import asyncio
import json
import threading
import time

import fakeredis
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models


@pytest.fixture
def gateway(load, monkeypatch):
    module = load("services/api_gateway", "app")
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        module, "redis_client", fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
    )
    monkeypatch.setattr(module, "QUERY_TIMEOUT", 0.3)
    module.test_redis = fakeredis.FakeRedis(server=server, decode_responses=True)
    # The reply listener opens its own connection
    monkeypatch.setattr(
        module, "Redis", lambda **_: fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
    )
    return module


REPLIES = "gateway:replies:test"


def result_of(r):
    """The result a stage pushed to the gateway's reply list, or None."""
    raw = r.lindex(REPLIES, 0)
    return json.loads(raw) if raw else None


def finish_with(monkeypatch, gateway, result):
    async def wait(job_id, deadline):
        return result

    monkeypatch.setattr(gateway, "wait_for_result", wait)


def test_gateway_picks_least_loaded_live_replica(gateway):
    gateway.in_flight.update({0: 2, 1: 1})
    assert gateway.pick_replica([0, 1]) == 1
    assert gateway.pick_replica([0]) == 0


def test_gateway_without_workers_returns_503(gateway):
    assert TestClient(gateway.app).post("/query", json={"query": "hi"}).status_code == 503


def test_gateway_queues_job_for_the_live_replica(gateway, monkeypatch):
    gateway.test_redis.set("llm:alive:1", 1)
    finish_with(monkeypatch, gateway, {"answer": "yes", "retrieved_docs": ["doc"]})
    response = TestClient(gateway.app).post("/query", json={"query": "hi"})
    assert response.status_code == 200
    assert response.json()["selected_replica"] == "replica-2"
    assert response.json()["retrieved_docs"] == ["doc"]
    job = json.loads(gateway.test_redis.lpop("job:encoder_in"))
    assert (job["query"], job["replica_index"]) == ("hi", 1)
    assert job["deadline"] > time.time() >= job["created_at"]
    assert gateway.in_flight == {0: 0, 1: 0}


def test_gateway_delivers_replies_to_waiting_requests(gateway, monkeypatch):
    monkeypatch.setattr(gateway, "QUERY_TIMEOUT", 5)
    gateway.test_redis.set("llm:alive:0", 1)

    def pipeline():
        """Stands in for the workers: answers each job on its reply list."""
        for _ in range(3):
            _, raw = gateway.test_redis.blpop("job:encoder_in", timeout=5)
            job = json.loads(raw)
            reply = {"job_id": job["job_id"], "answer": f"re: {job['query']}"}
            gateway.test_redis.rpush(job["reply_to"], json.dumps(reply))

    worker = threading.Thread(target=pipeline)
    worker.start()
    with TestClient(gateway.app) as client:  # runs the reply listener
        answers = [client.post("/query", json={"query": q}).json()["answer"] for q in "abc"]
    worker.join()
    assert answers == ["re: a", "re: b", "re: c"]
    assert gateway.pending == {}


def test_gateway_ignores_late_and_malformed_replies(gateway):
    gateway.deliver(json.dumps({"job_id": "nobody-waiting", "answer": "late"}))
    gateway.deliver("not json")
    assert gateway.pending == {}


def test_gateway_metrics_report_queue_lengths(gateway):
    gateway.test_redis.rpush("job:llm_in:1", "a", "b")
    body = TestClient(gateway.app).get("/metrics").text
    assert 'rag_queue_length{queue="job:llm_in:1"} 2.0' in body
    assert 'rag_queue_length{queue="job:encoder_in"} 0.0' in body


def test_gateway_reports_the_replica_that_answered(gateway, monkeypatch):
    gateway.test_redis.set("llm:alive:0", 1)
    finish_with(monkeypatch, gateway, {"answer": "yes", "replica_index": 1})
    response = TestClient(gateway.app).post("/query", json={"query": "hi"})
    assert response.json()["selected_replica"] == "replica-2"


@pytest.mark.parametrize("query", ["   ", "x" * 2001])
def test_gateway_rejects_blank_and_huge_queries(gateway, query):
    gateway.test_redis.set("llm:alive:0", 1)
    assert TestClient(gateway.app).post("/query", json={"query": query}).status_code == 422


def test_gateway_reports_stage_errors(gateway, monkeypatch):
    gateway.test_redis.set("llm:alive:0", 1)
    finish_with(monkeypatch, gateway, {"error": "boom"})
    response = TestClient(gateway.app).post("/query", json={"query": "hi"})
    assert (response.status_code, response.json()["detail"]) == (502, "boom")


def test_gateway_times_out(gateway):
    gateway.test_redis.set("llm:alive:0", 1)
    assert TestClient(gateway.app).post("/query", json={"query": "hi"}).status_code == 504
    assert gateway.in_flight == {0: 0, 1: 0}


def make_qdrant(collection):
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        collection,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    qdrant.upsert(collection, points=[
        models.PointStruct(id=0, vector=[1, 0], payload={"document": "relevant"}),
        models.PointStruct(id=1, vector=[0, 1], payload={"document": "unrelated"}),
    ])
    return qdrant


def test_retriever_routes_to_chosen_worker(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    r.set("llm:alive:0", 1)
    r.set("llm:alive:1", 1)
    deadline = time.time() + 60
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 1, "deadline": deadline,
           "reply_to": REPLIES}
    worker.handle_job(r, make_qdrant(worker.QDRANT_COLLECTION), json.dumps(job))
    out = json.loads(r.lpop("job:llm_in:1"))
    assert out["reply_to"] == REPLIES
    assert out["retrieved_docs"] == ["relevant"]
    assert "relevant" in out["prompt"] and out["prompt"].endswith("q?")
    assert (out["replica_index"], out["deadline"]) == (1, deadline)


def test_retriever_reroutes_when_chosen_worker_is_down(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    r.set("llm:alive:0", 1)
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 1}
    worker.handle_job(r, make_qdrant(worker.QDRANT_COLLECTION), json.dumps(job))
    assert r.llen("job:llm_in:1") == 0
    assert json.loads(r.lpop("job:llm_in:0"))["replica_index"] == 0


def test_retriever_fails_fast_without_workers(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 0, "reply_to": REPLIES}
    worker.handle_job(r, make_qdrant(worker.QDRANT_COLLECTION), json.dumps(job))
    assert "No LLM workers" in result_of(r)["error"]


def test_retriever_finds_collection_through_alias(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    r.set("llm:alive:0", 1)
    qdrant = make_qdrant("rag_v1")
    qdrant.update_collection_aliases(change_aliases_operations=[
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name="rag_v1", alias_name=worker.QDRANT_COLLECTION)
        )
    ])
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 0}
    worker.handle_job(r, qdrant, json.dumps(job))
    assert json.loads(r.lpop("job:llm_in:0"))["retrieved_docs"] == ["relevant"]


def test_every_stage_drops_expired_jobs(load, monkeypatch):
    stale = {"job_id": "a", "query": "q", "vector": [1, 0], "prompt": "p", "replica_index": 0,
             "deadline": time.time() - 1, "reply_to": REPLIES}

    retriever = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    r.set("llm:alive:0", 1)
    retriever.handle_job(r, make_qdrant(retriever.QDRANT_COLLECTION), json.dumps(stale))
    assert r.llen("job:llm_in:0") == 0 and result_of(r) is None

    llm = load("services/llm_generator", "worker")
    calls = []
    monkeypatch.setattr(llm, "generate", lambda *args: calls.append(args))
    llm.handle_job(r, json.dumps(stale))
    assert calls == [] and result_of(r) is None

    encoder = load("services/encoder_service", "app")
    monkeypatch.setattr(encoder, "encode_batch", lambda texts: calls.append(texts))
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    asyncio.run(encoder.handle_batch(client, [json.dumps(stale)]))
    assert calls == []


def test_encoder_embeds_waiting_jobs_in_one_batch(load, monkeypatch):
    encoder = load("services/encoder_service", "app")
    monkeypatch.setattr(encoder, "BATCH_SIZE", 3)
    batches = []

    def encode_batch(texts):
        batches.append(texts)
        return [[float(len(t)), 0.0] for t in texts]

    monkeypatch.setattr(encoder, "encode_batch", encode_batch)
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    deadline = time.time() + 60
    jobs = [{"job_id": str(i), "query": "q" * i, "replica_index": 0, "deadline": deadline}
            for i in range(1, 5)]
    stale = {"job_id": "old", "query": "x", "deadline": time.time() - 1}

    async def run():
        for job in [jobs[0], stale, jobs[1], jobs[2], jobs[3]]:
            await client.rpush(encoder.QUEUE_IN, json.dumps(job))
        first = await encoder.take_batch(client)  # stops at BATCH_SIZE
        await encoder.handle_batch(client, first + ["not json"])
        await encoder.handle_batch(client, await encoder.take_batch(client))
        return [json.loads(raw) for raw in await client.lrange("job:retriever_in", 0, -1)]

    out = asyncio.run(run())
    assert batches == [["q", "qq"], ["qqq", "qqqq"]]  # the expired job is dropped
    assert out == [{**job, "vector": [float(i), 0.0]} for i, job in enumerate(jobs, 1)]


def test_encoder_reports_failures_for_every_job_in_the_batch(load, monkeypatch):
    encoder = load("services/encoder_service", "app")

    def broken(texts):
        raise RuntimeError("model missing")

    monkeypatch.setattr(encoder, "encode_batch", broken)
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    jobs = [json.dumps({"job_id": job_id, "query": "q", "reply_to": REPLIES}) for job_id in ("a", "b")]

    async def run():
        await encoder.handle_batch(client, jobs)
        return [json.loads(raw) for raw in await client.lrange(REPLIES, 0, -1)]

    results = asyncio.run(run())
    assert [r["job_id"] for r in results] == ["a", "b"]
    assert all("model missing" in r["error"] for r in results)


def test_workers_put_back_unfinished_jobs_after_a_crash(load):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    r.rpush(worker.QUEUE_IN, "newer")
    r.rpush(worker.PROCESSING, "interrupted")
    worker.recover(r)
    assert r.llen(worker.PROCESSING) == 0
    assert r.lrange(worker.QUEUE_IN, 0, -1) == ["interrupted", "newer"]


def test_retriever_reports_missing_collection(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 0, "reply_to": REPLIES}
    worker.handle_job(r, QdrantClient(":memory:"), json.dumps(job))
    assert "Run the ingestion" in result_of(r)["error"]


def test_llm_worker_reports_failures_as_errors(load, monkeypatch):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)

    def fail(prompt, job_id, deadline):
        raise RuntimeError("LLM returned HTTP 500")

    monkeypatch.setattr(worker, "generate", fail)
    worker.handle_job(r, json.dumps({"job_id": "a", "prompt": "p", "reply_to": REPLIES}))
    result = result_of(r)
    assert "HTTP 500" in result["error"] and "answer" not in result
    assert result["replica_index"] == worker.REPLICA_INDEX


class Reply:
    def __init__(self, status, body=None):
        self.status_code, self.ok, self.body = status, status < 400, body

    def json(self):
        return self.body


def test_llm_client_calls_openai_compatible_api_and_retries(load, monkeypatch):
    client = load("services/llm_generator", "llm_client")
    monkeypatch.setattr(client, "API_BASE", "https://llm.test/v1")
    monkeypatch.setattr(client, "API_KEY", "key")
    monkeypatch.setattr(client, "MODEL", "some-model")
    monkeypatch.setattr(client, "BACKOFF", 0)
    replies = [Reply(500), Reply(200, {"choices": [{"message": {"content": "hello"}}]})]
    calls = []

    def post(url, json, headers, timeout):
        calls.append((url, json["model"], headers))
        return replies.pop(0)

    monkeypatch.setattr(client.requests, "post", post)
    assert client.generate("p") == "hello"
    assert calls == [
        ("https://llm.test/v1/chat/completions", "some-model", {"Authorization": "Bearer key"})
    ] * 2


def test_llm_client_does_not_retry_bad_requests(load, monkeypatch):
    client = load("services/llm_generator", "llm_client")
    calls = []
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: calls.append(1) or Reply(401))
    with pytest.raises(client.LLMError, match="401"):
        client.generate("p")
    assert len(calls) == 1


def test_llm_client_stays_within_the_deadline(load, monkeypatch):
    client = load("services/llm_generator", "llm_client")
    timeouts = []

    def post(url, json, headers, timeout):
        timeouts.append(timeout)
        return Reply(200, {"answer": "ok"})

    monkeypatch.setattr(client.requests, "post", post)
    assert client.generate("p", deadline=time.time() + 3) == "ok"
    assert 0 < timeouts[0] <= 3
    with pytest.raises(client.LLMError, match="deadline"):
        client.generate("p", deadline=time.time() - 1)
    assert len(timeouts) == 1


def mock_answer(load, monkeypatch, prompt):
    mock = load("services/mock_llm", "app")
    monkeypatch.setattr(mock.time, "sleep", lambda _: None)
    response = TestClient(mock.app).post("/generate", json={"prompt": prompt, "job_id": "a"})
    return mock, response.json()["answer"]


def test_mock_llm_answers_from_the_top_retrieved_passage(load, monkeypatch):
    retriever = load("services/retriever_service", "worker")
    prompt = retriever.build_prompt("What is caching?", ["Caching is fast.", "Other text."])
    _, answer = mock_answer(load, monkeypatch, prompt)
    assert answer == "(mock) From the documents: Caching is fast."


def test_mock_llm_without_passages_matches_only_the_question(load, monkeypatch):
    retriever = load("services/retriever_service", "worker")
    prompt = retriever.build_prompt("What is Kubernetes?", [])
    mock, answer = mock_answer(load, monkeypatch, prompt)
    assert answer == mock.MOCK_RESPONSES["kubernetes"]


def test_chunking_splits_paragraphs_and_long_text(load):
    ingestion = load("utils", "ingestion")
    assert ingestion.chunk_text("one\ntwo\n\n\n\nthree") == ["one two", "three"]
    chunks = ingestion.chunk_text("word " * 100, max_chars=50)
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks).split() == ["word"] * 100


def fake_encoder(model="m"):
    def encode(text):
        return [float(len(text)), 1.0], model
    return encode


def served(qdrant, name):
    points = qdrant.scroll(name, with_payload=True)[0]
    return sorted(p.payload["document"] for p in points)


def test_ingestion_switches_alias_and_skips_unchanged_corpus(load):
    ingestion = load("utils", "ingestion")
    qdrant = QdrantClient(":memory:")
    alias = ingestion.COLLECTION

    assert ingestion.ingest(qdrant, ["a", "bb"], fake_encoder())
    first = ingestion.alias_target(qdrant)
    assert served(qdrant, alias) == ["a", "bb"]

    assert not ingestion.ingest(qdrant, ["a", "bb"], fake_encoder())  # unchanged
    assert ingestion.alias_target(qdrant) == first

    assert ingestion.ingest(qdrant, ["a", "bb"], fake_encoder("other-model"))  # new model
    assert ingestion.ingest(qdrant, ["ccc"], fake_encoder("other-model"))  # new corpus
    assert served(qdrant, alias) == ["ccc"]
    names = {c.name for c in qdrant.get_collections().collections}
    assert names == {ingestion.alias_target(qdrant)}  # old versions are cleaned up


def test_forced_ingestion_never_removes_the_served_collection(load, monkeypatch):
    ingestion = load("utils", "ingestion")
    qdrant = QdrantClient(":memory:")
    ingestion.ingest(qdrant, ["a"], fake_encoder())
    first = ingestion.alias_target(qdrant)
    deleted = []
    real_delete = qdrant.delete_collection
    monkeypatch.setattr(qdrant, "delete_collection", lambda name: deleted.append(name) or real_delete(name))

    assert ingestion.ingest(qdrant, ["a"], fake_encoder(), force=True)
    forced = ingestion.alias_target(qdrant)
    assert forced != first and deleted == [first]  # old one removed only after the switch
    assert served(qdrant, ingestion.COLLECTION) == ["a"]
    assert not ingestion.ingest(qdrant, ["a"], fake_encoder())  # forced copy counts as current
    assert ingestion.ingest(qdrant, ["a"], fake_encoder(), force=True)


def test_ingestion_replaces_a_collection_from_the_old_layout(load):
    ingestion = load("utils", "ingestion")
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        ingestion.COLLECTION,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    assert ingestion.ingest(qdrant, ["new"], fake_encoder())
    assert served(qdrant, ingestion.COLLECTION) == ["new"]


def test_ingestion_failure_keeps_serving_old_data(load):
    ingestion = load("utils", "ingestion")
    qdrant = QdrantClient(":memory:")
    ingestion.ingest(qdrant, ["old"], fake_encoder())

    def broken(text):
        if text == "second":
            raise RuntimeError("encoder down")
        return [1.0, 0.0], "m"

    with pytest.raises(RuntimeError):
        ingestion.ingest(qdrant, ["first", "second"], broken)
    assert served(qdrant, ingestion.COLLECTION) == ["old"]


class Running:
    """Stands in for a background task that is still running."""

    def done(self):
        return False


def down_redis():
    server = fakeredis.FakeServer()
    server.connected = False
    return fakeredis.FakeAsyncRedis(server=server)


def failing(response):
    return {name for name, check in response.json()["checks"].items() if check["status"] != "ok"}


def test_gateway_is_ready_once_its_reply_listener_runs(gateway):
    assert failing(TestClient(gateway.app).get("/ready")) == {"reply_listener"}
    with TestClient(gateway.app) as client:  # runs the lifespan, which starts the listener
        response = client.get("/ready")
    assert (response.status_code, response.json()["status"]) == (200, "ok")


def test_gateway_is_not_ready_without_redis(gateway, monkeypatch):
    monkeypatch.setattr(gateway, "redis_client", down_redis())
    monkeypatch.setattr(gateway, "listener", Running())
    response = TestClient(gateway.app).get("/ready")
    assert (response.status_code, failing(response)) == (503, {"redis"})


def test_encoder_is_ready_only_once_the_model_has_loaded(load, monkeypatch):
    encoder = load("services/encoder_service", "app")
    monkeypatch.setattr(encoder, "ready_client", fakeredis.FakeAsyncRedis())
    monkeypatch.setattr(encoder, "worker", Running())
    client = TestClient(encoder.app)

    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["checks"]["model"]["status"] == "loading"

    monkeypatch.setattr(encoder, "_model_error", "no network")
    assert client.get("/ready").json()["checks"]["model"]["error"] == "no network"

    monkeypatch.setattr(encoder, "_model", object())
    assert client.get("/ready").status_code == 200

    monkeypatch.setattr(encoder, "ready_client", down_redis())
    assert failing(client.get("/ready")) == {"redis"}


def test_encoder_retries_loading_the_model(load, monkeypatch):
    encoder = load("services/encoder_service", "app")
    monkeypatch.setattr(encoder, "MODEL_RETRY_SECONDS", 0)
    attempts = []

    def get_model():
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("no network")

    monkeypatch.setattr(encoder, "get_model", get_model)
    asyncio.run(encoder.load_model())
    assert len(attempts) == 3 and encoder._model_error is None


def test_llm_generator_is_ready_while_its_worker_sends_heartbeats(load, monkeypatch):
    import httpx

    app = load("services/llm_generator", "app")
    redis_client = fakeredis.FakeAsyncRedis()
    monkeypatch.setattr(app, "redis_client", redis_client)
    mock_up = True

    def mock_llm(request):
        assert request.url.path == "/live"
        return httpx.Response(200 if mock_up else 500)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        app.httpx, "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(mock_llm), **kwargs),
    )
    client = TestClient(app.app)
    assert failing(client.get("/ready")) == {"queue_worker"}

    asyncio.run(redis_client.set(f"llm:alive:{app.REPLICA_INDEX}", 1))
    assert client.get("/ready").status_code == 200

    mock_up = False
    assert failing(client.get("/ready")) == {"mock_llm"}

    # With a real LLM API configured, the mock isn't checked (and the API isn't called)
    monkeypatch.setattr(app.llm_client, "API_BASE", "https://llm.example/v1")
    response = client.get("/ready")
    assert response.status_code == 200 and "mock_llm" not in response.json()["checks"]


def test_mock_llm_is_always_ready(load):
    assert TestClient(load("services/mock_llm", "app").app).get("/ready").status_code == 200
