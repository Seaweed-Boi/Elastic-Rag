import asyncio
import json
import time

import fakeredis
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from qdrant_client import QdrantClient, models


@pytest.fixture
def gateway(load, monkeypatch):
    for collector in list(REGISTRY._collector_to_names):
        REGISTRY.unregister(collector)
    module = load("services/api_gateway", "app")
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        module, "redis_client", fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
    )
    monkeypatch.setattr(module, "QUERY_TIMEOUT", 0.3)
    module.test_redis = fakeredis.FakeRedis(server=server, decode_responses=True)
    return module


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
    assert job["deadline"] > time.time()
    assert gateway.in_flight == {0: 0, 1: 0}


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
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 1, "deadline": deadline}
    worker.handle_job(r, make_qdrant(worker.QDRANT_COLLECTION), json.dumps(job))
    out = json.loads(r.lpop("job:llm_in:1"))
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
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 0}
    worker.handle_job(r, make_qdrant(worker.QDRANT_COLLECTION), json.dumps(job))
    assert "No LLM workers" in json.loads(r.get("job:completion:a"))["error"]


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
             "deadline": time.time() - 1}

    retriever = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    r.set("llm:alive:0", 1)
    retriever.handle_job(r, make_qdrant(retriever.QDRANT_COLLECTION), json.dumps(stale))
    assert r.llen("job:llm_in:0") == 0 and r.get("job:completion:a") is None

    llm = load("services/llm_generator", "worker")
    calls = []
    monkeypatch.setattr(llm, "generate", lambda *args: calls.append(args))
    llm.handle_job(r, json.dumps(stale))
    assert calls == [] and r.get("job:completion:a") is None

    encoder = load("services/encoder_service", "app")
    monkeypatch.setattr(encoder, "encode", lambda text: calls.append(text))
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    asyncio.run(encoder.handle_job(client, json.dumps(stale)))
    assert calls == []


def test_encoder_passes_job_on_with_its_vector(load, monkeypatch):
    encoder = load("services/encoder_service", "app")
    monkeypatch.setattr(encoder, "encode", lambda text: [0.5, 0.5])
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    job = {"job_id": "a", "query": "q", "replica_index": 0, "deadline": time.time() + 60}

    async def run():
        await encoder.handle_job(client, json.dumps(job))
        return json.loads(await client.lpop("job:retriever_in"))

    assert asyncio.run(run()) == {**job, "vector": [0.5, 0.5]}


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
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 0}
    worker.handle_job(r, QdrantClient(":memory:"), json.dumps(job))
    assert "Run the ingestion" in json.loads(r.get("job:completion:a"))["error"]


def test_llm_worker_reports_failures_as_errors(load, monkeypatch):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)

    def fail(prompt, job_id, deadline):
        raise RuntimeError("LLM returned HTTP 500")

    monkeypatch.setattr(worker, "generate", fail)
    worker.handle_job(r, json.dumps({"job_id": "a", "prompt": "p"}))
    result = json.loads(r.get("job:completion:a"))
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
