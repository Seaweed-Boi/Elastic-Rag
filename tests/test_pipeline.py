import asyncio
import json
import threading
import time

import fakeredis
import pytest
from fastapi.testclient import TestClient
from prometheus_client import generate_latest
from qdrant_client import AsyncQdrantClient, QdrantClient, models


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


def beat(r, worker="w1", age=0.0):
    """Register an LLM worker whose last heartbeat was `age` seconds ago."""
    r.zadd("llm:workers", {worker: time.time() - age})


def finish_with(monkeypatch, gateway, result):
    async def wait(job_id, deadline):
        return result

    monkeypatch.setattr(gateway, "wait_for_result", wait)


def test_gateway_without_live_workers_returns_503(gateway):
    client = TestClient(gateway.app)
    assert client.post("/query", json={"query": "hi"}).status_code == 503
    beat(gateway.test_redis, age=11)  # heartbeats stopped: no longer counts
    assert client.post("/query", json={"query": "hi"}).status_code == 503


def test_gateway_queues_the_job_and_reports_who_answered(gateway, monkeypatch):
    beat(gateway.test_redis)
    source = {"text": "doc", "score": 0.82, "rerank_score": 5.2, "document": "corpus.txt", "chunk": 4}
    finish_with(monkeypatch, gateway, {
        "answer": "yes", "retrieved_docs": ["doc"], "sources": [source], "worker_id": "w1",
    })
    response = TestClient(gateway.app).post("/query", json={"query": "hi"})
    assert response.status_code == 200
    assert response.json()["answered_by"] == "w1"
    assert response.json()["retrieved_docs"] == ["doc"]
    assert response.json()["sources"] == [source]
    job = json.loads(gateway.test_redis.lpop("job:encoder_in"))
    assert job["query"] == "hi"
    assert job["deadline"] > time.time() >= job["created_at"]


def test_gateway_delivers_replies_to_waiting_requests(gateway, monkeypatch):
    monkeypatch.setattr(gateway, "QUERY_TIMEOUT", 5)
    beat(gateway.test_redis)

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


def read_events(response):
    """The (event, data) pairs of a server-sent event stream."""
    events, event = [], None
    for line in response.iter_lines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            events.append((event, json.loads(line[6:])))
    return events


def stream_pipeline(gateway, *replies, delay=0):
    """Stands in for the workers: answers one job with the given messages."""
    def run():
        _, raw = gateway.test_redis.blpop("job:encoder_in", timeout=5)
        job = json.loads(raw)
        assert job["stream"] is True
        time.sleep(delay)
        for reply in replies:
            gateway.test_redis.rpush(job["reply_to"], json.dumps({"job_id": job["job_id"], **reply}))

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_gateway_streams_the_answer_as_server_sent_events(gateway, monkeypatch):
    monkeypatch.setattr(gateway, "QUERY_TIMEOUT", 5)
    beat(gateway.test_redis)
    sources = [{"text": "doc", "score": 0.8, "rerank_score": 3.1, "document": "corpus.txt", "chunk": 1}]
    thread = stream_pipeline(
        gateway,
        {"type": "start", "sources": sources, "worker_id": "w1"},
        {"type": "delta", "text": "Hel"},
        {"type": "delta", "text": "lo"},
        {"answer": "Hello", "retrieved_docs": ["doc"], "sources": sources, "worker_id": "w1"},
    )
    with TestClient(gateway.app) as client:  # runs the reply listener
        with client.stream("POST", "/query/stream", json={"query": "hi"}) as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            events = read_events(response)
        metrics = client.get("/metrics").text
    thread.join()
    assert [name for name, _ in events] == ["start", "delta", "delta", "done"]
    assert events[0][1]["sources"] == sources and events[0][1]["answered_by"] == "w1"
    assert "".join(data["text"] for name, data in events if name == "delta") == "Hello"
    done = events[-1][1]
    assert (done["answer"], done["sources"], done["answered_by"]) == ("Hello", sources, "w1")
    assert gateway.pending == {}
    assert "api_gateway_first_token_seconds_count 1.0" in metrics
    assert 'api_gateway_queries_total{status="success"} 1.0' in metrics


def test_gateway_streams_pipeline_errors_as_error_events(gateway, monkeypatch):
    monkeypatch.setattr(gateway, "QUERY_TIMEOUT", 5)
    beat(gateway.test_redis)
    thread = stream_pipeline(gateway, {"error": "Encoding failed: boom"})
    with TestClient(gateway.app) as client:
        with client.stream("POST", "/query/stream", json={"query": "hi"}) as response:
            events = read_events(response)
    thread.join()
    assert events == [("error", {"status": 502, "detail": "Encoding failed: boom"})]
    assert gateway.query_counter.labels(status="error")._value.get() == 1


def test_gateway_keeps_a_quiet_stream_open(gateway, monkeypatch):
    monkeypatch.setattr(gateway, "QUERY_TIMEOUT", 5)
    monkeypatch.setattr(gateway, "KEEPALIVE_SECONDS", 0.05)
    beat(gateway.test_redis)
    thread = stream_pipeline(gateway, {"answer": "late"}, delay=0.5)
    with TestClient(gateway.app) as client:
        with client.stream("POST", "/query/stream", json={"query": "hi"}) as response:
            lines = list(response.iter_lines())
    thread.join()
    assert ": keep-alive" in lines and "event: done" in lines


def test_gateway_cancels_a_stream_that_times_out(gateway):
    beat(gateway.test_redis)
    with TestClient(gateway.app).stream("POST", "/query/stream", json={"query": "hi"}) as response:
        events = read_events(response)
    assert events == [("error", {"status": 504, "detail": "Job timed out before completion"})]
    job = json.loads(gateway.test_redis.lpop("job:encoder_in"))
    assert gateway.test_redis.exists(gateway.CANCEL_PREFIX + job["job_id"])


def test_gateway_refuses_streams_before_they_start(gateway, monkeypatch):
    client = TestClient(gateway.app)
    response = client.post("/query/stream", json={"query": "hi"})
    assert (response.status_code, response.json()["detail"]) == (503, "No LLM workers are available")
    monkeypatch.setattr(gateway.access, "API_KEYS", ["key"])
    assert client.post("/query/stream", json={"query": "hi"}).status_code == 401
    assert client.post("/query/stream", json={"query": " "}, headers={"X-API-Key": "key"}).status_code == 422


def test_gateway_gives_queries_only_their_final_result(gateway):
    async def run():
        future = asyncio.get_running_loop().create_future()
        gateway.pending["j"] = future
        gateway.deliver(json.dumps({"job_id": "j", "type": "start", "sources": []}))
        gateway.deliver(json.dumps({"job_id": "j", "type": "delta", "text": "x"}))
        assert not future.done()
        gateway.deliver(json.dumps({"job_id": "j", "answer": "x"}))
        assert future.result()["answer"] == "x"
        gateway.pending.clear()
    asyncio.run(run())


def test_gateway_ignores_late_and_malformed_replies(gateway):
    gateway.deliver(json.dumps({"job_id": "nobody-waiting", "answer": "late"}))
    gateway.deliver("not json")
    assert gateway.pending == {}


def test_gateway_metrics_report_queue_lengths(gateway):
    gateway.test_redis.rpush("job:llm_in", "a", "b")
    beat(gateway.test_redis, "w1")
    beat(gateway.test_redis, "w2")
    beat(gateway.test_redis, "gone", age=30)
    body = TestClient(gateway.app).get("/metrics").text
    assert 'rag_queue_length{queue="job:llm_in"} 2.0' in body
    assert 'rag_queue_length{queue="job:encoder_in"} 0.0' in body
    assert "rag_llm_workers 2.0" in body


@pytest.mark.parametrize("query", ["   ", "x" * 2001])
def test_gateway_rejects_blank_and_huge_queries(gateway, query):
    beat(gateway.test_redis)
    assert TestClient(gateway.app).post("/query", json={"query": query}).status_code == 422


def test_gateway_reports_stage_errors(gateway, monkeypatch):
    beat(gateway.test_redis)
    finish_with(monkeypatch, gateway, {"error": "boom"})
    response = TestClient(gateway.app).post("/query", json={"query": "hi"})
    assert (response.status_code, response.json()["detail"]) == (502, "boom")


def test_gateway_times_out(gateway):
    beat(gateway.test_redis)
    assert TestClient(gateway.app).post("/query", json={"query": "hi"}).status_code == 504
    assert gateway.pending == {}


def test_gateway_requires_a_valid_api_key_once_keys_are_set(gateway, monkeypatch):
    monkeypatch.setattr(gateway.access, "API_KEYS", ["key-one", "key-two"])
    beat(gateway.test_redis)
    finish_with(monkeypatch, gateway, {"answer": "yes"})
    client = TestClient(gateway.app)
    query = {"query": "hi"}

    missing = client.post("/query", json=query)
    assert (missing.status_code, missing.headers["www-authenticate"]) == (401, "Bearer")
    assert client.post("/query", json=query, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.post("/query", json=query, headers={"X-API-Key": "key-one "}).status_code == 401
    assert client.post("/query", json=query, headers={"Authorization": "Bearer key-two"}).status_code == 200
    assert client.post("/query", json=query, headers={"X-API-Key": "key-one"}).status_code == 200
    # Health checks and Prometheus need no key
    for path in ("/live", "/metrics"):
        assert client.get(path).status_code == 200
    assert 'api_gateway_rejected_total{reason="unauthorized"} 3.0' in client.get("/metrics").text


def test_gateway_rate_limits_each_client(gateway, monkeypatch):
    monkeypatch.setattr(gateway.access, "API_KEYS", ["key-one", "key-two"])
    monkeypatch.setattr(gateway.access, "RATE_LIMIT_PER_MINUTE", 2)
    beat(gateway.test_redis)
    finish_with(monkeypatch, gateway, {"answer": "yes"})
    client = TestClient(gateway.app)

    def ask(key):
        return client.post("/query", json={"query": "hi"}, headers={"X-API-Key": key})

    assert [ask("key-one").status_code for _ in range(3)] == [200, 200, 429]
    limited = ask("key-one")
    assert limited.status_code == 429 and 1 <= int(limited.headers["retry-after"]) <= 60
    assert ask("key-two").status_code == 200  # its own limit
    # Redis stores a hash of the key, not the key
    assert not any("key-one" in name for name in gateway.test_redis.keys("ratelimit:*"))
    body = client.get("/metrics").text
    assert 'api_gateway_rejected_total{reason="rate_limited"} 2.0' in body
    assert 'api_gateway_queries_total{status="rate_limited"} 2.0' in body


def test_rate_limit_window_slides_and_refusals_do_not_count(load, monkeypatch):
    access = load("services/api_gateway", "access")
    monkeypatch.setattr(access, "RATE_LIMIT_PER_MINUTE", 2)
    r = fakeredis.FakeAsyncRedis()

    async def status(now):
        try:
            await access.check_rate_limit(r, "ip:1.2.3.4", now=now)
            return "ok"
        except access.HTTPException as exc:
            return f"{exc.status_code} after {exc.headers['Retry-After']}"

    async def run():
        return [await status(t) for t in (0, 1, 2, 30, 60.5, 61.5, 62)]

    # At 60.5 the query from 0 has left the window; refused queries never entered it
    assert asyncio.run(run()) == [
        "ok", "ok", "429 after 58", "429 after 30", "ok", "ok", "429 after 59",
    ]


def test_gateway_without_keys_limits_each_ip(gateway, monkeypatch):
    monkeypatch.setattr(gateway.access, "RATE_LIMIT_PER_MINUTE", 1)
    beat(gateway.test_redis)
    finish_with(monkeypatch, gateway, {"answer": "yes"})
    client = TestClient(gateway.app)
    assert [client.post("/query", json={"query": "hi"}).status_code for _ in range(2)] == [200, 429]
    assert gateway.test_redis.keys("ratelimit:*") == ["ratelimit:ip:testclient"]


def make_qdrant(collection):
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        collection,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    qdrant.upsert(collection, points=[
        models.PointStruct(id=0, vector=[1, 0], payload={"document": "relevant", "source": "notes.txt", "chunk": 3}),
        models.PointStruct(id=1, vector=[0, 1], payload={"document": "unrelated", "source": "notes.txt", "chunk": 4}),
    ])
    return qdrant


def test_retriever_builds_the_prompt_for_the_shared_llm_queue(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    beat(r)
    deadline = time.time() + 60
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "deadline": deadline, "reply_to": REPLIES}
    worker.handle_job(r, make_qdrant(worker.QDRANT_COLLECTION), json.dumps(job))
    out = json.loads(r.lpop("job:llm_in"))
    assert out["reply_to"] == REPLIES
    assert out["retrieved_docs"] == ["relevant"]
    # "unrelated" is below SCORE_THRESHOLD
    assert out["sources"] == [{"text": "relevant", "score": 1.0, "document": "notes.txt", "chunk": 3}]
    assert "relevant" in out["prompt"] and out["prompt"].endswith("q?")
    assert out["deadline"] == deadline
    assert "stream" not in out
    worker.handle_job(r, make_qdrant(worker.QDRANT_COLLECTION), json.dumps({**job, "stream": True}))
    assert json.loads(r.lpop("job:llm_in"))["stream"] is True


def reranking(worker, monkeypatch, handler):
    """Turn reranking on, with `handler` standing in for the encoder's /rerank."""
    import httpx
    monkeypatch.setattr(worker, "RERANK_MODEL", "tiny")
    monkeypatch.setattr(worker, "_rerank_failing", False)
    monkeypatch.setattr(worker, "http", httpx.Client(transport=httpx.MockTransport(handler)))


def make_ranked_qdrant(collection, texts):
    """Chunks whose similarity to the vector [1, 0] falls in the order given."""
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(collection, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    qdrant.upsert(collection, points=[
        models.PointStruct(id=i, vector=[1, i * 0.1], payload={"document": text, "source": "d.txt", "chunk": i})
        for i, text in enumerate(texts)
    ])
    return qdrant


def test_retriever_reranks_the_candidates_and_drops_irrelevant_ones(load, monkeypatch):
    import httpx
    worker = load("services/retriever_service", "worker")
    sent = []

    def encoder(request):
        body = json.loads(request.content)
        sent.append(body)
        scores = {"best": 7.5, "good": 2.0, "fine": 0.5, "off-topic": -9.0}
        return httpx.Response(200, json={"scores": [scores[t] for t in body["texts"]], "model": "tiny"})

    reranking(worker, monkeypatch, encoder)
    qdrant = make_ranked_qdrant(worker.QDRANT_COLLECTION, ["off-topic", "fine", "good", "best"])
    hits = worker.retrieve(qdrant, [1, 0], "q?")
    assert [h["text"] for h in hits] == ["best", "good", "fine"]  # reranked; top K_HITS
    assert hits[0]["rerank_score"] == 7.5 and 0 < hits[0]["score"] < 1
    assert sent[0]["query"] == "q?" and len(sent[0]["texts"]) == 4  # every candidate

    monkeypatch.setattr(worker, "RERANK_THRESHOLD", 1.0)
    assert [h["text"] for h in worker.retrieve(qdrant, [1, 0], "q?")] == ["best", "good"]


def test_retriever_falls_back_to_similarity_when_reranking_fails(load, monkeypatch, capsys):
    import httpx
    worker = load("services/retriever_service", "worker")
    reranking(worker, monkeypatch, lambda request: httpx.Response(503, json={"detail": "loading"}))
    qdrant = make_ranked_qdrant(worker.QDRANT_COLLECTION, ["a", "b", "c", "d"])
    for _ in range(3):
        hits = worker.retrieve(qdrant, [1, 0], "q?")
        assert [h["text"] for h in hits] == ["a", "b", "c"] and "rerank_score" not in hits[0]
    assert capsys.readouterr().out.count("Reranking failed") == 1  # logged once, not per query
    assert "rag_rerank_fallbacks_total 3.0" in generate_latest().decode()

    reranking(worker, monkeypatch, lambda request: httpx.Response(
        200, json={"scores": [1.0] * len(json.loads(request.content)["texts"]), "model": "tiny"}))
    monkeypatch.setattr(worker, "_rerank_failing", True)
    assert worker.retrieve(qdrant, [1, 0], "q?")[0]["rerank_score"] == 1.0
    assert "Reranking works again" in capsys.readouterr().out


def test_retriever_fails_fast_without_workers(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    beat(r, age=11)  # heartbeats stopped
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "reply_to": REPLIES}
    worker.handle_job(r, make_qdrant(worker.QDRANT_COLLECTION), json.dumps(job))
    assert "No LLM workers" in result_of(r)["error"]


def test_retriever_finds_collection_through_alias(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    beat(r)
    qdrant = make_qdrant("rag_v1")
    qdrant.update_collection_aliases(change_aliases_operations=[
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name="rag_v1", alias_name=worker.QDRANT_COLLECTION)
        )
    ])
    job = {"job_id": "a", "query": "q?", "vector": [1, 0]}
    worker.handle_job(r, qdrant, json.dumps(job))
    assert json.loads(r.lpop("job:llm_in"))["retrieved_docs"] == ["relevant"]


def test_retriever_reads_chunks_loaded_by_older_versions(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    beat(r)
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        worker.QDRANT_COLLECTION, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    qdrant.upsert(worker.QDRANT_COLLECTION, points=[
        models.PointStruct(id=7, vector=[1, 0], payload={"document": "old"}),
    ])
    worker.handle_job(r, qdrant, json.dumps({"job_id": "a", "query": "q?", "vector": [1, 0]}))
    source = json.loads(r.lpop("job:llm_in"))["sources"][0]
    assert (source["document"], source["chunk"]) == (None, 7)


def test_every_stage_drops_expired_jobs(load, monkeypatch):
    stale = {"job_id": "a", "query": "q", "vector": [1, 0], "prompt": "p", 
             "deadline": time.time() - 1, "reply_to": REPLIES}

    retriever = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    beat(r)
    retriever.handle_job(r, make_qdrant(retriever.QDRANT_COLLECTION), json.dumps(stale))
    assert r.llen("job:llm_in") == 0 and result_of(r) is None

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
    jobs = [{"job_id": str(i), "query": "q" * i, "deadline": deadline}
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


def test_llm_workers_put_back_the_jobs_of_dead_workers(load):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    r.rpush(worker.QUEUE_IN, "new")
    r.rpush(worker.PROCESSING_PREFIX + "dead", "d1", "d2")
    r.rpush(worker.PROCESSING_PREFIX + "alive", "a1")
    r.rpush(worker.PROCESSING, "mine")
    beat(r, "dead", age=30)
    beat(r, "alive")
    beat(r, worker.WORKER_ID, age=30)  # only cut off from Redis: never reaps itself
    worker.reap_dead_workers(r)
    assert r.lrange(worker.QUEUE_IN, 0, -1) == ["d1", "d2", "new"]  # oldest first
    assert r.lrange(worker.PROCESSING_PREFIX + "alive", 0, -1) == ["a1"]
    assert r.lrange(worker.PROCESSING, 0, -1) == ["mine"]
    assert set(r.zrange("llm:workers", 0, -1)) == {"alive", worker.WORKER_ID}


def test_llm_worker_finishes_its_jobs_and_unregisters_when_stopped(load, monkeypatch):
    worker = load("services/llm_generator", "worker")
    server = fakeredis.FakeServer()
    r = fakeredis.FakeRedis(server=server, decode_responses=True)
    monkeypatch.setattr(worker, "connect", lambda: fakeredis.FakeRedis(server=server, decode_responses=True))
    monkeypatch.setattr(worker, "start_http_server", lambda port: None)
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)  # only allowed on the main thread
    monkeypatch.setattr(worker, "BLOCK_SECONDS", 0.2)
    monkeypatch.setattr(worker, "CONCURRENCY", 2)
    started = threading.Event()

    def slow_generate(prompt, job_id, deadline):
        started.set()
        time.sleep(0.5)
        return f"answer to {prompt}"

    monkeypatch.setattr(worker, "generate", slow_generate)
    main = threading.Thread(target=worker.main)
    main.start()
    r.rpush(worker.QUEUE_IN, json.dumps({"job_id": "a", "prompt": "p", "reply_to": REPLIES}))
    assert started.wait(5)
    assert worker.WORKER_ID in r.zrange("llm:workers", 0, -1)

    worker.stop()  # what SIGTERM calls, while job "a" is still running
    r.rpush(worker.QUEUE_IN, "left for another worker")
    main.join(5)
    assert not main.is_alive()
    assert result_of(r)["answer"] == "answer to p"  # the running job was finished
    assert r.lrange(worker.QUEUE_IN, 0, -1) == ["left for another worker"]
    assert r.zrange("llm:workers", 0, -1) == []  # unregistered
    assert r.llen(worker.PROCESSING) == 0


def test_retriever_reports_missing_collection(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "reply_to": REPLIES}
    worker.handle_job(r, QdrantClient(":memory:"), json.dumps(job))
    assert "Run the ingestion" in result_of(r)["error"]


def test_llm_worker_passes_the_sources_on_with_the_answer(load, monkeypatch):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(worker, "generate", lambda prompt, job_id, deadline: "the answer")
    sources = [{"text": "doc", "score": 0.7, "chunk": 2}]
    job = {"job_id": "a", "prompt": "p", "retrieved_docs": ["doc"], "sources": sources, "reply_to": REPLIES}
    worker.handle_job(r, json.dumps(job))
    result = result_of(r)
    assert (result["answer"], result["retrieved_docs"], result["sources"]) == ("the answer", ["doc"], sources)


def test_gateway_answers_without_sources_from_older_workers(gateway, monkeypatch):
    beat(gateway.test_redis)
    finish_with(monkeypatch, gateway, {"answer": "yes", "retrieved_docs": ["doc"]})
    assert TestClient(gateway.app).post("/query", json={"query": "hi"}).json()["sources"] == []


def test_llm_worker_reports_failures_as_errors(load, monkeypatch):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)

    def fail(prompt, job_id, deadline):
        raise RuntimeError("LLM returned HTTP 500")

    monkeypatch.setattr(worker, "generate", fail)
    worker.handle_job(r, json.dumps({"job_id": "a", "prompt": "p", "reply_to": REPLIES}))
    result = result_of(r)
    assert "HTTP 500" in result["error"] and "answer" not in result
    assert result["worker_id"] == worker.WORKER_ID


class Reply:
    def __init__(self, status, body=None, lines=()):
        self.status_code, self.ok, self.body, self.lines = status, status < 400, body, lines
        self.closed = False

    def json(self):
        return self.body

    def iter_lines(self, decode_unicode=False):
        for line in self.lines:
            if isinstance(line, Exception):
                raise line
            yield line

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_llm_client_calls_openai_compatible_api_and_retries(load, monkeypatch):
    client = load("services/llm_generator", "llm_client")
    monkeypatch.setattr(client, "API_BASE", "https://llm.test/v1")
    monkeypatch.setattr(client, "API_KEY", "key")
    monkeypatch.setattr(client, "MODEL", "some-model")
    monkeypatch.setattr(client, "BACKOFF", 0)
    replies = [Reply(500), Reply(200, {"choices": [{"message": {"content": "hello"}}]})]
    calls = []

    def post(url, json, headers, timeout, stream):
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

    def post(url, json, headers, timeout, stream):
        timeouts.append(timeout)
        return Reply(200, {"answer": "ok"})

    monkeypatch.setattr(client.requests, "post", post)
    assert client.generate("p", deadline=time.time() + 3) == "ok"
    assert 0 < timeouts[0] <= 3
    with pytest.raises(client.LLMError, match="deadline"):
        client.generate("p", deadline=time.time() - 1)
    assert len(timeouts) == 1


def sse_lines(*events, done=True):
    lines = []
    for event in events:
        lines += [f"data: {json.dumps(event)}", ""]
    return lines + (["data: [DONE]", ""] if done else [])


def test_llm_client_streams_from_an_openai_compatible_api(load, monkeypatch):
    client = load("services/llm_generator", "llm_client")
    monkeypatch.setattr(client, "API_BASE", "https://llm.test/v1")
    monkeypatch.setattr(client, "MODEL", "some-model")
    monkeypatch.setattr(client, "BACKOFF", 0)
    body = sse_lines(
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [], "usage": {"total_tokens": 3}},
    )
    replies = [Reply(503), Reply(200, lines=[": comment", *body])]
    sent = []

    def post(url, json, headers, timeout, stream):
        sent.append((json["stream"], stream))
        return replies.pop(0)

    monkeypatch.setattr(client.requests, "post", post)
    assert list(client.generate_stream("p")) == ["Hel", "lo"]
    assert sent == [(True, True)] * 2  # retried: nothing had been sent yet


def test_llm_client_streams_from_the_mock_and_reports_failures(load, monkeypatch):
    client = load("services/llm_generator", "llm_client")
    reply = Reply(200, lines=sse_lines({"text": "a "}, {"text": "b"}))
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: reply)
    assert "".join(client.generate_stream("p")) == "a b"
    assert reply.closed

    monkeypatch.setattr(client.requests, "post", lambda *a, **k: Reply(200, lines=sse_lines()))
    with pytest.raises(client.LLMError, match="empty"):
        list(client.generate_stream("p"))
    broken = Reply(200, lines=[*sse_lines({"text": "a"}, done=False), client.requests.ConnectionError()])
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: broken)
    stream = client.generate_stream("p")
    assert next(stream) == "a"
    with pytest.raises(client.LLMError, match="stream failed"):
        next(stream)


def test_llm_client_stream_stops_at_the_deadline(load, monkeypatch):
    client = load("services/llm_generator", "llm_client")
    now = [1000.0]
    monkeypatch.setattr(client.time, "time", lambda: now[0])

    def lines():
        yield from sse_lines({"text": "a"}, done=False)
        now[0] += 10  # the LLM is slow
        yield from sse_lines({"text": "b"})

    reply = Reply(200)
    reply.iter_lines = lambda decode_unicode=False: lines()
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: reply)
    stream = client.generate_stream("p", deadline=1005)
    assert next(stream) == "a"
    with pytest.raises(client.LLMError, match="deadline"):
        next(stream)
    assert reply.closed


def messages_of(r):
    return [json.loads(raw) for raw in r.lrange(REPLIES, 0, -1)]


def test_llm_worker_streams_the_answer_in_pieces(load, monkeypatch):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(worker, "generate_stream", lambda prompt, job_id, deadline: (p for p in ["Hel", "lo"]))
    sources = [{"text": "doc", "score": 0.7}]
    job = {"job_id": "a", "prompt": "p", "sources": sources, "stream": True, "reply_to": REPLIES}
    worker.handle_job(r, json.dumps(job))
    start, *deltas, final = messages_of(r)
    assert (start["type"], start["sources"], start["worker_id"]) == ("start", sources, worker.WORKER_ID)
    assert [d["text"] for d in deltas] == ["Hel", "lo"]
    assert (final["answer"], final["sources"], "type" in final) == ("Hello", sources, False)


def test_llm_worker_stops_a_stream_the_gateway_cancelled(load, monkeypatch):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(worker, "CANCEL_CHECK_SECONDS", 0)
    closed = []

    def pieces(prompt, job_id, deadline):
        try:
            for n in range(100):
                if n == 2:
                    r.set(worker.CANCEL_PREFIX + job_id, 1)  # the client left
                yield f"{n} "
        finally:
            closed.append(True)

    monkeypatch.setattr(worker, "generate_stream", pieces)
    worker.handle_job(r, json.dumps({"job_id": "a", "prompt": "p", "stream": True, "reply_to": REPLIES}))
    kinds = [m.get("type", "final") for m in messages_of(r)]
    assert kinds == ["start", "delta", "delta", "delta"] and closed  # no final result

    r.delete(REPLIES)  # a job cancelled before any worker took it isn't started at all
    worker.handle_job(r, json.dumps({"job_id": "a", "prompt": "p", "stream": True, "reply_to": REPLIES}))
    assert messages_of(r) == []
    assert 'rag_stage_jobs_total{outcome="cancelled",stage="llm"} 2.0' in generate_latest().decode()


def test_mock_llm_streams_the_answer_a_word_at_a_time(load, monkeypatch):
    mock = load("services/mock_llm", "app")
    monkeypatch.setattr(mock.time, "sleep", lambda _: None)
    response = TestClient(mock.app).post("/generate/stream", json={"prompt": "What is an API?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    data = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert data[-1] == "[DONE]"
    words = [json.loads(d)["text"] for d in data[:-1]]
    assert len(words) > 5 and "".join(words) == mock.MOCK_RESPONSES["api"]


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
    documents = load("services/api_gateway", "documents")
    assert documents.chunk_text("one\ntwo\n\n\n\nthree") == ["one two", "three"]
    chunks = documents.chunk_text("word " * 100, max_chars=50)
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks).split() == ["word"] * 100


def test_chunk_size_can_be_changed_after_import(load, monkeypatch):
    documents = load("services/api_gateway", "documents")
    monkeypatch.setattr(documents, "MAX_CHARS", 10)
    assert documents.chunk_text("aaaa bbbb cccc") == ["aaaa bbbb", "cccc"]


def squad_article(title, *paragraphs):
    return {"title": title, "paragraphs": [
        {"context": context, "qas": [{"question": q, "answers": [{"text": a}]} for q, a in qas]}
        for context, qas in paragraphs
    ]}


def test_benchmark_counts_an_answer_only_from_its_own_paragraph(load):
    bench = load("eval", "retrieval_benchmark")
    articles = [
        squad_article("Rivers", ("The Nile is long.  It flows north.", [("Which way?", "north")])),
        squad_article("Cities", ("Paris lies north of Lyon.", [("Where is Paris?", "north of Lyon")])),
    ]
    docs, answerable, unanswerable = bench.split(articles, held_out=1, answerable=5, unanswerable=5, seed=0)
    assert len(docs) == len(answerable) == len(unanswerable) == 1
    assert bench.split(articles, 1, 5, 5, 0) == (docs, answerable, unanswerable)  # same every run
    q = {"question": "Which way?", "document": "Rivers", "paragraph": "the nile is long. it flows north.",
         "answers": ["north"]}
    right = {"text": "It flows  north.", "document": "Rivers"}
    assert bench.answers(q, right)
    assert not bench.answers(q, {"text": "Paris lies north of Lyon.", "document": "Cities"})  # other article
    assert not bench.answers(q, {"text": "The Nile is long.", "document": "Rivers"})  # no answer in it
    assert bench.rank_of_answer(q, [{"text": "The Nile is long.", "document": "Rivers"}, right]) == 2


def test_benchmark_report_applies_k_and_the_threshold(load):
    bench = load("eval", "retrieval_benchmark")
    q = {"document": "D", "paragraph": "the answer is here", "answers": ["answer"]}
    miss = {"text": "nothing", "document": "D", "score": 0.9}
    hit = {"text": "the answer is here", "document": "D", "score": 0.35}
    results = bench.report(
        [(q, [miss, hit]), (q, [miss, miss, miss, hit])], [[{"text": "x", "document": "E", "score": 0.5}]],
        k=3, thresholds=[0.0, 0.4, 0.6],
    )
    assert (results["hit@1"], results["hit@3"], results["hit@10"]) == (0, 0.5, 1)
    assert results["mrr@10"] == (1 / 2 + 1 / 4) / 2
    rows = {row["threshold"]: row for row in results["thresholds"]}
    assert rows[0.0]["answer_found"] == 0.5 and rows[0.4]["answer_found"] == 0  # 0.35 is cut
    assert rows[0.6]["unanswerable_with_passages"] == 0 and rows[0.4]["unanswerable_with_passages"] == 1


def fake_encoder(model="m", calls=None):
    async def encode(texts):
        if calls is not None:
            calls.extend(texts)
        return [[float(len(text)), 1.0] for text in texts], model
    return encode


def make_documents(load, model="m", calls=None):
    documents = load("services/api_gateway", "documents")
    docs = documents.Documents(
        AsyncQdrantClient(":memory:"), fakeredis.FakeAsyncRedis(decode_responses=True),
        fake_encoder(model, calls), "rag_collection",
    )
    return documents, docs


async def served(docs):
    """Each document's chunks as stored, in order."""
    points, _ = await docs.qdrant.scroll(docs.alias, limit=1000, with_payload=True)
    by_name = {}
    for point in sorted(points, key=lambda p: (p.payload.get("source", ""), p.payload.get("chunk", 0))):
        by_name.setdefault(point.payload.get("source"), []).append(point.payload["document"])
    return by_name


def test_ingest_loads_the_corpus_and_keeps_added_documents(load):
    async def run():
        documents, docs = make_documents(load)
        assert (await docs.sync("corpus.txt", "a\n\nbb")).startswith("Rebuilt")
        first = await docs.alias_target()
        assert await docs.put("notes.txt", "n1\n\nn2") == {"name": "notes.txt", "chunks": 2, "status": "created"}

        assert await docs.sync("corpus.txt", "a\n\nbb") == "corpus.txt: unchanged, 2 chunks"
        assert await docs.sync("corpus.txt", "ccc") == "corpus.txt: replaced, 1 chunks"
        assert await docs.alias_target() == first  # changed in place
        assert await served(docs) == {"corpus.txt": ["ccc"], "notes.txt": ["n1", "n2"]}
        assert await docs.list_documents() == [{"name": "corpus.txt", "chunks": 1}, {"name": "notes.txt", "chunks": 2}]
    asyncio.run(run())


def test_a_new_model_embeds_every_document_again_into_a_new_collection(load):
    async def run():
        documents, docs = make_documents(load)
        await docs.sync("corpus.txt", "a")
        await docs.put("notes.txt", "n1\n\nn2")
        first = await docs.alias_target()

        calls = []
        docs.encode = fake_encoder("other-model", calls)
        with pytest.raises(documents.NeedsRebuild):  # uploads refuse until it is rebuilt
            await docs.put("more.txt", "x")
        assert (await docs.sync("corpus.txt", "a")).startswith("Rebuilt")
        assert await docs.alias_target() != first
        assert await served(docs) == {"corpus.txt": ["a"], "notes.txt": ["n1", "n2"]}
        assert sorted(calls) == ["a", "a", "n1", "n2", "x"]  # embedded with the new model
        names = {c.name for c in (await docs.qdrant.get_collections()).collections}
        assert names == {await docs.alias_target()}  # the old one is removed
    asyncio.run(run())


def test_replacing_a_document_drops_its_extra_chunks(load):
    async def run():
        _, docs = make_documents(load)
        await docs.sync("corpus.txt", "a")
        await docs.put("notes.txt", "1\n\n2\n\n3")
        assert (await docs.put("notes.txt", "only"))["status"] == "replaced"
        assert (await served(docs))["notes.txt"] == ["only"]
        assert await docs.delete("notes.txt") == 1
        assert await docs.delete("notes.txt") == 0
        assert await served(docs) == {"corpus.txt": ["a"]}
        assert await docs.list_documents() == [{"name": "corpus.txt", "chunks": 1}]
    asyncio.run(run())


def test_listing_skips_deleted_documents_qdrant_still_counts(load, monkeypatch):
    async def run():
        documents, docs = make_documents(load)
        await docs.sync("corpus.txt", "a")

        async def facet(*args, **kwargs):
            return models.FacetResponse(hits=[
                models.FacetValueHit(value="corpus.txt", count=1), models.FacetValueHit(value="gone.txt", count=0),
            ])

        monkeypatch.setattr(docs.qdrant, "facet", facet)
        assert await docs.list_documents() == [{"name": "corpus.txt", "chunks": 1}]
    asyncio.run(run())


def test_documents_need_a_collection_and_the_lock(load):
    async def run():
        documents, docs = make_documents(load)
        with pytest.raises(documents.NotReady):
            await docs.put("notes.txt", "text")
        await docs.sync("corpus.txt", "a")
        with pytest.raises(ValueError):
            await docs.put("notes.txt", " \n\n ")
        async with documents.change_lock(docs.redis, wait=0):
            with pytest.raises(documents.Busy):
                await docs.put("notes.txt", "text", lock_wait=0.3)
        assert (await docs.put("notes.txt", "text"))["status"] == "created"
        assert await docs.redis.get(documents.LOCK_KEY) is None  # released
    asyncio.run(run())


def test_forced_rebuild_never_removes_the_served_collection(load, monkeypatch):
    async def run():
        _, docs = make_documents(load)
        await docs.sync("corpus.txt", "a")
        first = await docs.alias_target()
        deleted = []
        real_delete = docs.qdrant.delete_collection

        async def delete_collection(name):
            deleted.append(name)
            return await real_delete(name)

        monkeypatch.setattr(docs.qdrant, "delete_collection", delete_collection)
        assert (await docs.sync("corpus.txt", "a", force=True)).startswith("Rebuilt")
        forced = await docs.alias_target()
        assert forced != first and deleted == [first]  # old one removed only after the switch
        assert await served(docs) == {"corpus.txt": ["a"]}
        assert (await docs.sync("corpus.txt", "a")).endswith("unchanged, 1 chunks")  # still current
    asyncio.run(run())


def test_rebuild_replaces_data_from_older_versions(load):
    async def run():
        _, docs = make_documents(load)
        # Before aliases: a collection with the alias's name; later: chunks with no "source"
        await docs.qdrant.create_collection(
            docs.alias, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        await docs.qdrant.upsert(docs.alias, points=[
            models.PointStruct(id=0, vector=[1, 0], payload={"document": "old"}),
        ])
        await docs.sync("corpus.txt", "new")
        assert await served(docs) == {"corpus.txt": ["new"]}
    asyncio.run(run())


def test_failed_rebuild_keeps_serving_old_data(load):
    async def run():
        _, docs = make_documents(load)
        await docs.sync("corpus.txt", "old")

        async def broken(texts):
            if "second" in texts:
                raise RuntimeError("encoder down")
            return [[1.0, 0.0] for _ in texts], "new-model"

        docs.encode = broken
        with pytest.raises(RuntimeError):
            await docs.sync("corpus.txt", "first\n\nsecond")
        assert await served(docs) == {"corpus.txt": ["old"]}
        assert len((await docs.qdrant.get_collections()).collections) == 1  # half-built one removed
    asyncio.run(run())


@pytest.fixture
def docs_gateway(gateway, load, monkeypatch):
    documents = gateway.documents
    docs = documents.Documents(
        AsyncQdrantClient(":memory:"), gateway.redis_client, fake_encoder(), "rag_collection",
    )
    asyncio.run(docs.sync("corpus.txt", "corpus text"))
    monkeypatch.setattr(gateway, "docs", docs)
    return gateway


def test_gateway_adds_lists_and_deletes_documents(docs_gateway):
    client = TestClient(docs_gateway.app)
    created = client.put("/documents/notes.txt", content="first\n\nsecond")
    assert (created.status_code, created.json()) == (201, {"name": "notes.txt", "chunks": 2, "status": "created"})
    assert client.put("/documents/notes.txt", content="first\n\nsecond").json()["status"] == "unchanged"
    assert client.get("/documents").json() == {"documents": [
        {"name": "corpus.txt", "chunks": 1}, {"name": "notes.txt", "chunks": 2},
    ]}
    assert client.delete("/documents/notes.txt").json() == {"name": "notes.txt", "chunks": 2, "status": "deleted"}
    assert client.delete("/documents/notes.txt").status_code == 404
    assert 'api_gateway_document_changes_total{action="created"} 1.0' in client.get("/metrics").text


@pytest.mark.parametrize("name", ["..", "a/b", "-x", "_x", "x" * 129])
def test_gateway_refuses_bad_document_names(docs_gateway, name):
    assert TestClient(docs_gateway.app).put(f"/documents/{name}", content="text").status_code in (404, 422)


def test_gateway_refuses_bad_document_bodies(docs_gateway, monkeypatch):
    client = TestClient(docs_gateway.app)
    monkeypatch.setattr(docs_gateway, "MAX_DOCUMENT_BYTES", 10)
    assert client.put("/documents/big.txt", content="x" * 11).status_code == 413
    assert client.put("/documents/bin.txt", content=b"\xff\xfe").status_code == 400
    assert client.put("/documents/blank.txt", content="  ").status_code == 400
    async def busy(*args, **kwargs):
        raise docs_gateway.documents.Busy()
    monkeypatch.setattr(docs_gateway.docs, "put", busy)
    refused = client.put("/documents/a.txt", content="text")
    assert (refused.status_code, refused.headers["retry-after"]) == (409, "5")


def test_only_admin_keys_may_change_documents(docs_gateway, monkeypatch):
    monkeypatch.setattr(docs_gateway.access, "API_KEYS", ["query-key"])
    client = TestClient(docs_gateway.app)
    query, admin = {"X-API-Key": "query-key"}, {"X-API-Key": "admin-key"}

    assert client.put("/documents/a.txt", content="text").status_code == 401
    assert client.put("/documents/a.txt", content="text", headers=query).status_code == 403  # no admin keys
    monkeypatch.setattr(docs_gateway.access, "ADMIN_API_KEYS", ["admin-key"])
    assert client.put("/documents/a.txt", content="text", headers=query).status_code == 403
    assert client.delete("/documents/a.txt", headers=query).status_code == 403
    assert client.put("/documents/a.txt", content="text", headers=admin).status_code == 201
    assert client.get("/documents", headers=query).status_code == 200
    assert client.get("/documents").status_code == 401
    beat(docs_gateway.test_redis)
    finish_with(monkeypatch, docs_gateway, {"answer": "yes"})
    assert client.post("/query", json={"query": "hi"}, headers=admin).status_code == 200  # admins may query
    assert 'api_gateway_rejected_total{reason="forbidden"} 3.0' in client.get("/metrics").text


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


class FakeReranker:
    def __init__(self):
        self.batches = []

    def predict(self, pairs, batch_size):
        self.batches.append(len(pairs))
        return [float(len(passage)) for _, passage in pairs]


def test_encoder_reranks_requests_that_arrive_together_in_one_batch(load, monkeypatch):
    encoder = load("services/encoder_service", "app")
    monkeypatch.setattr(encoder, "RERANK_MODEL", "tiny")
    model = FakeReranker()
    monkeypatch.setattr(encoder, "_reranker", model)
    monkeypatch.setattr(encoder, "get_model", lambda: None)

    async def run():
        encoder.rerank_queue = asyncio.Queue()
        loop = asyncio.create_task(encoder.rerank_loop())
        first = encoder.rerank(encoder.RerankRequest(query="q", texts=["a", "bbb"]))
        second = encoder.rerank(encoder.RerankRequest(query="q", texts=["cc"]))
        results = await asyncio.gather(first, second)
        loop.cancel()
        return results

    first, second = asyncio.run(run())
    assert (first.scores, second.scores) == ([1.0, 3.0], [2.0])
    assert model.batches == [3]  # both requests in one call to the model


def test_encoder_refuses_to_rerank_without_a_reranker(load, monkeypatch):
    encoder = load("services/encoder_service", "app")
    client = TestClient(encoder.app)
    body = {"query": "q", "texts": ["a"]}
    assert client.post("/rerank", json=body).status_code == 404  # RERANK_MODEL not set
    monkeypatch.setattr(encoder, "RERANK_MODEL", "tiny")
    assert client.post("/rerank", json=body).json()["detail"] == "The reranker is still loading"


def test_encoder_is_ready_once_its_reranker_has_loaded_too(load, monkeypatch):
    encoder = load("services/encoder_service", "app")
    monkeypatch.setattr(encoder, "ready_client", fakeredis.FakeAsyncRedis())
    monkeypatch.setattr(encoder, "worker", Running())
    monkeypatch.setattr(encoder, "_model", object())
    monkeypatch.setattr(encoder, "RERANK_MODEL", "tiny")
    client = TestClient(encoder.app)
    assert client.get("/ready").json()["checks"]["reranker"]["status"] == "loading"
    monkeypatch.setattr(encoder, "_reranker_error", "no network")
    assert failing(client.get("/ready")) == {"reranker"}
    monkeypatch.setattr(encoder, "_reranker", FakeReranker())
    assert client.get("/ready").status_code == 200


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

    asyncio.run(redis_client.zadd("llm:workers", {app.WORKER_ID: time.time() - 11}))
    assert failing(client.get("/ready")) == {"queue_worker"}  # heartbeats stopped

    asyncio.run(redis_client.zadd("llm:workers", {app.WORKER_ID: time.time()}))
    assert client.get("/ready").status_code == 200

    mock_up = False
    assert failing(client.get("/ready")) == {"mock_llm"}

    # With a real LLM API configured, the mock isn't checked (and the API isn't called)
    monkeypatch.setattr(app.llm_client, "API_BASE", "https://llm.example/v1")
    response = client.get("/ready")
    assert response.status_code == 200 and "mock_llm" not in response.json()["checks"]


def test_mock_llm_is_always_ready(load):
    assert TestClient(load("services/mock_llm", "app").app).get("/ready").status_code == 200
