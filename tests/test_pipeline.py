import json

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
    assert gateway.in_flight == {0: 0, 1: 0}


def test_gateway_reports_stage_errors(gateway, monkeypatch):
    gateway.test_redis.set("llm:alive:0", 1)
    finish_with(monkeypatch, gateway, {"error": "boom"})
    response = TestClient(gateway.app).post("/query", json={"query": "hi"})
    assert (response.status_code, response.json()["detail"]) == (502, "boom")


def test_gateway_times_out(gateway):
    gateway.test_redis.set("llm:alive:0", 1)
    assert TestClient(gateway.app).post("/query", json={"query": "hi"}).status_code == 504
    assert gateway.in_flight == {0: 0, 1: 0}


def test_retriever_routes_to_chosen_worker(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection(
        worker.QDRANT_COLLECTION,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    qdrant.upsert(worker.QDRANT_COLLECTION, points=[
        models.PointStruct(id=0, vector=[1, 0], payload={"document": "relevant"}),
        models.PointStruct(id=1, vector=[0, 1], payload={"document": "unrelated"}),
    ])
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 1}
    worker.handle_job(r, qdrant, json.dumps(job))
    out = json.loads(r.lpop("job:llm_in:1"))
    assert out["retrieved_docs"] == ["relevant"]
    assert "relevant" in out["prompt"] and out["prompt"].endswith("q?")


def test_retriever_reports_missing_collection(load):
    worker = load("services/retriever_service", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)
    job = {"job_id": "a", "query": "q?", "vector": [1, 0], "replica_index": 0}
    worker.handle_job(r, QdrantClient(":memory:"), json.dumps(job))
    assert "Run the ingestion" in json.loads(r.get("job:completion:a"))["error"]


def test_llm_worker_reports_failures_as_errors(load, monkeypatch):
    worker = load("services/llm_generator", "worker")
    r = fakeredis.FakeRedis(decode_responses=True)

    def fail(prompt, job_id):
        raise RuntimeError("LLM returned HTTP 500")

    monkeypatch.setattr(worker, "generate", fail)
    worker.handle_job(r, json.dumps({"job_id": "a", "prompt": "p"}))
    result = json.loads(r.get("job:completion:a"))
    assert "HTTP 500" in result["error"] and "answer" not in result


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


def test_mock_llm_only_matches_the_question(load, monkeypatch):
    mock = load("services/mock_llm", "app")
    monkeypatch.setattr(mock.time, "sleep", lambda _: None)
    prompt = "CONTEXT:\nabout RAG and recursion\n\nUSER QUESTION: What is Kubernetes?"
    answer = TestClient(mock.app).post("/generate", json={"prompt": prompt, "job_id": "a"})
    assert answer.json()["answer"] == mock.MOCK_RESPONSES["kubernetes"]


def test_chunking_splits_paragraphs_and_long_text(load):
    ingestion = load("utils", "ingestion")
    assert ingestion.chunk_text("one\ntwo\n\n\n\nthree") == ["one two", "three"]
    chunks = ingestion.chunk_text("word " * 100, max_chars=50)
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks).split() == ["word"] * 100
