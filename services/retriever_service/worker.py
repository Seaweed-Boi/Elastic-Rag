"""Retriever: finds relevant chunks in Qdrant and builds the LLM prompt.

With RERANK_MODEL set, it takes RERANK_CANDIDATES chunks from Qdrant and has the encoder's
reranker score each against the question, then keeps the best K_HITS that score at least
RERANK_THRESHOLD. Without it, or if the reranker fails, it keeps Qdrant's best K_HITS
that are at least SCORE_THRESHOLD similar to the question.

Runs RETRIEVER_CONCURRENCY jobs at once, since each one mostly waits on Qdrant.
"""
import json
import os
import socket
import threading
import time
from pathlib import Path

import httpx
import redis
from dotenv import load_dotenv
from prometheus_client import Counter, Histogram, start_http_server
from qdrant_client import QdrantClient

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_collection")
K_HITS = int(os.getenv("K_HITS", "3"))
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.3"))
CONCURRENCY = int(os.getenv("RETRIEVER_CONCURRENCY", "4"))
ENCODER_URL = os.getenv("ENCODER_URL", "http://encoder_service:8000")
RERANK_MODEL = os.getenv("RERANK_MODEL", "")  # empty: no reranking
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "10"))
RERANK_THRESHOLD = float(os.getenv("RERANK_THRESHOLD", "-5"))
RERANK_TIMEOUT = float(os.getenv("RERANK_TIMEOUT", "5"))
METRICS_PORT = int(os.getenv("METRICS_PORT", "9100"))

QUEUE_IN = "job:retriever_in"
# Jobs being worked on stay here until done, so a crash doesn't lose them
PROCESSING = f"{QUEUE_IN}:processing:{os.getenv('WORKER_ID') or socket.gethostname()}"
LLM_QUEUE = "job:llm_in"  # shared by every LLM worker
LLM_WORKERS = "llm:workers"  # worker ids, scored by their last heartbeat
HEARTBEAT_TTL = 10
BLOCK_SECONDS = 5
RESULT_TTL = 300
HEARTBEAT_FILE = Path("/tmp/heartbeat")  # checked by the Compose health check
STAGE = "retriever"

jobs_total = Counter("rag_stage_jobs_total", "Jobs handled", ["stage", "outcome"])
duration = Histogram(
    "rag_stage_duration_seconds", "Time spent on one job", ["stage"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5],
)
rerank_seconds = Histogram(
    "rag_rerank_seconds", "Time to rerank one question's candidates",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5],
)
rerank_fallbacks = Counter(
    "rag_rerank_fallbacks_total", "Questions answered without reranking, because it failed",
)
http = httpx.Client()  # shared by the threads: keeps connections to the encoder open
age_at_pickup = Histogram(
    "rag_job_age_at_pickup_seconds", "Time since the gateway accepted the job", ["stage"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
)


def publish_result(r: redis.Redis, job: dict, result: dict) -> None:
    """Push the result to the reply list of the gateway waiting for it."""
    key = job.get("reply_to")
    if not key:
        return
    message = json.dumps({"job_id": job["job_id"], **result})
    # The expiry cleans up after a gateway that went away
    r.pipeline().rpush(key, message).expire(key, RESULT_TTL).execute()


def expired(job: dict) -> bool:
    """True once the gateway has stopped waiting for this job."""
    return time.time() > job.get("deadline", float("inf"))


def search(qdrant: QdrantClient, vector: list[float], limit: int) -> list[dict]:
    """Qdrant's closest chunks, best first: their text, similarity score and origin.

    The score is the cosine similarity to the question (1 is identical). The origin is the
    document's name and the chunk's position in it; data loaded by older versions has no
    name, and its id is the position.
    """
    try:
        hits = qdrant.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            limit=limit,
            with_payload=True,
        ).points
    except Exception:
        # Checked only on failure, so a normal query costs one round trip
        if not qdrant.collection_exists(QDRANT_COLLECTION) and not _is_alias(qdrant):
            raise RuntimeError(
                f"Collection '{QDRANT_COLLECTION}' doesn't exist. Run the ingestion first."
            ) from None
        raise
    return [
        {
            "text": hit.payload["document"],
            "score": round(hit.score, 4),
            "document": hit.payload.get("source"),
            "chunk": hit.payload.get("chunk", hit.id),
        }
        for hit in hits
    ]


def rerank(query: str, hits: list[dict], timeout: float = RERANK_TIMEOUT) -> list[dict]:
    """The hits with the reranker's score added, best first. Raises if it can't be reached."""
    if not hits:
        return []
    start = time.monotonic()
    try:
        response = http.post(
            f"{ENCODER_URL}/rerank", json={"query": query, "texts": [h["text"] for h in hits]},
            timeout=timeout,
        )
        response.raise_for_status()
        scores = response.json()["scores"]
    finally:
        rerank_seconds.observe(time.monotonic() - start)
    ranked = [{**hit, "rerank_score": round(score, 3)} for hit, score in zip(hits, scores)]
    return sorted(ranked, key=lambda h: h["rerank_score"], reverse=True)


_rerank_failing = False  # logged once each time reranking starts or stops failing


def retrieve(
    qdrant: QdrantClient, vector: list[float], query: str, deadline: float | None = None,
) -> list[dict]:
    """The chunks to give the LLM, best first (see the module's docstring)."""
    global _rerank_failing
    if not RERANK_MODEL:
        hits = search(qdrant, vector, K_HITS)
        return [h for h in hits if h["score"] >= SCORE_THRESHOLD]
    candidates = search(qdrant, vector, max(RERANK_CANDIDATES, K_HITS))
    timeout = RERANK_TIMEOUT
    if deadline is not None:
        timeout = max(0.1, min(timeout, deadline - time.time()))
    try:
        ranked = rerank(query, candidates, timeout)
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        rerank_fallbacks.inc()
        if not _rerank_failing:
            print(f"Reranking failed, using similarity alone until it works again: {exc}")
        _rerank_failing = True
        return [h for h in candidates[:K_HITS] if h["score"] >= SCORE_THRESHOLD]
    if _rerank_failing:
        print("Reranking works again")
        _rerank_failing = False
    return [h for h in ranked if h["rerank_score"] >= RERANK_THRESHOLD][:K_HITS]


def _is_alias(qdrant: QdrantClient) -> bool:
    aliases = qdrant.get_aliases().aliases
    return any(alias.alias_name == QDRANT_COLLECTION for alias in aliases)


def build_prompt(query: str, documents: list[str]) -> str:
    context = "\n---\n".join(documents) or "(no relevant documents found)"
    return (
        "Use the provided context to answer the user's question. "
        "If the context does not contain the answer, say that you cannot answer "
        "based on the provided documents.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"USER QUESTION: {query}"
    )


def live_llm_workers(r: redis.Redis) -> int:
    return r.zcount(LLM_WORKERS, time.time() - HEARTBEAT_TTL, "+inf")


def handle_job(r: redis.Redis, qdrant: QdrantClient, raw: str) -> None:
    job = json.loads(raw)
    job_id = job["job_id"]
    if "created_at" in job:
        age_at_pickup.labels(STAGE).observe(time.time() - job["created_at"])
    if expired(job):
        print(f"[{job_id}] Dropped: past its deadline")
        jobs_total.labels(STAGE, "expired").inc()
        return
    start = time.monotonic()
    try:
        sources = retrieve(qdrant, job["vector"], job["query"], job.get("deadline"))
        documents = [source["text"] for source in sources]
        print(f"[{job_id}] Found {len(documents)} chunks")
        # Fail now rather than leave the job queued until the gateway gives up
        if not live_llm_workers(r):
            raise RuntimeError("No LLM workers are available")
        output = {
            "job_id": job_id,
            "prompt": build_prompt(job["query"], documents),
            "retrieved_docs": documents,
            "sources": sources,
            "deadline": job.get("deadline"),
            "created_at": job.get("created_at"),
            "reply_to": job.get("reply_to"),
        }
        if job.get("stream"):
            output["stream"] = True  # the LLM worker sends the answer in pieces
        r.rpush(LLM_QUEUE, json.dumps(output))
        jobs_total.labels(STAGE, "done").inc()
    except Exception as exc:
        print(f"[{job_id}] Retrieval failed: {exc}")
        publish_result(r, job, {"error": f"Retrieval failed: {exc}"})
        jobs_total.labels(STAGE, "failed").inc()
    finally:
        duration.labels(STAGE).observe(time.monotonic() - start)


def recover(r: redis.Redis) -> None:
    """Put back jobs a previous run of this worker took but didn't finish."""
    while r.lmove(PROCESSING, QUEUE_IN, "RIGHT", "LEFT"):
        pass


def connect() -> redis.Redis:
    # The socket timeout must be longer than the blocking pop, or idle waits raise errors
    return redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT, decode_responses=True, socket_timeout=BLOCK_SECONDS + 10
    )


def work_loop() -> None:
    r = connect()
    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    while True:
        try:
            raw = r.blmove(QUEUE_IN, PROCESSING, BLOCK_SECONDS, "LEFT", "RIGHT")
            HEARTBEAT_FILE.touch()
            if raw:
                try:
                    handle_job(r, qdrant, raw)
                finally:
                    # Only a crash leaves the job here; an exception must not loop it
                    r.lrem(PROCESSING, 1, raw)
        except Exception as exc:
            print(f"Retriever worker error: {exc}")
            time.sleep(2)


def main() -> None:
    start_http_server(METRICS_PORT)
    r = connect()
    # Recover once, before any thread takes jobs: later, the processing list also holds
    # jobs other threads are working on
    while True:
        try:
            recover(r)
            break
        except redis.RedisError as exc:
            print(f"Waiting for Redis: {exc}")
            time.sleep(2)
    threads = [threading.Thread(target=work_loop, daemon=True) for _ in range(CONCURRENCY)]
    for thread in threads:
        thread.start()
    print(f"Retriever listening on {QUEUE_IN} with {CONCURRENCY} threads")
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
