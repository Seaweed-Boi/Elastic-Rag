"""Retriever: finds relevant chunks in Qdrant and builds the LLM prompt.

Runs RETRIEVER_CONCURRENCY jobs at once, since each one mostly waits on Qdrant.
"""
import json
import os
import socket
import threading
import time
from pathlib import Path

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


def retrieve(qdrant: QdrantClient, vector: list[float]) -> list[dict]:
    """The best-matching chunks, best first: their text, similarity score and origin.

    The score is the cosine similarity to the question (1 is identical). The origin is the
    document's name and the chunk's position in it; data loaded by older versions has no
    name, and its id is the position.
    """
    try:
        hits = qdrant.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            limit=K_HITS,
            with_payload=True,
            score_threshold=SCORE_THRESHOLD,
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
        sources = retrieve(qdrant, job["vector"])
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
