"""Retriever: finds relevant chunks in Qdrant and builds the LLM prompt."""
import json
import os
import socket
import time
from pathlib import Path

import redis
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_collection")
K_HITS = int(os.getenv("K_HITS", "3"))
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.3"))

QUEUE_IN = "job:retriever_in"
# Jobs being worked on stay here until done, so a crash doesn't lose them
PROCESSING = f"{QUEUE_IN}:processing:{os.getenv('WORKER_ID') or socket.gethostname()}"
LLM_QUEUE_PREFIX = "job:llm_in"
ALIVE_PREFIX = "llm:alive"
BLOCK_SECONDS = 5
RESULT_TTL = 300
HEARTBEAT_FILE = Path("/tmp/heartbeat")  # checked by the Compose health check


def expired(job: dict) -> bool:
    """True once the gateway has stopped waiting for this job."""
    return time.time() > job.get("deadline", float("inf"))


def retrieve(qdrant: QdrantClient, vector: list[float]) -> list[str]:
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
    return [hit.payload["document"] for hit in hits]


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


def pick_live_replica(r: redis.Redis, chosen: int) -> int:
    """Keep the gateway's choice unless that worker has stopped sending heartbeats."""
    if r.exists(f"{ALIVE_PREFIX}:{chosen}"):
        return chosen
    alive = sorted(int(key.rsplit(":", 1)[1]) for key in r.scan_iter(f"{ALIVE_PREFIX}:*"))
    if not alive:
        raise RuntimeError("No LLM workers are available")
    print(f"LLM worker {chosen} is down, rerouting to {alive[0]}")
    return alive[0]


def handle_job(r: redis.Redis, qdrant: QdrantClient, raw: str) -> None:
    job = json.loads(raw)
    job_id = job["job_id"]
    if expired(job):
        print(f"[{job_id}] Dropped: past its deadline")
        return
    try:
        documents = retrieve(qdrant, job["vector"])
        print(f"[{job_id}] Found {len(documents)} chunks")
        replica = pick_live_replica(r, job["replica_index"])
        output = {
            "job_id": job_id,
            "prompt": build_prompt(job["query"], documents),
            "retrieved_docs": documents,
            "replica_index": replica,
            "deadline": job.get("deadline"),
        }
        # Each LLM worker has its own queue
        r.rpush(f"{LLM_QUEUE_PREFIX}:{replica}", json.dumps(output))
    except Exception as exc:
        print(f"[{job_id}] Retrieval failed: {exc}")
        error = json.dumps({"job_id": job_id, "error": f"Retrieval failed: {exc}"})
        r.set(f"job:completion:{job_id}", error, ex=RESULT_TTL)


def recover(r: redis.Redis) -> None:
    """Put back jobs a previous run of this worker took but didn't finish."""
    while r.lmove(PROCESSING, QUEUE_IN, "RIGHT", "LEFT"):
        pass


def main() -> None:
    # The socket timeout must be longer than the blocking pop, or idle waits raise errors
    r = redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT, decode_responses=True, socket_timeout=BLOCK_SECONDS + 10
    )
    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    print(f"Retriever listening on {QUEUE_IN}")
    while True:
        try:
            recover(r)
            while True:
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


if __name__ == "__main__":
    main()
