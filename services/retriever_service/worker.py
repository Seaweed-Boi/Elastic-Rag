"""Retriever: finds relevant chunks in Qdrant and builds the LLM prompt."""
import json
import os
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
LLM_QUEUE_PREFIX = "job:llm_in"
BLOCK_SECONDS = 5
RESULT_TTL = 300
HEARTBEAT_FILE = Path("/tmp/heartbeat")  # checked by the Compose health check


def retrieve(qdrant: QdrantClient, vector: list[float]) -> list[str]:
    if not qdrant.collection_exists(QDRANT_COLLECTION):
        raise RuntimeError(f"Collection '{QDRANT_COLLECTION}' doesn't exist. Run the ingestion first.")
    hits = qdrant.query_points(
        collection_name=QDRANT_COLLECTION,
        query=vector,
        limit=K_HITS,
        with_payload=True,
        score_threshold=SCORE_THRESHOLD,
    ).points
    return [hit.payload["document"] for hit in hits]


def build_prompt(query: str, documents: list[str]) -> str:
    context = "\n---\n".join(documents) or "(no relevant documents found)"
    return (
        "Use the provided context to answer the user's question. "
        "If the context does not contain the answer, say that you cannot answer "
        "based on the provided documents.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"USER QUESTION: {query}"
    )


def handle_job(r: redis.Redis, qdrant: QdrantClient, raw: str) -> None:
    job = json.loads(raw)
    job_id = job["job_id"]
    try:
        documents = retrieve(qdrant, job["vector"])
        print(f"[{job_id}] Found {len(documents)} chunks")
        output = {
            "job_id": job_id,
            "prompt": build_prompt(job["query"], documents),
            "retrieved_docs": documents,
        }
        # Each LLM worker has its own queue, so the gateway's choice is honoured
        r.rpush(f"{LLM_QUEUE_PREFIX}:{job['replica_index']}", json.dumps(output))
    except Exception as exc:
        print(f"[{job_id}] Retrieval failed: {exc}")
        error = json.dumps({"job_id": job_id, "error": f"Retrieval failed: {exc}"})
        r.set(f"job:completion:{job_id}", error, ex=RESULT_TTL)


def main() -> None:
    # The socket timeout must be longer than the blocking pop, or idle waits raise errors
    r = redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT, decode_responses=True, socket_timeout=BLOCK_SECONDS + 10
    )
    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    print(f"Retriever listening on {QUEUE_IN}")
    while True:
        try:
            item = r.blpop(QUEUE_IN, timeout=BLOCK_SECONDS)
            HEARTBEAT_FILE.touch()
            if item:
                handle_job(r, qdrant, item[1])
        except Exception as exc:
            print(f"Retriever worker error: {exc}")
            time.sleep(2)


if __name__ == "__main__":
    main()
