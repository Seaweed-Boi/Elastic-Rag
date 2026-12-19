"""LLM worker: takes prompts from this replica's own queue and stores the answers."""
import json
import os
import threading
import time

import redis
from dotenv import load_dotenv

load_dotenv()

from llm_client import generate  # noqa: E402  (reads its settings at import time)

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REPLICA_INDEX = int(os.getenv("REPLICA_INDEX", "0"))
QUEUE_IN = f"job:llm_in:{REPLICA_INDEX}"
BLOCK_SECONDS = 5
RESULT_TTL = 300
HEARTBEAT_SECONDS = 5
HEARTBEAT_TTL = 15


def connect() -> redis.Redis:
    # The socket timeout must be longer than the blocking pop, or idle waits raise errors
    return redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT, decode_responses=True, socket_timeout=BLOCK_SECONDS + 10
    )


def heartbeat_loop() -> None:
    """Tell the gateway this replica is alive, even during a slow LLM call."""
    r = connect()
    while True:
        try:
            r.set(f"llm:alive:{REPLICA_INDEX}", 1, ex=HEARTBEAT_TTL)
        except redis.RedisError as exc:
            print(f"Heartbeat failed: {exc}")
        time.sleep(HEARTBEAT_SECONDS)


def handle_job(r: redis.Redis, raw: str) -> None:
    job = json.loads(raw)
    job_id = job["job_id"]
    start = time.monotonic()
    try:
        result = {
            "answer": generate(job["prompt"], job_id),
            "retrieved_docs": job.get("retrieved_docs", []),
        }
        print(f"[{job_id}] Answered in {time.monotonic() - start:.2f}s")
    except Exception as exc:
        print(f"[{job_id}] Generation failed: {exc}")
        result = {"error": f"Generation failed: {exc}"}
    r.set(f"job:completion:{job_id}", json.dumps({"job_id": job_id, **result}), ex=RESULT_TTL)


def main() -> None:
    threading.Thread(target=heartbeat_loop, daemon=True).start()
    r = connect()
    print(f"LLM worker listening on {QUEUE_IN}")
    while True:
        try:
            item = r.blpop(QUEUE_IN, timeout=BLOCK_SECONDS)
            if item:
                handle_job(r, item[1])
        except Exception as exc:
            print(f"LLM worker error: {exc}")
            time.sleep(2)


if __name__ == "__main__":
    main()
