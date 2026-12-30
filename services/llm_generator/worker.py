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
# Jobs being worked on stay here until done, so a crash doesn't lose them
PROCESSING = f"{QUEUE_IN}:processing"
BLOCK_SECONDS = 5
RESULT_TTL = 300
HEARTBEAT_SECONDS = 3
HEARTBEAT_TTL = 10  # how soon a dead worker stops getting new jobs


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
    deadline = job.get("deadline")
    if deadline is not None and time.time() > deadline:
        print(f"[{job_id}] Dropped: past its deadline")
        return
    start = time.monotonic()
    try:
        result = {
            "answer": generate(job["prompt"], job_id, deadline),
            "retrieved_docs": job.get("retrieved_docs", []),
        }
        print(f"[{job_id}] Answered in {time.monotonic() - start:.2f}s")
    except Exception as exc:
        print(f"[{job_id}] Generation failed: {exc}")
        result = {"error": f"Generation failed: {exc}"}
    result["replica_index"] = REPLICA_INDEX
    r.set(f"job:completion:{job_id}", json.dumps({"job_id": job_id, **result}), ex=RESULT_TTL)


def recover(r: redis.Redis) -> None:
    """Put back jobs a previous run of this worker took but didn't finish."""
    while r.lmove(PROCESSING, QUEUE_IN, "RIGHT", "LEFT"):
        pass


def main() -> None:
    threading.Thread(target=heartbeat_loop, daemon=True).start()
    r = connect()
    print(f"LLM worker listening on {QUEUE_IN}")
    while True:
        try:
            recover(r)
            while True:
                raw = r.blmove(QUEUE_IN, PROCESSING, BLOCK_SECONDS, "LEFT", "RIGHT")
                if raw:
                    try:
                        handle_job(r, raw)
                    finally:
                        # Only a crash leaves the job here; an exception must not loop it
                        r.lrem(PROCESSING, 1, raw)
        except Exception as exc:
            print(f"LLM worker error: {exc}")
            time.sleep(2)


if __name__ == "__main__":
    main()
