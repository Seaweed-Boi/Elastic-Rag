"""LLM worker: takes prompts from this replica's own queue and stores the answers.

Runs LLM_CONCURRENCY jobs at once, since each one mostly waits on the LLM.
"""
import json
import os
import threading
import time

import redis
from dotenv import load_dotenv
from prometheus_client import Counter, Histogram, start_http_server

load_dotenv()

from llm_client import generate  # noqa: E402  (reads its settings at import time)

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REPLICA_INDEX = int(os.getenv("REPLICA_INDEX", "0"))
CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "4"))
METRICS_PORT = int(os.getenv("METRICS_PORT", "9100"))
QUEUE_IN = f"job:llm_in:{REPLICA_INDEX}"
# Jobs being worked on stay here until done, so a crash doesn't lose them
PROCESSING = f"{QUEUE_IN}:processing"
BLOCK_SECONDS = 5
RESULT_TTL = 300
HEARTBEAT_SECONDS = 3
HEARTBEAT_TTL = 10  # how soon a dead worker stops getting new jobs
STAGE = "llm"

jobs_total = Counter("rag_stage_jobs_total", "Jobs handled", ["stage", "outcome"])
duration = Histogram(
    "rag_stage_duration_seconds", "Time spent on one job", ["stage"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
)
age_at_pickup = Histogram(
    "rag_job_age_at_pickup_seconds", "Time since the gateway accepted the job", ["stage"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
)


def connect() -> redis.Redis:
    # The socket timeout must be longer than the blocking pop, or idle waits raise errors
    return redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT, decode_responses=True, socket_timeout=BLOCK_SECONDS + 10
    )


def publish_result(r: redis.Redis, job: dict, result: dict) -> None:
    """Push the result to the reply list of the gateway waiting for it."""
    key = job.get("reply_to")
    if not key:
        return
    message = json.dumps({"job_id": job["job_id"], **result})
    # The expiry cleans up after a gateway that went away
    r.pipeline().rpush(key, message).expire(key, RESULT_TTL).execute()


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
    if "created_at" in job:
        age_at_pickup.labels(STAGE).observe(time.time() - job["created_at"])
    deadline = job.get("deadline")
    if deadline is not None and time.time() > deadline:
        print(f"[{job_id}] Dropped: past its deadline")
        jobs_total.labels(STAGE, "expired").inc()
        return
    start = time.monotonic()
    try:
        result = {
            "answer": generate(job["prompt"], job_id, deadline),
            "retrieved_docs": job.get("retrieved_docs", []),
        }
        outcome = "done"
        print(f"[{job_id}] Answered in {time.monotonic() - start:.2f}s")
    except Exception as exc:
        print(f"[{job_id}] Generation failed: {exc}")
        result = {"error": f"Generation failed: {exc}"}
        outcome = "failed"
    duration.labels(STAGE).observe(time.monotonic() - start)
    jobs_total.labels(STAGE, outcome).inc()
    result["replica_index"] = REPLICA_INDEX
    publish_result(r, job, result)


def recover(r: redis.Redis) -> None:
    """Put back jobs a previous run of this worker took but didn't finish."""
    while r.lmove(PROCESSING, QUEUE_IN, "RIGHT", "LEFT"):
        pass


def work_loop() -> None:
    r = connect()
    while True:
        try:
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
    threading.Thread(target=heartbeat_loop, daemon=True).start()
    threads = [threading.Thread(target=work_loop, daemon=True) for _ in range(CONCURRENCY)]
    for thread in threads:
        thread.start()
    print(f"LLM worker listening on {QUEUE_IN} with {CONCURRENCY} threads")
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
