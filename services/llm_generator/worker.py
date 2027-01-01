"""LLM worker: takes prompts from the shared LLM queue and returns the answers.

Any number of workers can run (docker compose up --scale llm_generator=N). They all pull
from one queue, so each takes a job only when it has a free thread: no worker is sent more
than it can handle, and a new worker starts helping as soon as it is up.

Each worker registers itself by sending heartbeats. Workers put back the unfinished jobs of
any worker whose heartbeats stop, so a crashed or removed worker loses nothing.

Runs LLM_CONCURRENCY jobs at once, since each one mostly waits on the LLM.

A job with "stream" set gets its answer in pieces as the LLM writes it: a "start" message
with the sources, a "delta" message per piece, then the usual final result. If the gateway
gives up on it (its client left), it sets the job's cancel key and the worker stops.
"""
import json
import os
import signal
import socket
import threading
import time

import redis
from dotenv import load_dotenv
from prometheus_client import Counter, Histogram, start_http_server

load_dotenv()

from llm_client import generate, generate_stream  # noqa: E402  (reads its settings at import time)

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
# The container's hostname, unique per replica, and kept across restarts
WORKER_ID = os.getenv("WORKER_ID") or socket.gethostname()
CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "4"))
METRICS_PORT = int(os.getenv("METRICS_PORT", "9100"))
QUEUE_IN = "job:llm_in"
# Jobs being worked on stay in the worker's own list until done, so a crash loses none
PROCESSING_PREFIX = f"{QUEUE_IN}:processing:"
PROCESSING = PROCESSING_PREFIX + WORKER_ID
# Live workers: a sorted set of worker ids, scored by the time of their last heartbeat
WORKERS = "llm:workers"
BLOCK_SECONDS = 5
RESULT_TTL = 300
HEARTBEAT_SECONDS = 3
HEARTBEAT_TTL = 10  # a worker silent this long is dead, and its jobs are put back
CANCEL_PREFIX = "job:cancel:"  # set by the gateway when nobody waits for the job any more
CANCEL_CHECK_SECONDS = 0.5
STAGE = "llm"

stopping = threading.Event()  # set on SIGTERM: take no more jobs
drained = threading.Event()  # set once the jobs in progress are finished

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


class Cancelled(Exception):
    pass


def stream_answer(r: redis.Redis, job: dict) -> str:
    """Send the answer to the gateway piece by piece, and return all of it."""
    job_id = job["job_id"]
    publish_result(r, job, {"type": "start", "sources": job.get("sources", []), "worker_id": WORKER_ID})
    pieces = []
    checked = time.monotonic()
    stream = generate_stream(job["prompt"], job_id, job.get("deadline"))
    try:
        for piece in stream:
            pieces.append(piece)
            publish_result(r, job, {"type": "delta", "text": piece})
            if time.monotonic() - checked >= CANCEL_CHECK_SECONDS:
                checked = time.monotonic()
                if r.exists(CANCEL_PREFIX + job_id):
                    raise Cancelled()
    finally:
        stream.close()  # closes the connection, so the LLM stops writing too
    return "".join(pieces)


def reap_dead_workers(r: redis.Redis) -> None:
    """Put back the unfinished jobs of workers that stopped sending heartbeats."""
    for worker in r.zrangebyscore(WORKERS, "-inf", time.time() - HEARTBEAT_TTL):
        if worker == WORKER_ID:
            continue  # this worker was only cut off from Redis for a while
        moved = 0
        # Back to the front of the queue: they are the oldest jobs. Each move is atomic,
        # so two workers reaping at once can't put back the same job twice.
        while r.lmove(PROCESSING_PREFIX + worker, QUEUE_IN, "RIGHT", "LEFT"):
            moved += 1
        r.zrem(WORKERS, worker)
        print(f"Worker {worker} stopped sending heartbeats; put back {moved} of its jobs")


def heartbeat_loop() -> None:
    """Keep this worker registered, even during a slow LLM call, and reap dead workers."""
    r = connect()
    while True:
        try:
            r.zadd(WORKERS, {WORKER_ID: time.time()})
            reap_dead_workers(r)
        except redis.RedisError as exc:
            print(f"Heartbeat failed: {exc}")
        if drained.wait(HEARTBEAT_SECONDS):
            return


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
    if job.get("stream") and r.exists(CANCEL_PREFIX + job_id):
        print(f"[{job_id}] Dropped: cancelled")
        jobs_total.labels(STAGE, "cancelled").inc()
        return
    start = time.monotonic()
    try:
        if job.get("stream"):
            answer = stream_answer(r, job)
        else:
            answer = generate(job["prompt"], job_id, deadline)
        result = {
            "answer": answer,
            "retrieved_docs": job.get("retrieved_docs", []),
            "sources": job.get("sources", []),
        }
        outcome = "done"
        print(f"[{job_id}] Answered in {time.monotonic() - start:.2f}s")
    except Cancelled:
        print(f"[{job_id}] Stopped: cancelled by the gateway")
        duration.labels(STAGE).observe(time.monotonic() - start)
        jobs_total.labels(STAGE, "cancelled").inc()
        return
    except Exception as exc:
        print(f"[{job_id}] Generation failed: {exc}")
        result = {"error": f"Generation failed: {exc}"}
        outcome = "failed"
    duration.labels(STAGE).observe(time.monotonic() - start)
    jobs_total.labels(STAGE, outcome).inc()
    result["worker_id"] = WORKER_ID
    publish_result(r, job, result)


def recover(r: redis.Redis) -> None:
    """Put back jobs a previous run of this worker took but didn't finish."""
    while r.lmove(PROCESSING, QUEUE_IN, "RIGHT", "LEFT"):
        pass


def work_loop() -> None:
    r = connect()
    while not stopping.is_set():
        try:
            raw = r.blmove(QUEUE_IN, PROCESSING, BLOCK_SECONDS, "LEFT", "RIGHT")
            if raw and stopping.is_set():
                # Stopped while waiting: leave the job, at the front, for another worker
                r.pipeline().lrem(PROCESSING, 1, raw).lpush(QUEUE_IN, raw).execute()
            elif raw:
                try:
                    handle_job(r, raw)
                finally:
                    # Only a crash leaves the job here; an exception must not loop it
                    r.lrem(PROCESSING, 1, raw)
        except Exception as exc:
            print(f"LLM worker error: {exc}")
            time.sleep(2)


def stop(*_) -> None:
    print("Stopping: finishing the jobs in progress")
    stopping.set()


def main() -> None:
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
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
    heartbeat = threading.Thread(target=heartbeat_loop, daemon=True)
    heartbeat.start()
    threads = [threading.Thread(target=work_loop, daemon=True) for _ in range(CONCURRENCY)]
    for thread in threads:
        thread.start()
    print(f"LLM worker {WORKER_ID} listening on {QUEUE_IN} with {CONCURRENCY} threads")
    for thread in threads:
        thread.join()

    # Stopped: unregister, so nobody waits for this worker's heartbeats to run out
    drained.set()
    heartbeat.join()
    recover(r)  # normally empty
    r.zrem(WORKERS, WORKER_ID)
    print(f"LLM worker {WORKER_ID} stopped")


if __name__ == "__main__":
    main()
