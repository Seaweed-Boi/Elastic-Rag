"""Encoder: turns text into vectors, over HTTP (/encode, /embed) and as a Redis queue worker.

The worker embeds every query waiting in its queue, up to ENCODER_BATCH_SIZE, in one
batch: much faster per query than one at a time, and it adds no wait when traffic is low.
"""
import asyncio
import json
import os
import socket
import threading
import time
from contextlib import asynccontextmanager

import redis.asyncio as redis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from health import ready_response, router as health_router

load_dotenv()
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
QUEUE_IN = "job:encoder_in"
QUEUE_OUT = "job:retriever_in"
# Jobs being worked on stay here until done, so a crash doesn't lose them
PROCESSING = f"{QUEUE_IN}:processing:{os.getenv('WORKER_ID') or socket.gethostname()}"
BATCH_SIZE = int(os.getenv("ENCODER_BATCH_SIZE", "32"))
BLOCK_SECONDS = 5
MODEL_RETRY_SECONDS = 10
READY_TIMEOUT = 2
RESULT_TTL = 300
STAGE = "encoder"

jobs_total = Counter("rag_stage_jobs_total", "Jobs handled", ["stage", "outcome"])
duration = Histogram(
    "rag_stage_duration_seconds", "Time spent on one batch of jobs", ["stage"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5],
)
age_at_pickup = Histogram(
    "rag_job_age_at_pickup_seconds", "Time since the gateway accepted the job", ["stage"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
)
batch_size = Histogram(
    "rag_encoder_batch_size", "Queries embedded together", buckets=[1, 2, 4, 8, 16, 32, 64],
)

_model = None
_model_lock = threading.Lock()
_model_error: str | None = None  # why the last load failed, for /ready
worker: asyncio.Task | None = None
# For /ready; the worker has its own connection, which spends most of its time blocked
ready_client = redis.Redis(
    host=REDIS_HOST, port=REDIS_PORT, socket_connect_timeout=READY_TIMEOUT,
    socket_timeout=READY_TIMEOUT,
)


def get_model():
    """Load the model once, on first use. Raises if it can't be loaded."""
    global _model
    with _model_lock:
        if _model is None:
            # Imported here because it is slow, and /live should respond meanwhile
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(MODEL_NAME, device=EMBEDDING_DEVICE)
        return _model


def encode(text: str) -> list[float]:
    return get_model().encode(text, convert_to_tensor=False).tolist()


def encode_batch(texts: list[str]) -> list[list[float]]:
    return get_model().encode(texts, convert_to_tensor=False, batch_size=BATCH_SIZE).tolist()


def expired(job: dict) -> bool:
    """True once the gateway has stopped waiting for this job."""
    return time.time() > job.get("deadline", float("inf"))


async def publish_error(client, job: dict, error: str) -> None:
    """Push the error to the reply list of the gateway waiting for it."""
    key = job.get("reply_to")
    if not key:
        return
    message = json.dumps({"job_id": job["job_id"], "error": error})
    # The expiry cleans up after a gateway that went away
    await client.pipeline().rpush(key, message).expire(key, RESULT_TTL).execute()


async def handle_batch(client, raws: list[str]) -> None:
    jobs = []
    for raw in raws:
        try:
            job = json.loads(raw)
            job["job_id"]
        except (ValueError, KeyError, TypeError) as exc:
            print(f"Skipping malformed job {raw[:80]!r}: {exc}")
            continue
        if "created_at" in job:
            age_at_pickup.labels(STAGE).observe(time.time() - job["created_at"])
        if expired(job):
            print(f"[{job['job_id']}] Dropped: past its deadline")
            jobs_total.labels(STAGE, "expired").inc()
        else:
            jobs.append(job)
    if not jobs:
        return

    batch_size.observe(len(jobs))
    start = time.monotonic()
    try:
        vectors = await asyncio.to_thread(encode_batch, [job["query"] for job in jobs])
        pipe = client.pipeline()
        for job, vector in zip(jobs, vectors):
            pipe.rpush(QUEUE_OUT, json.dumps({**job, "vector": vector}))
        await pipe.execute()
        jobs_total.labels(STAGE, "done").inc(len(jobs))
    except Exception as exc:
        print(f"Encoding failed for {len(jobs)} jobs: {exc}")
        for job in jobs:
            await publish_error(client, job, f"Encoding failed: {exc}")
        jobs_total.labels(STAGE, "failed").inc(len(jobs))
    finally:
        duration.labels(STAGE).observe(time.monotonic() - start)


async def take_batch(client) -> list[str]:
    """Wait for one job, then take whatever else is already waiting, up to BATCH_SIZE."""
    raw = await client.blmove(QUEUE_IN, PROCESSING, BLOCK_SECONDS, "LEFT", "RIGHT")
    if not raw:
        return []
    batch = [raw]
    while len(batch) < BATCH_SIZE:
        raw = await client.lmove(QUEUE_IN, PROCESSING, "LEFT", "RIGHT")
        if not raw:
            break
        batch.append(raw)
    return batch


async def load_model() -> None:
    """Load the model at startup, retrying until it works (e.g. once the network is back)."""
    global _model_error
    while True:
        try:
            await asyncio.to_thread(get_model)
            _model_error = None
            print("Encoder model loaded")
            return
        except Exception as exc:
            _model_error = str(exc)
            print(f"Could not load the model, retrying in {MODEL_RETRY_SECONDS}s: {exc}")
            await asyncio.sleep(MODEL_RETRY_SECONDS)


async def worker_loop() -> None:
    # The socket timeout must be longer than the blocking pop, or idle waits raise errors
    client = redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT, decode_responses=True, socket_timeout=BLOCK_SECONDS + 10
    )
    while True:
        try:
            # Put back jobs a previous run of this worker took but didn't finish
            while await client.lmove(PROCESSING, QUEUE_IN, "RIGHT", "LEFT"):
                pass
            while True:
                batch = await take_batch(client)
                if batch:
                    try:
                        await handle_batch(client, batch)
                    finally:
                        # Only a crash leaves jobs here; an exception must not loop them
                        pipe = client.pipeline()
                        for raw in batch:
                            pipe.lrem(PROCESSING, 1, raw)
                        await pipe.execute()
        except Exception as exc:
            print(f"Encoder worker error: {exc}")
            await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global worker
    loader = asyncio.create_task(load_model())
    worker = asyncio.create_task(worker_loop())
    yield
    loader.cancel()
    worker.cancel()


app = FastAPI(title="Encoder Service", lifespan=lifespan)
app.include_router(health_router)


@app.get("/ready")
async def ready():
    checks = {}
    try:
        # A time limit for the whole check: the client retries a failed connection
        await asyncio.wait_for(ready_client.ping(), READY_TIMEOUT)
        checks["redis"] = {"status": "ok"}
    except Exception as exc:
        checks["redis"] = {"status": "down", "error": str(exc) or "no answer in time"}
    # Only reports on the model: loading it here would block for as long as the download
    if _model is not None:
        checks["model"] = {"status": "ok", "name": MODEL_NAME}
    elif _model_error:
        checks["model"] = {"status": "down", "name": MODEL_NAME, "error": _model_error}
    else:
        checks["model"] = {"status": "loading", "name": MODEL_NAME}
    running = worker is not None and not worker.done()
    checks["queue_worker"] = {"status": "ok" if running else "down"}
    return ready_response(checks)


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


class EncodeRequest(BaseModel):
    text: str


class VectorResponse(BaseModel):
    vector: list[float]
    dim: int
    model: str  # lets ingestion tell when the embedding model has changed


@app.post("/encode", response_model=VectorResponse)
async def encode_query(request: EncodeRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty")
    try:
        vector = await asyncio.to_thread(encode, request.text)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Encoding failed: {exc}") from exc
    return VectorResponse(vector=vector, dim=len(vector), model=MODEL_NAME)


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    dim: int
    model: str


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest):
    """Embed several texts in one batch, for loading documents."""
    if not all(text.strip() for text in request.texts):
        raise HTTPException(status_code=400, detail="Texts cannot be empty")
    try:
        vectors = await asyncio.to_thread(encode_batch, request.texts)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Encoding failed: {exc}") from exc
    return EmbedResponse(vectors=vectors, dim=len(vectors[0]), model=MODEL_NAME)
