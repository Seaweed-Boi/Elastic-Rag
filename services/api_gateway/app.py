"""API gateway: accepts a query, queues it, and waits for the pipeline's answer.

Each job names this gateway's reply list. One background task waits on that list and
hands each result to the request waiting for it, so waiting requests cost no Redis
connections and no polling.
"""
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import BlockingConnectionPool, Redis
from redis.exceptions import RedisError

import access
from health import ready_response, router as health_router

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
QUERY_TIMEOUT = float(os.getenv("QUERY_TIMEOUT", "60"))
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "2000"))
ENCODER_QUEUE = "job:encoder_in"
QUEUES = [ENCODER_QUEUE, "job:retriever_in", "job:llm_in"]
LLM_WORKERS = "llm:workers"  # worker ids, scored by their last heartbeat
HEARTBEAT_TTL = 10

REPLY_QUEUE = f"gateway:replies:{uuid.uuid4().hex}"
REPLY_BLOCK_SECONDS = 5
REDIS_MAX_CONNECTIONS = int(os.getenv("REDIS_MAX_CONNECTIONS", "100"))
READY_TIMEOUT = 2

# A burst of requests waits briefly for a free connection, instead of failing with
# "Too many connections" as the default pool does once it hits its limit
redis_client = Redis(connection_pool=BlockingConnectionPool(
    host=REDIS_HOST, port=REDIS_PORT, decode_responses=True,
    socket_connect_timeout=2, socket_timeout=5,
    max_connections=REDIS_MAX_CONNECTIONS, timeout=10,
))

# Requests waiting for their result, by job id
pending: dict[str, asyncio.Future] = {}

# The task that hands results to waiting requests; without it every query times out
listener: asyncio.Task | None = None


def deliver(raw: str) -> None:
    """Hand a result to the request waiting for it. Late results are ignored."""
    try:
        result = json.loads(raw)
        future = pending.get(result["job_id"])
    except (ValueError, KeyError, TypeError) as exc:
        print(f"Ignoring malformed reply {raw[:80]!r}: {exc}")
        return
    if future and not future.done():
        future.set_result(result)


async def listen_for_replies() -> None:
    # Its own connection, with a socket timeout longer than the blocking pop
    client = Redis(
        host=REDIS_HOST, port=REDIS_PORT, decode_responses=True,
        socket_connect_timeout=2, socket_timeout=REPLY_BLOCK_SECONDS + 10,
    )
    while True:
        try:
            item = await client.blpop(REPLY_QUEUE, timeout=REPLY_BLOCK_SECONDS)
            if item:
                deliver(item[1])
        except Exception as exc:  # keep listening: one bad moment must not stop every reply
            print(f"Reply listener error: {exc}")
            await asyncio.sleep(1)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global listener
    if not access.API_KEYS:
        print("WARNING: API_KEYS is not set, so anyone who can reach this gateway can query it")
    listener = asyncio.create_task(listen_for_replies())
    yield
    listener.cancel()


app = FastAPI(title="API Gateway", version="1.2", lifespan=lifespan)
app.include_router(health_router)

query_counter = Counter("api_gateway_queries_total", "Total queries processed", ["status"])
query_latency = Histogram(
    "api_gateway_query_latency_seconds", "Query latency in seconds",
    buckets=[0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
)
active_jobs = Gauge("api_gateway_active_jobs", "Number of active jobs")
llm_workers = Gauge("rag_llm_workers", "LLM workers sending heartbeats")
queue_length = Gauge("rag_queue_length", "Jobs waiting in each queue", ["queue"])


class QueryInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


class Source(BaseModel):
    text: str
    score: float = Field(description="Cosine similarity to the question; 1 is identical")
    chunk: int | str | None = Field(None, description="The chunk's position in the corpus")


class FinalResponse(BaseModel):
    job_id: str
    answer: str
    retrieved_docs: list[str]  # the passages' text; `sources` adds their scores
    sources: list[Source]
    latency_ms: float
    answered_by: str  # the LLM worker that answered (its container hostname)


async def live_llm_workers() -> int:
    """Workers with a recent heartbeat. They share one queue, so any of them can answer."""
    return await redis_client.zcount(LLM_WORKERS, time.time() - HEARTBEAT_TTL, "+inf")


async def wait_for_result(job_id: str, deadline: float) -> dict | None:
    """Wait until the listener delivers this job's result, or the deadline passes."""
    future = pending[job_id]
    try:
        return await asyncio.wait_for(future, timeout=max(deadline - time.monotonic(), 0))
    except asyncio.TimeoutError:
        return None


async def run_job(text: str) -> FinalResponse:
    start = time.monotonic()
    # Wall-clock deadline, so every stage can drop the job once nobody is waiting for it
    created_at = time.time()
    deadline = created_at + QUERY_TIMEOUT
    if not await live_llm_workers():
        raise HTTPException(status_code=503, detail="No LLM workers are available")

    job_id = str(uuid.uuid4())
    # Registered before the job is queued, so even an instant result finds its request
    pending[job_id] = asyncio.get_running_loop().create_future()
    try:
        job = {
            "job_id": job_id, "query": text,
            "deadline": deadline, "created_at": created_at, "reply_to": REPLY_QUEUE,
        }
        await redis_client.rpush(ENCODER_QUEUE, json.dumps(job))
        result = await wait_for_result(job_id, start + QUERY_TIMEOUT)
    finally:
        pending.pop(job_id, None)

    if result is None:
        raise HTTPException(status_code=504, detail="Job timed out before completion")
    if result.get("error"):
        raise HTTPException(status_code=502, detail=result["error"])
    return FinalResponse(
        job_id=job_id,
        answer=result["answer"],
        retrieved_docs=result.get("retrieved_docs", []),
        sources=result.get("sources", []),
        latency_ms=(time.monotonic() - start) * 1000,
        answered_by=result.get("worker_id", "unknown"),
    )


@app.get("/ready")
async def ready():
    checks = {}
    try:
        await asyncio.wait_for(redis_client.ping(), READY_TIMEOUT)
        checks["redis"] = {"status": "ok"}
    except (RedisError, asyncio.TimeoutError) as exc:
        checks["redis"] = {"status": "down", "error": str(exc) or "no answer in time"}
    running = listener is not None and not listener.done()
    checks["reply_listener"] = {"status": "ok" if running else "down"}
    return ready_response(checks)


@app.get("/metrics")
async def metrics():
    try:
        pipe = redis_client.pipeline()
        for queue in QUEUES:
            pipe.llen(queue)
        pipe.zcount(LLM_WORKERS, time.time() - HEARTBEAT_TTL, "+inf")
        *lengths, workers = await pipe.execute()
        for queue, length in zip(QUEUES, lengths):
            queue_length.labels(queue=queue).set(length)
        llm_workers.set(workers)
    except RedisError as exc:
        print(f"Could not read queue lengths: {exc}")
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/query", response_model=FinalResponse)
async def process_rag_query(body: QueryInput, client: str = Depends(access.authenticate)):
    """Run the full pipeline: encode -> retrieve -> generate."""
    status = "error"
    try:
        await access.check_rate_limit(redis_client, client)
        with active_jobs.track_inprogress():
            response = await run_job(body.query)
        status = "success"
        query_latency.observe(response.latency_ms / 1000)
        return response
    except HTTPException as exc:
        status = {504: "timeout", 429: "rate_limited"}.get(exc.status_code, "error")
        raise
    except RedisError as exc:
        raise HTTPException(status_code=503, detail=f"Queue unavailable: {exc}") from exc
    finally:
        query_counter.labels(status=status).inc()
