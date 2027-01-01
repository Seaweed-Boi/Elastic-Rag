"""API gateway: accepts a query, queues it, and waits for the pipeline's answer.

Each job names this gateway's reply list. One background task waits on that list and
hands each result to the request waiting for it, so waiting requests cost no Redis
connections and no polling.

/query returns the whole answer at once. /query/stream sends it as server-sent events
while the LLM writes it: "start" (the sources), "delta" (each piece of the answer), then
"done" or "error". If the client leaves, the gateway tells the LLM worker to stop.

It also manages the documents queries are answered from, under /documents (see
documents.py).
"""
import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio
import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient
from redis.asyncio import BlockingConnectionPool, Redis
from redis.exceptions import RedisError

import access
import documents
from health import ready_response, router as health_router

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
QUERY_TIMEOUT = float(os.getenv("QUERY_TIMEOUT", "60"))
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "2000"))
MAX_DOCUMENT_BYTES = int(os.getenv("MAX_DOCUMENT_BYTES", str(1024 * 1024)))
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_collection")
ENCODER_URL = os.getenv("ENCODER_URL", "http://encoder_service:8000")
# Letters, digits, spaces, dots, dashes and underscores; starts with a letter or digit
DOCUMENT_NAME = r"^[^\W_][\w .-]{0,127}$"
ENCODER_QUEUE = "job:encoder_in"
QUEUES = [ENCODER_QUEUE, "job:retriever_in", "job:llm_in"]
LLM_WORKERS = "llm:workers"  # worker ids, scored by their last heartbeat
HEARTBEAT_TTL = 10

REPLY_QUEUE = f"gateway:replies:{uuid.uuid4().hex}"
REPLY_BLOCK_SECONDS = 5
REPLY_BATCH = 100  # replies taken at once when several are waiting
CANCEL_PREFIX = "job:cancel:"  # tells the LLM worker nobody waits for the job any more
CANCEL_TTL = 120
KEEPALIVE_SECONDS = 15  # a comment sent on a quiet stream, so proxies keep it open
REDIS_MAX_CONNECTIONS = int(os.getenv("REDIS_MAX_CONNECTIONS", "100"))
READY_TIMEOUT = 2

# A burst of requests waits briefly for a free connection, instead of failing with
# "Too many connections" as the default pool does once it hits its limit
redis_client = Redis(connection_pool=BlockingConnectionPool(
    host=REDIS_HOST, port=REDIS_PORT, decode_responses=True,
    socket_connect_timeout=2, socket_timeout=5,
    max_connections=REDIS_MAX_CONNECTIONS, timeout=10,
))

# Neither client connects until first used
docs = documents.Documents(
    AsyncQdrantClient(host=QDRANT_HOST, port=QDRANT_PORT),
    redis_client,
    documents.http_encoder(httpx.AsyncClient(timeout=300), ENCODER_URL),
    QDRANT_COLLECTION,
)

# Requests waiting for their result, by job id: a future for the final result, or for a
# stream, a queue that gets every message
pending: dict[str, asyncio.Future | asyncio.Queue] = {}

# The task that hands results to waiting requests; without it every query times out
listener: asyncio.Task | None = None


def deliver(raw: str) -> None:
    """Hand a result to the request waiting for it. Late results are ignored."""
    try:
        result = json.loads(raw)
        waiting = pending.get(result["job_id"])
    except (ValueError, KeyError, TypeError) as exc:
        print(f"Ignoring malformed reply {raw[:80]!r}: {exc}")
        return
    if isinstance(waiting, asyncio.Queue):
        waiting.put_nowait(result)
    elif waiting and not waiting.done() and result.get("type") not in ("start", "delta"):
        waiting.set_result(result)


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
                # Streams send many small replies: take whatever else is waiting at once
                for raw in await client.lpop(REPLY_QUEUE, REPLY_BATCH) or []:
                    deliver(raw)
        except Exception as exc:  # keep listening: one bad moment must not stop every reply
            print(f"Reply listener error: {exc}")
            await asyncio.sleep(1)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global listener
    if not access.auth_enabled():
        print(
            "WARNING: API_KEYS and ADMIN_API_KEYS are not set, so anyone who can reach this "
            "gateway can query it and change its documents"
        )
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
first_token_latency = Histogram(
    "api_gateway_first_token_seconds", "Time until a streamed answer's first piece",
    buckets=[0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
)
active_jobs = Gauge("api_gateway_active_jobs", "Number of active jobs")
llm_workers = Gauge("rag_llm_workers", "LLM workers sending heartbeats")
queue_length = Gauge("rag_queue_length", "Jobs waiting in each queue", ["queue"])
document_changes = Counter("api_gateway_document_changes_total", "Documents changed", ["action"])


class QueryInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


class Source(BaseModel):
    text: str
    score: float = Field(description="Cosine similarity to the question; 1 is identical")
    rerank_score: float | None = Field(
        None, description="The reranker's score, if reranking is on: higher is more relevant",
    )
    document: str | None = Field(None, description="The name of the document it comes from")
    chunk: int | str | None = Field(None, description="The chunk's position in its document")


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


async def queue_job(job_id: str, text: str, stream: bool = False) -> None:
    # Wall-clock deadline, so every stage can drop the job once nobody is waiting for it
    created_at = time.time()
    job = {
        "job_id": job_id, "query": text, "deadline": created_at + QUERY_TIMEOUT,
        "created_at": created_at, "reply_to": REPLY_QUEUE,
    }
    if stream:
        job["stream"] = True
    await redis_client.rpush(ENCODER_QUEUE, json.dumps(job))


async def require_llm_workers() -> None:
    if not await live_llm_workers():
        raise HTTPException(status_code=503, detail="No LLM workers are available")


def final_response(job_id: str, result: dict, start: float) -> FinalResponse:
    return FinalResponse(
        job_id=job_id,
        answer=result["answer"],
        retrieved_docs=result.get("retrieved_docs", []),
        sources=result.get("sources", []),
        latency_ms=(time.monotonic() - start) * 1000,
        answered_by=result.get("worker_id", "unknown"),
    )


async def run_job(text: str) -> FinalResponse:
    start = time.monotonic()
    await require_llm_workers()
    job_id = str(uuid.uuid4())
    # Registered before the job is queued, so even an instant result finds its request
    pending[job_id] = asyncio.get_running_loop().create_future()
    try:
        await queue_job(job_id, text)
        result = await wait_for_result(job_id, start + QUERY_TIMEOUT)
    finally:
        pending.pop(job_id, None)

    if result is None:
        raise HTTPException(status_code=504, detail="Job timed out before completion")
    if result.get("error"):
        raise HTTPException(status_code=502, detail=result["error"])
    return final_response(job_id, result, start)


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def stream_job(text: str) -> AsyncIterator[str]:
    """The server-sent events of one streamed query, as the pipeline produces them."""
    start = time.monotonic()
    job_id = str(uuid.uuid4())
    replies: asyncio.Queue = asyncio.Queue()
    pending[job_id] = replies
    status, finished = "cancelled", False  # until it ends some other way: the client left
    active_jobs.inc()
    try:
        await queue_job(job_id, text, stream=True)
        deadline = start + QUERY_TIMEOUT
        first_piece = True
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                status = "timeout"
                yield sse("error", {"status": 504, "detail": "Job timed out before completion"})
                return
            try:
                result = await asyncio.wait_for(replies.get(), min(remaining, KEEPALIVE_SECONDS))
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"
                continue
            kind = result.get("type")
            if kind == "start":
                yield sse("start", {
                    "job_id": job_id, "sources": result.get("sources", []),
                    "answered_by": result.get("worker_id", "unknown"),
                })
            elif kind == "delta":
                if first_piece:
                    first_token_latency.observe(time.monotonic() - start)
                    first_piece = False
                yield sse("delta", {"text": result.get("text", "")})
            elif result.get("error"):
                finished, status = True, "error"
                yield sse("error", {"status": 502, "detail": result["error"]})
                return
            else:
                finished = True
                response = final_response(job_id, result, start)
                status = "success"
                query_latency.observe(response.latency_ms / 1000)
                yield sse("done", response.model_dump())
                return
    except RedisError as exc:
        status = "error"
        yield sse("error", {"status": 503, "detail": f"Queue unavailable: {exc}"})
    finally:
        pending.pop(job_id, None)
        active_jobs.dec()
        query_counter.labels(status=status).inc()
        if not finished:
            # The client left or the time ran out: stop the LLM worker, which may already
            # be writing. Shielded: this runs while the response is being cancelled.
            with anyio.CancelScope(shield=True):
                try:
                    await redis_client.set(CANCEL_PREFIX + job_id, 1, ex=CANCEL_TTL)
                except RedisError as exc:
                    print(f"[{job_id}] Could not cancel: {exc}")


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


class DocumentInfo(BaseModel):
    name: str
    chunks: int


class DocumentList(BaseModel):
    documents: list[DocumentInfo]


class DocumentChange(BaseModel):
    name: str
    chunks: int
    status: str = Field(description="created, replaced, unchanged or deleted")


DocumentName = Path(pattern=DOCUMENT_NAME, description="Letters, digits, spaces, . - and _")


async def read_text(request: Request) -> str:
    """The request body as text, refusing more than MAX_DOCUMENT_BYTES without reading it all."""
    too_large = HTTPException(
        status_code=413, detail=f"Documents may be at most {MAX_DOCUMENT_BYTES} bytes",
    )
    if int(request.headers.get("content-length") or 0) > MAX_DOCUMENT_BYTES:
        raise too_large
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > MAX_DOCUMENT_BYTES:
            raise too_large
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="The document must be UTF-8 text") from None


@asynccontextmanager
async def document_errors():
    """Turn the ways a document change fails into HTTP errors."""
    try:
        yield
    except documents.Busy:
        raise HTTPException(
            status_code=409, detail="Another change to the documents is in progress; try again shortly",
            headers={"Retry-After": "5"},
        ) from None
    except documents.NeedsRebuild:
        raise HTTPException(
            status_code=409,
            detail="The documents were embedded with another model, or stored by an older "
                   "version. Rebuild them first: docker compose run --rm ingest",
        ) from None
    except documents.NotReady:
        raise HTTPException(
            status_code=503, detail="There are no documents yet: wait for the ingest job to finish",
        ) from None
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Embedding failed: {exc}") from exc
    except RedisError as exc:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # Qdrant's client raises several unrelated types
        print(f"Document change failed: {exc!r}")
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {exc}") from exc


@app.get("/documents", response_model=DocumentList)
async def list_documents(_: str = Depends(access.authenticate)):
    """The documents queries are answered from, with how many chunks each has."""
    async with document_errors():
        return DocumentList(documents=await docs.list_documents())


@app.put("/documents/{name}", response_model=DocumentChange, responses={201: {"model": DocumentChange}})
async def put_document(
    request: Request, name: str = DocumentName, _: str = Depends(access.authenticate_admin),
):
    """Add a document, or replace the one with this name. The body is its text (UTF-8).

    For example: curl -X PUT --data-binary @notes.txt http://localhost:8000/documents/notes.txt
    """
    text = await read_text(request)
    async with document_errors():
        result = await docs.put(name, text)
    document_changes.labels(action=result["status"]).inc()
    return JSONResponse(result, status_code=201 if result["status"] == "created" else 200)


@app.delete("/documents/{name}", response_model=DocumentChange)
async def delete_document(name: str = DocumentName, _: str = Depends(access.authenticate_admin)):
    async with document_errors():
        removed = await docs.delete(name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"No document named {name!r}")
    document_changes.labels(action="deleted").inc()
    return DocumentChange(name=name, chunks=removed, status="deleted")


@app.post("/query/stream", response_class=StreamingResponse, responses={200: {
    "content": {"text/event-stream": {}},
    "description": "Server-sent events: start, delta (repeated), then done or error",
}})
async def stream_rag_query(body: QueryInput, client: str = Depends(access.authenticate)):
    """Like /query, but sends the answer while it is written, as server-sent events.

    Refusals (401, 429, 503) come as ordinary HTTP errors, before the stream starts.
    """
    try:
        await access.check_rate_limit(redis_client, client)
        await require_llm_workers()
    except HTTPException as exc:
        query_counter.labels(status="rate_limited" if exc.status_code == 429 else "error").inc()
        raise
    except RedisError as exc:
        query_counter.labels(status="error").inc()
        raise HTTPException(status_code=503, detail=f"Queue unavailable: {exc}") from exc
    return StreamingResponse(
        stream_job(body.query), media_type="text/event-stream",
        # No caching, and no buffering by proxies such as nginx, which would hold the pieces
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
