"""HTTP side of the LLM generator: health checks and a direct /generate endpoint."""
import asyncio
import os
import socket
import time

import httpx
import redis.asyncio as redis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()

from health import ready_response, router as health_router  # noqa: E402
import llm_client  # noqa: E402  (reads its settings at import time)
from llm_client import LLMError, generate  # noqa: E402

# Same id as the queue worker in this container (see worker.py)
WORKER_ID = os.getenv("WORKER_ID") or socket.gethostname()
WORKERS = "llm:workers"
HEARTBEAT_TTL = 10
READY_TIMEOUT = 2
redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "redis"), port=int(os.getenv("REDIS_PORT", "6379")),
    socket_connect_timeout=READY_TIMEOUT, socket_timeout=READY_TIMEOUT,
)

app = FastAPI(title="LLM Generator Service", version="1.1")
app.include_router(health_router)


class GeneratorRequest(BaseModel):
    prompt: str
    job_id: str = ""


class GeneratorResponse(BaseModel):
    job_id: str
    answer: str
    latency_ms: float


@app.get("/ready")
async def ready():
    checks = {}
    # The queue worker runs in its own process and refreshes this key while it is up
    try:
        # A time limit for the whole check: the client retries a failed connection
        last_beat = await asyncio.wait_for(redis_client.zscore(WORKERS, WORKER_ID), READY_TIMEOUT)
        checks["redis"] = {"status": "ok"}
        if last_beat and time.time() - last_beat < HEARTBEAT_TTL:
            checks["queue_worker"] = {"status": "ok", "id": WORKER_ID}
        else:
            checks["queue_worker"] = {"status": "down", "id": WORKER_ID, "error": "no heartbeat"}
    except Exception as exc:
        checks["redis"] = {"status": "down", "error": str(exc) or "no answer in time"}
    # A real API isn't called here: health checks would spend tokens and rate limit
    if not llm_client.API_BASE:
        try:
            async with httpx.AsyncClient(timeout=READY_TIMEOUT) as client:
                response = await client.get(f"{llm_client.MOCK_URL}/live")
            response.raise_for_status()
            checks["mock_llm"] = {"status": "ok"}
        except httpx.HTTPError as exc:
            checks["mock_llm"] = {"status": "down", "error": str(exc) or type(exc).__name__}
    return ready_response(checks)


@app.post("/generate", response_model=GeneratorResponse)
def generate_response(request: GeneratorRequest):
    start = time.monotonic()
    try:
        answer = generate(request.prompt, request.job_id)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return GeneratorResponse(
        job_id=request.job_id, answer=answer, latency_ms=(time.monotonic() - start) * 1000
    )
