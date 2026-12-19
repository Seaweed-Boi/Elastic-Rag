"""Encoder: turns text into vectors, over HTTP (/encode) and as a Redis queue worker."""
import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager

import redis.asyncio as redis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from health import router as health_router

load_dotenv()
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
QUEUE_IN = "job:encoder_in"
QUEUE_OUT = "job:retriever_in"
BLOCK_SECONDS = 5
RESULT_TTL = 300

_model = None
_model_lock = threading.Lock()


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


async def handle_job(client, raw: str) -> None:
    job = json.loads(raw)
    job_id = job["job_id"]
    try:
        vector = await asyncio.to_thread(encode, job["query"])
        await client.rpush(QUEUE_OUT, json.dumps({**job, "vector": vector}))
    except Exception as exc:
        print(f"[{job_id}] Encoding failed: {exc}")
        error = json.dumps({"job_id": job_id, "error": f"Encoding failed: {exc}"})
        await client.set(f"job:completion:{job_id}", error, ex=RESULT_TTL)


async def worker_loop() -> None:
    # The socket timeout must be longer than the blocking pop, or idle waits raise errors
    client = redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT, decode_responses=True, socket_timeout=BLOCK_SECONDS + 10
    )
    try:
        await asyncio.to_thread(get_model)
        print("Encoder model loaded")
    except Exception as exc:
        print(f"Could not load the model yet, will retry on the next job: {exc}")
    while True:
        try:
            item = await client.blpop(QUEUE_IN, timeout=BLOCK_SECONDS)
            if item:
                await handle_job(client, item[1])
        except Exception as exc:
            print(f"Encoder worker error: {exc}")
            await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(worker_loop())
    yield
    task.cancel()


app = FastAPI(title="Encoder Service", lifespan=lifespan)
app.include_router(health_router)


class EncodeRequest(BaseModel):
    text: str


class VectorResponse(BaseModel):
    vector: list[float]
    dim: int


@app.post("/encode", response_model=VectorResponse)
async def encode_query(request: EncodeRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty")
    try:
        vector = await asyncio.to_thread(encode, request.text)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Encoding failed: {exc}") from exc
    return VectorResponse(vector=vector, dim=len(vector))
