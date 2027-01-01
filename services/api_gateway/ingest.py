"""Load data/corpus.txt into Qdrant, as the document named after the file (corpus.txt).

Runs automatically with `docker compose up`; to run it again after editing the corpus:
docker compose run --rm ingest

An unchanged corpus is left as it is. A changed one replaces its chunks in place, and
documents added through the gateway's /documents API stay. If the encoder's model has
changed, every document is embedded again into a new collection first (see documents.py).
Set INGEST_FORCE=1 to rebuild the collection anyway.
"""
import asyncio
import os
import sys
from pathlib import Path

import httpx
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from documents import Documents, http_encoder

CORPUS_PATH = os.getenv("CORPUS_PATH", "data/corpus.txt")
ENCODER_URL = os.getenv("ENCODER_URL", "http://localhost:8001")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_collection")
FORCE = os.getenv("INGEST_FORCE", "") not in ("", "0", "false")


async def main() -> None:
    path = Path(CORPUS_PATH)
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        sys.exit(f"{CORPUS_PATH} is empty, nothing to ingest")

    redis = Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    qdrant = AsyncQdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    async with httpx.AsyncClient(timeout=600) as client:
        docs = Documents(qdrant, redis, http_encoder(client, ENCODER_URL), COLLECTION)
        print(await docs.sync(path.name, text, force=FORCE))
    await qdrant.close()
    await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())
