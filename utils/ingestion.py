"""Load data/corpus.txt into Qdrant, replacing what was there.

Chunks are embedded by the running encoder service, so documents and queries always use
the same model. Runs automatically with `docker compose up`; to re-run it after editing
the corpus: docker compose run --rm ingest
"""
import os
import sys

import httpx
from qdrant_client import QdrantClient, models

CORPUS_PATH = os.getenv("CORPUS_PATH", "data/corpus.txt")
ENCODER_URL = os.getenv("ENCODER_URL", "http://localhost:8001")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_collection")
MAX_CHARS = 800


def chunk_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split on blank lines, then split paragraphs that are too long at word boundaries."""
    chunks = []
    for paragraph in text.split("\n\n"):
        current = ""
        for word in paragraph.split():
            if current and len(current) + 1 + len(word) > max_chars:
                chunks.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        if current:
            chunks.append(current)
    return chunks


def main() -> None:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        chunks = chunk_text(f.read())
    if not chunks:
        sys.exit(f"{CORPUS_PATH} is empty, nothing to ingest")

    # Embed everything before touching the collection. The first call can be slow
    # because the encoder may still be downloading its model.
    points = []
    with httpx.Client(timeout=600) as client:
        for i, chunk in enumerate(chunks):
            response = client.post(f"{ENCODER_URL}/encode", json={"text": chunk})
            response.raise_for_status()
            vector = response.json()["vector"]
            points.append(models.PointStruct(id=i, vector=vector, payload={"document": chunk}))

    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    if qdrant.collection_exists(COLLECTION):
        qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(
            size=len(points[0].vector), distance=models.Distance.COSINE
        ),
    )
    qdrant.upsert(COLLECTION, points=points, wait=True)
    print(f"Ingested {len(points)} chunks into '{COLLECTION}'")


if __name__ == "__main__":
    main()
