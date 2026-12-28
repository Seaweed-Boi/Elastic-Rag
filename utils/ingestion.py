"""Load data/corpus.txt into Qdrant.

Chunks are embedded by the running encoder service, so documents and queries always use
the same model. Runs automatically with `docker compose up`; to re-run it after editing
the corpus: docker compose run --rm ingest

The data goes into a new collection named after a fingerprint of the corpus and model,
and the `rag_collection` alias is then switched to it in one step, so queries never see
a missing or half-loaded collection. If nothing changed since the last run, nothing is
reloaded. Set INGEST_FORCE=1 to reload anyway.
"""
import hashlib
import os
import sys
import time
from collections.abc import Callable

import httpx
from qdrant_client import QdrantClient, models

CORPUS_PATH = os.getenv("CORPUS_PATH", "data/corpus.txt")
ENCODER_URL = os.getenv("ENCODER_URL", "http://localhost:8001")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_collection")
FORCE = os.getenv("INGEST_FORCE", "") not in ("", "0", "false")
MAX_CHARS = 800

# Encodes one text, returning (vector, model name)
Encoder = Callable[[str], tuple[list[float], str]]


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


def version_name(chunks: list[str], model: str) -> str:
    digest = hashlib.sha256("\0".join([model, *chunks]).encode()).hexdigest()
    return f"{COLLECTION}_{digest[:12]}"


def alias_target(qdrant: QdrantClient) -> str | None:
    for alias in qdrant.get_aliases().aliases:
        if alias.alias_name == COLLECTION:
            return alias.collection_name
    return None


def ingest(qdrant: QdrantClient, chunks: list[str], encode: Encoder, force: bool = False) -> bool:
    """Load chunks behind the alias. Returns False if they were already loaded."""
    # The first call can be slow because the encoder may still be downloading its model
    first_vector, model = encode(chunks[0])
    name = version_name(chunks, model)
    current = alias_target(qdrant)
    # A forced reload gets a suffix, so it never overwrites the collection being served
    up_to_date = current is not None and (current == name or current.startswith(f"{name}_"))
    if up_to_date and not force:
        print(f"'{COLLECTION}' is already up to date ({current}), nothing to do")
        return False
    if up_to_date:
        name = f"{name}_{time.time_ns()}"

    # Embed everything before touching Qdrant, so a failure leaves the old data serving
    vectors = [first_vector] + [encode(chunk)[0] for chunk in chunks[1:]]
    if qdrant.collection_exists(name):
        qdrant.delete_collection(name)  # left over from an interrupted or forced run
    qdrant.create_collection(
        name,
        vectors_config=models.VectorParams(size=len(first_vector), distance=models.Distance.COSINE),
    )
    qdrant.upsert(name, wait=True, points=[
        models.PointStruct(id=i, vector=vector, payload={"document": chunk})
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ])

    if current is None and qdrant.collection_exists(COLLECTION):
        # Older versions stored the data directly in a collection with the alias's name.
        # It must go before the alias can take its name: a one-time gap of a moment.
        qdrant.delete_collection(COLLECTION)
    operations = [models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name=name, alias_name=COLLECTION)
    )]
    if current is not None:
        operations.insert(0, models.DeleteAliasOperation(
            delete_alias=models.DeleteAlias(alias_name=COLLECTION)
        ))
    qdrant.update_collection_aliases(change_aliases_operations=operations)  # atomic switch
    if current is not None and current != name:
        qdrant.delete_collection(current)
    print(f"Ingested {len(chunks)} chunks into {name}, now served as '{COLLECTION}'")
    return True


def main() -> None:
    with open(CORPUS_PATH, encoding="utf-8") as f:
        chunks = chunk_text(f.read())
    if not chunks:
        sys.exit(f"{CORPUS_PATH} is empty, nothing to ingest")

    with httpx.Client(timeout=600) as client:
        def encode(text: str) -> tuple[list[float], str]:
            response = client.post(f"{ENCODER_URL}/encode", json={"text": text})
            response.raise_for_status()
            body = response.json()
            return body["vector"], body["model"]

        ingest(QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT), chunks, encode, FORCE)


if __name__ == "__main__":
    main()
