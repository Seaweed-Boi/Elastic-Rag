"""The documents the pipeline answers from: add, replace, list and delete them.

Each document is split into chunks, embedded by the encoder service and stored in Qdrant
behind the `rag_collection` alias. A chunk's payload holds its text ("document"), the name
of its document ("source"), its position in that document ("chunk") and a hash of the
whole document ("doc_hash"). A chunk's id comes from its document's name and position, so
loading a document again overwrites its chunks in place.

The collection behind the alias is named after the embedding model. When the model
changes, `rebuild` embeds every document again, from the text stored in Qdrant, into a new
collection, then switches the alias to it in one step: queries never see a missing or
half-loaded collection.

Every change holds a lock in Redis, so a document added during a rebuild isn't lost.
"""
import asyncio
import hashlib
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

MAX_CHARS = 800
EMBED_BATCH = 64  # chunks per request to the encoder
SCROLL_PAGE = 256
LOCK_KEY = "documents:lock"
LOCK_TTL = 60  # seconds; renewed while the change runs
ID_NAMESPACE = uuid.UUID("5d2f0c8e-6f0e-4a4e-9b8e-3a3c2b6f1d10")

# Embeds texts, returning (vectors, model name)
Encoder = Callable[[list[str]], Awaitable[tuple[list[list[float]], str]]]


class Busy(Exception):
    """Another change to the documents is in progress."""


class NotReady(Exception):
    """There is no collection yet: the ingest job creates it."""


class NeedsRebuild(Exception):
    """The documents were embedded with another model, or stored by an older version.

    The ingest job rebuilds them; it runs on every start.
    """


def chunk_text(text: str, max_chars: int | None = None) -> list[str]:
    """Split on blank lines, then split paragraphs that are too long at word boundaries."""
    max_chars = max_chars or MAX_CHARS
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


def document_hash(chunks: list[str]) -> str:
    return hashlib.sha256("\0".join(chunks).encode()).hexdigest()


def point_id(name: str, position: int) -> str:
    return str(uuid.uuid5(ID_NAMESPACE, f"{name}\0{position}"))


def collection_for(alias: str, model: str) -> str:
    return f"{alias}_{hashlib.sha256(model.encode()).hexdigest()[:12]}"


def is_version_of(collection: str | None, expected: str) -> bool:
    """A forced rebuild adds a suffix, and still counts as the same model's collection."""
    return collection is not None and (collection == expected or collection.startswith(f"{expected}_"))


def source_is(name: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=name))])


def http_encoder(client: httpx.AsyncClient, encoder_url: str) -> Encoder:
    async def encode(texts: list[str]) -> tuple[list[list[float]], str]:
        vectors, model = [], ""
        for start in range(0, len(texts), EMBED_BATCH):
            response = await client.post(f"{encoder_url}/embed", json={"texts": texts[start:start + EMBED_BATCH]})
            response.raise_for_status()
            body = response.json()
            vectors.extend(body["vectors"])
            model = body["model"]
        return vectors, model

    return encode


@asynccontextmanager
async def change_lock(redis, wait: float):
    """Hold the lock on the documents, waiting up to `wait` seconds for it. Raises Busy."""
    token = uuid.uuid4().hex
    deadline = time.monotonic() + wait
    while not await redis.set(LOCK_KEY, token, nx=True, ex=LOCK_TTL):
        if time.monotonic() >= deadline:
            raise Busy()
        await asyncio.sleep(0.2)
    keeper = asyncio.create_task(_keep_lock(redis, token))
    try:
        yield
    finally:
        keeper.cancel()
        await _if_still_ours(redis, token, lambda pipe: pipe.delete(LOCK_KEY))


async def _keep_lock(redis, token: str) -> None:
    while True:
        await asyncio.sleep(LOCK_TTL / 3)
        await _if_still_ours(redis, token, lambda pipe: pipe.expire(LOCK_KEY, LOCK_TTL))


async def _if_still_ours(redis, token: str, command) -> None:
    """Run command on the lock only if this change still holds it (it may have expired)."""
    async with redis.pipeline() as pipe:
        await pipe.watch(LOCK_KEY)
        if await pipe.get(LOCK_KEY) == token:
            pipe.multi()
            command(pipe)
            await pipe.execute()


class Documents:
    def __init__(self, qdrant: AsyncQdrantClient, redis, encode: Encoder, alias: str):
        self.qdrant = qdrant
        self.redis = redis
        self.encode = encode
        self.alias = alias

    async def alias_target(self) -> str | None:
        for alias in (await self.qdrant.get_aliases()).aliases:
            if alias.alias_name == self.alias:
                return alias.collection_name
        return None

    async def list_documents(self) -> list[dict]:
        if await self.alias_target() is None:
            return []
        try:
            hits = (await self.qdrant.facet(self.alias, key="source", limit=100_000, exact=True)).hits
        except UnexpectedResponse as exc:
            if exc.status_code == 400 and b"index" in exc.content:
                raise NeedsRebuild() from exc  # older versions made no index on "source"
            raise
        # Qdrant's index can still list a deleted document, with a count of 0
        found = [{"name": hit.value, "chunks": hit.count} for hit in hits if hit.count]
        return sorted(found, key=lambda d: d["name"])

    async def stored_hash(self, name: str) -> str | None:
        points, _ = await self.qdrant.scroll(self.alias, scroll_filter=source_is(name), limit=1, with_payload=True)
        return points[0].payload.get("doc_hash") if points else None

    async def put(self, name: str, text: str, lock_wait: float = 10) -> dict:
        """Add a document, or replace the one with this name. Chunks must not be empty."""
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("The document has no text")
        target = await self.alias_target()
        if target is None:
            raise NotReady()
        doc_hash = document_hash(chunks)
        previous = await self.stored_hash(name)
        if previous == doc_hash:
            return {"name": name, "chunks": len(chunks), "status": "unchanged"}

        # Embedding is the slow part, so it happens before taking the lock
        vectors, model = await self.encode(chunks)
        async with change_lock(self.redis, lock_wait):
            target = await self.alias_target()  # a rebuild may have switched it meanwhile
            if not is_version_of(target, collection_for(self.alias, model)):
                raise NeedsRebuild()
            await self._write(target, name, chunks, vectors)
            # Chunks past the new end are left from a longer version of the document
            await self.qdrant.delete(target, wait=True, points_selector=models.FilterSelector(filter=models.Filter(
                must=[*source_is(name).must, models.FieldCondition(key="chunk", range=models.Range(gte=len(chunks)))],
            )))
        return {"name": name, "chunks": len(chunks), "status": "created" if previous is None else "replaced"}

    async def delete(self, name: str, lock_wait: float = 10) -> int:
        """Remove a document. Returns how many chunks it had (0 if there was no such document)."""
        async with change_lock(self.redis, lock_wait):
            target = await self.alias_target()
            if target is None:
                return 0
            count = (await self.qdrant.count(target, count_filter=source_is(name), exact=True)).count
            if count:
                await self.qdrant.delete(target, wait=True, points_selector=models.FilterSelector(filter=source_is(name)))
            return count

    async def sync(self, name: str, text: str, force: bool = False, lock_wait: float = 600) -> str:
        """Make `name` hold `text`, rebuilding the collection first if the model changed.

        Used by the ingest job for the corpus. Returns what happened, for its log.
        """
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError(f"{name} has no text")
        # The first call can be slow, since the encoder may still be loading its model
        _, model = await self.encode(chunks[:1])
        expected = collection_for(self.alias, model)
        target = await self.alias_target()
        if force or not is_version_of(target, expected):
            count = await self.rebuild(model, {name: text}, lock_wait)
            return f"Rebuilt '{self.alias}' for model {model}: {count} chunks"
        result = await self.put(name, text, lock_wait)
        return f"{name}: {result['status']}, {result['chunks']} chunks"

    async def rebuild(self, model: str, replace: dict[str, str], lock_wait: float = 600) -> int:
        """Embed every document again into a new collection, then switch the alias to it.

        Documents in `replace` take the given text instead of their stored one. Chunks
        without a "source" are from older versions, which held only the corpus, and are
        dropped. Returns the number of chunks in the new collection.
        """
        async with change_lock(self.redis, lock_wait):
            current = await self.alias_target()
            name = collection_for(self.alias, model)
            if is_version_of(current, name):
                name = f"{name}_{time.time_ns()}"  # forced: never overwrite what is served
            if await self.qdrant.collection_exists(name):
                await self.qdrant.delete_collection(name)  # left over from an interrupted run
            created = False
            try:
                total = 0
                for doc, text in replace.items():
                    chunks = chunk_text(text)
                    vectors, _ = await self.encode(chunks)
                    if not created:
                        await self._create(name, len(vectors[0]))
                        created = True
                    await self._write(name, doc, chunks, vectors)
                    total += len(chunks)
                if current is not None:
                    async for points in self._pages(current):
                        points = [p for p in points if "source" in p.payload and p.payload["source"] not in replace]
                        if not points:
                            continue
                        vectors, _ = await self.encode([p.payload["document"] for p in points])
                        if not created:
                            await self._create(name, len(vectors[0]))
                            created = True
                        await self.qdrant.upsert(name, wait=True, points=[
                            models.PointStruct(id=p.id, vector=v, payload=p.payload) for p, v in zip(points, vectors)
                        ])
                        total += len(points)
                if not created:
                    raise ValueError("There are no documents to load")
            except BaseException:
                if created:  # the old collection keeps serving
                    await self.qdrant.delete_collection(name)
                raise

            if current is None and await self.qdrant.collection_exists(self.alias):
                # Older versions stored the data in a collection with the alias's name. It
                # must go before the alias can take its name: a one-time gap of a moment.
                await self.qdrant.delete_collection(self.alias)
            operations = [models.CreateAliasOperation(
                create_alias=models.CreateAlias(collection_name=name, alias_name=self.alias)
            )]
            if current is not None:
                operations.insert(0, models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=self.alias)))
            await self.qdrant.update_collection_aliases(change_aliases_operations=operations)  # atomic switch
            if current is not None:
                await self.qdrant.delete_collection(current)
            return total

    async def _create(self, name: str, size: int) -> None:
        await self.qdrant.create_collection(
            name, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )
        # Lets Qdrant find a document's chunks, and count them per document, without a full scan
        await self.qdrant.create_payload_index(name, "source", models.PayloadSchemaType.KEYWORD)
        await self.qdrant.create_payload_index(name, "chunk", models.PayloadSchemaType.INTEGER)

    async def _write(self, collection: str, name: str, chunks: list[str], vectors: list[list[float]]) -> None:
        doc_hash = document_hash(chunks)
        points = [
            models.PointStruct(
                id=point_id(name, i), vector=vector,
                payload={"document": chunk, "source": name, "chunk": i, "doc_hash": doc_hash},
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        for start in range(0, len(points), SCROLL_PAGE):
            await self.qdrant.upsert(collection, wait=True, points=points[start:start + SCROLL_PAGE])

    async def _pages(self, collection: str):
        offset = None
        while True:
            points, offset = await self.qdrant.scroll(
                collection, limit=SCROLL_PAGE, offset=offset, with_payload=True,
            )
            if points:
                yield points
            if offset is None:
                return
