"""Retrieval benchmark: how often does the pipeline find the passage that answers a question?

    docker compose up -d               # the benchmark uses the running encoder and Qdrant
    pip install -r requirements-dev.txt
    python eval/retrieval_benchmark.py

It loads Wikipedia articles from SQuAD v1.1 (the dev set, downloaded once into
eval/.cache) into a temporary Qdrant collection through the same chunking and loading code
as the ingest job, searches it with the retriever's own code, and then deletes it. As in
the pipeline, Qdrant's candidates are reranked by the encoder's reranker, unless
--no-rerank is given.

Two kinds of questions:
- Answerable: about the loaded articles. A question is answered if a retrieved chunk comes
  from the paragraph the question was written about, and contains its answer.
- Unanswerable: about held-out articles that aren't loaded. The pipeline should find
  nothing for these, rather than hand the LLM unrelated passages.

SQuAD is by Rajpurkar et al. (https://rajpurkar.github.io/SQuAD-explorer/), under CC BY-SA 4.0.
"""
import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

import fakeredis
import httpx
from qdrant_client import AsyncQdrantClient, QdrantClient

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "services/api_gateway"), str(ROOT / "services/retriever_service")]
import documents  # noqa: E402  (the ingest job's chunking and loading)
import worker as retriever  # noqa: E402  (the retriever's search)

DATASET_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
DATASET_SHA256 = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
CACHE = Path(__file__).resolve().parent / ".cache" / "squad-dev-v1.1.json"
ALIAS = "eval_retrieval"
DEPTH = 10  # ranks looked at, for the metrics that go past the pipeline's K_HITS
THRESHOLDS = "0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8"  # cosine similarity
RERANK_THRESHOLDS = "-8,-6,-5,-4,-3,-2,0,2"  # the reranker's scores


def load_dataset() -> list[dict]:
    if not CACHE.exists():
        print(f"Downloading {DATASET_URL}")
        CACHE.parent.mkdir(exist_ok=True)
        data = urllib.request.urlopen(DATASET_URL, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != DATASET_SHA256:
            sys.exit("The downloaded dataset isn't the expected file (checksum mismatch)")
        CACHE.write_bytes(data)
    return json.loads(CACHE.read_text())["data"]


def normalize(text: str) -> str:
    """As the chunker leaves text: single spaces. Lowercase, for matching answers."""
    return " ".join(text.split()).lower()


def split(articles: list[dict], held_out: int, answerable: int, unanswerable: int, seed: int):
    """The documents to load, and the two samples of questions, chosen the same way each run."""
    rng = random.Random(seed)
    articles = sorted(articles, key=lambda a: a["title"])
    rng.shuffle(articles)
    loaded, unseen = articles[held_out:], articles[:held_out]
    docs = {a["title"]: "\n\n".join(p["context"] for p in a["paragraphs"]) for a in loaded}

    def questions(group):
        return [
            {"question": qa["question"], "document": a["title"], "paragraph": normalize(p["context"]),
             "answers": sorted({normalize(ans["text"]) for ans in qa["answers"]})}
            for a in group for p in a["paragraphs"] for qa in p["qas"]
        ]

    return (
        docs,
        rng.sample(questions(loaded), min(answerable, len(questions(loaded)))),
        rng.sample(questions(unseen), min(unanswerable, len(questions(unseen)))),
    )


def answers(question: dict, hit: dict) -> bool:
    """Whether the retrieved chunk holds the answer, from the paragraph it was asked about."""
    text = normalize(hit["text"])
    if hit["document"] != question["document"]:
        return False
    from_paragraph = text in question["paragraph"] or question["paragraph"] in text
    return from_paragraph and any(answer in text for answer in question["answers"])


def rank_of_answer(question: dict, hits: list[dict]) -> int | None:
    for rank, hit in enumerate(hits, 1):
        if answers(question, hit):
            return rank
    return None


def report(
    answerable: list[tuple[dict, list[dict]]], unanswerable: list[list[dict]], k: int,
    thresholds: list[float], score: str = "score",
) -> dict:
    """Print and return the metrics. Hits must be best first; `score` is the one thresholded."""
    ranks = [rank_of_answer(q, hits) for q, hits in answerable]
    n = len(ranks)

    def hit_at(cutoff):
        return sum(r is not None and r <= cutoff for r in ranks) / n

    results = {
        "questions": n, "unanswerable_questions": len(unanswerable), "k": k,
        "hit@1": hit_at(1), f"hit@{k}": hit_at(k), f"hit@{DEPTH}": hit_at(DEPTH),
        f"mrr@{DEPTH}": sum(1 / r for r in ranks if r) / n,
        "thresholds": [],
    }
    print(f"\n{n} answerable questions (ranks over all results, no threshold):")
    print(f"  hit@1 {results['hit@1']:.1%}   hit@{k} {results[f'hit@{k}']:.1%}   "
          f"hit@{DEPTH} {results[f'hit@{DEPTH}']:.1%}   MRR@{DEPTH} {results[f'mrr@{DEPTH}']:.3f}")

    print(f"\nWhat the pipeline passes to the LLM (top {k}, with a {score} at or above the threshold):")
    print("  threshold   answer found   answerable, got nothing   unanswerable, got passages")
    for threshold in thresholds:
        found = empty = 0
        for (q, hits), rank in zip(answerable, ranks):
            # Keeping hits from the top down, as the retriever does
            kept = [h for h in hits if h[score] >= threshold][:k]
            found += any(answers(q, h) for h in kept)
            empty += not kept
        fooled = sum(any(h[score] >= threshold for h in hits) for hits in unanswerable)
        row = {"threshold": threshold, "answer_found": found / n, "answerable_empty": empty / n,
               "unanswerable_with_passages": fooled / max(len(unanswerable), 1)}
        results["thresholds"].append(row)
        print(f"  {threshold:9.2f}   {row['answer_found']:12.1%}   {row['answerable_empty']:23.1%}   "
              f"{row['unanswerable_with_passages']:26.1%}")
    return results


async def build(docs: dict[str, str], encoder_url: str, qdrant_host: str, qdrant_port: int) -> float:
    """Load the documents into the benchmark's own collection. Returns the seconds it took."""
    qdrant = AsyncQdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)
    async with httpx.AsyncClient(timeout=300) as client:
        encode = documents.http_encoder(client, encoder_url)
        # Its own lock, so it never holds up document changes on the real collection
        store = documents.Documents(qdrant, fakeredis.FakeAsyncRedis(decode_responses=True), encode, ALIAS)
        start = time.monotonic()
        _, model = await encode(["warm up"])
        chunks = await store.rebuild(model, docs)
        elapsed = time.monotonic() - start
    print(f"Loaded {len(docs)} articles as {chunks} chunks with {model} in {elapsed:.0f}s")
    await qdrant.close()
    return elapsed


async def drop(qdrant_host: str, qdrant_port: int) -> None:
    qdrant = AsyncQdrantClient(host=qdrant_host, port=qdrant_port)
    store = documents.Documents(qdrant, None, None, ALIAS)
    target = await store.alias_target()
    if target:
        await qdrant.delete_collection(target)  # its alias goes with it
    await qdrant.close()


async def embed(texts: list[str], encoder_url: str) -> list[list[float]]:
    async with httpx.AsyncClient(timeout=300) as client:
        vectors, _ = await documents.http_encoder(client, encoder_url)(texts)
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoder-url", default=os.getenv("ENCODER_URL", "http://localhost:8001"))
    parser.add_argument("--qdrant-host", default=os.getenv("QDRANT_HOST", "localhost"))
    parser.add_argument("--qdrant-port", type=int, default=int(os.getenv("QDRANT_PORT", "6333")))
    parser.add_argument("--questions", type=int, default=500, help="answerable questions to ask")
    parser.add_argument("--unanswerable", type=int, default=200, help="questions about held-out articles")
    parser.add_argument("--held-out", type=int, default=8, help="articles left out for those questions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=retriever.K_HITS, help="passages given to the LLM")
    parser.add_argument("--chunk-chars", type=int, default=documents.MAX_CHARS)
    parser.add_argument("--no-rerank", action="store_true", help="rank by similarity alone")
    parser.add_argument("--rerank-model", help="the encoder's RERANK_MODEL (only reported)",
                        default=retriever.RERANK_MODEL or "cross-encoder/ms-marco-TinyBERT-L2-v2")
    parser.add_argument("--candidates", type=int, default=retriever.RERANK_CANDIDATES,
                        help="chunks taken from Qdrant for the reranker")
    parser.add_argument("--thresholds",
                        help="thresholds to compare, comma-separated: RERANK_THRESHOLD values, "
                             "or with --no-rerank SCORE_THRESHOLD values")
    parser.add_argument("--keep", action="store_true", help="keep the collection, to run again faster")
    parser.add_argument("--json", type=Path, help="also write the results to this file")
    args = parser.parse_args()

    documents.MAX_CHARS = args.chunk_chars
    docs, answerable, unanswerable = split(
        load_dataset(), args.held_out, args.questions, args.unanswerable, args.seed,
    )
    # Reuse a kept collection only if it was built the same way
    settings = json.dumps({"chunk_chars": args.chunk_chars, "seed": args.seed, "held_out": args.held_out})
    marker = CACHE.parent / "collection.json"
    reuse = args.keep and marker.exists() and marker.read_text() == settings
    if not reuse:
        asyncio.run(drop(args.qdrant_host, args.qdrant_port))
        asyncio.run(build(docs, args.encoder_url, args.qdrant_host, args.qdrant_port))
        marker.unlink(missing_ok=True)

    try:
        questions = [q["question"] for q in answerable] + [q["question"] for q in unanswerable]
        vectors = asyncio.run(embed(questions, args.encoder_url))
        qdrant = QdrantClient(host=args.qdrant_host, port=args.qdrant_port)
        retriever.QDRANT_COLLECTION, retriever.ENCODER_URL = ALIAS, args.encoder_url
        start = time.monotonic()
        results = []
        for question, vector in zip(questions, vectors):
            if args.no_rerank:
                results.append(retriever.search(qdrant, vector, DEPTH))
            else:
                # Every candidate, reranked: the thresholds are applied when reporting
                results.append(retriever.rerank(question, retriever.search(qdrant, vector, args.candidates), 30))
        per_query_ms = (time.monotonic() - start) / len(vectors) * 1000
        if args.no_rerank:
            print("\nRanked by similarity alone")
        else:
            print(f"\nReranked the top {args.candidates} with {args.rerank_model}")
        score = "score" if args.no_rerank else "rerank_score"
        thresholds = args.thresholds or (THRESHOLDS if args.no_rerank else RERANK_THRESHOLDS)
        summary = report(
            list(zip(answerable, results[:len(answerable)])), results[len(answerable):], args.k,
            [float(t) for t in thresholds.split(",")], score,
        )
        summary.update(
            chunk_chars=args.chunk_chars, seed=args.seed, retrieval_ms=per_query_ms,
            rerank=None if args.no_rerank else {"model": args.rerank_model, "candidates": args.candidates},
        )
        print(f"\nRetrieval took {per_query_ms:.1f} ms per question, one at a time")
        if args.json:
            args.json.write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        if args.keep:
            marker.write_text(settings)
        else:
            asyncio.run(drop(args.qdrant_host, args.qdrant_port))


if __name__ == "__main__":
    main()
