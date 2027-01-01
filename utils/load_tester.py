"""Load tester: keep N clients sending /query for a fixed time, then report throughput and latency.

    python utils/load_tester.py --concurrency 200 --duration 30 --processes 4

With --stream it uses /query/stream instead, and also reports the time to the first piece
of each answer.

If the gateway has API_KEYS set, pass one with --api-key (or CLIENT_API_KEY), and raise or
turn off RATE_LIMIT_PER_MINUTE: all these clients share one key, so they share its limit.

One Python process tops out at a few hundred requests per second; past that it measures
itself, not the system. Spread the clients over more processes (--processes) until the
throughput stops rising.
"""
import argparse
import asyncio
import multiprocessing
import os
import statistics
import time
from collections import Counter

import httpx

SAMPLE_QUERIES = [
    "What is recursion in computer science?",
    "Explain the difference between REST and GraphQL.",
    "How does machine learning improve RAG systems?",
    "What are the benefits of microservices architecture?",
    "Describe the role of embeddings in vector databases.",
]


async def stream_query(client: httpx.AsyncClient, url: str, query: str, start: float,
                       first_pieces: list[float]) -> str:
    """Read one streamed answer. Returns its outcome: 200, the HTTP status, or "error event"."""
    async with client.stream("POST", url, json={"query": query}) as response:
        if response.status_code != 200:
            await response.aread()
            return str(response.status_code)
        first = True
        async for line in response.aiter_lines():
            if line == "event: delta" and first:
                first_pieces.append((time.monotonic() - start) * 1000)
                first = False
            elif line == "event: done":
                return "200"
            elif line == "event: error":
                return "error event"
    return "stream ended early"


async def client_loop(client: httpx.AsyncClient, url: str, end: float, offset: int,
                      latencies: list[float], first_pieces: list[float], outcomes: Counter,
                      stream: bool) -> None:
    i = offset
    while time.monotonic() < end:
        start = time.monotonic()
        query = SAMPLE_QUERIES[i % len(SAMPLE_QUERIES)]
        try:
            if stream:
                outcome = await stream_query(client, url, query, start, first_pieces)
            else:
                outcome = str((await client.post(url, json={"query": query})).status_code)
            outcomes[outcome] += 1
            if outcome == "200":
                latencies.append((time.monotonic() - start) * 1000)
        except httpx.HTTPError as exc:
            outcomes[type(exc).__name__] += 1
        i += 1


def percentile(sorted_ms: list[float], p: int) -> float:
    if len(sorted_ms) == 1:
        return sorted_ms[0]
    return statistics.quantiles(sorted_ms, n=100, method="inclusive")[p - 1]


async def run_clients(url: str, concurrency: int, duration: float, api_key: str,
                      stream: bool) -> tuple[list[float], list[float], Counter]:
    latencies: list[float] = []
    first_pieces: list[float] = []
    outcomes: Counter = Counter()
    limits = httpx.Limits(max_connections=concurrency)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=70, limits=limits, headers=headers) as client:
        end = time.monotonic() + duration
        await asyncio.gather(*(
            client_loop(client, url, end, i, latencies, first_pieces, outcomes, stream)
            for i in range(concurrency)
        ))
    return latencies, first_pieces, outcomes


def run_process(args: tuple[str, int, float, str, bool]) -> tuple[list[float], list[float], Counter]:
    return asyncio.run(run_clients(*args))


def report(name: str, latencies: list[float]) -> None:
    ms = sorted(latencies)
    print(f"{name} ms: p50 {percentile(ms, 50):.0f}, p95 {percentile(ms, 95):.0f}, "
          f"p99 {percentile(ms, 99):.0f}, max {ms[-1]:.0f}")


def run(url: str, concurrency: int, duration: float, processes: int, api_key: str = "",
        stream: bool = False) -> None:
    shares = [concurrency // processes + (i < concurrency % processes) for i in range(processes)]
    started = time.monotonic()
    with multiprocessing.Pool(processes) as pool:
        results = pool.map(run_process, [
            (url, share, duration, api_key, stream) for share in shares if share
        ])
    elapsed = time.monotonic() - started
    latencies = [ms for result in results for ms in result[0]]
    first_pieces = [ms for result in results for ms in result[1]]
    outcomes = sum((result[2] for result in results), Counter())

    total = sum(outcomes.values())
    print(f"\n--- {concurrency} clients in {processes} processes for {elapsed:.1f}s against {url} ---")
    print(f"Requests: {total}, by result: {dict(outcomes)}")
    print(f"Throughput: {len(latencies) / elapsed:.1f} successful requests/s")
    if first_pieces:
        report("First piece", first_pieces)
    if latencies:
        report("Latency" if not stream else "Whole answer", latencies)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000/query"))
    parser.add_argument("--concurrency", type=int, default=int(os.getenv("LT_CONCURRENCY", "50")))
    parser.add_argument("--duration", type=float, default=float(os.getenv("LT_DURATION", "30")))
    parser.add_argument("--processes", type=int, default=int(os.getenv("LT_PROCESSES", "1")))
    parser.add_argument("--api-key", default=os.getenv("CLIENT_API_KEY", ""),
                        help="one of the gateway's API_KEYS, if it has any")
    parser.add_argument("--stream", action="store_true",
                        help="use /query/stream (the default --url becomes it)")
    args = parser.parse_args()
    url = args.url
    if args.stream and url.endswith("/query"):
        url += "/stream"
    processes = max(1, min(args.processes, args.concurrency))
    run(url, args.concurrency, args.duration, processes, args.api_key, args.stream)


if __name__ == "__main__":
    main()
