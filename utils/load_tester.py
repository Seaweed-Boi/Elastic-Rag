"""Load tester: keep N clients sending /query for a fixed time, then report throughput and latency.

    python utils/load_tester.py --concurrency 200 --duration 30 --processes 4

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


async def client_loop(client: httpx.AsyncClient, url: str, end: float, offset: int,
                      latencies: list[float], outcomes: Counter) -> None:
    i = offset
    while time.monotonic() < end:
        start = time.monotonic()
        try:
            response = await client.post(url, json={"query": SAMPLE_QUERIES[i % len(SAMPLE_QUERIES)]})
            outcomes[str(response.status_code)] += 1
            if response.status_code == 200:
                latencies.append((time.monotonic() - start) * 1000)
        except httpx.HTTPError as exc:
            outcomes[type(exc).__name__] += 1
        i += 1


def percentile(sorted_ms: list[float], p: int) -> float:
    if len(sorted_ms) == 1:
        return sorted_ms[0]
    return statistics.quantiles(sorted_ms, n=100, method="inclusive")[p - 1]


async def run_clients(url: str, concurrency: int, duration: float,
                      api_key: str) -> tuple[list[float], Counter]:
    latencies: list[float] = []
    outcomes: Counter = Counter()
    limits = httpx.Limits(max_connections=concurrency)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=70, limits=limits, headers=headers) as client:
        end = time.monotonic() + duration
        await asyncio.gather(*(
            client_loop(client, url, end, i, latencies, outcomes) for i in range(concurrency)
        ))
    return latencies, outcomes


def run_process(args: tuple[str, int, float, str]) -> tuple[list[float], Counter]:
    return asyncio.run(run_clients(*args))


def run(url: str, concurrency: int, duration: float, processes: int, api_key: str = "") -> None:
    shares = [concurrency // processes + (i < concurrency % processes) for i in range(processes)]
    started = time.monotonic()
    with multiprocessing.Pool(processes) as pool:
        results = pool.map(run_process, [(url, share, duration, api_key) for share in shares if share])
    elapsed = time.monotonic() - started
    latencies = [ms for result_latencies, _ in results for ms in result_latencies]
    outcomes = sum((result_outcomes for _, result_outcomes in results), Counter())

    total = sum(outcomes.values())
    print(f"\n--- {concurrency} clients in {processes} processes for {elapsed:.1f}s against {url} ---")
    print(f"Requests: {total}, by result: {dict(outcomes)}")
    print(f"Throughput: {len(latencies) / elapsed:.1f} successful requests/s")
    if latencies:
        ms = sorted(latencies)
        print(f"Latency ms: p50 {percentile(ms, 50):.0f}, p95 {percentile(ms, 95):.0f}, "
              f"p99 {percentile(ms, 99):.0f}, max {ms[-1]:.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000/query"))
    parser.add_argument("--concurrency", type=int, default=int(os.getenv("LT_CONCURRENCY", "50")))
    parser.add_argument("--duration", type=float, default=float(os.getenv("LT_DURATION", "30")))
    parser.add_argument("--processes", type=int, default=int(os.getenv("LT_PROCESSES", "1")))
    parser.add_argument("--api-key", default=os.getenv("CLIENT_API_KEY", ""),
                        help="one of the gateway's API_KEYS, if it has any")
    args = parser.parse_args()
    processes = max(1, min(args.processes, args.concurrency))
    run(args.url, args.concurrency, args.duration, processes, args.api_key)


if __name__ == "__main__":
    main()
