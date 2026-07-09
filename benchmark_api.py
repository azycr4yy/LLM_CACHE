"""
Benchmark the live FastAPI server (app.py) in two ways:

1. Load test  - concurrent mixed requests against /query, measuring
                throughput and latency.
2. Herd test  - fires many concurrent paraphrases of one brand-new
                question at once, and reads /stats before/after to get
                an exact count of how many times the LLM actually ran.
                With no dedup in front of the cache, expect roughly one
                LLM call per request; a working single-flight/dedup layer
                should collapse that down toward 1.

Requires the server running first:
    python app.py
(or: uvicorn app:app --reload)

Usage:
    python benchmark_api.py
"""

import asyncio
import random
import statistics
import sys
import time

import httpx

BASE_URL = "http://localhost:8000"

DISTINCT_PROMPTS = [
    "What is the capital of France?",
    "How does a neural network learn?",
    "What causes the northern lights?",
    "Explain the greenhouse effect.",
    "How does the stock market work?",
    "What is the boiling point of water?",
    "Who wrote Romeo and Juliet?",
    "What is the speed of light?",
    "How do vaccines work?",
    "What is the largest planet in the solar system?",
]

# A few different topics to paraphrase for the herd test. A random topic is
# picked each run so repeated runs don't just hit an already-cached topic
# from a previous run (which would make llm_calls look artificially low).
HERD_TOPICS = [
    [
        "What is the tallest mountain in the world?",
        "Which mountain is the tallest on Earth?",
        "Name the highest mountain on the planet.",
        "What's the world's tallest peak called?",
        "Which peak is the highest above sea level?",
    ],
    [
        "What is the longest river in the world?",
        "Which river is the longest on Earth?",
        "Name the world's longest river.",
        "What's the longest-running river on the planet?",
    ],
    [
        "Who was the first person to walk on the moon?",
        "Who was the first human on the moon?",
        "Name the first astronaut to step on the moon.",
        "Which person first set foot on the lunar surface?",
    ],
]


async def fetch(client: httpx.AsyncClient, prompt: str):
    t0 = time.perf_counter()
    r = await client.get(f"{BASE_URL}/query", params={"prompt": prompt})
    latency_ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    return latency_ms, r.json()["response"]


async def get_stats(client: httpx.AsyncClient) -> dict:
    r = await client.get(f"{BASE_URL}/stats")
    r.raise_for_status()
    return r.json()


async def load_test(client: httpx.AsyncClient, n_requests: int = 100):
    print(f"\n{'─'*60}")
    print(f"Load test: {n_requests} concurrent requests (mixed distinct prompts)")
    print(f"{'─'*60}")

    prompts = [random.choice(DISTINCT_PROMPTS) for _ in range(n_requests)]

    t0 = time.perf_counter()
    results = await asyncio.gather(*(fetch(client, p) for p in prompts))
    total_time = time.perf_counter() - t0

    latencies = [lat for lat, _ in results]
    latencies.sort()
    print(f"  Total wall time : {total_time:.2f}s")
    print(f"  Throughput      : {n_requests / total_time:.2f} req/s")
    print(f"  Latency mean    : {statistics.mean(latencies):.1f}ms")
    print(f"  Latency p95     : {latencies[int(len(latencies) * 0.95)]:.1f}ms")


async def herd_test(client: httpx.AsyncClient, n_requests: int = 20):
    print(f"\n{'─'*60}")
    print(f"Herd test: {n_requests} concurrent paraphrases of one new question")
    print(f"{'─'*60}")

    topic = random.choice(HERD_TOPICS)
    prompts = [topic[i % len(topic)] for i in range(n_requests)]

    before = await get_stats(client)
    t0 = time.perf_counter()
    await asyncio.gather(*(fetch(client, p) for p in prompts))
    total_time = time.perf_counter() - t0
    after = await get_stats(client)

    llm_calls = after["misses"] - before["misses"]
    print(f"  Topic sample       : {prompts[0]!r}")
    print(f"  Requests sent      : {n_requests}")
    print(f"  Actual LLM calls   : {llm_calls}")
    print(f"  Wall time          : {total_time:.2f}s")

    if llm_calls >= n_requests:
        print("  -> no dedup happening: ~every request triggered its own LLM call")
    elif llm_calls == 1:
        print("  -> single-flight dedup working: all requests collapsed into 1 LLM call")
    else:
        print(f"  -> partial dedup: {llm_calls} calls for {n_requests} requests")

    if before["misses"] > 0 and llm_calls == 0:
        print("  (note: this topic looks like it was already cached from a "
              "previous run - rerun for a fresh reading)")


async def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # NOTE: this machine is running the LLM on CPU with no dedup/batching in
    # front of it yet (see InFlightList.py / DynamicBatcher.py), so each
    # concurrent miss competes for the same limited CPU instead of running
    # in parallel. Keep concurrency modest and the timeout generous until
    # those are wired into app.py's /query route - otherwise this just times
    # out client-side while the server is still honestly working through
    # the backlog.
    async with httpx.AsyncClient(timeout=180.0) as client:
        r = await client.get(f"{BASE_URL}/health")
        r.raise_for_status()
        print("Server is up.")

        await load_test(client, n_requests=15)
        await herd_test(client, n_requests=10)


if __name__ == "__main__":
    asyncio.run(main())