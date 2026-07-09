"""
Benchmark: FT (HNSW) vs brute-force cosine scan, latency vs N cached entries.

Usage:
    python benchmark.py
Outputs a summary table to stdout and saves benchmark_crossover.png.
"""

import redis
import time
import statistics
import numpy as np

from enqueue import Redis_Store
from model_config import Embedder

# ── Config ────────────────────────────────────────────────────────────────────

N_VALUES   = [10, 50, 100, 500, 1000, 2000]
QUERY_REPS = 10   # times each test query is run per (N, method) cell

TEST_QUERIES = [
    "What is the capital of France?",
    "How does a neural network learn?",
    "What causes the northern lights?",
    "Explain the greenhouse effect.",
    "How does the stock market work?",
]

# Pool of diverse sentences embedded once and cycled when N > len(pool).
# Real embeddings make the HNSW graph realistic; cycling is fine for
# a latency benchmark — we care about N, not embedding diversity.
SENTENCE_POOL = [
    "The mitochondria is the powerhouse of the cell.",
    "Photosynthesis converts sunlight into chemical energy.",
    "Water boils at 100 degrees Celsius at sea level.",
    "The speed of light is approximately 299,792 km/s.",
    "DNA carries genetic instructions for living organisms.",
    "Gravity pulls objects toward the center of the Earth.",
    "The French Revolution began in 1789.",
    "Shakespeare wrote Hamlet around 1600.",
    "Python is an interpreted, high-level programming language.",
    "Machine learning is a subset of artificial intelligence.",
    "Redis is an in-memory data structure store.",
    "HTTP stands for HyperText Transfer Protocol.",
    "A binary tree has at most two children per node.",
    "Quicksort has average time complexity O(n log n).",
    "Dijkstra's algorithm finds the shortest path in a graph.",
    "Transformers use self-attention to process sequences.",
    "BERT is a bidirectional language model by Google.",
    "GPT stands for Generative Pre-trained Transformer.",
    "The Eiffel Tower is located in Paris, France.",
    "Mount Everest is the tallest mountain on Earth.",
    "The Amazon River is the largest river by discharge.",
    "Photons are particles that make up light.",
    "Electrons carry a negative electric charge.",
    "The periodic table organises elements by atomic number.",
    "Vaccines train the immune system to fight pathogens.",
    "The human genome contains approximately 3 billion base pairs.",
    "Black holes are regions where gravity is extremely strong.",
    "The Big Bang occurred approximately 13.8 billion years ago.",
    "Plate tectonics explains continental drift.",
    "El Niño affects global weather patterns.",
    "Supply and demand determine market prices.",
    "Inflation measures the rate of price level increase.",
    "Central banks control monetary policy.",
    "A recession is defined as two consecutive quarters of GDP decline.",
    "Newton's laws describe classical mechanics.",
    "Quantum mechanics governs subatomic particles.",
    "The Schrödinger equation describes quantum state evolution.",
    "Entropy measures disorder in a thermodynamic system.",
    "A neural network consists of layers of interconnected nodes.",
    "Backpropagation computes gradients via the chain rule.",
    "Convolutional networks excel at image recognition tasks.",
    "Recurrent networks process sequential data.",
    "Embeddings map discrete tokens to dense vectors.",
    "Cosine similarity measures the angle between two vectors.",
    "K-nearest neighbours is a non-parametric classification method.",
    "Random forests aggregate predictions from many decision trees.",
    "Gradient boosting builds trees sequentially to correct errors.",
    "HNSW is a graph-based approximate nearest neighbour algorithm.",
    "Redis RediSearch provides full-text and vector search capabilities.",
    "Semantic caching reduces LLM calls for similar queries.",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def clear_data(r: redis.Redis) -> None:
    """Delete all cache:* and exact_key:* keys without touching the index."""
    keys = list(r.scan_iter("cache:*")) + list(r.scan_iter("exact_key:*"))
    if keys:
        r.delete(*keys)


def populate(store: Redis_Store, pool_embeddings: list, n: int) -> None:
    """Fill the store with exactly n entries, cycling the pool as needed."""
    clear_data(store.r)
    for i in range(n):
        sentence, emb = pool_embeddings[i % len(pool_embeddings)]
        store.store(sentence, emb, f"cached response #{i}")


def bench(store: Redis_Store, query_embeddings: list, method: str, reps: int) -> list:
    """Return per-query latencies (ms) for all reps."""
    latencies = []
    fn = store.search_Ft if method == "ft" else store._brute_force_approach
    for _ in range(reps):
        for emb in query_embeddings:
            t0 = time.perf_counter()
            fn(emb)
            latencies.append((time.perf_counter() - t0) * 1000)
    return latencies


def fmt(latencies: list) -> str:
    mean = statistics.mean(latencies)
    p95  = sorted(latencies)[int(len(latencies) * 0.95)]
    return f"mean={mean:6.2f}ms  p95={p95:6.2f}ms"


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    r = redis.Redis(host="localhost", port=6380, db=0)  # RediSearch only supports indexes on db 0; redis-stack-cache container
    r.ping()

    store    = Redis_Store(r, client_id="bench")
    embedder = Embedder("all-MiniLM-L6-v2")
    embedder.initialize_model()

    print("Embedding sentence pool…")
    pool_embeddings = [(s, embedder.embed(s)) for s in SENTENCE_POOL]

    print("Embedding test queries…")
    query_embeddings = [embedder.embed(q) for q in TEST_QUERIES]

    results = {}  # (n, method) → [latency_ms]

    for n in N_VALUES:
        print(f"\nN={n}  populating…", end=" ", flush=True)
        populate(store, pool_embeddings, n)
        print("done")

        for method in ("ft", "brute"):
            latencies = bench(store, query_embeddings, method, QUERY_REPS)
            results[(n, method)] = latencies
            print(f"  {method:5s}  {fmt(latencies)}")

    # ── Summary table ──────────────────────────────────────────────────────────
    print("\n" + "─" * 52)
    print(f"{'N':>6}  {'FT mean (ms)':>14}  {'Brute mean (ms)':>16}")
    print("─" * 52)
    for n in N_VALUES:
        ft_mean    = statistics.mean(results[(n, "ft")])
        brute_mean = statistics.mean(results[(n, "brute")])
        winner = "<── FT wins" if ft_mean < brute_mean else "<── Brute wins"
        print(f"{n:>6}  {ft_mean:>14.2f}  {brute_mean:>16.2f}  {winner}")
    print("─" * 52)

    # ── Plot ───────────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt

        ft_means    = [statistics.mean(results[(n, "ft")])    for n in N_VALUES]
        brute_means = [statistics.mean(results[(n, "brute")]) for n in N_VALUES]
        ft_p95      = [sorted(results[(n, "ft")])[int(len(results[(n,"ft")])*0.95)]    for n in N_VALUES]
        brute_p95   = [sorted(results[(n, "brute")])[int(len(results[(n,"brute")])*0.95)] for n in N_VALUES]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(N_VALUES, ft_means,    marker="o", label="FT / HNSW (mean)")
        ax.plot(N_VALUES, brute_means, marker="s", label="Brute force (mean)")
        ax.fill_between(N_VALUES, ft_means,    ft_p95,    alpha=0.15)
        ax.fill_between(N_VALUES, brute_means, brute_p95, alpha=0.15)
        ax.set_xlabel("Cached entries (N)")
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Semantic search latency: FT/HNSW vs brute-force cosine scan")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig("benchmark_crossover.png", dpi=150)
        print("\nChart saved → benchmark_crossover.png")
    except ImportError:
        print("\n(matplotlib not installed — pip install matplotlib for the chart)")