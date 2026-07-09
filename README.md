# LLM_CACHE


A caching layer for LLM calls that matches prompts by *meaning*, not just
exact text — a paraphrase of an already-answered question hits the cache
too. Backed by Redis: exact repeats resolve via a hash lookup, everything
else is checked against cached prompts using vector similarity search
(HNSW), so the cache stays fast as it grows instead of scanning every
entry on each lookup.

The harder problem this project is actually about is what happens when
many similar requests arrive at once, before any of them has been
answered yet. Without protection, that's a "thundering herd": N concurrent
paraphrases of a brand-new question all miss the cache and each fire off
its own expensive LLM call. This cache instead deduplicates concurrent
in-flight requests before they reach the model, and batches whatever
distinct requests remain into a single GPU generation pass. Measured
under load: 10 concurrent paraphrases of one new question collapsed into
4 real LLM calls, not 10.

## Benchmarks

**HNSW vs. brute-force vector search** (`benchmark.py`) — cosine similarity
search latency as the number of cached entries grows:

| Cached entries (N) | HNSW mean | Brute-force mean |
|---:|---:|---:|
| 10    | 0.76 ms | 7.05 ms |
| 50    | 0.79 ms | 35.31 ms |
| 100   | 0.70 ms | 66.84 ms |
| 500   | 0.81 ms | 323.95 ms |
| 1000  | 0.79 ms | 645.14 ms |
| 2000  | 0.70 ms | 1295.76 ms |

HNSW latency stays flat regardless of cache size; brute-force scales
linearly with it — ~1850x slower than HNSW at 2000 entries.

**End-to-end pipeline, before vs. after** (`benchmark_api.py`, against the
live FastAPI service):

| | Before (CPU, no dedup/batching) | After (GPU + single-flight dedup + batching) |
|---|---|---|
| Single cache-miss latency | ~8.8s | ~1.1s |
| 15 concurrent requests | Client timed out at 180s (thread-pool starvation behind slow misses) | Completed in 9.97s (mean 1.6s) |
| 10 concurrent paraphrases of one new question | ~10 separate LLM calls (no dedup) | 4 real LLM calls |

The single biggest factor in the first row wasn't a caching decision at
all — it was `torch` silently running on CPU with the model partially
offloaded to disk, despite a capable GPU being available. Fixing the
CUDA install accounts for most of that latency drop on its own; the dedup
and batching numbers are the improvement on top of that fix.


## How it works

1. **Redis Store** — Sets up a single index in Redis with the fields `prompt`, `response`, and `embedding` (HNSW, cosine distance). Exact repeats of a prompt are looked up directly via a hash of the prompt text. Everything else is checked against the index via cosine similarity search, so a differently-worded question with the same meaning can still be answered from the cache instead of calling the LLM again.

2. **InFlightList** — arguably the most interesting part of this project. On every request, we first check the cache (exact, then semantic). On a miss, instead of calling the LLM directly, the prompt goes to the in-flight list, which checks whether a similar request is *already* being processed. If not, this request registers itself (with a future) and gets handed to the dynamic batcher, which will eventually resolve that future with an answer. If a similar request *is* already in flight, we just `await` that existing future and return the same answer once it resolves — no duplicate LLM call.

3. **Dynamic Batcher** — groups multiple pending requests into a single GPU pass, waiting either until a fixed number of requests have queued up or a max wait time elapses, whichever comes first, before running generation. Batching amortizes the fixed overhead of a forward pass across several requests at once, then hands each request's answer back through its own future.