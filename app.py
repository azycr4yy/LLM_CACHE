from fastapi import FastAPI
from contextlib import asynccontextmanager
import asyncio
import uvicorn
from model_config import Embedder,LLMClient
from SemanticCache import SemanticCache
from enqueue import Redis_Store
from InFlightList import InFlightList
from DynamicBatcher import DynamicBatcher
import redis

ml_models = {}

async def lifespan(app:FastAPI):
    r = redis.Redis(host="localhost", port=6380, db=0)
    r.ping()
    ml_models["embedder"] = Embedder("all-MiniLM-L6-v2")
    ml_models["embedder"].initialize_model()
    ml_models["LLM"] = LLMClient()
    ml_models["redis_store"] = store = Redis_Store(r, client_id="smoke_test")
    ml_models["cache"] = SemanticCache(ml_models["embedder"], ml_models["LLM"], store, threshold=0.85)
    ml_models["inflight"] = InFlightList()

    batcher_queue = asyncio.Queue()
    ml_models["batcher_queue"] = batcher_queue
    dynamic_batcher = DynamicBatcher(
        max_timeout=100,      # ms - how long to wait to fill a batch
        max_queue_size=4,
        batcher=batcher_queue,
        llm=ml_models["LLM"],
    )
    ml_models["batcher_task"] = asyncio.create_task(dynamic_batcher.run())

    yield
    ml_models["batcher_task"].cancel()
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/stats")
async def stats():
    return ml_models["cache"].stats

@app.get("/query")
async def query(prompt: str):
    cache = ml_models["cache"]
    inflight = ml_models["inflight"]
    batcher_queue = ml_models["batcher_queue"]
    loop = asyncio.get_event_loop()

    response, embedding = await loop.run_in_executor(None, cache.check_cache, prompt)
    if response is not None:
        return {"response": response}

    is_new, future = await inflight.find_or_register(embedding)
    if not is_new:
        result = await future
        return {"response": result}

    await batcher_queue.put((prompt, future))
    try:
        result = await future
        cache.stats["misses"] += 1
        await loop.run_in_executor(None, cache.store.store, prompt, embedding, result)
    finally:
        await inflight.release(future)

    return {"response": result}


if __name__ == "__main__":
    import os
    reload_enabled = os.environ.get("APP_RELOAD", "true").lower() == "true"
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=reload_enabled)