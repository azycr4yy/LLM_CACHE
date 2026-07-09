from enqueue import Redis_Store
from model_config import Embedder, LLMClient
class SemanticCache:
    def __init__(
        self,
        embedder: Embedder,
        llm: LLMClient,
        store: Redis_Store,
        threshold: float = 0.85,
    ):
        self.embedder = embedder
        self.llm = llm
        self.store = store
        self.threshold = threshold
        self.stats = {"exact_hits": 0, "semantic_hits": 0, "misses": 0}

    def check_cache(self, prompt: str):
        """Exact + semantic lookup only - never calls the LLM. Returns
        (response, embedding); response is None on a miss, embedding is
        always computed since the caller needs it either way."""
        exact = self.store.get_exact(prompt)
        if exact:
            self.stats["exact_hits"] += 1
            return exact, None

        embedding = self.embedder.embed(prompt)
        semantic = self.store.search_Ft(embedding)
        if semantic and semantic["score"] >= self.threshold:
            self.stats["semantic_hits"] += 1
            return semantic["response"], embedding

        return None, embedding

    def query(self, prompt: str, verbose: bool = False) -> str:
        response, embedding = self.check_cache(prompt)
        if response is not None:
            if verbose:
                print(f"  [CACHE HIT]")
            return response

        self.stats["misses"] += 1
        if verbose:
            print(f"  [MISS → calling LLM]")
        response = self.llm.respond(prompt)
        self.store.store(prompt, embedding, response)
        return response