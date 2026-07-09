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

    def query(self, prompt: str, verbose: bool = False) -> str:
        exact = self.store.get_exact(prompt)
        if exact:
            if verbose:
                print(f"  [EXACT HIT]")
            return exact

        embedding = self.embedder.embed(prompt)

        semantic = self.store.search_Ft(embedding)
        if semantic and semantic["score"] >= self.threshold:
            if verbose:
                print(f"  [SEMANTIC HIT  score={semantic['score']:.4f}]")
            return semantic["response"]

        if verbose:
            print(f"  [MISS → calling LLM]")
        response = self.llm.respond(prompt)
        self.store.store(prompt, embedding, response)
        return response


if __name__ == "__main__":
    import redis

    r = redis.Redis(host="localhost", port=6379, db=0)
    r.ping()

    store = Redis_Store(r, client_id="smoke_test")
    embedder = Embedder("all-MiniLM-L6-v2")
    embedder.initialize_model()
    llm = LLMClient()

    cache = SemanticCache(embedder, llm, store, threshold=0.85)

    queries = [
        # (label, prompt)
        ("1 – first call, expect LLM miss",     "What is the capital of France?"),
        ("2 – exact repeat, expect exact hit",  "What is the capital of France?"),
        ("3 – paraphrase, expect semantic hit", "Which city serves as France's capital?"),
        ("4 – new topic, expect LLM miss",      "Explain how a transformer neural network works."),
        ("5 – paraphrase #4, expect semantic",  "How does the transformer architecture work in deep learning?"),
    ]

    for label, prompt in queries:
        print(f"\n{'─'*60}")
        print(f"Query {label}")
        print(f"  Prompt : {prompt!r}")
        response = cache.query(prompt, verbose=True)
        print(f"  Response: {response[:120]}{'...' if len(response) > 120 else ''}")

    print(f"\n{'─'*60}")
    print("Cache entries stored in Redis (prompt field only):")
    for key in r.scan_iter("cache:*"):
        prompt_val = r.hget(key, "prompt")
        print(f"  {key.decode()}  →  {prompt_val.decode() if prompt_val else '?'}")

