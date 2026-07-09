"""cache:{uuid4()} → {
    prompt: sentence,
    embedding: embedding.tobytes(),
    response: response string
}"""
"""exact:{uuid5(sentence)} → response string"""
import redis
import uuid
import numpy as np
from redis.commands.search.query import Query
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.json.path import Path
from redis.commands.search.query import Query


class Redis_Store:
    def __init__(self,redis_client:redis.Redis,client_id):
        self.r = redis_client
        self.__NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "semantic-cache")
        self.client_id = client_id
        self._set_up_index()

    def _set_up_index(self):
        try:
            self.r.ft(f"vector_idx").info()
            return
        except redis.exceptions.ResponseError:
            pass
        try:
            self.r.ft(f"vector_idx").dropindex(False)
        except redis.exceptions.ResponseError:
            pass
        schema = [
            TextField("prompt"),
            TextField("response"),
            VectorField("embedding","HNSW",{
                "TYPE":"FLOAT32",
                "DIM":384,
                "DISTANCE_METRIC":"COSINE"
            })
        ]
        self.r.ft(f"vector_idx").create_index(
                    schema,
                    definition=IndexDefinition(
                        prefix=["cache:"], index_type=IndexType.HASH
                    )
                )
        
    def store(self,prompt:str,embedding,response):
        exact_key = uuid.uuid5(self.__NAMESPACE,prompt.lower().strip())
        self.r.set(f"exact_key:{exact_key}",response)
        self.r.expire(f"exact_key:{exact_key}", 60*60*24)
        cache_id = uuid.uuid4()
        self.r.hset(
            f"cache:{cache_id}",
            mapping={
                "prompt":prompt,
                "embedding":embedding.tobytes(),
                "response":response
            }
        )
        self.r.expire(f"cache:{cache_id}", 60*60*24*7) 

    def cosine_similarity(self,a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def get_exact(self,prompt:str):
        exact_id = uuid.uuid5(
            self.__NAMESPACE,
            prompt.lower().strip()
        )
        cache_return = self.r.get(f"exact_key:{exact_id}")
        if cache_return:
            return cache_return.decode()
        return None
    
    def _brute_force_approach(self,encoding):
        best_score = -1
        best_key = None
        for key in self.r.scan_iter("cache:*"):
            curr = self.r.hgetall(key)
            stored_embed = np.frombuffer(
                curr[b"embedding"],dtype=np.float32
            )
            score = self.cosine_similarity(encoding,stored_embed)
            if score>best_score:
                best_score = score
                best_key = {
                    "response":curr[b"response"].decode(),
                    "score":score
                }
        return best_key
    
    def search_Ft(self,query_embedding):
        blob = query_embedding.astype(np.float32).tobytes()
        q = (
        Query("*=>[KNN 1 @embedding $vec AS score]")
        .sort_by("score")
        .return_fields("response", "prompt", "score")
        .dialect(2)
        )
        results = self.r.ft(f"vector_idx").search(q, query_params={"vec": blob})
        if not results.docs:
            return None
        doc = results.docs[0]
        return {
            "response": doc.response,
            "score": 1 - float(doc.score)  # Redis returns cosine distance, convert to similarity
        }
    
    