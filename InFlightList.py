import asyncio
import numpy as np

class InFlightList:
    def __init__(self,threshold=0.8):
        self.entries = []
        self.lock = asyncio.Lock()
        self.threshold = threshold
        
    def cosine_similarity(self,a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    async def find_or_register(self, embedding):
        async with self.lock:
            for stored_embedding, future in self.entries:
                if self.cosine_similarity(embedding, stored_embedding) >= self.threshold:
                    return False, future
            future = asyncio.get_event_loop().create_future()
            self.entries.append((embedding, future))
            return True, future

    async def release(self, future):
        async with self.lock:
            self.entries = [(emb, f) for emb, f in self.entries if f is not future]
