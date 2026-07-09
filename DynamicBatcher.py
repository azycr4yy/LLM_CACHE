import asyncio
from typing import List
from model_config import LLMClient

class DynamicBatcher:
    def __init__(self,max_timeout,max_queue_size,batcher: asyncio.Queue, llm: LLMClient, max_new_tokens: int = 256):
        self.max_timeout = max_timeout / 1000.0
        self.max_queue_size = max_queue_size
        self.queue = batcher
        self.llm = llm
        self.max_new_tokens = max_new_tokens
        if self.llm.tokenizer.pad_token is None:
            self.llm.tokenizer.pad_token = self.llm.tokenizer.eos_token
        self.llm.tokenizer.padding_side = "left"

    def remaining_time(self,deadline):
        if deadline - asyncio.get_event_loop().time() < 0:
            return False
        else : return True

    def seperate_Lists(self , batch:List[any]):
        text = [item[0] for item in batch]
        future = [item[1] for item in batch]
        return text , future
    
    async def process_input(self, batch:List[any]):
        text , future = self.seperate_Lists(batch)

        messages = [[{"role": "user", "content": t}] for t in text]
        prompts = [
            self.llm.tokenizer.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True
            )
            for m in messages
        ]

        inputs = self.llm.tokenizer(
            prompts, return_tensors="pt", padding=True
        ).to(self.llm.model.device)

        loop = asyncio.get_event_loop()
        try:
            
            outputs = await loop.run_in_executor(
                None,
                lambda: self.llm.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                ),
            )
        except Exception as e:
            for f in future:
                if not f.done():
                    f.set_exception(e)
            return

        # every row was left-padded to the same input width, so generated
        # tokens for every sequence in the batch start at this same column
        # regardless of that sequence's original prompt length.
        input_len = inputs.input_ids.shape[1]
        generated = outputs[:, input_len:]
        responses = self.llm.tokenizer.batch_decode(generated, skip_special_tokens=True)

        for f, response in zip(future, responses):
            if not f.done():
                f.set_result(response)

    async def run(self):
        while True:
            try:
                first_item = await self.queue.get()
            except asyncio.CancelledError:
                break
            batch = [first_item]
            deadline = asyncio.get_event_loop().time() + self.max_timeout
            while len(batch)<self.max_queue_size and self.remaining_time(deadline):
                try:
                    next_item = await asyncio.wait_for(self.queue.get(), timeout=deadline - asyncio.get_event_loop().time())
                except asyncio.CancelledError:
                    break
                except asyncio.TimeoutError:
                    break
                if next_item:
                    batch.append(next_item)
                else: raise Exception("Error with batch item line 29 Dynamic Batcher")

            await self.process_input(batch)

            
        