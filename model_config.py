from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name, is_local=False, local_path=None):
        self.model_name = model_name
        self.is_local = is_local
        self.local_path = local_path

    def initialize_model(self):
        if self.is_local:
            self.model = SentenceTransformer(self.local_path or self.model_name)
        else:
            self.model = SentenceTransformer(self.model_name) 
    def embed(self, statement: str):
        return self.model.encode(statement)

class LLMClient:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )

    def respond(self, prompt: str, max_new_tokens: int = 256) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False  
        )

        response_ids = outputs[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(response_ids, skip_special_tokens=True)