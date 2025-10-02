import logging
from abc import ABC
from typing import List, Dict, Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BaseEmbeddingExtractor(ABC):
    """Base class providing common utilities for embedding extraction."""

    def __init__(self, model_name: str, device: str = "cuda") -> None:
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
            output_hidden_states=True,
            trust_remote_code=True,
        ).eval()

    # tokenization helpers
    def tokenize_text(self, text: str):
        """Tokenize a raw text string."""
        return self.tokenizer(text, return_tensors="pt").to(self.device)

    def tokenize_chat(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        **chat_kwargs: Any,
    ):
        """Tokenize a list of chat messages."""
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template is not None:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **chat_kwargs,
            )
        else:
            text = ""
            for message in messages:
                role = message["role"]
                content = message["content"]
                if role == "user":
                    text += f"<|user|>\n{content}\n"
                elif role == "assistant":
                    text += f"<|assistant|>\n{content}\n"
            if add_generation_prompt:
                text += "<|assistant|>\n"
        return self.tokenizer([text], return_tensors="pt").to(self.device)

    # embedding helpers
    def embed_text(self, text: str):
        inputs = self.tokenize_text(text)
        return self._compute_embeddings(inputs)

    def embed_chat(self, messages: List[Dict[str, str]], **chat_kwargs: Any):
        inputs = self.tokenize_chat(messages, **chat_kwargs)
        return self._compute_embeddings(inputs)

    def _compute_embeddings(self, inputs):
        with torch.no_grad():
            outputs = self.model(**inputs)
        hidden_states = torch.stack(outputs.hidden_states)
        seq_mean = hidden_states.mean(dim=2).permute(1, 0, 2)
        return seq_mean.cpu()

    def embed_text_return_full_sequence(self, text: str):
        inputs = self.tokenize_text(text)
        return self._compute_full_sequence_embeddings(inputs), text

    def embed_chat_return_full_sequence(self, messages: List[Dict[str, str]], **chat_kwargs: Any):
        inputs = self.tokenize_chat(messages, **chat_kwargs)
        return self._compute_full_sequence_embeddings(inputs)

    def _compute_full_sequence_embeddings(self, inputs):
        with torch.no_grad():
            outputs = self.model(**inputs)
        hidden_states = torch.stack(outputs.hidden_states)
        hidden_states = hidden_states.permute(1, 0, 2, 3)
        return hidden_states.cpu()

    def chunked_sequence_average(self, embeddings: torch.Tensor, chunk_size: int):
        bsz, nlayers, seq_len, hdim = embeddings.shape
        num_chunks = seq_len // chunk_size
        if seq_len % chunk_size != 0:
            embeddings = embeddings[:, :, : num_chunks * chunk_size, :]
        embeddings_reshaped = embeddings.view(bsz, nlayers, num_chunks, chunk_size, hdim)
        return embeddings_reshaped.mean(dim=3)

    # generation helpers
    def generate_text(self, messages: List[Dict[str, str]], **chat_kwargs: Any) -> str:
        inputs = self.tokenize_chat(messages, **chat_kwargs)
        generated_ids = self.model.generate(**inputs, max_new_tokens=1024)
        return self.tokenizer.batch_decode(generated_ids)[0]

    def generate_text_with_hidden_states(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        last_tokens_window: int = 0,
        return_text: bool = False,
        **chat_kwargs: Any,
    ):
        inputs = self.tokenize_chat(messages, **chat_kwargs)
        with torch.no_grad():
            gen_out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                # temperature=0.6,
                # top_p=0.95,
                # top_k=30,
                output_hidden_states=True,
                return_dict_in_generate=True,
                use_cache=True,
            )
        

        text_output = self.tokenizer.batch_decode(
            gen_out.sequences, skip_special_tokens=True
        )[0]
    
        step_tensors = [ torch.stack(layer_tensors, dim=0) for step in gen_out.hidden_states[1:] for layer_tensors in [step]]
        # step_tensors = [torch.stack(step, dim=0) for step in gen_out.hidden_states[1:]] 
        
        all_steps = torch.stack(step_tensors, dim=0)                                    

        if last_tokens_window > 0:
            final_tensor = all_steps[-last_tokens_window:].mean(0)
        else:
            final_tensor = all_steps.mean(0)
        embeddings = final_tensor.permute(1, 0, 2, 3)
        if return_text:
            return embeddings, text_output
        return embeddings
