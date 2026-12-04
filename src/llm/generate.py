"""
Text generation with an open-weights chat LLM (Part 3).

Loads a HuggingFace chat model once and generates greedy replies to chat messages. 
Greedy decoding always picks the most likely next token, so the same messages 
give the same reply on the same setup. Nothing here is specific to query2doc, so 
any Part 3 model can use it.

Usage:
    from src.llm.generate import ChatGenerator
    generator = ChatGenerator("Qwen/Qwen2.5-3B-Instruct")
    reply = generator.generate(messages, max_new_tokens=128)
    reply.text, reply.num_tokens, reply.hit_limit
"""
from dataclasses import dataclass 

import torch 
import transformers 
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

@dataclass(frozen=True)
class Reply:
    """One generated reply."""

    text: str           # the reply, without special tokens
    num_tokens: int     # tokens generated, including the end-of-turn token if reached
    hit_limit: bool     # True if generation stopped at max_new_tokens (reply may be cut off)

def cached_commit(model_name, revision):
    """
    Return the commit hash of the cached model snapshot, or None if not cached.

    Downloads are stored as $HF_HOME/hub/models--<org>--<name>/snapshots/<commit>/,
    so the folder holding config.json is named after the exact commit used.
    """
    path = try_to_load_from_cache(model_name, "config.json", revision=revision)
    return Path(path).parent.name if isinstance(path, str) else None

class ChatGenerator:
    """A chat model and its tokenizer, loaded once and reused for every prompt."""

    def __init__(self, model_name, revision="main", dtype="float16"):
        """
        Load the model and tokenizer (downloaded to $HF_HOME on first use).

        Args: 
            model_name (str): HuggingFace model ID, e.g., "Qwen/Qwen2.5-3B-Instruct".
            revision (str): Branch, tag, or commit hash of the model repository.
            dtype (str): Weight preicision, a torch dtype name such as "float16".
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            revision=revision, 
            dtype=getattr(torch, dtype), 
            device_map="auto",
        )
        self.model.eval()

        # Saved with every output, so results can be traced to the exact weights 
        # and settings. "commit" is the resolved revision, even when revision="main".
        # "generation_defaults" are the model's own defaults: generate() replaces 
        # sampling with greedy decoding, but the rest (e.g. reptition_penalty) still apply.
        self.info = {
            "model": model_name,
            "revision": revision,
            "commit": cached_commit(model_name, revision),
            "dtype": dtype,
            "device": str(self.model.device),
            "transformers": transformers.__version__,
            "generation_defaults": self.model.generation_config.to_diff_dict(),
        }

    @torch.inference_mode()
    def generate(self, messages, max_new_tokens):
        """
        Generate a greedy reply to chat messages. 

        Args: 
            messages (list of dict): Messages with "role" and "content".
            max_new_tokens (int): Most tokens to generate.

        Returns: 
            Reply: The reply text and how generation ended.
        """
        inputs = self.tokenizer.apply_chat_template(
            messages, 
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt", 
        ).to(self.model.device)

        output = self.model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            do_sample=False, 
            # Cleared so the model's sampling defaults don't trigger warnings under greedy decoding.
            temperature=None, 
            top_p=None, 
            top_k=None,
        )

        # The output repeats the prompt first; keep only the new tokens.
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return Reply(text=text, num_tokens=len(new_tokens), hit_limit=len(new_tokens) >= max_new_tokens)