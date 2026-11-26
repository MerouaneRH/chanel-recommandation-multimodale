"""Cross-encoder re-ranking with Qwen/Qwen3-Reranker-0.6B (2025, Apache-2.0).

A bi-encoder scores query and product separately; a cross-encoder reads them
together and judges the match, which is more accurate but too slow for the
whole catalogue. It is therefore applied to the top_n candidates of a first,
fast retrieval. Prompt format copied from the model card; the instruction is
fixed before measuring. Product documents contain the name and title only:
never the category codes, which are the evaluation labels.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np
import torch

from src.config import load_config
from src.vision.deep import get_device

INSTRUCTION = ("Given a shopping request in German, French or English, judge whether the Chanel "
               "product described in the Document is what the user is looking for")
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
          "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Qwen3Reranker:
    def __init__(self, device=None, max_length: int = 256):
        self.device = device or get_device()
        self.max_length = max_length

    @cached_property
    def _model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        hf_id = load_config()["modern"]["reranker"]["hf_id"]
        self.tok = AutoTokenizer.from_pretrained(hf_id, padding_side="left")
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tok.encode(SUFFIX, add_special_tokens=False)
        return AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.float16,
                                                    use_safetensors=True).eval().to(self.device)

    @torch.no_grad()
    def score(self, query: str, documents: list[str], batch_size: int = 16) -> np.ndarray:
        """Probability that each document matches the query."""
        if not documents:
            return np.empty(0)
        model = self._model
        texts = [f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {d}" for d in documents]
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], padding=False, truncation="longest_first",
                           return_attention_mask=False,
                           max_length=self.max_length - len(self.prefix) - len(self.suffix))
            enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
            batch = self.tok.pad(enc, padding=True, return_tensors="pt").to(self.device)
            try:   # only the last position is needed; avoids a full-vocabulary tensor per token
                logits = model(**batch, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**batch).logits[:, -1, :]
            pair = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out.append(torch.softmax(pair, dim=1)[:, 1].cpu().numpy())
        return np.concatenate(out)


def rerank(scores: np.ndarray, query: str, documents: list[str], reranker: Qwen3Reranker,
           top_n: int | None = None) -> np.ndarray:
    """Re-order the top_n items of `scores` by the cross-encoder; the others
    stay below them in their original order. Excluded items (-inf) stay excluded."""
    top_n = top_n or load_config()["modern"]["reranker"]["top_n"]
    s = np.asarray(scores, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(s))
    top = finite[np.argsort(-s[finite])][:top_n]
    out = np.where(np.isfinite(s), s - s[np.isfinite(s)].max() - 10.0, -np.inf)  # everything below the block
    out[top] = reranker.score(query, [documents[i] for i in top])
    return out
