"""Wave 3: recent open models (2025-2026) for image, text and joint image+text.

All checkpoints are Apache-2.0, ungated, loaded from safetensors without
remote code (checked on the Hugging Face API before use):

- siglip2      google/siglip2-base-patch16-256 (Feb 2025). Image and text
               towers in one space; the text tower is multilingual.
- dinov2       facebook/dinov2-base. Self-supervised image features, good at
               fine visual similarity (shape, material), no text.
- qwen3_text   Qwen/Qwen3-Embedding-0.6B (2025). Multilingual text embedding,
               instruction-aware queries.
- qwen3vl      Qwen/Qwen3-VL-Embedding-2B (Jan 2026). One space for text,
               images and text+image together: a product can be embedded from
               its photo AND its name at once, and a combined query (photo +
               "rose") is a single vector, no score fusion needed.

Every encoder returns L2-normalised float32 rows.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np
import torch
from PIL import Image

from src.config import load_config
from src.data.images import pad_to_square
from src.vision.deep import get_device, l2_normalize

# Instructions are fixed before measuring (Qwen recommends English instructions).
QWEN3_QUERY_PROMPT = ("Instruct: Given a shopping request in German, French or English, "
                      "retrieve Chanel product descriptions that match it\nQuery: ")
QWEN3VL_QUERY_PROMPT = "Retrieve Chanel products (photo and description) that match the shopping request."


def _features(out) -> torch.Tensor:
    """transformers >= 5 returns model outputs where < 5 returned tensors."""
    return getattr(out, "pooler_output", out)


def _cfg(name: str) -> dict:
    return load_config()["modern"][name]


class SigLIP2:
    name = "siglip2"

    def __init__(self, device=None):
        self.device = device or get_device()

    @cached_property
    def _model(self):
        from transformers import AutoModel, AutoProcessor
        hf_id = _cfg("siglip2")["hf_id"]
        self.processor = AutoProcessor.from_pretrained(hf_id)
        return AutoModel.from_pretrained(hf_id, use_safetensors=True).eval().to(self.device)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        model, out = self._model, []
        for i in range(0, len(images), batch_size):
            batch = [pad_to_square(im.convert("RGB")) for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            out.append(_features(model.get_image_features(**inputs)).float().cpu().numpy())
        return l2_normalize(np.concatenate(out))

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        # SigLIP was trained on lower-cased text padded to 64 tokens: same at inference
        model, out = self._model, []
        for i in range(0, len(texts), batch_size):
            inputs = self.processor(text=[(t or " ").lower() for t in texts[i:i + batch_size]], padding="max_length",
                                    max_length=64, truncation=True, return_tensors="pt").to(self.device)
            out.append(_features(model.get_text_features(**inputs)).float().cpu().numpy())
        return l2_normalize(np.concatenate(out))


class DINOv2:
    name = "dinov2"

    def __init__(self, device=None):
        self.device = device or get_device()

    @cached_property
    def _model(self):
        from transformers import AutoImageProcessor, AutoModel
        hf_id = _cfg("dinov2")["hf_id"]
        self.processor = AutoImageProcessor.from_pretrained(hf_id)
        return AutoModel.from_pretrained(hf_id, use_safetensors=True).eval().to(self.device)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        model, out = self._model, []
        for i in range(0, len(images), batch_size):
            batch = [pad_to_square(im.convert("RGB")) for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            out.append(model(**inputs).pooler_output.float().cpu().numpy())   # CLS token
        return l2_normalize(np.concatenate(out))


class Qwen3Text:
    name = "qwen3_text"

    def __init__(self, device=None):
        self.device = device or get_device()

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(_cfg("qwen3_text")["hf_id"], device=str(self.device),
                                   model_kwargs={"torch_dtype": torch.float16})

    def encode_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return l2_normalize(self._model.encode([t or " " for t in texts], batch_size=batch_size,
                                               show_progress_bar=False, convert_to_numpy=True))

    def encode_queries(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return l2_normalize(self._model.encode([t or " " for t in texts], batch_size=batch_size,
                                               prompt=QWEN3_QUERY_PROMPT, show_progress_bar=False,
                                               convert_to_numpy=True))


class Qwen3VL:
    """Inputs are strings (text), PIL images, or {"text": ..., "image": PIL} dicts."""
    name = "qwen3vl"

    def __init__(self, device=None):
        self.device = device or get_device()

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(_cfg("qwen3vl")["hf_id"], device=str(self.device),
                                   model_kwargs={"torch_dtype": torch.float16})

    @staticmethod
    def _prep(x):
        if isinstance(x, Image.Image):
            return {"image": pad_to_square(x.convert("RGB")).resize((384, 384))}
        if isinstance(x, dict):
            d = dict(x)
            if "image" in d:
                d["image"] = pad_to_square(d["image"].convert("RGB")).resize((384, 384))
            if not d.get("text"):
                d.pop("text", None)
            return d
        return x or " "

    def _encode(self, items: list, prompt: str | None, batch_size: int) -> np.ndarray:
        kwargs = {"prompt": prompt} if prompt else {}
        out = []
        for i in range(0, len(items), batch_size):
            out.append(self._model.encode([self._prep(x) for x in items[i:i + batch_size]],
                                          batch_size=batch_size, show_progress_bar=False,
                                          convert_to_numpy=True, **kwargs))
        return l2_normalize(np.concatenate(out))

    def encode_documents(self, items: list, batch_size: int = 8) -> np.ndarray:
        return self._encode(items, None, batch_size)

    def encode_queries(self, items: list, batch_size: int = 8) -> np.ndarray:
        return self._encode(items, QWEN3VL_QUERY_PROMPT, batch_size)
