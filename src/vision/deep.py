"""Pretrained deep visual descriptors (Part 2, deep learning family).

Direct feature extraction (S p.2 "modèles pré-entraînés") from:
- resnet50        : torchvision, ImageNet, global-average-pooled features, 2 048 dims
- efficientnet_b0 : torchvision, ImageNet, pooled features, 1 280 dims
- clip_vit_b32    : OpenAI CLIP ViT-B/32 image encoder (Hugging Face), 512 dims,
                    in the same space as the CLIP text encoder used in Part 3

All vectors are L2-normalised, so cosine similarity is a dot product.
Images go through src.data.images (white padding to a square, 224 x 224).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from PIL import Image

from src.config import load_config
from src.data.images import normalize, resize

DEEP_METHODS = ("resnet50", "efficientnet_b0", "clip_vit_b32")


def get_device() -> torch.device:
    want = load_config()["vision"]["device"]
    if want == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if want == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


@dataclass
class Extractor:
    """A model plus the function turning a batch of PIL images into features."""
    name: str
    dim: int
    encode: Callable[[list[Image.Image]], np.ndarray]


def _torchvision_extractor(name: str, device: torch.device,
                           state_dict: dict | None = None) -> Extractor:
    import torchvision.models as tvm

    cfg = load_config()["vision"]["deep"]
    if name.startswith("resnet50"):
        model = tvm.resnet50(weights=cfg["resnet50"]["weights"])
        dim = model.fc.in_features
        model.fc = torch.nn.Identity()
    elif name.startswith("efficientnet_b0"):
        model = tvm.efficientnet_b0(weights=cfg["efficientnet_b0"]["weights"])
        dim = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
    else:
        raise ValueError(name)
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=False)
    model.eval().to(device)

    @torch.no_grad()
    def encode(images: list[Image.Image]) -> np.ndarray:
        x = torch.from_numpy(np.stack([normalize(resize(im, 224)) for im in images])).to(device)
        return l2_normalize(model(x).float().cpu().numpy())

    return Extractor(name, dim, encode)


def _clip_extractor(device: torch.device) -> Extractor:
    from transformers import CLIPModel, CLIPProcessor

    hf_id = load_config()["vision"]["deep"]["clip_vit_b32"]["hf_id"]
    model = CLIPModel.from_pretrained(hf_id).eval().to(device)
    processor = CLIPProcessor.from_pretrained(hf_id)

    @torch.no_grad()
    def encode(images: list[Image.Image]) -> np.ndarray:
        # pad to square first so CLIP's centre crop keeps the whole product
        batch = processor(images=[resize(im, 224) for im in images], return_tensors="pt")
        out = model.get_image_features(pixel_values=batch["pixel_values"].to(device))
        # transformers >= 5 returns a model output whose pooler_output holds the
        # projected embedding; older versions return the tensor directly
        feats = getattr(out, "pooler_output", out)
        return l2_normalize(feats.float().cpu().numpy())

    return Extractor("clip_vit_b32", model.config.projection_dim, encode)


def build_extractor(name: str, device: torch.device | None = None,
                    state_dict: dict | None = None) -> Extractor:
    device = device or get_device()
    if name == "clip_vit_b32":
        return _clip_extractor(device)
    return _torchvision_extractor(name, device, state_dict)


def encode_images(extractor: Extractor, images: list[Image.Image],
                  batch_size: int | None = None) -> np.ndarray:
    """Encode a list of images in batches; returns an (n, dim) float32 array."""
    bs = batch_size or load_config()["vision"]["batch_size"]
    out = [extractor.encode(images[i:i + bs]) for i in range(0, len(images), bs)]
    return np.concatenate(out) if out else np.zeros((0, extractor.dim), np.float32)
