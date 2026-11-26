"""Encode the gallery with the wave-3 models (src/modern/encoders.py).

Outputs in artifacts/modern/ (rows aligned with the Part 2 image index for
*_image files, with products.parquet for the others):
- siglip2_image, dinov2_image, qwen3vl_image   : 904 product photos
- siglip2_text, qwen3_text, qwen3vl_text       : 1 428 enriched texts (name + title)
- qwen3vl_product : 1 428 joint documents: photo + text when the product has a
                    photo, text alone otherwise (same space, so all products rank together)
Each .npy has a .json with dimension, timing and the exact model revision.

Usage:
    python -m src.modern.extract [--only qwen3vl_product ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, path
from src.data.images import load_rgb
from src.modern.encoders import DINOv2, Qwen3Text, Qwen3VL, SigLIP2
from src.vision.extract import image_index

OUTPUTS = ("siglip2_image", "siglip2_text", "dinov2_image", "qwen3_text",
           "qwen3vl_image", "qwen3vl_text", "qwen3vl_product")


def out_dir() -> Path:
    d = ROOT / load_config()["modern"]["artifacts"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_modern(name: str) -> np.ndarray:
    return np.load(out_dir() / f"{name}.npy")


def revision(hf_id: str) -> str:
    """Commit of the cached checkpoint (snapshots/<sha>/config.json). Read from the
    cache, not snapshot_download, since pickle weights were deliberately not downloaded."""
    from huggingface_hub import try_to_load_from_cache
    found = try_to_load_from_cache(hf_id, "config.json")
    return Path(found).parent.name if isinstance(found, str) else "unknown"


def product_texts(products: pd.DataFrame) -> list[str]:
    """Name from the URL + cleaned title (the enriched text of Part 3)."""
    return products.text_enriched.fillna("").tolist()


def save(name: str, X: np.ndarray, seconds: float, hf_id: str) -> None:
    np.save(out_dir() / f"{name}.npy", X.astype(np.float32))
    (out_dir() / f"{name}.json").write_text(json.dumps({
        "name": name, "n": int(X.shape[0]), "dim": int(X.shape[1]), "seconds": round(seconds, 1),
        "ms_per_item": round(1000 * seconds / max(len(X), 1), 1), "hf_id": hf_id,
        "revision": revision(hf_id)}, indent=2))
    print(f"{name}: {X.shape} in {seconds:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=OUTPUTS, default=list(OUTPUTS))
    args = parser.parse_args()
    cfg = load_config()["modern"]
    products = pd.read_parquet(path("products"))
    idx = image_index()
    texts = product_texts(products)
    images = [load_rgb(f) for f in idx.image_path] if any("image" in o or "product" in o for o in args.only) else []

    def run(name, fn, hf_id):
        t = time.perf_counter()
        save(name, fn(), time.perf_counter() - t, hf_id)

    if {"siglip2_image", "siglip2_text"} & set(args.only):
        enc = SigLIP2()
        if "siglip2_image" in args.only:
            run("siglip2_image", lambda: enc.encode_images(images), cfg["siglip2"]["hf_id"])
        if "siglip2_text" in args.only:
            run("siglip2_text", lambda: enc.encode_texts(texts), cfg["siglip2"]["hf_id"])
    if "dinov2_image" in args.only:
        run("dinov2_image", lambda: DINOv2().encode_images(images), cfg["dinov2"]["hf_id"])
    if "qwen3_text" in args.only:
        run("qwen3_text", lambda: Qwen3Text().encode_documents(texts), cfg["qwen3_text"]["hf_id"])
    if {"qwen3vl_image", "qwen3vl_text", "qwen3vl_product"} & set(args.only):
        enc = Qwen3VL()
        hf = cfg["qwen3vl"]["hf_id"]
        if "qwen3vl_image" in args.only:
            run("qwen3vl_image", lambda: enc.encode_documents(images), hf)
        if "qwen3vl_text" in args.only:
            run("qwen3vl_text", lambda: enc.encode_documents(texts), hf)
        if "qwen3vl_product" in args.only:
            pos = {r: i for i, r in enumerate(idx.row)}
            docs = [{"text": t, "image": images[pos[r]]} if r in pos else t for r, t in enumerate(texts)]
            run("qwen3vl_product", lambda: enc.encode_documents(docs), hf)


if __name__ == "__main__":
    main()
