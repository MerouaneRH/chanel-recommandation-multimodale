"""Extract every visual descriptor for the products that have an image.

Outputs, per method, in artifacts/vision/:
- <method>.npy  : (n_images, dim) float32, L2-normalised, rows in the order of
                  artifacts/vision/index.csv
- <method>.json : dimension, extraction time, input hash

A method is skipped when its .npy exists and the input hash (image list +
method parameters) is unchanged. Use --force to recompute.

Usage:
    python -m src.vision.extract                       # all methods
    python -m src.vision.extract --methods hog clip_vit_b32
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import ROOT, load_config, path
from src.data.images import load_rgb, resize
from src.vision.classic import descriptor_fns
from src.vision.deep import DEEP_METHODS, build_extractor, encode_images, get_device, l2_normalize

CLASSIC_METHODS = ("color_hsv", "lbp", "gabor", "hog")
ALL_METHODS = CLASSIC_METHODS + DEEP_METHODS


def artifacts_dir() -> Path:
    d = ROOT / load_config()["vision"]["artifacts"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def image_index() -> pd.DataFrame:
    """Products with an image, in a fixed order shared by every descriptor."""
    df = pd.read_parquet(path("products"))
    idx = df[df.has_image].reset_index(names="row")[["row", "product_code", "image_path"]]
    return idx


def input_hash(method: str, files: list[str]) -> str:
    cfg = load_config()["vision"]
    params = cfg["classic"] if method in CLASSIC_METHODS else cfg["deep"].get(method, {})
    blob = json.dumps({"method": method, "files": files, "params": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_embeddings(method: str) -> np.ndarray:
    return np.load(artifacts_dir() / f"{method}.npy")


def _classic(method: str, files: list[str]) -> np.ndarray:
    cfg = load_config()
    fn = descriptor_fns(cfg)[method]
    size = cfg["vision"]["classic"]["size"]
    feats = np.stack([fn(resize(load_rgb(f), size)) for f in tqdm(files, desc=method)])
    if method == "gabor":  # raw energies: standardise each dimension first
        feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)
    return l2_normalize(feats)


def _deep(method: str, files: list[str]) -> np.ndarray:
    ext = build_extractor(method, get_device())
    images = [load_rgb(f) for f in files]
    return encode_images(ext, images)


def extract(method: str, files: list[str], force: bool = False) -> dict:
    out = artifacts_dir()
    h = input_hash(method, files)
    meta_file = out / f"{method}.json"
    if not force and meta_file.exists() and (out / f"{method}.npy").exists():
        meta = json.loads(meta_file.read_text())
        if meta.get("input_hash") == h:
            print(f"{method}: cached ({meta['dim']} dims)")
            return meta
    t0 = time.perf_counter()
    feats = _classic(method, files) if method in CLASSIC_METHODS else _deep(method, files)
    seconds = time.perf_counter() - t0
    np.save(out / f"{method}.npy", feats.astype(np.float32))
    meta = {"method": method, "family": "classic" if method in CLASSIC_METHODS else "deep",
            "n": int(feats.shape[0]), "dim": int(feats.shape[1]),
            "extract_seconds": round(seconds, 2),
            "ms_per_image": round(1000 * seconds / max(len(files), 1), 2),
            "device": "cpu" if method in CLASSIC_METHODS else str(get_device()),
            "input_hash": h}
    meta_file.write_text(json.dumps(meta, indent=2))
    print(f"{method}: {feats.shape} in {seconds:.1f}s")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=ALL_METHODS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    idx = image_index()
    idx.to_csv(artifacts_dir() / "index.csv", index=False)
    files = idx.image_path.tolist()
    for m in args.methods:
        extract(m, files, args.force)


if __name__ == "__main__":
    main()
