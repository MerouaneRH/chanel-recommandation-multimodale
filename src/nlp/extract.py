"""Encode every product text with every text method, for both text variants.

Decision D2: each method runs on
- `title_clean`   : the cleaned German title only (as the subject asks)
- `text_enriched` : product name from the URL + cleaned title

Models are fitted on the de-duplicated corpus of the variant (dedup_corpus):
repeated titles do not skew IDF weights or FastText training. Each unique
text is encoded once and every product receives the vector of its text;
products with an empty text get a zero vector.

Outputs, in artifacts/nlp/<variant>/:
- <method>.npy (dense) or <method>.npz (sparse CSR), rows = products.parquet order
- <method>.json : dimension, fit and encode times, input hash
- fitted models (TF-IDF vocabularies, FastText) for encoding new queries

Usage:
    python -m src.nlp.extract
    python -m src.nlp.extract --methods tfidf_char sbert_multilingual --variants text_enriched
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import ROOT, load_config, path
from src.data.preprocess import dedup_corpus
from src.nlp.encoders import ALL_TEXT_METHODS, EXTRA_TEXT_METHODS, SPARSE, build_encoder

VERSION = {"fasttext": 1}


def variant_dir(variant: str) -> Path:
    d = ROOT / load_config()["nlp"]["artifacts"] / variant
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_text_embeddings(method: str, variant: str):
    d = variant_dir(variant)
    if method in SPARSE:
        return sparse.load_npz(d / f"{method}.npz").tocsr()
    return np.load(d / f"{method}.npy")


def input_hash(method: str, variant: str, texts: list[str]) -> str:
    cfg = load_config()["nlp"]
    params = cfg["sparse"].get(method) or (cfg["fasttext"] if method == "fasttext"
                                           else cfg["transformers"].get(method))
    blob = json.dumps({"m": method, "v": variant, "texts": texts, "p": params,
                       "version": VERSION.get(method, 1)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def expand(unique_vecs, idx: np.ndarray):
    """Map unique-text vectors back to product rows; -1 (empty text) -> zero row."""
    if sparse.issparse(unique_vecs):
        zero = sparse.csr_matrix((1, unique_vecs.shape[1]), dtype=np.float32)
        stacked = sparse.vstack([unique_vecs, zero]).tocsr()
        return stacked[np.where(idx < 0, unique_vecs.shape[0], idx)]
    padded = np.vstack([unique_vecs, np.zeros((1, unique_vecs.shape[1]), np.float32)])
    return padded[np.where(idx < 0, len(unique_vecs), idx)]


def extract(method: str, variant: str, texts: pd.Series, force: bool = False) -> dict:
    d = variant_dir(variant)
    h = input_hash(method, variant, texts.tolist())
    meta_file = d / f"{method}.json"
    if not force and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if meta.get("input_hash") == h:
            print(f"{variant}/{method}: cached ({meta['dim']} dims)")
            return meta
    uniques, idx = dedup_corpus(texts)
    enc = build_encoder(method)
    t0 = time.perf_counter()
    enc.fit(uniques)
    fit_s = time.perf_counter() - t0
    if hasattr(enc, "_load"):
        enc._load()  # model loading is not part of the encoding time
    t1 = time.perf_counter()
    vecs = enc.encode(uniques)
    enc_s = time.perf_counter() - t1
    X = expand(vecs, idx)
    if sparse.issparse(X):
        sparse.save_npz(d / f"{method}.npz", X)
    else:
        np.save(d / f"{method}.npy", X.astype(np.float32))
    enc.save(d)
    meta = {"method": method, "variant": variant,
            "family": "classic" if method in SPARSE else "advanced",
            "n": int(X.shape[0]), "dim": int(X.shape[1]), "n_unique_texts": len(uniques),
            "n_empty": int((idx < 0).sum()), "fit_seconds": round(fit_s, 2),
            "encode_seconds": round(enc_s, 2),
            "ms_per_text": round(1000 * enc_s / max(len(uniques), 1), 3),
            "input_hash": h}
    meta_file.write_text(json.dumps(meta, indent=2))
    print(f"{variant}/{method}: {X.shape}, fit {fit_s:.1f}s, encode {enc_s:.1f}s")
    return meta


def main() -> None:
    cfg = load_config()["nlp"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=list(ALL_TEXT_METHODS),
                        choices=ALL_TEXT_METHODS + EXTRA_TEXT_METHODS)
    parser.add_argument("--variants", nargs="+", default=cfg["variants"], choices=cfg["variants"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    df = pd.read_parquet(path("products"))
    for v in args.variants:
        for m in args.methods:
            extract(m, v, df[v].fillna(""), args.force)


if __name__ == "__main__":
    main()
