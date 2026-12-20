"""Compare all visual descriptors and write artifacts/metrics/visual.json.

For each descriptor, and for both labels (decision D1):
- retrieval: Precision@10 and mAP@10, with a random baseline
- class structure (test images only): mean intra- vs inter-class cosine, silhouette
- a strict variant of retrieval: queries without a near-duplicate twin
- cost: dimension, extraction time per image, query latency

Protocol:
- queries = `test` split products with an image, minus products whose photo is
  shared with another product (174 runway photos would match trivially)
- gallery = all 904 products with an image; a query never retrieves itself
  nor another product with the same photo
- relevant = same label as the query (proxy, no human judgements)

The JSON records the git commit so every number in the notebook can be
traced to the code that produced it.

Usage:
    python -m src.evaluation.visual_benchmark
"""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, path
from src.evaluation.retrieval import (class_separation, masked_similarities,
                                      retrieval_metrics, top_k)
from src.evaluation.split import load_split
from src.vision.extract import ALL_METHODS, artifacts_dir, image_index, load_embeddings

LABELS = ("category1_code", "category2_code")


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    # Untracked files and
    # artifacts/metrics/ are outputs (a benchmark run in sequence rewrites the metrics file of the
    # previous one), reports/ and notebooks/ are generated from them: metrics depend on none of these
    return {"git_sha": run("rev-parse", "HEAD"),
            "git_dirty": bool(run("status", "--porcelain", "--untracked-files=no", "--", ".",
                                  ":(exclude)artifacts/metrics", ":(exclude)reports", ":(exclude)notebooks"))}


def available_methods() -> list[str]:
    methods = [m for m in ALL_METHODS if (artifacts_dir() / f"{m}.npy").exists()]
    if (artifacts_dir() / "resnet50_ft.npy").exists():
        methods.append("resnet50_ft")
    return methods


def visual_meta() -> pd.DataFrame:
    """products.parquet rows for the images, in embedding order, plus split and query flag."""
    idx = image_index()
    products = pd.read_parquet(path("products"))
    meta = products.loc[idx.row].reset_index(drop=True)
    meta["split"] = meta.product_code.map(load_split())
    meta["is_query"] = meta.split.eq("test") & ~meta.img_shared_photo
    # Products in a near-duplicate pair (same shape, other colourway). A test
    # query whose twin sits in the train split is easy for a fine-tuned model.
    near = products[products.img_near_dup]
    twins = set(near.product_code) | set(products.loc[near.img_dup_of.astype(int), "product_code"])
    meta["has_near_twin"] = meta.product_code.isin(twins)
    return meta


def query_latency_ms(emb: np.ndarray, k: int, n: int = 200) -> float:
    """Mean time to score one query against the whole gallery and take the top k."""
    rng = np.random.default_rng(0)
    qs = rng.integers(0, len(emb), n)
    t0 = time.perf_counter()
    for q in qs:
        top_k((emb @ emb[q])[None, :], k)
    return 1000 * (time.perf_counter() - t0) / n


def run() -> dict:
    state = git_state()  # snapshot before computing: files edited meanwhile must not count
    cfg = load_config()
    k = cfg["evaluation"]["k"]
    meta = visual_meta()
    queries = meta.is_query.to_numpy()
    strict_q = queries & ~meta.has_near_twin.to_numpy()
    results = {}
    for m in available_methods():
        emb = load_embeddings(m)
        info = json.loads((artifacts_dir() / f"{m}.json").read_text())
        sim = masked_similarities(emb, meta.img_photo_group.to_numpy())
        r = {"family": info["family"], "dim": info["dim"], "ms_per_image": info["ms_per_image"],
             "query_ms": round(query_latency_ms(emb, k), 3)}
        test = meta.split.eq("test").to_numpy()
        for lab in LABELS:
            # class structure on test images only: the fine-tuned model has seen
            # the train images with their labels, which would flatter it
            strict = retrieval_metrics(sim, meta[lab].to_numpy(), strict_q, k)
            r[lab] = {**retrieval_metrics(sim, meta[lab].to_numpy(), queries, k),
                      "strict_precision@k": strict["precision@k"], "strict_map@k": strict["map@k"],
                      **class_separation(emb[test], meta.loc[test, lab].to_numpy())}
        results[m] = r
    return {**state, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "protocol": {"k": k, "n_gallery": int(len(meta)), "n_queries": int(queries.sum()),
                         "queries": "test split, image available, photo not shared",
                         "relevance": "same label as the query",
                         "class_structure": "computed on the test-split images only",
                         "n_strict_queries": int(strict_q.sum()),
                         "strict": "queries without a near-duplicate twin anywhere in the gallery"},
            "methods": results}


def to_frame(report: dict, label: str) -> pd.DataFrame:
    rows = []
    for m, r in report["methods"].items():
        x = r[label]
        rows.append({"méthode": m, "famille": r["family"], "dim": r["dim"],
                     "P@10": x["precision@k"], "mAP@10": x["map@k"],
                     "hasard P@10": x["random_precision"],
                     "P@10 strict": x["strict_precision@k"],
                     "cos intra": x["intra_cos"], "cos inter": x["inter_cos"],
                     "écart": x["gap"], "silhouette": x["silhouette"],
                     "ms/image": r["ms_per_image"], "ms/requête": r["query_ms"]})
    return pd.DataFrame(rows).set_index("méthode")


def main() -> None:
    report = run()
    out = ROOT / "artifacts" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "visual.json").write_text(json.dumps(report, indent=2))
    for lab in LABELS:
        print(f"\n{lab}")
        print(to_frame(report, lab).round(3).to_string())


if __name__ == "__main__":
    main()
