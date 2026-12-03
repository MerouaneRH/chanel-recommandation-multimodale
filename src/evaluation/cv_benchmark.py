"""Cross-validated evaluation of the visual and text descriptors (Parts 2 and 3).

Replaces the single 70/30 split by the grouped, stratified 5-fold scheme of
src/evaluation/cv.py. For each fold k, the products of fold k are the queries
and the gallery is the whole catalogue (a query never retrieves itself, nor a
product that shares its photo or its exact text). What depends on training is
re-done per fold, on the other folds only:
- the fine-tuned ResNet50 (python -m src.vision.finetune --cv);
- an inductive variant of the corpus-fitted text models (BoW, TF-IDF,
  FastText), refitted without the texts of fold k, to measure whether fitting
  them on the whole catalogue (transductive, the default) flatters them.
Pretrained descriptors have no training step; for them the folds only give
the spread of the scores across five disjoint query sets.

Measures (src/evaluation/retrieval.py): P@10, mAP@10, normalised precision
and R-precision (no ceiling for small classes), micro and macro averages,
results per class-size bin and per category1_code, mean and standard
deviation over the folds.

Usage:
    python -m src.evaluation.cv_benchmark      # writes artifacts/metrics/cv.json
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import ROOT, load_config, path
from src.data.preprocess import dedup_corpus
from src.evaluation.cv import check_folds, fold_of, load_folds
from src.evaluation.retrieval import masked_similarities, per_query, summarize
from src.evaluation.text_benchmark import same_text_groups, text_meta
from src.evaluation.visual_benchmark import LABELS, git_state, visual_meta
from src.modern.extract import load_modern, out_dir as modern_dir
from src.nlp.encoders import ALL_TEXT_METHODS, SPARSE, build_encoder
from src.nlp.extract import expand, load_text_embeddings
from src.vision.extract import ALL_METHODS, artifacts_dir, load_embeddings

MODERN_IMAGE = ("siglip2_image", "dinov2_image", "qwen3vl_image")
MODERN_TEXT = ("qwen3_text", "siglip2_text", "qwen3vl_text")
CORPUS_FITTED = ("bow", "tfidf_word", "tfidf_char", "fasttext")


def evaluate(pq_by_fold: dict[int, pd.DataFrame], meta: pd.DataFrame, lab: str) -> dict:
    """Pooled out-of-fold summary, per-fold scores, per-category1 scores."""
    pq = pd.concat(pq_by_fold.values(), ignore_index=True)
    sizes = meta[lab].value_counts()
    out = summarize(pq, sizes)
    per_fold = [summarize(p) for _, p in sorted(pq_by_fold.items())]
    for key in ("precision@k", "map@k", "p_norm", "macro_precision@k"):
        vals = np.array([f[key] for f in per_fold])
        out[f"{key}_folds"] = vals.round(4).tolist()
        out[f"{key}_std"] = float(vals.std(ddof=1))
    cat1 = meta.category1_code.to_numpy()[pq.row.to_numpy()]
    out["by_category1"] = {c: {"n_queries": int(len(g)), "precision@k": float(g.p_at_k.mean()),
                               "p_norm": float(g.p_norm.mean())}
                           for c, g in pq.groupby(cat1)}
    out["per_class"] = {c: {"n": int(sizes[c]), "precision@k": float(g.p_at_k.mean()),
                            "p_norm": float(g.p_norm.mean())} for c, g in pq.groupby("label")}
    return out


def run_folds(sim_for_fold, meta: pd.DataFrame, query_mask: np.ndarray, folds: np.ndarray, k: int) -> dict:
    """{label: evaluate(...)} where sim_for_fold(f) returns the masked similarity
    matrix to use for the queries of fold f."""
    res = {}
    sims = {f: sim_for_fold(f) for f in np.unique(folds)}
    for lab in LABELS:
        y = meta[lab].to_numpy()
        pq = {int(f): per_query(sims[f], y, query_mask & (folds == f), k) for f in sims}
        res[lab] = evaluate(pq, meta, lab)
    return res


# ------------------------------------------------------------------------- visual
def visual(k: int) -> dict:
    meta = visual_meta()
    folds = fold_of(meta.product_code)
    groups = meta.img_photo_group.to_numpy()
    queries = ~meta.img_shared_photo.to_numpy()
    strict = queries & ~meta.has_near_twin.to_numpy()
    embs = {m: load_embeddings(m) for m in ALL_METHODS if (artifacts_dir() / f"{m}.npy").exists()}
    embs.update({m: load_modern(m) for m in MODERN_IMAGE if (modern_dir() / f"{m}.npy").exists()})
    out = {}
    for m, emb in embs.items():
        sim = masked_similarities(emb, groups)
        out[m] = run_folds(lambda f: sim, meta, queries, folds, k)
        out[m]["strict"] = run_folds(lambda f: sim, meta, strict, folds, k)["category2_code"]["precision@k"]
        print(f"visual {m:16s} P@10 {out[m]['category1_code']['precision@k']:.3f} / "
              f"{out[m]['category2_code']['precision@k']:.3f}  macro {out[m]['category2_code']['macro_precision@k']:.3f}")
    cv_dir = artifacts_dir() / "cv"
    if all((cv_dir / f"resnet50_ft_fold{f}.npy").exists() for f in np.unique(folds)):
        per_fold = {f: masked_similarities(np.load(cv_dir / f"resnet50_ft_fold{f}.npy"), groups)
                    for f in np.unique(folds)}
        out["resnet50_ft"] = run_folds(lambda f: per_fold[f], meta, queries, folds, k)
        out["resnet50_ft"]["strict"] = run_folds(lambda f: per_fold[f], meta, strict, folds, k)[
            "category2_code"]["precision@k"]
        hist = [json.loads((cv_dir / f"resnet50_ft_fold{f}_history.json").read_text()) for f in np.unique(folds)]
        out["resnet50_ft"]["fold_test_acc"] = [h["history"][-1]["test_acc"] for h in hist]
        print(f"visual resnet50_ft (cv)  P@10 {out['resnet50_ft']['category1_code']['precision@k']:.3f} / "
              f"{out['resnet50_ft']['category2_code']['precision@k']:.3f}")
    ft = modern_dir() / "cv"
    if all((ft / f"siglip2ft_image_fold{f}.npy").exists() for f in np.unique(folds)):
        sims = {f: masked_similarities(np.load(ft / f"siglip2ft_image_fold{f}.npy"), groups) for f in np.unique(folds)}
        out["siglip2ft_image"] = run_folds(lambda f: sims[f], meta, queries, folds, k)
        out["siglip2ft_image"]["strict"] = run_folds(lambda f: sims[f], meta, strict, folds, k)["category2_code"]["precision@k"]
        print(f"visual siglip2ft_image (cv) P@10 {out['siglip2ft_image']['category1_code']['precision@k']:.3f} / "
              f"{out['siglip2ft_image']['category2_code']['precision@k']:.3f}")
    return {"n_gallery": int(len(meta)), "n_queries": int(queries.sum()),
            "n_strict_queries": int(strict.sum()), "methods": out}


# --------------------------------------------------------------------------- text
def refit_without(method: str, texts: pd.Series, train_rows: np.ndarray):
    """Corpus model fitted on the texts of train_rows only, then applied to all rows."""
    uniques_train, _ = dedup_corpus(texts.iloc[train_rows])
    enc = build_encoder(method).fit(uniques_train)
    uniques, idx = dedup_corpus(texts)
    X = expand(enc.encode(uniques), idx)
    if sparse.issparse(X):
        X = X.tocsr()
    return X


def text(k: int) -> dict:
    meta = text_meta()
    folds = fold_of(meta.product_code)
    queries = ~meta.title_missing.to_numpy()
    variants = {}
    for variant in load_config()["nlp"]["variants"]:
        groups = same_text_groups(meta[variant].fillna(""))
        methods = {m: load_text_embeddings(m, variant) for m in ALL_TEXT_METHODS}
        if variant == "text_enriched":
            methods.update({m: load_modern(m) for m in MODERN_TEXT if (modern_dir() / f"{m}.npy").exists()})
        res = {}
        for m, emb in methods.items():
            sim = masked_similarities(emb, groups)
            res[m] = run_folds(lambda f: sim, meta, queries, folds, k)
            print(f"text {variant:13s} {m:18s} P@10 {res[m]['category1_code']['precision@k']:.3f} / "
                  f"{res[m]['category2_code']['precision@k']:.3f}  macro {res[m]['category2_code']['macro_precision@k']:.3f}")
        ft = modern_dir() / "cv"
        if variant == "text_enriched" and all((ft / f"siglip2ft_text_fold{f}.npy").exists() for f in np.unique(folds)):
            sims = {f: masked_similarities(np.load(ft / f"siglip2ft_text_fold{f}.npy"), groups) for f in np.unique(folds)}
            res["siglip2ft_text"] = run_folds(lambda f: sims[f], meta, queries, folds, k)
            print(f"text siglip2ft_text (cv) P@10 {res['siglip2ft_text']['category1_code']['precision@k']:.3f} / "
                  f"{res['siglip2ft_text']['category2_code']['precision@k']:.3f}")
        if variant == "text_enriched":       # inductive check of the corpus-fitted models
            texts = meta[variant].fillna("")
            for m in CORPUS_FITTED:
                sims = {f: masked_similarities(refit_without(m, texts, np.flatnonzero(folds != f)), groups)
                        for f in np.unique(folds)}
                res[f"{m}_inductive"] = run_folds(lambda f: sims[f], meta, queries, folds, k)
                print(f"text inductive {m:14s} P@10 {res[f'{m}_inductive']['category1_code']['precision@k']:.3f} / "
                      f"{res[f'{m}_inductive']['category2_code']['precision@k']:.3f}")
        variants[variant] = res
    return {"n_gallery": int(len(meta)), "n_queries": int(queries.sum()), "variants": variants}


def main() -> None:
    state = git_state()
    k = load_config()["evaluation"]["k"]
    products = pd.read_parquet(path("products"))
    report = {**state, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "protocol": {"k": k, "folds": load_config()["cv"]["n_splits"],
                           "scheme": "StratifiedGroupKFold on category1_code; groups = shared photo, "
                                     "near-duplicate image, identical enriched text",
                           "queries": "every product once, in its own fold; image: photo not shared; "
                                      "text: non-empty title",
                           "relevance": "same label as the query (proxy)",
                           "bins": "category2_code size in the gallery: rare <= 10, moyenne 11-50, fréquente > 50"},
              "folds": check_folds(products, load_folds()),
              "visual": visual(k), "text": text(k)}
    out = ROOT / "artifacts" / "metrics" / "cv.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
