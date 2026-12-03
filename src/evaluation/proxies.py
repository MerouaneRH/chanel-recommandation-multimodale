"""Products without a photo in image search: a text proxy in the image space.

37 % of the catalogue has no photo (Part 1), so a photo query can never
return them. SigLIP 2 and CLIP embed text and images in one space: the text
vector of a product can stand in for its missing photo. Two corrections are
needed, both fitted only on products outside the evaluated fold:
- modality gap: image and text vectors occupy two separate cones of the
  shared space (Liang et al., 2022, "Mind the Gap"); the proxy is shifted by
  the difference between the mean image vector and the mean text vector;
- score calibration: a photo-to-proxy cosine is not on the scale of a
  photo-to-photo cosine. For each query, its proxy scores are rescaled to the
  mean and spread of its photo scores, both measured on the products of the
  other folds, which have a photo and a proxy (moment matching). A least
  squares map was tried first and dropped: regression to the mean shrinks the
  spread of the proxy scores, so proxies almost never reached the top 10.

Simulation (the truth is known): for fold f, the photos of fold f are hidden
and replaced by proxies; queries are the photos of the other folds; the
gallery is all 904 products with a photo. Bounds: hidden products unreachable
(no proxy) and real photos (no hiding). The share of the gap closed between
the two measures how much of a real photo the proxy is worth.

Real use: the 524 products that truly have no photo get the best proxy; image
search over the whole catalogue (1 428) is measured as in cv_fusion.

Usage:
    python -m src.evaluation.proxies      # writes artifacts/metrics/proxies.json
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT, path
from src.evaluation.cv import fold_of
from src.evaluation.cv_fusion import exclusion
from src.evaluation.retrieval import per_query
from src.evaluation.text_benchmark import same_text_groups
from src.evaluation.visual_benchmark import git_state, visual_meta
from src.modern.extract import load_modern, out_dir as modern_dir
from src.nlp.extract import load_text_embeddings
from src.vision.deep import l2_normalize
from src.vision.extract import image_index, load_embeddings

VARIANTS = ["aucun substitut", "texte brut", "texte, écart corrigé", "texte, écart corrigé + calibré", "vraie photo"]


def embeddings(model: str, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """(image vectors in image_index order, text vectors in product order)."""
    if model == "SigLIP 2 fine-tuné":
        d = modern_dir() / "cv"
        return np.load(d / f"siglip2ft_image_fold{fold}.npy"), np.load(d / f"siglip2ft_text_fold{fold}.npy")
    if model == "SigLIP 2":
        return load_modern("siglip2_image"), load_modern("siglip2_text")
    if model == "CLIP ViT-B/32":
        return load_embeddings("clip_vit_b32"), load_text_embeddings("clip_text", "text_enriched")
    raise ValueError(model)


def gap_shift(I_fit: np.ndarray, T_fit: np.ndarray) -> np.ndarray:
    """Vector added to a text embedding to move it into the image cone."""
    return I_fit.mean(axis=0) - T_fit.mean(axis=0)


def moment_match(S_proxy: np.ndarray, S_photo_ref: np.ndarray, S_proxy_ref: np.ndarray) -> np.ndarray:
    """Per query row: proxy scores mapped to the mean and spread of the photo
    scores. The reference columns are products that have both (other folds)."""
    mp, sp = np.nanmean(S_proxy_ref, 1, keepdims=True), np.nanstd(S_proxy_ref, 1, keepdims=True) + 1e-9
    mi, si = np.nanmean(S_photo_ref, 1, keepdims=True), np.nanstd(S_photo_ref, 1, keepdims=True)
    return (S_proxy - mp) / sp * si + mi


def proxy_scores(I: np.ndarray, T: np.ndarray, fit: np.ndarray, hidden: np.ndarray, variant: str,
                 ex: np.ndarray) -> np.ndarray:
    """Query photos (all rows) against the gallery where `hidden` rows are proxies.
    `ex`: excluded pairs (self, same photo, same text), left out of the
    calibration statistics as they are left out of the ranking."""
    S = I @ I.T
    if variant == "vraie photo":
        return S
    if variant == "aucun substitut":
        S[:, hidden] = -1e9                       # unreachable, still counted as relevant
        return S
    P = T
    if variant != "texte brut":
        P = l2_normalize(T + gap_shift(I[fit], T[fit]))
    SP = I @ P.T
    S[:, hidden] = SP[:, hidden]
    if variant == "texte, écart corrigé + calibré":
        ref_ok = ~ex[:, fit]
        S[:, hidden] = moment_match(SP[:, hidden], np.where(ref_ok, S[:, fit], np.nan),
                                    np.where(ref_ok, SP[:, fit], np.nan))
    return S


def simulate(model: str, meta: pd.DataFrame, rows: np.ndarray, folds: np.ndarray, ex: np.ndarray,
             labels: np.ndarray, seed: int) -> dict:
    out = {v: [] for v in VARIANTS}
    share_top = {v: [] for v in VARIANTS}
    queries_base = ~meta.img_shared_photo.to_numpy()
    for f in np.unique(folds):
        I, Tall = embeddings(model, f)
        T = Tall[rows]
        hidden, fit = folds == f, folds != f
        q = queries_base & fit
        for v in VARIANTS:
            S = proxy_scores(I, T, fit, hidden, v, ex)
            S[ex] = -np.inf
            pq = per_query(S, labels, q)
            out[v].append(pq)
            top = np.argsort(-S[q], 1, kind="stable")[:, :10]
            share_top[v].append(hidden[top].mean())
    res = {}
    for v in VARIANTS:
        pq = pd.concat(out[v])
        res[v] = {"precision@k": float(pq.p_at_k.mean()), "r_prec": float(pq.r_prec.mean()),
                  "share_top10_hidden": float(np.mean(share_top[v]))}
    lo, hi = res["aucun substitut"]["r_prec"], res["vraie photo"]["r_prec"]
    for v in VARIANTS:
        res[v]["gap_closed"] = float((res[v]["r_prec"] - lo) / (hi - lo)) if hi > lo else None
    res["share_gallery_hidden"] = float(np.mean([(folds == f).mean() for f in np.unique(folds)]))
    for v in VARIANTS:
        print(f"{model:20s} {v:32s} R-prec {res[v]['r_prec']:.3f}  P@10 {res[v]['precision@k']:.3f}  "
              f"top10 cachés {res[v]['share_top10_hidden']:.3f}  écart comblé {res[v]['gap_closed']}")
    return res


def real_use(model: str, products: pd.DataFrame, idx: pd.DataFrame, seed: int) -> dict:
    """Whole catalogue; the 524 products without photo get the corrected and calibrated proxy.
    Query fold f uses the model, the gap shift and the calibration fitted without fold f."""
    n = len(products)
    has = np.zeros(n, bool)
    has[idx.row.to_numpy()] = True
    folds = fold_of(products.product_code)
    ex = exclusion(products.img_photo_group.to_numpy(), same_text_groups(products.text_enriched.fillna("")))
    queries = has & ~products.img_shared_photo.to_numpy()
    y = products.category2_code.to_numpy()
    res = {"sans substitut": [], "avec substitut": []}
    tops = {"sans substitut": [], "avec substitut": []}
    for f in np.unique(folds):
        Iv, T = embeddings(model, f)
        G = np.zeros((n, Iv.shape[1]), np.float32)
        G[idx.row.to_numpy()] = Iv
        fit_rows = idx.row.to_numpy()[fold_of(products.product_code.iloc[idx.row.to_numpy()]) != f]
        P = l2_normalize(T + gap_shift(G[fit_rows], T[fit_rows]))
        q = queries & (folds == f)
        S = G[q] @ G.T
        SP = G[q] @ P.T
        # excluded pairs share the query's leakage group, hence its fold: none is in fit_rows
        S_proxy = moment_match(SP, S[:, fit_rows], SP[:, fit_rows])
        for name in res:
            M = np.where(has[None, :], S, (S_proxy if name == "avec substitut" else -1e9))
            full = np.full((n, n), -np.inf)
            full[q] = M
            full[ex] = -np.inf
            pq = per_query(full, y, q)
            res[name].append(pq)
            tops[name].append((~has[np.argsort(-full[q], 1, kind="stable")[:, :10]]).mean())
    out = {}
    for name, parts in res.items():
        pq = pd.concat(parts)
        c1 = products.category1_code.to_numpy()[pq.row.to_numpy()]
        out[name] = {"precision@k": float(pq.p_at_k.mean()), "r_prec": float(pq.r_prec.mean()),
                     "share_top10_without_photo": float(np.mean(tops[name])),
                     "by_category1_r_prec": {c: float(g.r_prec.mean()) for c, g in pq.groupby(c1)}}
        print(f"{model:20s} catalogue {name:16s} R-prec {out[name]['r_prec']:.3f}  top10 sans photo "
              f"{out[name]['share_top10_without_photo']:.3f}")
    return {"n_without_photo": int((~has).sum()), "share_gallery_without_photo": float((~has).mean()), **out}


def main() -> None:
    state = git_state()
    seed = 42
    products = pd.read_parquet(path("products"))
    meta = visual_meta()
    idx = image_index()
    rows = idx.row.to_numpy()
    folds = fold_of(meta.product_code)
    ex = exclusion(meta.img_photo_group.to_numpy(), same_text_groups(meta.text_enriched.fillna("")))
    labels = meta.category2_code.to_numpy()
    models = ["CLIP ViT-B/32", "SigLIP 2"]
    # the fine-tuned model is left out of the simulation: there, its queries and visible photos are the
    # very pairs it was trained on (in-sample). It is measured in real use, where queries are held out.
    real_models = list(models)
    if all((modern_dir() / "cv" / f"siglip2ft_text_fold{f}.npy").exists() for f in np.unique(folds)):
        real_models.append("SigLIP 2 fine-tuné")
    report = {**state, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "protocol": {"relevance": "same category2_code (as in the retrieval benchmarks)",
                           "fine_tuned": "real use only (in the simulation its queries would be training pairs)",
                           "simulation": "photos of fold f hidden, queries = "
                           "photos of the other folds, gallery = 904 products with a photo",
                           "fitting": "gap shift and calibration fitted on products outside the evaluated fold"},
              "simulation": {m: simulate(m, meta, rows, folds, ex, labels, seed) for m in models},
              "catalogue": {m: real_use(m, products, idx, seed) for m in real_models}}
    out = ROOT / "artifacts" / "metrics" / "proxies.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
