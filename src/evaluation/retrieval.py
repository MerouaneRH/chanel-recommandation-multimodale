"""Retrieval and cluster-quality metrics, shared by the visual and text parts.

Relevance is a proxy: a result is relevant when it has the same label as the
query (category1_code or category2_code, decision D1). No human relevance
judgements exist for this dataset; the notebooks say so next to every number.

All embeddings are L2-normalised, so cosine similarity = dot product.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score


def cosine_matrix(emb, other=None) -> np.ndarray:
    """Dense cosine similarity matrix for dense arrays or scipy sparse matrices
    (rows already L2-normalised)."""
    other = emb if other is None else other
    sim = emb @ other.T
    return sim.toarray() if hasattr(sim, "toarray") else np.asarray(sim)


def masked_similarities(emb: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Similarity matrix where each item cannot retrieve itself, nor an item
    of the same `groups` value (e.g. the same shared photo). Excluded pairs get -inf."""
    sim = cosine_matrix(emb).astype(np.float64)
    np.fill_diagonal(sim, -np.inf)
    if groups is not None:
        g = pd.Series(groups)
        has = g.notna().to_numpy()
        same = (g.to_numpy()[:, None] == g.to_numpy()[None, :]) & has[:, None] & has[None, :]
        sim[same] = -np.inf
    return sim


def top_k(sim_rows: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first."""
    part = np.argpartition(-sim_rows, kth=min(k, sim_rows.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(sim_rows, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def retrieval_metrics(sim: np.ndarray, labels: np.ndarray, queries: np.ndarray,
                      k: int = 10) -> dict:
    """Precision@k, mAP@k and a random baseline for the given query rows.

    `sim` comes from `masked_similarities` (self and excluded pairs at -inf).
    AP@k is normalised by min(k, number of relevant items reachable)."""
    labels = np.asarray(labels)
    q = np.flatnonzero(queries)
    idx = top_k(sim[q], k)
    rel = labels[idx] == labels[q][:, None]
    reachable = np.isfinite(sim[q])
    n_rel = ((labels[None, :] == labels[q][:, None]) & reachable).sum(axis=1)
    prec_at_i = np.cumsum(rel, axis=1) / np.arange(1, k + 1)
    ap = (prec_at_i * rel).sum(axis=1) / np.maximum(np.minimum(n_rel, k), 1)
    baseline = (n_rel / reachable.sum(axis=1)).mean()
    return {"precision@k": float(rel.mean()), "map@k": float(ap.mean()),
            "random_precision": float(baseline), "n_queries": int(len(q)), "k": k}


def class_separation(emb: np.ndarray, labels: np.ndarray, min_size: int = 2) -> dict:
    """Mean cosine similarity within classes vs between classes, and the
    cosine silhouette score. Classes smaller than `min_size` are ignored."""
    labels = pd.Series(labels)
    keep = labels.map(labels.value_counts()).ge(min_size).to_numpy()
    e, lab = emb[keep], labels[keep].to_numpy()
    sim = cosine_matrix(e)
    same = lab[:, None] == lab[None, :]
    off = ~np.eye(len(lab), dtype=bool)
    intra = sim[same & off].mean()
    inter = sim[~same].mean()
    return {"intra_cos": float(intra), "inter_cos": float(inter),
            "gap": float(intra - inter),
            "silhouette": float(silhouette_score(e, lab, metric="cosine")),
            "n_items": int(keep.sum()), "n_classes": int(pd.Series(lab).nunique())}


def per_class_intra(emb: np.ndarray, labels: np.ndarray, min_size: int = 2) -> pd.Series:
    """Mean intra-class cosine similarity per class (classes with >= min_size items)."""
    labels = pd.Series(labels)
    out = {}
    for c, idx in labels.groupby(labels).groups.items():
        if len(idx) >= min_size:
            s = cosine_matrix(emb[list(idx)])
            out[c] = s[~np.eye(len(idx), dtype=bool)].mean()
    return pd.Series(out).sort_values(ascending=False)


# ----------------------------------------------------------------- per-query metrics (cross-validation)
def per_query(sim: np.ndarray, labels: np.ndarray, queries: np.ndarray, k: int = 10) -> pd.DataFrame:
    """One row per query: hits in the top k, P@k, AP@k, number of relevant items
    the query can reach, normalised precision and R-precision.

    With very unequal classes, P@10 has a ceiling: a query whose class has only
    3 other items cannot exceed 0.3. Two imbalance-aware measures remove it:
    - p_norm = hits@k / min(k, n_rel): share of the reachable relevant items
      that made the top k (equals P@k when n_rel >= k);
    - r_prec = precision in the top R, R = n_rel (Manning et al., ch. 8).
    Queries with n_rel = 0 (nothing relevant reachable) get NaN for both."""
    labels = np.asarray(labels)
    q = np.flatnonzero(queries)
    rows = sim[q]
    same = labels[None, :] == labels[q][:, None]
    reachable = np.isfinite(rows)
    n_rel = (same & reachable).sum(axis=1)
    order = np.argsort(-rows, axis=1, kind="stable")
    rel_sorted = np.take_along_axis(same & reachable, order, axis=1)
    cum = np.cumsum(rel_sorted, axis=1)
    hits = cum[:, k - 1]
    prec_at_i = cum[:, :k] / np.arange(1, k + 1)
    ap = (prec_at_i * rel_sorted[:, :k]).sum(axis=1) / np.maximum(np.minimum(n_rel, k), 1)
    r_hits = cum[np.arange(len(q)), np.maximum(n_rel, 1) - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        p_norm = np.where(n_rel > 0, hits / np.minimum(n_rel, k), np.nan)
        r_prec = np.where(n_rel > 0, r_hits / n_rel, np.nan)
    return pd.DataFrame({"row": q, "label": labels[q], "n_rel": n_rel, "hits": hits,
                         "p_at_k": hits / k, "ap": ap, "p_norm": p_norm, "r_prec": r_prec})


def size_bin(n: int, rare: int = 10, frequent: int = 50) -> str:
    """Class-size bins used for the under-represented analysis (gallery counts)."""
    return "rare" if n <= rare else ("fréquente" if n > frequent else "moyenne")


def summarize(pq: pd.DataFrame, class_size: pd.Series | None = None) -> dict:
    """Micro (mean over queries) and macro (mean over classes) averages, and,
    when class sizes are given, the same measures per class-size bin."""
    out = {"n_queries": int(len(pq)),
           "precision@k": float(pq.p_at_k.mean()), "map@k": float(pq.ap.mean()),
           "p_norm": float(pq.p_norm.mean()), "r_prec": float(pq.r_prec.mean()),
           "macro_precision@k": float(pq.groupby("label").p_at_k.mean().mean()),
           "macro_p_norm": float(pq.groupby("label").p_norm.mean().mean()),
           "n_classes": int(pq.label.nunique()),
           "no_relevant_reachable": int(pq.n_rel.eq(0).sum())}
    if class_size is not None:
        b = pq.label.map(class_size).map(size_bin)
        out["bins"] = {name: {"n_queries": int(len(g)), "n_classes": int(g.label.nunique()),
                              "precision@k": float(g.p_at_k.mean()), "p_norm": float(g.p_norm.mean()),
                              "map@k": float(g.ap.mean())}
                       for name, g in pq.groupby(b)}
    return out


def bootstrap_ci(diff: np.ndarray, n: int = 2000, seed: int = 0, clusters: np.ndarray | None = None) -> dict:
    """Mean paired difference and its 95 % percentile bootstrap interval.

    With `clusters` (one id per query, e.g. the leakage group of cv.py), whole
    clusters are resampled instead of single queries: near-copies of a product
    do not count as independent evidence, so the interval is not too narrow."""
    diff = np.asarray(diff, dtype=float)
    ok = np.isfinite(diff)
    diff = diff[ok]
    rng = np.random.default_rng(seed)
    if clusters is None:
        means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    else:
        _, inv = np.unique(np.asarray(clusters)[ok], return_inverse=True)
        sums, counts = np.bincount(inv, weights=diff), np.bincount(inv)
        pick = rng.integers(0, len(sums), (n, len(sums)))
        means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"gain": float(diff.mean()), "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}
