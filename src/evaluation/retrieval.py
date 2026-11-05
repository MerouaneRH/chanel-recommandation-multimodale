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
