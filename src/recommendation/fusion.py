"""Score fusion for the combined image + text search (S p.5, D p.12).

Cosine scores from two different encoders do not live on the same scale
(CLIP image-image similarities sit around 0.6-0.95, text similarities lower
and more spread). Each score vector is therefore standardised over the
gallery for the current query before the weighted sum:

    score = alpha * norm(sim_image) + (1 - alpha) * norm(sim_text)

alpha = 1 is pure image search, alpha = 0 pure text search.
"""
from __future__ import annotations

import numpy as np


def normalize_scores(s: np.ndarray, method: str = "zscore") -> np.ndarray:
    """Standardise one query's scores over the gallery. -inf entries
    (excluded items) are ignored for the statistics and stay -inf."""
    s = np.asarray(s, dtype=np.float64)
    finite = np.isfinite(s)
    out = np.full_like(s, -np.inf)
    v = s[finite]
    if v.size == 0:
        return out
    if method == "zscore":
        out[finite] = (v - v.mean()) / (v.std() + 1e-12)
    elif method == "minmax":
        out[finite] = (v - v.min()) / (v.max() - v.min() + 1e-12)
    elif method == "raw":
        out[finite] = v
    else:
        raise ValueError(method)
    return out


def fuse(sim_image: np.ndarray, sim_text: np.ndarray, alpha: float, method: str = "zscore") -> np.ndarray:
    """Weighted sum of normalised image and text scores (1-D or row-wise 2-D)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if np.ndim(sim_image) == 2:
        return np.stack([fuse(a, b, alpha, method) for a, b in zip(sim_image, sim_text)])
    if alpha == 1.0:
        return normalize_scores(sim_image, method)
    if alpha == 0.0:
        return normalize_scores(sim_text, method)
    return alpha * normalize_scores(sim_image, method) + (1 - alpha) * normalize_scores(sim_text, method)
