"""Comparison charts shared by the visual (Part 2) and text (Part 3) notebooks.

Same chrome as src/data/eda_plots.py. Categorical colours follow the
validated reference palette in a fixed order (category -> colour never
changes between charts). Three slots sit below 3:1 contrast on the light
surface, so every categorical chart also carries direct labels or a legend.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from src.data.eda_plots import BLUE, BLUE_LIGHT, INK, INK_2, MUTED, SURFACE, save

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CAT1_ORDER = ["FASHION", "FRAGRANCE", "JEWELRY", "EYEWEAR", "MAKEUP", "SKINCARE", "WATCHES"]
CAT1_COLOR = dict(zip(CAT1_ORDER, CATEGORICAL))
SEQ_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def metric_bars(frame: pd.DataFrame, metric: str, baseline: str | None, title: str, name: str,
                highlight: str | None = None) -> plt.Figure:
    """One horizontal bar per method; optional baseline tick; value labels."""
    f = frame.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(f) + 1.2))
    colors = [BLUE if m != highlight else INK for m in f.index]
    bars = ax.barh(f.index, f[metric], height=0.62, color=colors)
    top = max(1.0, f[metric].max() * 1.15) if metric in ("P@10", "mAP@10") else f[metric].max() * 1.2
    for b, v in zip(bars, f[metric]):
        ax.text(b.get_width() + top * 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                va="center", color=INK_2, fontsize=8.5)
    if baseline:
        for i, v in enumerate(f[baseline]):
            ax.plot([v, v], [i - 0.4, i + 0.4], color=MUTED, linewidth=1.5)
        ax.text(f[baseline].iloc[-1], len(f) - 0.45, " hasard", color=MUTED, fontsize=8, va="bottom")
    ax.set_xlim(0, top)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel(metric)
    fig.tight_layout()
    save(fig, name)
    return fig


def intra_inter(frame: pd.DataFrame, title: str, name: str) -> plt.Figure:
    """Dumbbell: mean inter-class vs intra-class cosine per method."""
    f = frame.sort_values("écart")
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(f) + 1.4))
    y = np.arange(len(f))
    ax.hlines(y, f["cos inter"], f["cos intra"], color=MUTED, linewidth=1.5)
    ax.scatter(f["cos inter"], y, s=46, color=CATEGORICAL[1], zorder=3, label="inter-classe",
               edgecolors=SURFACE, linewidths=1.5)
    ax.scatter(f["cos intra"], y, s=46, color=CATEGORICAL[0], zorder=3, label="intra-classe",
               edgecolors=SURFACE, linewidths=1.5)
    for yi, (a, b) in enumerate(zip(f["cos inter"], f["cos intra"])):
        ax.text(max(a, b) + 0.015, yi, f"écart {b - a:+.2f}", va="center", color=INK_2, fontsize=8)
    ax.set_yticks(y, f.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("similarité cosinus moyenne")
    ax.set_xlim(min(f["cos inter"].min(), 0) - 0.05, 1.12)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(title)
    fig.tight_layout()
    save(fig, name)
    return fig


def heatmap(table: pd.DataFrame, title: str, name: str, fmt: str = "{:.2f}") -> plt.Figure:
    """Sequential one-hue heatmap with the value printed in each cell."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blues", SEQ_BLUES)
    fig, ax = plt.subplots(figsize=(0.95 * table.shape[1] + 2.4, 0.42 * table.shape[0] + 1.3))
    v = table.to_numpy(dtype=float)
    im = ax.imshow(v, cmap=cmap, aspect="auto", vmin=np.nanmin(v), vmax=np.nanmax(v))
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            frac = (v[i, j] - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v) + 1e-12)
            ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=8,
                    color="#ffffff" if frac > 0.55 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
    ax.set_title(title)
    fig.tight_layout()
    save(fig, name)
    return fig


def tsne_2d(emb: np.ndarray, seed: int, perplexity: float = 30) -> np.ndarray:
    return TSNE(n_components=2, perplexity=perplexity, init="pca", metric="cosine",
                random_state=seed).fit_transform(emb)


def tsne_grid(points: dict[str, np.ndarray], labels: np.ndarray, title: str, name: str,
              ncols: int = 4) -> plt.Figure:
    """Small multiples of 2-D projections coloured by category1_code, with the
    category name written at each cluster's median (direct labels)."""
    n = len(points)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.5 * nrows + 0.6))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (m, xy) in zip(axes, points.items()):
        for cat in CAT1_ORDER:
            sel = labels == cat
            if sel.any():
                ax.scatter(xy[sel, 0], xy[sel, 1], s=7, color=CAT1_COLOR[cat], alpha=0.85,
                           edgecolors="none", label=cat)
                cx, cy = np.median(xy[sel], axis=0)
                ax.text(cx, cy, cat.title()[:4], fontsize=7, color=INK, ha="center", va="center",
                        fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE,
                                                     ec="none", alpha=0.75))
        ax.set_title(m, fontsize=10, loc="center")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=len(labs), frameon=False,
               markerscale=2.5, fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1 - 0.45 / fig.get_figheight()))
    save(fig, name)
    return fig


def paired_dots(a: pd.Series, b: pd.Series, label_a: str, label_b: str, title: str, name: str,
                xlabel: str = "P@10", xlim: tuple[float, float] = (0, 1.08)) -> plt.Figure:
    """Two values per method (e.g. two text variants), joined by a line,
    sorted by the second value. Legend plus the change written on each row."""
    order = b.sort_values().index
    a, b = a.reindex(order), b.reindex(order)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(order) + 1.4))
    y = np.arange(len(order))
    ax.hlines(y, a, b, color=MUTED, linewidth=1.5)
    ax.scatter(a, y, s=46, color=CATEGORICAL[1], zorder=3, label=label_a, edgecolors=SURFACE, linewidths=1.5)
    ax.scatter(b, y, s=46, color=CATEGORICAL[0], zorder=3, label=label_b, edgecolors=SURFACE, linewidths=1.5)
    for yi, (va, vb) in enumerate(zip(a, b)):
        ax.text(max(va, vb) + 0.012, yi, f"{vb - va:+.2f}", va="center", color=INK_2, fontsize=8)
    ax.set_yticks(y, order)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.legend(loc="lower left", frameon=False)
    ax.set_title(title)
    fig.tight_layout()
    save(fig, name)
    return fig


def training_curves(history: list[dict], name: str) -> plt.Figure:
    h = pd.DataFrame(history)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    a1.plot(h.epoch, h.train_loss, color=BLUE, linewidth=2, marker="o", markersize=5)
    a1.set_title("Perte d'entraînement")
    a1.set_xlabel("époque")
    for col, color, lab in (("train_acc", CATEGORICAL[0], "entraînement"),
                            ("test_acc", CATEGORICAL[1], "test (jamais vu)")):
        a2.plot(h.epoch, h[col], color=color, linewidth=2, marker="o", markersize=5, label=lab)
        a2.text(h.epoch.iloc[-1] + 0.15, h[col].iloc[-1], f"{h[col].iloc[-1]:.2f}",
                color=INK_2, fontsize=8, va="center")
    a2.set_title("Exactitude de classification (category2_code regroupée)")
    a2.set_xlabel("époque")
    a2.set_ylim(0, 1.05)
    a2.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, name)
    return fig


__all__ = ["CATEGORICAL", "CAT1_COLOR", "CAT1_ORDER", "metric_bars", "intra_inter", "heatmap",
           "tsne_2d", "tsne_grid", "training_curves", "BLUE_LIGHT"]
