"""Charts for the cross-validated results (cv.json, cv_fusion.json).

Same chrome as src/evaluation/plots.py.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.eda_plots import BLUE, BLUE_LIGHT, INK, INK_2, MUTED, save
from src.evaluation.plots import CATEGORICAL

BIN_ORDER = ["rare", "moyenne", "fréquente"]


def cv_frame(methods: dict, label: str, names: dict | None = None) -> pd.DataFrame:
    """One row per method: pooled scores, fold mean / std, imbalance-aware measures."""
    rows = []
    for m, r in methods.items():
        x = r[label]
        bins = x.get("bins", {})
        rows.append({"méthode": (names or {}).get(m, m),
                     "P@10": x["precision@k"], "écart-type plis": x["precision@k_std"],
                     "min pli": min(x["precision@k_folds"]), "max pli": max(x["precision@k_folds"]),
                     "mAP@10": x["map@k"], "P@10 normalisée": x["p_norm"], "R-précision": x["r_prec"],
                     "P@10 macro": x["macro_precision@k"],
                     **{f"P@10 {b}": bins[b]["precision@k"] for b in BIN_ORDER if b in bins},
                     **{f"norm. {b}": bins[b]["p_norm"] for b in BIN_ORDER if b in bins}})
    return pd.DataFrame(rows).set_index("méthode").sort_values("P@10", ascending=False)


def fold_dots(methods: dict, label: str, title: str, name: str, names: dict | None = None) -> plt.Figure:
    """P@10 of each fold (dots) and their mean (bar tick): how much one split can move a score."""
    f = cv_frame(methods, label, names).sort_values("P@10")
    folds = {(names or {}).get(m, m): r[label]["precision@k_folds"] for m, r in methods.items()}
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(f) + 1.3))
    for i, m in enumerate(f.index):
        v = folds[m]
        ax.hlines(i, min(v), max(v), color=BLUE_LIGHT, lw=3)
        ax.scatter(v, [i] * len(v), s=18, color=BLUE, zorder=3)
        ax.plot([f.loc[m, "P@10"]] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.6)
        ax.text(max(v) + 0.006, i, f"{f.loc[m, 'P@10']:.3f} ± {f.loc[m, 'écart-type plis']:.3f}",
                va="center", fontsize=8, color=INK_2)
    ax.set_yticks(range(len(f)), f.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("P@10 par pli (points) et moyenne (trait)")
    ax.set_title(title)
    ax.set_xlim(right=ax.get_xlim()[1] + 0.06)
    fig.tight_layout()
    save(fig, name)
    return fig


def bins_chart(methods: dict, title: str, name: str, names: dict | None = None,
               label: str = "category2_code") -> plt.Figure:
    """P@10 and normalised precision per class-size bin, per method."""
    f = cv_frame(methods, label, names)
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.34 * len(f) + 1.6), sharey=True)
    y = np.arange(len(f))
    for ax, prefix, ttl in ((axes[0], "P@10", "P@10"), (axes[1], "norm.", "Précision normalisée")):
        for j, b in enumerate(BIN_ORDER):
            col = f"{prefix} {b}"
            if col in f:
                ax.barh(y + (1 - j) * 0.26, f[col], height=0.25, color=CATEGORICAL[j], label=b)
        ax.set_title(ttl)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, f.index)
    axes[1].legend(frameon=False, fontsize=8, title="taille de classe", title_fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, name)
    return fig


def class_scatter(methods: dict, chosen: list[str], title: str, name: str,
                  names: dict | None = None, label: str = "category2_code") -> plt.Figure:
    """Per-class P@10 against class size (log): under-represented classes on the left."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for c, m in zip(CATEGORICAL, chosen):
        pc = methods[m][label]["per_class"]
        n = np.array([v["n"] for v in pc.values()])
        p = np.array([v["precision@k"] for v in pc.values()])
        ax.scatter(n, p, s=22, color=c, alpha=0.8, label=(names or {}).get(m, m))
    xs = np.arange(1, 260)
    ax.plot(xs, np.minimum((xs - 1) / 10, 1), color=MUTED, lw=1, ls="--", label="plafond de P@10")
    ax.set_xscale("log")
    ax.set_xlabel("produits dans la classe (échelle log)")
    ax.set_ylabel("P@10 moyenne de la classe")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return fig


def fusion_bars(pairs: dict, label: str, title: str, name: str) -> plt.Figure:
    """For each image/text pair: image, text and each fusion strategy."""
    order = ["image", "texte", "somme brute (= concaténation)", "z-score", "RRF"]
    fig, ax = plt.subplots(figsize=(9, 0.9 * len(pairs) + 1.4))
    y = np.arange(len(pairs))
    h = 0.16
    for j, s in enumerate(order):
        vals = [(p["single"].get(s) or p["fusion"].get(s))[label]["precision@k"] for p in pairs.values()]
        ax.barh(y + (2 - j) * h, vals, height=h * 0.95, color=CATEGORICAL[j], label=s)
        for yi, v in zip(y, vals):
            ax.text(v + 0.004, yi + (2 - j) * h, f"{v:.3f}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(y, list(pairs))
    ax.set_xlim(0, 1.08)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.1))
    ax.set_title(title)
    ax.set_xlabel("P@10 (validation croisée, 5 plis)")
    fig.tight_layout()
    save(fig, name)
    return fig


def gain_ci(gains: dict, title: str, name: str) -> plt.Figure:
    """Mean gain and its 95 % bootstrap interval, one row per group."""
    keys = list(gains)
    g = np.array([gains[k]["gain"] for k in keys])
    lo = np.array([gains[k]["ci95"][0] for k in keys])
    hi = np.array([gains[k]["ci95"][1] for k in keys])
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(keys) + 1.2))
    y = np.arange(len(keys))
    ax.hlines(y, lo, hi, color=BLUE_LIGHT, lw=3)
    ax.scatter(g, y, color=BLUE, zorder=3)
    ax.axvline(0, color=INK, lw=0.8)
    for yi, (v, a, b) in enumerate(zip(g, lo, hi)):
        ax.text(b + 0.005, yi, f"{v:+.3f} [{a:+.3f} ; {b:+.3f}]", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, keys)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel("gain de P@10 (IC 95 % bootstrap apparié)")
    ax.set_xlim(right=hi.max() + 0.12)
    fig.tight_layout()
    save(fig, name)
    return fig


def alpha_curves(pairs: dict, label: str, title: str, name: str) -> plt.Figure:
    """P@10 against the image weight alpha (z-score fusion, all queries)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    grid = np.linspace(0, 1, 11)
    for c, (pname, p) in zip(CATEGORICAL, pairs.items()):
        ax.plot(grid, p["fusion"]["z-score"]["curve_all_queries"][label], marker="o", ms=3, color=c, label=pname)
    ax.set_xlabel("α (0 = texte seul, 1 = image seule)")
    ax.set_ylabel("P@10")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, name)
    return fig


SHOT_ORDER = ["zero-shot", "1-shot prototype", "1-shot hybride", "2-shot hybride", "5-shot prototype",
              "5-shot hybride", "linear", "linear (classes pondérées)", "linear + zero-shot"]


def shots_chart(image: dict, model: str, title: str, name: str) -> plt.Figure:
    """Accuracy, balanced accuracy and accuracy on rare classes, per method."""
    r = image[model]
    keys = [k for k in SHOT_ORDER if k in r][::-1]
    cols = [("accuracy", "exactitude"), ("balanced_accuracy", "exactitude équilibrée"), ("rare", "classes rares")]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(keys) + 1.4))
    y = np.arange(len(keys))
    for j, (key, lab) in enumerate(cols):
        vals = [r[k]["bins"].get("rare", np.nan) if key == "rare" else r[k][key] for k in keys]
        ax.barh(y + (1 - j) * 0.26, vals, height=0.25, color=CATEGORICAL[j], label=lab)
        for yi, v in zip(y, vals):
            ax.text(v + 0.005, yi + (1 - j) * 0.26, f"{v:.2f}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(y, keys)
    ax.set_xlim(0, 1.05)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.08))
    ax.set_title(title)
    fig.tight_layout()
    save(fig, name)
    return fig


def shots_curve(image: dict, title: str, name: str) -> plt.Figure:
    """Balanced accuracy against the number of labelled photos per class."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    xs = [0, 1, 2, 5]
    for c, (model, r) in zip(CATEGORICAL, image.items()):
        hyb = [r["zero-shot"]["balanced_accuracy"]] + [r[f"{k}-shot hybride"]["balanced_accuracy"] for k in xs[1:]]
        pro = [np.nan] + [r[f"{k}-shot prototype"]["balanced_accuracy"] for k in xs[1:]]
        ax.plot(xs, hyb, marker="o", color=c, label=f"{model}, mots + photos")
        ax.plot(xs, pro, marker="o", ls="--", color=c, alpha=0.6, label=f"{model}, photos seules")
        ax.axhline(r["linear (classes pondérées)"]["balanced_accuracy"], color=c, lw=0.8, ls=":")
    ax.set_xticks(xs, ["0 (zero-shot)", "1", "2", "5"])
    ax.set_xlabel("photos étiquetées par classe (pointillés fins : toutes les photos, classifieur linéaire)")
    ax.set_ylabel("exactitude équilibrée")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, name)
    return fig


def proxies_chart(sim: dict, title: str, name: str) -> plt.Figure:
    """Share of the gap closed between 'no proxy' and 'real photo', per proxy variant and model."""
    variants = ["texte brut", "texte, écart corrigé", "texte, écart corrigé + calibré"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(variants))
    for j, (model, r) in enumerate(sim.items()):
        vals = [r[v]["gap_closed"] for v in variants]
        ax.barh(y + (1 - j) * 0.26, vals, height=0.25, color=CATEGORICAL[j], label=model)
        for yi, v in zip(y, vals):
            ax.text(max(v, 0) + 0.01, yi + (1 - j) * 0.26, f"{v:.0%}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(y, variants)
    ax.set_xlim(0, 1.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("part de l'écart comblée (0 = produit introuvable, 1 = vraie photo), R-précision")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    save(fig, name)
    return fig
