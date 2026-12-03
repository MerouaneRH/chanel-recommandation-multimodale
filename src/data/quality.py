"""Dataset limits measured, not just described (Part 1): class imbalance and
missing data, and what they imply for the evaluation of Parts 2 and 3.

- Imbalance: imbalance ratio, normalised entropy, Gini coefficient of the
  class sizes, and the share of queries whose class is too small for P@10 to
  reach 1 (a class with n products offers only n - 1 relevant results).
- Missing images: is a missing photo independent of the category (MCAR) or
  not? Chi-square test of independence and Cramér's V against category1_code;
  Mann-Whitney test on the price. Rubin (1976) distinguishes MCAR (missing
  completely at random), MAR (depends on observed variables) and MNAR
  (depends on the missing value itself); a dependence on the category rules
  out MCAR, so results measured on products with a photo do not transfer
  as-is to the whole catalogue.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.data.eda_plots import BLUE, BLUE_LIGHT, INK, MUTED, save


def imbalance(sizes: pd.Series, k: int = 10) -> dict:
    """Imbalance indicators of a class-size vector (one count per class)."""
    n = sizes.sort_values().to_numpy(dtype=float)
    p = n / n.sum()
    lorenz = np.cumsum(n) / n.sum()
    gini = 1 - 2 * lorenz.mean() + 1 / len(n)
    capped = sizes[sizes - 1 < k]                       # fewer than k other relevant items
    return {"n_classes": int(len(n)), "largest": int(n.max()), "smallest": int(n.min()),
            "imbalance_ratio": float(n.max() / n.min()),
            "entropy_norm": float(-(p * np.log(p)).sum() / np.log(len(n))),
            "gini": float(gini),
            "classes_lt5": int((n < 5).sum()), "classes_le10": int((n <= 10).sum()),
            "items_in_capped_classes": int(capped.sum()),
            "share_items_capped": float(capped.sum() / n.sum())}


def imbalance_table(df: pd.DataFrame, labels=("category1_code", "category2_code")) -> pd.DataFrame:
    """Imbalance indicators on the catalogue and on the products with a photo."""
    rows = {}
    for lab in labels:
        rows[f"{lab}, catalogue"] = imbalance(df[lab].value_counts())
        rows[f"{lab}, avec photo"] = imbalance(df.loc[df.has_image, lab].value_counts())
    return pd.DataFrame(rows).T


def cramers_v(table: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def missing_images(df: pd.DataFrame) -> dict:
    """Is a missing photo independent of the category and of the price?"""
    tab = pd.crosstab(df.category1_code, df.has_image)
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    price_with = df.loc[df.has_image, "price_eur"].dropna()
    price_without = df.loc[~df.has_image, "price_eur"].dropna()
    mw = stats.mannwhitneyu(price_with, price_without)
    by_cat = (df.groupby("category1_code").has_image.agg(["size", "mean"])
              .rename(columns={"size": "produits", "mean": "part_avec_photo"}))
    by_cat["part_du_catalogue"] = by_cat.produits / len(df)
    by_cat["part_de_la_galerie_image"] = df[df.has_image].category1_code.value_counts(normalize=True)
    return {"chi2": float(chi2), "dof": int(dof), "p_value": float(p), "cramers_v": cramers_v(tab),
            "price_median_with": float(price_with.median()), "price_median_without": float(price_without.median()),
            "price_mannwhitney_p": float(mw.pvalue),
            "n_missing": int((~df.has_image).sum()), "share_missing": float((~df.has_image).mean()),
            "title_missing": int(df.title_missing.sum()),
            "title_missing_and_no_image": int((df.title_missing & ~df.has_image).sum()),
            "by_category1": by_cat.round(3)}


def plot_class_sizes(df: pd.DataFrame, lab: str = "category2_code", k: int = 10):
    """Sizes of the sub-categories (log scale), with the P@10 ceiling line."""
    cat = df[lab].value_counts()
    img = df.loc[df.has_image, lab].value_counts().reindex(cat.index).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(cat))
    ax.bar(x, cat.to_numpy(), color=BLUE_LIGHT, label="catalogue")
    ax.bar(x, img.to_numpy(), color=BLUE, width=0.5, label="avec photo")
    ax.axhline(k + 1, color=INK, lw=1, ls="--")
    ax.text(len(cat) - 1, k + 1.6, f"{k + 1} produits : en dessous, P@{k} ne peut pas atteindre 1",
            ha="right", color=INK, fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(x, cat.index, rotation=90, fontsize=6)
    ax.set_ylabel("produits (échelle log)")
    ax.set_title(f"Taille des {len(cat)} sous-catégories", loc="left")
    ax.legend(frameon=False)
    save(fig, "quality_class_sizes")
    return fig


def plot_missing(df: pd.DataFrame):
    """Share of products with a photo per category1_code, and the catalogue vs
    image-gallery composition: the visual gallery over-represents FASHION."""
    info = missing_images(df)["by_category1"].sort_values("part_avec_photo")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].barh(info.index, info.part_avec_photo, color=BLUE)
    for i, (v, n) in enumerate(zip(info.part_avec_photo, info.produits)):
        axes[0].text(v + 0.01, i, f"{v:.0%} de {n}", va="center", fontsize=8, color=MUTED)
    axes[0].set_xlim(0, 1.15)
    axes[0].set_title("Produits avec photo, par univers", loc="left")
    comp = info[["part_du_catalogue", "part_de_la_galerie_image"]]
    y = np.arange(len(comp))
    axes[1].barh(y + 0.2, comp.part_du_catalogue, height=0.4, color=BLUE_LIGHT, label="catalogue")
    axes[1].barh(y - 0.2, comp.part_de_la_galerie_image, height=0.4, color=BLUE, label="galerie image")
    axes[1].set_yticks(y, comp.index)
    axes[1].set_title("Composition : catalogue vs galerie image", loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "quality_missing_images")
    return fig
