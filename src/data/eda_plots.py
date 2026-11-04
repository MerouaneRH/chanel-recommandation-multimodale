"""Charts for the exploratory analysis (notebooks/01_eda.ipynb).

Static matplotlib figures for a light notebook surface. Palette and chrome
follow the project's dataviz reference: one hue (blue) for magnitude,
recessive grid and axes, text in ink colours, direct value labels on bars.
Every figure is also saved to reports/figures/ for later reuse.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.config import path
from src.data.images import load_rgb, pad_to_square

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"     # series / sequential default
BLUE_LIGHT = "#86b6ef"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "figure.dpi": 110, "savefig.dpi": 150,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "font.size": 9.5,
    })


def save(fig: plt.Figure, name: str) -> None:
    out = path("figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight")


def hbar(values: pd.Series, title: str, xlabel: str, name: str,
         fmt: str = "{:.0f}", color: str = BLUE, xmax: float | None = None) -> plt.Figure:
    """Horizontal bars, largest on top, each bar labelled with its value."""
    values = values.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(values) + 1.1))
    bars = ax.barh(values.index.astype(str), values.to_numpy(), height=0.62, color=color)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    top = xmax or values.max() * 1.15
    ax.set_xlim(0, top)
    for bar, v in zip(bars, values.to_numpy()):
        ax.text(bar.get_width() + top * 0.01, bar.get_y() + bar.get_height() / 2,
                fmt.format(v), va="center", color=INK_2, fontsize=8.5)
    fig.tight_layout()
    save(fig, name)
    return fig


def price_distribution(df: pd.DataFrame, by: str = "category1_code") -> plt.Figure:
    """Log-scale price histogram plus per-category strip of prices with medians."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    bins = np.logspace(np.log10(df.price.min()), np.log10(df.price.max()), 40)
    a1.hist(df.price, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1)
    a1.set_xscale("log")
    a1.set_title("Prix (EUR, échelle log)")
    a1.set_xlabel("prix")
    a1.set_ylabel("produits")
    euro = FuncFormatter(lambda v, _: f"{v:,.0f} €".replace(",", " "))
    a1.xaxis.set_major_formatter(euro)
    order = df.groupby(by).price.median().sort_values().index
    rng = np.random.default_rng(0)
    for i, cat in enumerate(order):
        p = df.loc[df[by] == cat, "price"].to_numpy()
        a2.scatter(p, i + rng.uniform(-0.22, 0.22, len(p)), s=9, color=BLUE_LIGHT,
                   edgecolors="none", alpha=0.8)
        med = np.median(p)
        a2.plot([med, med], [i - 0.32, i + 0.32], color=INK, linewidth=2)
        a2.text(df.price.max() * 1.6, i, f"médiane {med:,.0f} €".replace(",", " "),
                va="center", color=INK_2, fontsize=8)
    a2.set_yticks(range(len(order)), order)
    a2.set_xscale("log")
    a2.xaxis.set_major_formatter(euro)
    a2.set_xlim(df.price.min() / 1.5, df.price.max() * 12)
    a2.grid(axis="y", visible=False)
    a2.set_title(f"Prix par {by} (trait = médiane)")
    fig.tight_layout()
    save(fig, f"price_by_{by}")
    return fig


def hist(values: pd.Series, title: str, xlabel: str, name: str, bins=None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(values, bins=bins if bins is not None else 20, color=BLUE,
            edgecolor=SURFACE, linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("produits")
    fig.tight_layout()
    save(fig, name)
    return fig


def image_grid(files: list[str], captions: list[str], title: str, name: str,
               ncols: int = 6, thumb: int = 160) -> plt.Figure:
    """Thumbnails on white squares with a short caption under each."""
    nrows = max(1, int(np.ceil(len(files) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.9 * ncols, 2.25 * nrows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, f, cap in zip(np.atleast_1d(axes).ravel(), files, captions):
        ax.imshow(pad_to_square(load_rgb(f)).resize((thumb, thumb)))
        ax.set_title(cap, fontsize=7.5, color=INK_2, loc="center", fontweight="normal")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    height_in = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / height_in))  # keep room for the title
    save(fig, name)
    return fig


def color_swatches(df: pd.DataFrame, by: str = "category1_code", per_cat: int = 40) -> plt.Figure:
    """Dominant product colour (white background excluded) of up to `per_cat`
    images per category, one row per category. Colours are data, not encoding."""
    cats = df[df.has_image].groupby(by).size().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(cats) + 0.8))
    for i, cat in enumerate(cats):
        sub = df[(df[by] == cat) & df.has_image].head(per_cat)
        for j, colors in enumerate(sub.img_dominant_colors):
            ax.add_patch(plt.Rectangle((j, i - 0.38), 0.92, 0.76, color=colors[0]))
    ax.set_xlim(0, per_cat)
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_yticks(range(len(cats)), cats)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Couleur dominante du produit, {per_cat} premières images par catégorie")
    fig.tight_layout()
    save(fig, f"dominant_colors_by_{by}")
    return fig
