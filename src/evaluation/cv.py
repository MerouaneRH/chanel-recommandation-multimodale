"""Grouped, stratified K-fold cross-validation folds (replaces the single split).

Every product is assigned to one of K folds. Fold k serves as the query set
once; the other K-1 folds are the "train" side, used to fine-tune a model or
to choose a weight. Over the K rounds every product is a query exactly once,
so the scores average over the whole catalogue instead of one 30 % sample,
and the spread across folds says how much a single split could mislead.

Leakage control: products that are near-copies of each other must never sit on
both sides. They are put in the same group, and a group never spans two folds:
- products that share the same photo (runway looks, img_photo_group);
- near-duplicate images (same shape, other colourway, img_dup_of);
- products with an identical enriched text (same name and title).
Groups are the connected components of these links (union-find).

Stratification on category1_code (7 classes) keeps the class mix of each fold
close to the catalogue; category2_code has classes of 1 to 4 products, which
cannot be spread over 5 folds, so it is reported per fold instead.

Usage:
    python -m src.evaluation.cv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import ROOT, load_config, path


def folds_path():
    return ROOT / load_config()["cv"]["path"]


def leakage_groups(df: pd.DataFrame) -> np.ndarray:
    """Group id per product row: connected components of shared photo,
    near-duplicate image and identical enriched text."""
    parent = list(range(len(df)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    pos = {idx: i for i, idx in enumerate(df.index)}
    for _, members in df.groupby("img_photo_group").groups.items():
        m = [pos[x] for x in members]
        for x in m[1:]:
            union(m[0], x)
    for idx, other in df.img_dup_of.dropna().astype(int).items():
        if other in pos:
            union(pos[idx], pos[other])
    text = df.text_enriched.fillna("")
    for _, members in df[text.ne("")].groupby("text_enriched").groups.items():
        m = [pos[x] for x in members]
        for x in m[1:]:
            union(m[0], x)
    return np.array([find(i) for i in range(len(df))])


def make_folds(df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config()
    groups = leakage_groups(df)
    skf = StratifiedGroupKFold(n_splits=cfg["cv"]["n_splits"], shuffle=True, random_state=cfg["seed"])
    fold = np.empty(len(df), dtype=int)
    for k, (_, test) in enumerate(skf.split(df, df[cfg["labels"]["coarse"]], groups)):
        fold[test] = k
    return pd.DataFrame({"product_code": df.product_code.to_numpy(), "fold": fold, "group": groups})


def load_folds() -> pd.DataFrame:
    """product_code, fold, group. Builds the folds on first use."""
    p = folds_path()
    if not p.exists():
        make_folds(pd.read_parquet(path("products"))).to_csv(p, index=False)
    return pd.read_csv(p)


def fold_of(product_codes: pd.Series) -> np.ndarray:
    f = load_folds().set_index("product_code").fold
    return product_codes.map(f).to_numpy()


def check_folds(df: pd.DataFrame, folds: pd.DataFrame) -> dict:
    """No group across folds; class mix and image coverage per fold."""
    m = df.merge(folds, on="product_code")
    spans = m.groupby("group").fold.nunique()
    return {"n_groups": int(m.group.nunique()),
            "n_grouped_products": int(m.group.map(m.group.value_counts()).gt(1).sum()),
            "largest_group": int(m.group.value_counts().max()),
            "groups_across_folds": int(spans.gt(1).sum()),
            "fold_sizes": m.fold.value_counts().sort_index().tolist(),
            "images_per_fold": m[m.has_image].fold.value_counts().sort_index().tolist(),
            "category1_share": pd.crosstab(m.category1_code, m.fold, normalize="columns").round(3).to_dict()}


def main() -> None:
    df = pd.read_parquet(path("products"))
    folds = make_folds(df)
    folds.to_csv(folds_path(), index=False)
    info = check_folds(df, folds)
    for key, v in info.items():
        if key != "category1_share":
            print(f"{key:24s} {v}")
    print(pd.DataFrame(info["category1_share"]).to_string())


if __name__ == "__main__":
    main()
