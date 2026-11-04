"""Train / test split of the products, shared by Parts 2, 3 and 4.

- `test` products are the only ones used as queries when measuring
  retrieval quality, and they are never seen by a fine-tuned model.
- `train` products are used to fine-tune models.
Every product stays in the search gallery; a query is only excluded from
its own results.

Stratified on category1_code, seeded from config.yaml.

Usage:
    python -m src.evaluation.split
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ROOT, load_config, path


def split_path():
    return ROOT / load_config()["split"]["path"]


def make_split(df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config()
    train, test = train_test_split(df.product_code, test_size=cfg["split"]["test_size"],
                                   stratify=df[cfg["labels"]["coarse"]],
                                   random_state=cfg["seed"])
    return pd.concat([pd.DataFrame({"product_code": train, "split": "train"}),
                      pd.DataFrame({"product_code": test, "split": "test"})]).reset_index(drop=True)


def load_split() -> pd.Series:
    """product_code -> 'train' | 'test'. Builds the split on first use."""
    p = split_path()
    if not p.exists():
        make_split(pd.read_parquet(path("products"))).to_csv(p, index=False)
    s = pd.read_csv(p)
    return s.set_index("product_code")["split"]


def main() -> None:
    df = pd.read_parquet(path("products"))
    s = make_split(df)
    s.to_csv(split_path(), index=False)
    merged = df.merge(s, on="product_code")
    print(pd.crosstab(merged.category1_code, merged.split, margins=True).to_string())
    print("with image:", pd.crosstab(merged.has_image, merged.split).loc[True].to_dict())


if __name__ == "__main__":
    main()
