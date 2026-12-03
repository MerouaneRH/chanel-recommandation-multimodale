"""Tests for the cross-validation scheme, the imbalance-aware metrics, the
fusion helpers and the dataset-quality indicators."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.quality import imbalance
from src.evaluation.cv import leakage_groups
from src.evaluation.cv_fusion import exclusion, rrf, wsum, zrows
from src.evaluation.retrieval import bootstrap_ci, per_query, size_bin, summarize


def toy_products() -> pd.DataFrame:
    return pd.DataFrame({
        "product_code": list("abcdef"),
        "img_photo_group": ["g1", "g1", None, None, None, None],     # a, b share a photo
        "img_dup_of": [np.nan, np.nan, np.nan, 2, np.nan, np.nan],   # d is a near-copy of c
        "text_enriched": ["x", "y", "z", "w", "same", "same"],       # e, f same text
    })


def test_leakage_groups_join_photo_duplicate_and_text_links():
    g = leakage_groups(toy_products())
    assert g[0] == g[1] and g[2] == g[3] and g[4] == g[5]
    assert len({g[0], g[2], g[4]}) == 3


def test_real_folds_never_split_a_group():
    from src.config import path
    if not path("products").exists():
        pytest.skip("run python -m src.data.preprocess first")
    from src.evaluation.cv import check_folds, make_folds
    df = pd.read_parquet(path("products"))
    folds = make_folds(df)
    info = check_folds(df, folds)
    assert info["groups_across_folds"] == 0
    assert max(info["fold_sizes"]) - min(info["fold_sizes"]) <= 10
    assert make_folds(df).fold.equals(folds.fold)          # deterministic (seeded)


def test_per_query_normalised_precision_removes_the_ceiling():
    labels = np.array(["a", "a", "a", "b", "b", "b", "b", "b", "b", "b", "b", "b", "b", "b"])
    rng = np.random.default_rng(0)
    sim = rng.random((14, 14))
    sim[0, 1] = sim[0, 2] = 10                     # query 0 finds its 2 class-mates first
    np.fill_diagonal(sim, -np.inf)
    pq = per_query(sim, labels, np.arange(14) == 0, k=10)
    r = pq.iloc[0]
    assert r.n_rel == 2 and r.hits == 2
    assert r.p_at_k == pytest.approx(0.2)          # capped by the class size
    assert r.p_norm == pytest.approx(1.0) and r.r_prec == pytest.approx(1.0)
    assert r.ap == pytest.approx(1.0)


def test_per_query_with_nothing_reachable_is_nan():
    labels = np.array(["a", "b", "b"])
    sim = np.ones((3, 3))
    np.fill_diagonal(sim, -np.inf)
    pq = per_query(sim, labels, np.array([True, False, False]), k=2)
    assert pq.n_rel.iloc[0] == 0 and np.isnan(pq.p_norm.iloc[0]) and np.isnan(pq.r_prec.iloc[0])


def test_summarize_macro_weights_classes_equally():
    pq = pd.DataFrame({"row": range(4), "label": ["big", "big", "big", "small"], "n_rel": [5, 5, 5, 1],
                       "hits": [10, 10, 10, 0], "p_at_k": [1.0, 1.0, 1.0, 0.0], "ap": [1, 1, 1, 0],
                       "p_norm": [1.0, 1.0, 1.0, 0.0], "r_prec": [1.0, 1.0, 1.0, 0.0]})
    s = summarize(pq, pd.Series({"big": 60, "small": 2}))
    assert s["precision@k"] == pytest.approx(0.75) and s["macro_precision@k"] == pytest.approx(0.5)
    assert set(s["bins"]) == {"fréquente", "rare"}
    assert [size_bin(n) for n in (3, 10, 11, 50, 51)] == ["rare", "rare", "moyenne", "moyenne", "fréquente"]


def test_bootstrap_ci_on_a_constant_gain():
    ci = bootstrap_ci(np.full(50, 0.1))
    assert ci["gain"] == pytest.approx(0.1) and ci["ci95"] == pytest.approx([0.1, 0.1]) and ci["significant"]
    assert not bootstrap_ci(np.array([-1.0, 1.0] * 50))["significant"]


def test_fusion_helpers_keep_exclusions_and_never_produce_nan():
    A = np.array([[-np.inf, 0.9, 0.1], [0.2, -np.inf, 0.8], [0.5, 0.4, -np.inf]])
    B = np.array([[-np.inf, 0.1, 0.7], [0.3, -np.inf, 0.1], [0.9, 0.2, -np.inf]])
    for a in (0.0, 0.5, 1.0):
        S = wsum(a, zrows(A), zrows(B))
        assert not np.isnan(S).any() and np.isneginf(np.diag(S)).all()
    assert np.array_equal(np.argsort(-wsum(1.0, A, B)[0])[:2], [1, 2])     # alpha = 1: image order
    R = rrf(A, B)
    assert np.isneginf(np.diag(R)).all() and np.isfinite(R[~np.eye(3, dtype=bool)]).all()
    ex = exclusion(np.array(["p", "p", None], dtype=object), np.array([None, None, None], dtype=object))
    assert ex[0, 1] and ex[1, 0] and not ex[0, 2] and ex.diagonal().all()


def test_imbalance_indicators():
    out = imbalance(pd.Series({"a": 100, "b": 10, "c": 2}), k=10)
    assert out["imbalance_ratio"] == 50 and out["classes_lt5"] == 1 and out["classes_le10"] == 2
    assert out["items_in_capped_classes"] == 12
    assert 0 < out["entropy_norm"] < 1 and 0 < out["gini"] < 1
    even = imbalance(pd.Series({"a": 10, "b": 10}))
    assert even["entropy_norm"] == pytest.approx(1) and even["gini"] == pytest.approx(0)


def test_cluster_bootstrap_is_wider_for_correlated_queries():
    rng = np.random.default_rng(0)
    cluster_effect = rng.normal(0, 1, 40)
    clusters = np.repeat(np.arange(40), 10)                 # 10 near-copies per cluster
    diff = cluster_effect[clusters] + rng.normal(0, 0.1, 400)
    iid, grouped = bootstrap_ci(diff), bootstrap_ci(diff, clusters=clusters)
    assert iid["gain"] == pytest.approx(grouped["gain"])
    assert np.diff(grouped["ci95"])[0] > 2 * np.diff(iid["ci95"])[0]


def test_calibrated_fusion_puts_photo_items_on_the_text_scale():
    from src.evaluation.cv_fusion import calibrated_fusion
    rng = np.random.default_rng(0)
    zT, zI = rng.normal(size=(3, 50)), rng.normal(size=(3, 50))
    has = np.arange(50) < 30
    zI[:, ~has] = -np.inf
    F = calibrated_fusion(zI, zT, has, 0.5)
    assert np.allclose(F[:, ~has], zT[:, ~has])                         # no photo: text score
    assert np.allclose(F[:, has].mean(1), zT[:, has].mean(1))           # photo: same mean and spread
    assert np.allclose(F[:, has].std(1), zT[:, has].std(1), rtol=1e-6)
