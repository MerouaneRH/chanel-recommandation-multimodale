"""Tests for Part 2: classic descriptors, retrieval metrics, split, artifacts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import load_config
from src.evaluation.retrieval import (class_separation, masked_similarities,
                                      retrieval_metrics, top_k)
from src.vision.classic import color_hsv, descriptor_fns, foreground_mask, gabor_energy, hog, lbp_grid
from src.vision.deep import l2_normalize
from src.vision.finetune import build_model, make_labels, set_train_mode


def product_on_white(color=(200, 30, 30), side=128, box=(32, 32, 96, 96)) -> Image.Image:
    im = Image.new("RGB", (side, side), (255, 255, 255))
    im.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), color), box[:2])
    return im


# ------------------------------------------------------------------ classic descriptors
def test_classic_dimensions():
    fns = descriptor_fns(load_config())
    im = product_on_white()
    dims = {name: fn(im).shape for name, fn in fns.items()}
    assert dims == {"color_hsv": (128,), "lbp": (40,), "lbp_fg": (40,), "gabor": (24,), "hog": (1764,)}


def test_lbp_fg_ignores_background_but_lbp_does_not():
    # the same repeating texture covering a small vs a large part of the frame
    tile = np.random.default_rng(0).integers(0, 200, (8, 8, 3), dtype=np.uint8)
    texture = Image.fromarray(np.tile(tile, (16, 16, 1)))
    small, large = (Image.new("RGB", (128, 128), (255, 255, 255)) for _ in range(2))
    small.paste(texture.crop((0, 0, 48, 48)), (40, 40))
    large.paste(texture.crop((0, 0, 112, 112)), (8, 8))
    fg = lambda im: lbp_grid(im, foreground_only=True)
    # whole-image LBP changes a lot with the product's size (background share);
    # product-only LBP changes much less
    whole_cos = lbp_grid(small) @ lbp_grid(large) / (np.linalg.norm(lbp_grid(small)) * np.linalg.norm(lbp_grid(large)))
    fg_cos = fg(small) @ fg(large) / (np.linalg.norm(fg(small)) * np.linalg.norm(fg(large)))
    assert fg_cos > whole_cos


def test_color_hist_ignores_white_background():
    small = product_on_white(box=(48, 48, 80, 80))
    large = product_on_white(box=(8, 8, 120, 120))
    a, b = color_hsv(small), color_hsv(large)
    assert np.allclose(a, b, atol=1e-6)  # same product colour, different amount of background
    assert np.isclose((a ** 2).sum(), 1.0)  # Hellinger mapping: unit L2 norm
    assert color_hsv(product_on_white((30, 30, 200))) @ a < 0.5  # blue vs red


def test_foreground_mask_falls_back_for_white_products():
    white = np.full((64, 64, 3), 250, np.uint8)
    assert foreground_mask(white).all()


def test_lbp_hog_gabor_are_deterministic_and_finite():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8))
    for fn in (lbp_grid, hog, gabor_energy):
        a, b = fn(im), fn(im)
        assert np.array_equal(a, b) and np.isfinite(a).all()


def test_l2_normalize():
    x = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(x[0], [0.6, 0.8]) and np.allclose(x[1], 0)


# ------------------------------------------------------------------ retrieval metrics
def toy_embeddings():
    # two well separated classes of 3 items each
    e = l2_normalize(np.array([[1, 0.1], [1, 0.0], [1, -0.1], [0.1, 1], [0, 1], [-0.1, 1]], float))
    labels = np.array(["a", "a", "a", "b", "b", "b"])
    return e, labels


def test_masked_similarities_excludes_self_and_groups():
    e, _ = toy_embeddings()
    groups = np.array(["g", "g", None, None, None, None], dtype=object)
    sim = masked_similarities(e, groups)
    assert np.isneginf(np.diag(sim)).all()
    assert np.isneginf(sim[0, 1]) and np.isneginf(sim[1, 0])
    assert np.isfinite(sim[0, 2]) and np.isfinite(sim[2, 3])


def test_top_k_orders_best_first():
    sim = np.array([[0.1, 0.9, 0.5, -np.inf]])
    assert top_k(sim, 3).tolist() == [[1, 2, 0]]


def test_retrieval_metrics_perfect_and_baseline():
    e, labels = toy_embeddings()
    sim = masked_similarities(e)
    r = retrieval_metrics(sim, labels, np.ones(6, bool), k=2)
    assert r["precision@k"] == 1.0 and r["map@k"] == 1.0
    assert r["random_precision"] == pytest.approx(2 / 5)  # 2 relevant among 5 candidates
    r3 = retrieval_metrics(sim, labels, np.ones(6, bool), k=3)
    assert r3["precision@k"] == pytest.approx(2 / 3)  # third result is necessarily wrong
    assert r3["map@k"] == 1.0  # both reachable relevant items ranked first


def test_retrieval_metrics_query_subset():
    e, labels = toy_embeddings()
    q = np.array([True, False, False, False, False, False])
    assert retrieval_metrics(masked_similarities(e), labels, q, k=2)["n_queries"] == 1


def test_class_separation_on_separated_classes():
    e, labels = toy_embeddings()
    s = class_separation(e, labels)
    assert s["intra_cos"] > 0.9 and s["inter_cos"] < 0.2 and s["silhouette"] > 0.8


# ------------------------------------------------------------------ fine-tuning labels
def test_make_labels_merges_rare_classes():
    meta = pd.DataFrame({"category2_code": ["A"] * 5 + ["B"] * 2 + ["C"],
                         "category1_code": ["X"] * 5 + ["Y"] * 2 + ["Y"]})
    train = np.array([True] * 7 + [False])
    labels = make_labels(meta, train, min_size=3)
    assert labels.tolist() == ["A"] * 5 + ["OTHER_Y"] * 3


def test_frozen_batchnorm_stays_in_eval_mode():
    import torch
    model = build_model(3, "layer4")
    set_train_mode(model, "layer4")
    assert not model.bn1.training and not model.layer1[0].bn1.training
    assert model.layer4[0].bn1.training and model.training
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert frozen and all(not n.startswith(("layer4", "fc")) for n in frozen)
    before = model.layer1[0].bn1.running_mean.clone()
    model(torch.randn(2, 3, 64, 64))
    assert torch.equal(before, model.layer1[0].bn1.running_mean)


def test_gabor_standardization_roundtrip(tmp_path, monkeypatch):
    from src.vision import extract
    monkeypatch.setattr(extract, "gabor_stats_file", lambda: tmp_path / "g.json")
    x = np.random.default_rng(0).normal(5, 3, (50, 4)).astype(np.float32)
    z = extract.standardize_gabor(x, fit=True)
    assert np.allclose(z.mean(0), 0, atol=1e-4) and np.allclose(z.std(0), 1, atol=1e-3)
    # a new query reuses the gallery statistics instead of its own
    assert np.allclose(extract.standardize_gabor(x[:1]), z[:1], atol=1e-5)


# ------------------------------------------------------------------ split and artifacts
def test_split_is_disjoint_and_stratified():
    from src.evaluation.split import make_split
    df = pd.DataFrame({"product_code": [f"p{i}" for i in range(100)],
                       "category1_code": ["A"] * 70 + ["B"] * 30})
    s = make_split(df)
    assert s.product_code.is_unique and len(s) == 100
    test = df.merge(s[s.split == "test"], on="product_code")
    assert len(test) == 30
    assert test.category1_code.value_counts().to_dict() == {"A": 21, "B": 9}


@pytest.mark.parametrize("method, dim", [
    ("color_hsv", 128), ("lbp", 40), ("lbp_fg", 40), ("gabor", 24), ("hog", 1764),
    ("resnet50", 2048), ("efficientnet_b0", 1280), ("clip_vit_b32", 512), ("resnet50_ft", 2048),
])
def test_embedding_artifacts(method, dim):
    from src.vision.extract import artifacts_dir, image_index
    f = artifacts_dir() / f"{method}.npy"
    if not f.exists():
        pytest.skip(f"run the extraction first ({method})")
    e = np.load(f)
    assert e.shape == (len(image_index()), dim)
    assert np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)
    assert json.loads((artifacts_dir() / f"{method}.json").read_text())["dim"] == dim
