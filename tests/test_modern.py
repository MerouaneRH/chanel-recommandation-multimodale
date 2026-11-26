"""Tests for wave 3 (recent models): re-ranking logic, input preparation, artifacts."""
from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from src.modern.encoders import Qwen3VL
from src.modern.reranker import rerank


class FakeReranker:
    """Scores documents by whether they contain the query word."""
    def score(self, query, documents):
        return np.array([1.0 if query in d else 0.1 for d in documents])


def test_rerank_reorders_only_the_top_block():
    docs = ["rot", "blau", "rosa tasche", "rosa", "grün"]
    base = np.array([0.9, 0.8, 0.7, 0.1, -np.inf])
    out = rerank(base, "rosa", docs, FakeReranker(), top_n=3)
    order = np.argsort(-out)
    assert order[0] == 2                       # 'rosa tasche' was in the top 3 and matches
    assert order[3] == 3                       # 'rosa' was outside the top 3: stays below the block
    assert np.isneginf(out[4])                 # excluded stays excluded
    assert set(order[:3]) == {0, 1, 2}


def test_qwen3vl_input_preparation():
    im = Image.new("RGBA", (40, 20), (255, 0, 0, 0))
    prepared = Qwen3VL._prep(im)
    assert prepared["image"].size == (384, 384) and prepared["image"].mode == "RGB"
    joint = Qwen3VL._prep({"image": im, "text": "rosa"})
    assert joint["text"] == "rosa" and joint["image"].size == (384, 384)
    assert "text" not in Qwen3VL._prep({"image": im, "text": ""})
    assert Qwen3VL._prep("") == " "


def test_benchmark_cache_reuses_results(tmp_path, monkeypatch):
    from src.evaluation import models_benchmark as mb
    monkeypatch.setattr(mb, "out_dir", lambda: tmp_path)
    calls = []
    fn = lambda: calls.append(1) or np.ones((2, 3))
    a = mb.cached("x", ["q1", "q2"], fn)
    b = mb.cached("x", ["q1", "q2"], fn)
    c = mb.cached("x", ["q1", "q3"], fn)
    assert len(calls) == 2 and np.array_equal(a, b) and c.shape == (2, 3)


@pytest.mark.parametrize("name, n, dim", [
    ("siglip2_image", 904, 768), ("dinov2_image", 904, 768), ("siglip2_text", 1428, 768),
    ("qwen3_text", 1428, 1024), ("qwen3vl_image", 904, 2048), ("qwen3vl_text", 1428, 2048),
    ("qwen3vl_product", 1428, 2048),
])
def test_modern_artifacts(name, n, dim):
    from src.modern.extract import out_dir
    f = out_dir() / f"{name}.npy"
    if not f.exists():
        pytest.skip("run python -m src.modern.extract first")
    X = np.load(f)
    assert X.shape == (n, dim)
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-3)
    meta = json.loads((out_dir() / f"{name}.json").read_text())
    assert meta["dim"] == dim and len(meta["revision"]) == 40     # exact model revision recorded


# ------------------------------------------------------------------ engine with recent models
def _have(*names):
    from src.modern.extract import out_dir
    return all((out_dir() / f"{n}.npy").exists() for n in names)


@pytest.fixture(scope="module")
def rec():
    from src.recommendation.engine import Recommender
    return Recommender()


@pytest.mark.skipif(not _have("siglip2_image"), reason="siglip2 embeddings missing")
def test_siglip2_image_search_stays_in_category(rec):
    from src.data.images import load_rgb
    row = int(rec.examples[rec.examples.category2_code.eq("SUNGLASSES")].index[0])
    out = rec.search_image(load_rgb(rec.products.image_path[row]), method="siglip2_image", exclude_rows=[row])
    assert len(out.results) == 10 and row not in out.results.row.tolist()
    assert out.results.category1_code.eq("EYEWEAR").mean() >= 0.8


@pytest.mark.skipif(not _have("qwen3vl_product"), reason="qwen3vl embeddings missing")
def test_joint_combined_search_follows_the_colour(rec):
    from src.data.images import load_rgb
    ex = rec.products.loc[rec.image_rows]
    row = int(ex[ex.category2_code.eq("HANDBAGS") & ex.title_clean.str.contains("schwarz", na=False)].index[0])
    out = rec.search_combined(load_rgb(rec.products.image_path[row]), "rose", text_method="qwen3vl_joint",
                              exclude_rows=[row], attributes=False)
    r = out.results
    assert len(r) == 10 and r.image_path.notna().all() and row not in r.row.tolist()
    assert out.extra["text_score"] == "joint" and out.extra["alpha"] is None
    assert r.title_clean.str.contains("rosa", na=False).sum() >= 3      # the colour is followed
    assert r.category1_code.eq("FASHION").mean() >= 0.8                  # the product type is kept


@pytest.mark.skipif(not _have("qwen3_text"), reason="qwen3 embeddings missing")
def test_text_search_with_cross_encoder(rec):
    out = rec.search_text("sac à main noir en cuir", method="qwen3_text", attributes=False, rerank=True)
    assert out.extra["text_score"] == "cross-encoder"
    assert out.results.category2_code.isin(["HANDBAGS", "SMALL LEATHER GOODS"]).mean() >= 0.5
