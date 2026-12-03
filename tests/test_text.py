"""Tests for Part 3: tokenisation, sparse and FastText encoders, text benchmark helpers."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.config import ROOT, load_config, path
from src.evaluation.text_benchmark import first_words, metrics_on, same_text_groups
from src.nlp.encoders import ALL_TEXT_METHODS, FastTextEncoder, SparseEncoder, tokenize
from src.nlp.extract import expand

CORPUS = ["kalbsleder, schwarz", "lammleder, schwarz", "18 karat gelbgold, diamanten",
          "eau de parfum zerstäuber", "sonnenbrille schwarz, gläser grau"]


def row_norms(X):
    X = X.toarray() if sparse.issparse(X) else X
    return np.linalg.norm(X, axis=1)


def test_tokenize_drops_stopwords_keeps_umlauts():
    assert tokenize("Tasche für die Gläser und mit Kette") == ["tasche", "gläser", "kette"]
    assert tokenize("") == []


@pytest.mark.parametrize("name", ["bow", "tfidf_word", "tfidf_char"])
def test_sparse_encoders(name):
    enc = SparseEncoder(name).fit(CORPUS)
    X = enc.encode(CORPUS + [""])
    assert sparse.issparse(X) and X.shape == (6, enc.dim)
    assert np.allclose(row_norms(X)[:5], 1, atol=1e-5)
    assert row_norms(X)[5] == 0  # empty text -> zero vector
    assert np.allclose(enc.encode(["kalbsleder, schwarz"]).toarray(), X[0].toarray())


def test_char_ngrams_link_german_compounds():
    word = SparseEncoder("tfidf_word").fit(CORPUS)
    char = SparseEncoder("tfidf_char").fit(CORPUS)
    a, b = "kalbsleder", "lammleder"
    assert (word.encode([a]) @ word.encode([b]).T).toarray()[0, 0] == 0
    assert (char.encode([a]) @ char.encode([b]).T).toarray()[0, 0] > 0.2


def test_fasttext_deterministic_and_handles_unseen_words():
    e1 = FastTextEncoder().fit(CORPUS * 5)
    e2 = FastTextEncoder().fit(CORPUS * 5)
    X1, X2 = e1.encode(CORPUS), e2.encode(CORPUS)
    assert np.allclose(X1, X2)
    assert np.allclose(row_norms(X1), 1, atol=1e-5)
    unseen = e1.encode(["straussenleder"])  # never in the corpus: subwords still give a vector
    assert row_norms(unseen)[0] > 0.99
    assert row_norms(e1.encode([""]))[0] == 0


def test_expand_maps_unique_vectors_to_rows():
    u = np.array([[1, 0], [0, 1]], np.float32)
    idx = np.array([1, 0, -1, 1])
    out = expand(u, idx)
    assert out.tolist() == [[0, 1], [1, 0], [0, 0], [0, 1]]
    out_s = expand(sparse.csr_matrix(u), idx)
    assert np.array_equal(out_s.toarray(), out)


def test_benchmark_helpers():
    g = same_text_groups(pd.Series(["a", "b", "a", "", ""]))
    assert g.tolist() == ["a", None, "a", None, None]
    assert first_words("metall, harz & strass, schwarz") == "metall harz"
    sim = np.array([[0.9, 0.1, 0.5], [0.2, 0.8, 0.7]])
    r = metrics_on(sim, np.array(["x", "y", "x"]), np.array(["x", "y"]), k=2)
    assert r["precision@k"] == pytest.approx(0.75)  # q0: x,x ; q1: y,x
    assert r["map@k"] == pytest.approx((1.0 + 1.0) / 2)  # q1 has one relevant item, ranked first


def test_text_report_protocols():
    f = ROOT / "artifacts" / "metrics" / "text.json"
    if not f.exists():
        pytest.skip("run python -m src.evaluation.text_benchmark first")
    r = json.loads(f.read_text())
    for key, m in r["methods"].items():
        for lab in ("category1_code", "category2_code"):
            x = m[lab]
            # allowing identical texts back can only add easy matches for the title variant
            if m["variant"] == "title_clean":
                assert x["with_duplicates"]["precision@k"] >= x["precision@k"] - 1e-9
            assert 0 <= x["truncated"]["precision@k"] <= 1
            assert x["handmade"]["n_queries"] == r["protocol"]["n_handmade_queries"]


def test_handmade_queries_use_existing_labels():
    q = pd.read_csv(ROOT / load_config()["nlp"]["queries_file"])
    products = pd.read_parquet(path("products")) if path("products").exists() else None
    assert set(q.lang) == {"de", "fr", "en"} and q["query"].is_unique
    if products is not None:
        assert set(q.expected_category1) <= set(products.category1_code)
        assert set(q.expected_category2) <= set(products.category2_code)


@pytest.mark.parametrize("variant", ["title_clean", "text_enriched"])
@pytest.mark.parametrize("method", ALL_TEXT_METHODS)
def test_text_artifacts(method, variant):
    from src.nlp.extract import load_text_embeddings, variant_dir
    meta_file = variant_dir(variant) / f"{method}.json"
    # the .json metadata is versioned, the embeddings are not: check both
    if not meta_file.exists() or not any((variant_dir(variant) / f"{method}{ext}").exists() for ext in (".npy", ".npz")):
        pytest.skip("run python -m src.nlp.extract first")
    meta = json.loads(meta_file.read_text())
    X = load_text_embeddings(method, variant)
    assert X.shape == (1428, meta["dim"])
    norms = row_norms(X)
    n_empty = meta["n_empty"]
    assert (norms < 1e-6).sum() == n_empty
    assert np.allclose(norms[norms > 1e-6], 1, atol=1e-4)
    expected = {"sbert_multilingual": 384, "mbert_mean": 768, "clip_text": 512, "fasttext": 100}
    if method in expected:
        assert meta["dim"] == expected[method]
