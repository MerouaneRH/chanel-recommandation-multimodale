"""Tests for the improvement wave: rank fusion, attributes, virtual image embeddings."""
from __future__ import annotations

import numpy as np
import pytest

from src.recommendation.hybrid import (attribute_match, calibrate_virtual, fit_virtual_calibration,
                                       product_has, query_attributes, ranks, rerank_with_attributes, rrf,
                                       virtual_image_embeddings)
from src.vision.deep import l2_normalize


def test_ranks_and_rrf():
    assert ranks(np.array([0.1, 0.9, 0.5])).tolist() == [3, 1, 2]
    assert ranks(np.array([0.1, -np.inf]))[1] == 3
    a = np.array([0.9, 0.5, 0.1])        # item 0 first
    b = np.array([0.2, 0.8, 0.1])        # item 1 first
    c = np.array([0.7, 0.6, -np.inf])    # item 0 first, item 2 excluded
    f = rrf([a, b, c])
    assert np.argmax(f) == 0             # first in two lists out of three
    assert f[2] < f[1]
    assert np.isneginf(rrf([np.array([-np.inf, 1.0])])[0])


def test_rrf_is_scale_free_and_row_wise():
    a = np.array([0.3, 0.2, 0.1])
    assert np.allclose(rrf([a, a * 100]), rrf([a, a]))
    m = rrf([np.stack([a, a[::-1]]), np.stack([a, a[::-1]])])
    assert m.shape == (2, 3) and np.argmax(m[0]) == 0 and np.argmax(m[1]) == 2


@pytest.mark.parametrize("query, expected", [
    ("sac à main noir en cuir", {"schwarz", "leder"}),
    ("black leather handbag", {"schwarz", "leder"}),
    ("schwarze Tasche aus Kalbsleder", {"schwarz", "kalbsleder"}),
    ("boucles d'oreilles rose", {"rosa"}),
    ("eau de parfum", set()),
])
def test_query_attributes_in_three_languages(query, expected):
    assert query_attributes(query) == expected


def test_product_has_matches_german_compounds():
    assert product_has("kalbsleder & goldfarbenes metall, schwarz", "leder")
    assert product_has("weiss & beige", "weiß")
    assert product_has("lammleder, schwarzes metall", "schwarz")
    assert not product_has("tweed, rosa", "schwarz")


def test_attribute_match_and_rerank():
    texts = ["tasche, schwarz", "tasche, rosa", "tasche, rosa & schwarz", "schuh, weiß"]
    m = attribute_match("rose", texts)
    assert m.tolist() == [0, 1, 1, 0]
    assert attribute_match("eau de parfum", texts).tolist() == [0, 0, 0, 0]
    scores = np.array([0.9, 0.5, 0.4, 0.8])
    out = rerank_with_attributes(scores, m, weight=4.0, top_n=4)
    assert np.argsort(-out)[:2].tolist() == [1, 2]          # pink items move up
    assert np.array_equal(rerank_with_attributes(scores, m, 0.0), scores)
    # outside top_n nothing can overtake the re-ranked block
    out2 = rerank_with_attributes(np.array([0.9, 0.8, 0.1, 0.05]), np.array([0, 0, 1, 1]), 4.0, top_n=2)
    assert np.argsort(-out2)[:2].tolist() == [0, 1]


def test_virtual_image_embeddings():
    rng = np.random.default_rng(0)
    text = l2_normalize(rng.normal(size=(6, 8)))
    text[5] = text[0]                                     # product 5 reads like product 0
    image_rows = np.array([0, 1, 2, 3])                   # products 4 and 5 have no image
    img = l2_normalize(rng.normal(size=(4, 16)))
    v = virtual_image_embeddings(text, img, image_rows, np.array([4, 5]), k=1)
    assert v.shape == (2, 16) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert np.allclose(v[1], img[0])                      # nearest by text is product 0
    # a product never borrows its own image, and the pool can be restricted
    v0 = virtual_image_embeddings(text, img, image_rows, np.array([0]), k=1, allowed_rows=np.array([1, 2]))
    assert not np.allclose(v0[0], img[0])


def test_virtual_calibration_is_monotonic_and_deflates_centroid_scores():
    rng = np.random.default_rng(1)
    centres = l2_normalize(rng.normal(size=(4, 32)))
    img = l2_normalize(np.repeat(centres, 10, axis=0) + 0.6 * rng.normal(size=(40, 32)))
    text = l2_normalize(np.repeat(centres, 10, axis=0) + 0.3 * rng.normal(size=(40, 32)))
    rows = np.arange(40)
    cal = fit_virtual_calibration(text, img, rows, rows[:30], k=5)
    x = np.linspace(-1, 1, 50)
    y = calibrate_virtual(x, cal)
    assert np.all(np.diff(y) >= -1e-12)                       # order preserved
    virt = virtual_image_embeddings(text, img, rows, rows[30:], k=5, allowed_rows=rows[:30])
    raw = img[:30] @ virt.T                                   # averages look closer than photos...
    assert raw.mean() > (img[:30] @ img[30:].T).mean()
    assert calibrate_virtual(raw, cal).mean() < raw.mean()    # ...calibration pulls them back
