"""Tests for Part 1: text cleaning, image validation and preprocessing, products table."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import ROOT, path
from src.data.download import url_key, validate_image_bytes
from src.data.images import augment, load_rgb, normalize, pad_to_square, preprocess, resize
from src.data.preprocess import (clean_title, dedup_corpus, dhash, dup_distance, enriched_text,
                                 find_visual_duplicates, hamming, image_matches_item, url_name,
                                 url_section)


def png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------- text
@pytest.mark.parametrize("raw, expected", [
    ("Samt  Schwarz", "samt, schwarz"),
    ("REINIGUNGSMILCH<br>VERWANDELT SICH", "reinigungsmilch, verwandelt sich"),
    ("LES EAUX DE CHANEL – KÖRPERMILCH", "les eaux de chanel - körpermilch"),
    ("  Metall &amp; Harz  ", "metall & harz"),
    ("n.a.", ""),
    ("", ""),
    (None, ""),
])
def test_clean_title(raw, expected):
    assert clean_title(raw) == expected


def test_url_name_and_enriched_text():
    name = url_name("https://www.chanel.com/de/uhren/p/H5201/boy-friend-tweed-uhr/")
    assert name == "boy friend tweed uhr"
    assert url_name("https://www.chanel.com/de/") == ""
    assert enriched_text("edelstahl", name) == "boy friend tweed uhr, edelstahl"
    assert enriched_text("", name) == name


def test_image_matches_item():
    item = "https://www.chanel.com/de/schmuck/p/J10213/comete-perlee-ring/"
    assert image_matches_item(item, "https://x/w_620/comete-ring-j10213-952898.jpg") is True
    assert image_matches_item(item, "https://x/w_620/other-ring-j99999-952898.jpg") is False
    assert image_matches_item(item, "https://res.cloudinary.com/x/e_trim/n.a.") is None
    # eyewear file names truncate the item code: the 16-character prefix must still match
    glasses = "https://www.chanel.com/de/brillen/p/A71441X08101S221254MOCCI/brille/"
    assert image_matches_item(glasses, "https://x/butterfly-a71441x08101s2212-88532.jpg") is True


def test_url_section():
    assert url_section("https://www.chanel.com/de/uhren/p/H5201/boy-friend-tweed-uhr/") == "uhren"
    assert url_section("https://www.chanel.com/de/make-up/p/186808/les-beiges/") == "make-up"
    assert url_section("https://example.com/") == ""


def test_dedup_corpus_maps_every_row_to_its_text():
    texts = pd.Series(["b", "a", "b", "", "a"])
    uniques, idx = dedup_corpus(texts)
    assert uniques == ["a", "b"]
    assert idx.tolist() == [1, 0, 1, -1, 0]
    assert [uniques[i] if i >= 0 else "" for i in idx] == texts.tolist()


# ------------------------------------------------------------------- image validation
def test_validate_image_accepts_valid_png():
    fmt, w, h = validate_image_bytes(png_bytes(Image.new("RGB", (40, 30), "red")))
    assert (fmt, w, h) == ("PNG", 40, 30)


@pytest.mark.parametrize("data", [
    b"",
    b"not an image at all",
    png_bytes(Image.new("RGB", (40, 30)))[:60],  # truncated file
])
def test_validate_image_rejects_corrupt(data):
    with pytest.raises(ValueError):
        validate_image_bytes(data)


def test_validate_image_rejects_tiny():
    with pytest.raises(ValueError, match="too small"):
        validate_image_bytes(png_bytes(Image.new("RGB", (8, 8))))


def test_url_key_is_stable_and_distinct():
    assert url_key("a") == url_key("a")
    assert url_key("a") != url_key("b")
    assert len(url_key("a")) == 16


# ---------------------------------------------------------------- image preprocessing
def test_load_rgb_flattens_transparency_on_white(tmp_path):
    im = Image.new("RGBA", (20, 20), (0, 0, 0, 0))  # fully transparent black
    f = tmp_path / "t.png"
    im.save(f)
    out = load_rgb(f)
    assert out.mode == "RGB"
    assert np.asarray(out).min() == 255  # background became white, not black


def test_pad_resize_normalize_shapes(tmp_path):
    im = Image.new("RGB", (100, 40), (255, 255, 255))
    sq = pad_to_square(im)
    assert sq.size == (100, 100)
    assert resize(im, 224).size == (224, 224)
    x = normalize(resize(im, 224))
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    # white normalised with ImageNet stats: (1 - mean) / std per channel
    assert np.allclose(x[:, 0, 0], (1 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225]),
                       atol=1e-5)
    f = tmp_path / "w.png"
    im.save(f)
    assert preprocess(f, 64).shape == (3, 64, 64)


def test_normalize_accepts_array_stats():
    im = Image.new("RGB", (8, 8), (255, 255, 255))
    x = normalize(im, mean=np.zeros(3), std=np.ones(3))
    assert np.allclose(x, 1.0)


def test_augment_default_rng_varies_between_calls():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    outs = [np.asarray(augment(im)) for _ in range(3)]
    assert not (np.array_equal(outs[0], outs[1]) and np.array_equal(outs[1], outs[2]))


def test_augment_keeps_size_and_is_seeded():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    a = augment(im, np.random.default_rng(1))
    b = augment(im, np.random.default_rng(1))
    c = augment(im, np.random.default_rng(2))
    assert a.size == im.size
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(c))


# ----------------------------------------------------------------------- duplicates
def test_dhash_and_duplicates():
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    same = base.resize((128, 128))
    other = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    h0, h1, h2 = dhash(base), dhash(same), dhash(other)
    assert hamming(h0, h1) <= 4
    assert hamming(h0, h2) > 10
    hashes = pd.Series([f"{h0:016x}", f"{h1:016x}", f"{h2:016x}", None])
    groups = find_visual_duplicates(hashes, max_distance=4)
    assert groups.iloc[1] == 0
    assert pd.isna(groups.iloc[0]) and pd.isna(groups.iloc[2]) and pd.isna(groups.iloc[3])
    dist = dup_distance(hashes, groups)
    assert dist.iloc[1] == hamming(h0, h1) and pd.isna(dist.iloc[0])


# -------------------------------------------------------------- built products table
@pytest.fixture(scope="module")
def products():
    p = path("products")
    if not p.exists():
        pytest.skip("run `python -m src.data.download` and `python -m src.data.preprocess` first")
    return pd.read_parquet(p)


def test_products_integrity(products):
    assert len(products) == 1428
    assert products.product_code.is_unique
    assert products.category1_code.nunique() == 7
    assert products.category2_code.nunique() == 51
    assert (products.title_clean == products.title_clean.str.lower()).all()
    assert not products.title_clean.str.contains("  ").any()


def test_products_images_exist_and_decode(products):
    with_img = products[products.has_image]
    assert len(with_img) > 800  # 904 on 2026-11-05; URLs may die further
    assert with_img.image_path.map(lambda f: (ROOT / f).exists()).all()
    assert products.loc[~products.has_image, "image_path"].isna().all()
    for f in with_img.image_path.sample(20, random_state=0):
        assert load_rgb(f).mode == "RGB"


def test_products_flags_are_consistent(products):
    # shared photos and near-duplicates are disjoint; both need an image
    assert not (products.img_shared_photo & products.img_near_dup).any()
    assert products.loc[products.img_shared_photo | products.img_near_dup, "has_image"].all()
    assert products.section_matches_category.mean() > 0.99
    assert products.product_code.is_unique


def test_products_text_variants(products):
    assert products.url_name.ne("").all()
    assert (products.text_enriched.str.len() >= products.title_clean.str.len()).all()
    assert products.loc[products.title_missing, "title_clean"].eq("").all()
