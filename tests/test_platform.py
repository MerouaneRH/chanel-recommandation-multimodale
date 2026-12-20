"""Tests for Part 4: score fusion, recommendation engine, Streamlit app smoke test."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.config import ROOT
from src.recommendation.fusion import fuse, normalize_scores

ARTIFACTS_READY = (ROOT / "artifacts" / "vision" / "clip_vit_b32.npy").exists() and \
    (ROOT / "artifacts" / "nlp" / "text_enriched" / "clip_text.npy").exists()
needs_artifacts = pytest.mark.skipif(not ARTIFACTS_READY, reason="run the Part 2 and 3 extraction first")


# --------------------------------------------------------------------------- fusion
def test_normalize_scores_ignores_excluded_items():
    s = np.array([1.0, 2.0, 3.0, -np.inf])
    z = normalize_scores(s, "zscore")
    assert np.isneginf(z[3])
    assert np.isclose(z[:3].mean(), 0) and np.isclose(z[:3].std(), 1)
    m = normalize_scores(s, "minmax")
    assert m[:3].tolist() == pytest.approx([0, 0.5, 1])


def test_fuse_extremes_and_validation():
    img = np.array([0.9, 0.1, 0.5])
    txt = np.array([0.0, 1.0, 0.2])
    assert np.argmax(fuse(img, txt, 1.0)) == 0
    assert np.argmax(fuse(img, txt, 0.0)) == 1
    both = fuse(np.stack([img, img]), np.stack([txt, txt]), 0.5)
    assert both.shape == (2, 3) and np.allclose(both[0], both[1])
    with pytest.raises(ValueError):
        fuse(img, txt, 1.5)


def test_fuse_is_scale_invariant_with_zscore():
    img = np.array([0.90, 0.80, 0.85, 0.95])
    txt = np.array([0.1, 0.4, 0.2, 0.3])
    a = fuse(img, txt, 0.5)
    b = fuse(img * 10 + 3, txt * 0.1, 0.5)  # rescaling either side must not change the fusion
    assert np.allclose(a, b)


# --------------------------------------------------------------------------- engine
@pytest.fixture(scope="module")
def rec():
    if not ARTIFACTS_READY:
        pytest.skip("artifacts missing")
    from src.recommendation.engine import Recommender
    return Recommender()


def png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_image_from_bytes_rejects_corrupt_and_flattens_alpha():
    from src.recommendation.engine import InvalidQuery, image_from_bytes
    with pytest.raises(InvalidQuery):
        image_from_bytes(b"definitely not an image")
    with pytest.raises(InvalidQuery):
        image_from_bytes(png(Image.new("RGB", (40, 40)))[:50])
    im = image_from_bytes(png(Image.new("RGBA", (40, 40), (0, 0, 0, 0))))
    assert im.mode == "RGB" and np.asarray(im).min() == 255


def test_upload_handles_phone_photos_and_limits():
    from src.recommendation import engine
    # EXIF orientation 6 = rotated 90°: a 40x20 landscape file must come back as 20x40
    im = Image.new("RGB", (40, 20), (200, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    assert engine.image_from_bytes(buf.getvalue()).size == (20, 40)
    with pytest.raises(engine.InvalidQuery, match="trop petite"):
        engine.image_from_bytes(png(Image.new("RGB", (8, 8))))
    with pytest.raises(engine.InvalidQuery, match="trop lourde"):
        engine.image_from_bytes(b"0" * (engine.MAX_UPLOAD_BYTES + 1))


def test_score_kind_labels_fused_text_methods():
    from src.recommendation.engine import score_kind
    assert score_kind("clip_text") == "cosinus"
    assert score_kind("clip_text+fasttext") == "z-score"


@needs_artifacts
def test_text_search_returns_k_sorted_results(rec):
    out = rec.search_text("red lipstick", k=10)
    r = out.results
    assert len(r) == 10 and r["rank"].tolist() == list(range(1, 11))
    assert (np.diff(r.score.to_numpy()) <= 1e-9).all()
    assert {"product_code", "category2_code", "image_path", "score"} <= set(r.columns)
    assert r.category2_code.eq("LIPS").sum() >= 5


@needs_artifacts
def test_empty_text_is_rejected(rec):
    from src.recommendation.engine import InvalidQuery
    with pytest.raises(InvalidQuery):
        rec.search_text("   ")


@needs_artifacts
def test_image_search_excludes_query_and_stays_in_category(rec):
    from src.data.images import load_rgb
    row = int(rec.examples[rec.examples.category1_code.eq("WATCHES")].index[0])
    img = load_rgb(rec.products.image_path[row])
    with_self = rec.search_image(img, k=5)
    assert with_self.results.row.iloc[0] == row  # identical image ranks first
    out = rec.search_image(img, k=10, exclude_rows=[row])
    assert row not in out.results.row.tolist()
    assert out.results.image_path.notna().all()
    assert out.results.category1_code.eq("WATCHES").mean() >= 0.8


@needs_artifacts
def test_combined_alpha_one_equals_image_search(rec):
    from src.data.images import load_rgb
    row = int(rec.examples.index[0])
    img = load_rgb(rec.products.image_path[row])
    a = rec.search_image(img, k=10, exclude_rows=[row]).results.row.tolist()
    b = rec.search_combined(img, "schwarz", alpha=1.0, k=10, exclude_rows=[row],
                            attributes=False).results.row.tolist()
    assert a == b
    c = rec.search_combined(img, "schwarz", alpha=0.5, k=10, exclude_rows=[row])
    assert {"sim_image", "sim_text"} <= set(c.results.columns)


@needs_artifacts
def test_attribute_reranking_brings_requested_colour(rec):
    from src.data.images import load_rgb
    ex = rec.products.loc[rec.image_rows]
    row = int(ex[ex.category2_code.eq("HANDBAGS") & ex.title_clean.str.contains("schwarz", na=False)].index[0])
    img = load_rgb(rec.products.image_path[row])
    pink = lambda out: int(out.results.title_clean.str.contains("rosa", na=False).sum())
    off = rec.search_combined(img, "rose", alpha=0.8, exclude_rows=[row], attributes=False)
    on = rec.search_combined(img, "rose", alpha=0.8, exclude_rows=[row], attributes=True)
    assert pink(on) > pink(off)                       # French "rose" maps to German "rosa"
    assert on.results.category1_code.eq("FASHION").mean() >= 0.8


@needs_artifacts
def test_excluded_query_photo_does_not_leak_into_virtual_images(rec):
    from src.data.images import load_rgb
    row = int(rec.examples[rec.examples.category1_code.eq("JEWELRY")].index[0])
    img = load_rgb(rec.products.image_path[row])
    out = rec.search_image(img, k=10, exclude_rows=[row], include_no_image=True).results
    # before the fix, 10/10 results were products without photo whose virtual image
    # contained the query's own photo, all with near-identical scores
    assert out.score.round(3).nunique() >= 3
    assert out.image_path.notna().any()


@needs_artifacts
def test_text_score_kind_reflects_reranking(rec):
    assert rec.search_text("black handbag", method="hybrid_rrf4", attributes=True).extra["text_score"] == "reranked"
    assert rec.search_text("black handbag", method="hybrid_rrf4", attributes=False).extra["text_score"] == "rrf"
    assert rec.search_text("handbag", method="clip_text", attributes=False).extra["text_score"] == "cosinus"


@needs_artifacts
def test_image_search_can_include_products_without_photo(rec):
    from src.data.images import load_rgb
    row = int(rec.examples[rec.examples.category1_code.eq("JEWELRY")].index[0])
    img = load_rgb(rec.products.image_path[row])
    out = rec.search_image(img, k=10, exclude_rows=[row], include_no_image=True)
    assert out.results.image_path.isna().any()        # jewelry without photo now reachable
    assert out.results.category1_code.eq("JEWELRY").mean() >= 0.7
    assert rec.search_image(img, k=10, exclude_rows=[row]).results.image_path.notna().all()
    # Products without photo must not crowd out real photos (bug seen in Chrome before the
    # calibration): for categories that mostly have photos, photos still make most results.
    def run(coverage):
        photos = same = total = 0
        for cat in ("HANDBAGS", "SUNGLASSES"):
            for r in rec.examples[rec.examples.category2_code.eq(cat)].index[:3]:
                res = rec.search_image(load_rgb(rec.products.image_path[r]), k=10, exclude_rows=[r],
                                       include_no_image=coverage).results
                photos += int(res.image_path.notna().sum())
                same += int(res.category2_code.eq(cat).sum())
                total += len(res)
        return photos / total, same / total
    photos, same_cov = run(True)
    _, same_photos_only = run(False)
    assert photos >= 0.5                                   # real photos are not crowded out
    assert same_cov >= same_photos_only - 0.05             # and relevance does not drop


@needs_artifacts
def test_siglip2_photo_substitutes_reach_products_without_photo(rec):
    from src.data.images import load_rgb
    row = int(rec.examples[rec.examples.category1_code.eq("WATCHES")].index[0])
    out = rec.search_image(load_rgb(rec.products.image_path[row]), k=10, method="siglip2_image",
                           exclude_rows=[row], include_no_image=True)
    r = out.results
    assert out.extra["no_image"] == "substitut texte SigLIP 2"
    assert row not in r.row.tolist() and r.image_path.isna().any() and r.image_path.notna().any()
    assert r.category1_code.eq("WATCHES").mean() >= 0.8
    assert r.score.is_monotonic_decreasing


@needs_artifacts
def test_text_search_photos_only_and_previews(rec):
    out = rec.search_text("sac à main noir en cuir", photos_only=True)
    assert out.results.image_path.notna().all() and len(out.results) == 10
    full = rec.search_text("sac à main noir en cuir").results
    assert full.image_path.isna().any()
    # previews only come from a photographed product of the same sub-category, never the product itself
    for r, (twin, kind) in list(rec.photo_twins.items())[:50]:
        assert isinstance(rec.products.image_path[twin], str) and twin != r
        assert rec.products.category2_code[twin] == rec.products.category2_code[r]
        assert kind in ("même modèle, autre coloris", "modèle de la même ligne")


@needs_artifacts
def test_category_prediction_out_of_fold_and_upload(rec):
    from src.data.images import load_rgb
    from src.evaluation.prompts import class_labels
    row = int(rec.examples[rec.examples.category2_code.eq("SUNGLASSES")].index[0])
    img = load_rgb(rec.products.image_path[row])
    oof = rec.predict_category(img, row=row)
    up = rec.predict_category(img)
    assert len(oof) == 3 and all(c in class_labels() for c, _ in oof + up)
    assert oof[0][1] >= oof[1][1] >= oof[2][1]
    assert oof[0][0].startswith("EYEWEAR/") and up[0][0].startswith("EYEWEAR/")


@needs_artifacts
@pytest.mark.parametrize("method", ["hog", "resnet50_ft"])
def test_other_image_methods_work(rec, method):
    from src.data.images import load_rgb
    img = load_rgb(rec.products.image_path[int(rec.examples.index[3])])
    assert len(rec.search_image(img, k=10, method=method).results) == 10


# --------------------------------------------------------------------------- app smoke test
@needs_artifacts
def test_streamlit_app_runs_all_modes():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    assert any("Recommandation multimodale" in t.value for t in at.title)
    # image mode with a catalogue example
    at.radio(key="img_src").set_value("Exemple du catalogue").run()
    assert not at.exception
    assert any("produits recommandés" in s.value for s in at.subheader)
    assert any("Catégorie prédite" in m.value for m in at.markdown)
    [c for c in at.sidebar.checkbox if c.label.startswith("Inclure")][0].check().run()
    assert not at.exception
    assert any("produits recommandés" in s.value for s in at.subheader)
    # text mode
    at.sidebar.radio[0].set_value("Recherche par texte").run()
    at.text_input[0].set_value("red lipstick").run()
    assert not at.exception
    assert any("produits recommandés" in s.value for s in at.subheader)
    [c for c in at.sidebar.checkbox if c.label.startswith("Seulement")][0].check().run()
    assert not at.exception
    # combined mode needs both inputs
    at.sidebar.radio[0].set_value("Recherche combinée").run()
    at.radio(key="comb_src").set_value("Exemple du catalogue").run()
    at.text_input[0].set_value("rosa").run()
    assert not at.exception
    assert any("produits recommandés" in s.value for s in at.subheader)
