"""Recommendation engine behind the platform (Part 4).

Three search modes (S p.4-5, D p.11):
- image    : uploaded image -> the k most similar product images
- text     : free text -> the k products with the closest description
- combined : image + text -> weighted fusion of both similarities

The gallery embeddings are those computed in Parts 2 and 3; the engine only
encodes the query, scores it against the gallery (cosine similarity) and
ranks. Image and combined searches cover the 904 products with an image
(decision D3); text search covers all 1 428 products.

Usage:
    rec = Recommender()
    rec.search_text("sac à main noir en cuir")
    rec.search_image(PIL.Image.open("bag.jpg"))
    rec.search_combined(PIL.Image.open("bag.jpg"), "rouge", alpha=0.5)
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from src.config import load_config, path
from src.data.images import load_rgb  # noqa: F401  (re-exported for the app)
from src.evaluation.retrieval import cosine_matrix, top_k
from src.nlp.encoders import load_encoder
from src.nlp.extract import load_text_embeddings, variant_dir
from src.recommendation.fusion import fuse, normalize_scores
from src.recommendation.hybrid import (attribute_match, calibrate_virtual, fit_virtual_calibration,
                                       rerank_with_attributes, rrf, virtual_image_embeddings)
from src.vision.deep import build_extractor, encode_images, get_device
from src.vision.extract import CLASSIC_METHODS, artifacts_dir, encode_classic, image_index, load_embeddings

TEXT_FUSIONS = {"clip_text+fasttext": ("clip_text", "fasttext", 0.5)}
# Reciprocal rank fusion of several encoders (src/recommendation/hybrid.py)
# Wave 3 (src/modern): recent models. Image methods -> encoder key; text methods ->
# (encoder key, gallery file in artifacts/modern); joint photo+text query for the combined mode.
MODERN_IMAGE = {"siglip2_image": "siglip2", "dinov2_image": "dinov2", "qwen3vl_image": "qwen3vl"}
MODERN_TEXT = {"qwen3vl_text": ("qwen3vl", "qwen3vl_text"),
               "qwen3_text": ("qwen3_text", "qwen3_text"), "siglip2_text": ("siglip2", "siglip2_text"),
               "qwen3vl_product": ("qwen3vl", "qwen3vl_product")}
IMAGE_RRF = {"ensemble_rrf": ("clip_vit_b32", "siglip2_image", "dinov2_image", "qwen3vl_image")}
JOINT = "qwen3vl_joint"
TEXT_RRF = {"hybrid_v3": ("tfidf_char", "fasttext", "qwen3_text", "qwen3vl_product"),
            "hybrid_rrf3": ("tfidf_char", "fasttext", "clip_text"),
            "hybrid_rrf4": ("tfidf_char", "fasttext", "clip_text", "mclip_text")}
RESULT_COLUMNS = ["product_code", "category1_code", "category2_code", "url_name", "title_clean",
                  "price", "image_path", "itemurl"]


def score_kind(text_method: str) -> str:
    """What a text score means: a cosine, a z-score (fused encoders) or an RRF score."""
    if text_method in TEXT_RRF:
        return "rrf"
    return "z-score" if text_method in TEXT_FUSIONS else "cosinus"


class InvalidQuery(ValueError):
    """Raised for an empty text or an unreadable image; the message is shown to the user."""


# Formats a user may upload. MPO is what many phones write into ".jpg" files.
UPLOAD_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "GIF", "BMP", "TIFF"}
MAX_UPLOAD_BYTES = 10_000_000


def image_from_bytes(data: bytes) -> Image.Image:
    """Decode an uploaded file into RGB: size-capped, checked by PIL, rotated
    according to its EXIF orientation (phone photos), transparency flattened
    on white. Raises InvalidQuery for anything that is not a sane image."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidQuery(f"Image trop lourde ({len(data) / 1e6:.1f} Mo, maximum {MAX_UPLOAD_BYTES / 1e6:.0f} Mo).")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:  # PIL raises many types for corrupt input, incl. decompression bombs
        raise InvalidQuery(f"Image illisible : {type(exc).__name__}") from exc
    if im.format not in UPLOAD_FORMATS:
        raise InvalidQuery(f"Format d'image non pris en charge : {im.format}.")
    if min(im.size) < 16:
        raise InvalidQuery(f"Image trop petite : {im.width} x {im.height} pixels.")
    return flatten_on_white(ImageOps.exif_transpose(im))


def flatten_on_white(im: Image.Image) -> Image.Image:
    """RGB image, with any transparency flattened onto white (as in Part 1)."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return im.convert("RGB")


@dataclass
class SearchResult:
    results: pd.DataFrame
    mode: str
    methods: dict
    ms: float
    extra: dict = field(default_factory=dict)


class Recommender:
    def __init__(self, image_method: str | None = None, text_method: str | None = None):
        cfg = load_config()["platform"]
        self.cfg = cfg
        self.k = cfg["k"]
        self.image_method = image_method or cfg["default_image_method"]
        self.text_method = text_method or cfg["default_text_method"]
        self.variant = cfg["text_variant"]
        self.products = pd.read_parquet(path("products"))
        idx = image_index()
        self.image_rows = idx.row.to_numpy()            # products row of each image embedding
        self._image_emb: dict[str, np.ndarray] = {}
        self._text_emb: dict[str, object] = {}
        self._image_enc: dict[str, object] = {}
        self._text_enc: dict[str, object] = {}
        self._virtual: dict[str, np.ndarray] = {}
        self._virtual_cal: dict[str, tuple] = {}
        self._modern: dict[str, object] = {}
        self.text_rerank = bool(cfg.get("text_rerank", False))
        self.attr_weight = float(cfg.get("attribute_weight", 0.0))

    # ------------------------------------------------------------------ loading
    def image_embeddings(self, method: str) -> np.ndarray:
        if method not in self._image_emb:
            from src.modern.extract import load_modern
            self._image_emb[method] = load_modern(method) if method in MODERN_IMAGE else load_embeddings(method)
        return self._image_emb[method]

    def modern(self, key: str):
        """One shared instance per recent model (SigLIP 2 serves both image and text)."""
        if key not in self._modern:
            from src.modern import encoders
            cls = {"siglip2": encoders.SigLIP2, "dinov2": encoders.DINOv2,
                   "qwen3_text": encoders.Qwen3Text, "qwen3vl": encoders.Qwen3VL}[key]
            self._modern[key] = cls(get_device())
        return self._modern[key]

    @cached_property
    def reranker(self):
        from src.modern.reranker import Qwen3Reranker
        return Qwen3Reranker()

    def text_embeddings(self, method: str):
        if method not in self._text_emb:
            self._text_emb[method] = load_text_embeddings(method, self.variant)
        return self._text_emb[method]

    def _image_encoder(self, method: str):
        if method not in self._image_enc:
            if method in MODERN_IMAGE:
                enc = self.modern(MODERN_IMAGE[method])
                fn = enc.encode_documents if MODERN_IMAGE[method] == "qwen3vl" else enc.encode_images
                self._image_enc[method] = fn
            elif method in CLASSIC_METHODS:
                self._image_enc[method] = lambda ims, m=method: encode_classic(m, ims)
            else:
                state = None
                base = method
                if method == "resnet50_ft":
                    base = "resnet50"
                    state = torch.load(artifacts_dir() / "resnet50_ft.pt", map_location="cpu")
                ext = build_extractor(base, get_device(), state_dict=state)
                self._image_enc[method] = lambda ims, e=ext: encode_images(e, ims)
        return self._image_enc[method]

    def virtual_embeddings(self, method: str) -> np.ndarray:
        """Image-space embeddings for the products without an image (text k-NN
        over FastText enriched texts, see hybrid.virtual_image_embeddings)."""
        if method not in self._virtual:
            missing = np.setdiff1d(np.arange(len(self.products)), self.image_rows)
            self._virtual[method] = virtual_image_embeddings(
                load_text_embeddings("fasttext", self.variant), self.image_embeddings(method),
                self.image_rows, missing, k=5)
        return self._virtual[method]

    def virtual_calibration(self, method: str) -> tuple:
        """Quantile calibration of virtual-image scores, fitted on train products."""
        if method not in self._virtual_cal:
            from src.evaluation.split import load_split
            split = self.products.product_code.map(load_split())
            train_rows = np.flatnonzero(split.eq("train").to_numpy())
            self._virtual_cal[method] = fit_virtual_calibration(
                load_text_embeddings("fasttext", self.variant), self.image_embeddings(method),
                self.image_rows, train_rows, k=5)
        return self._virtual_cal[method]

    @cached_property
    def photo_proxies(self):
        """SigLIP 2 text substitutes for the products without a photo (cross_modal.py)."""
        from src.recommendation.cross_modal import PhotoProxies
        return PhotoProxies(self.image_rows, len(self.products))

    @cached_property
    def category_predictor(self):
        from src.recommendation.cross_modal import CategoryPredictor
        return CategoryPredictor(self.products, self.image_rows)

    def predict_category(self, image: Image.Image, row: int | None = None, top: int = 3) -> list[tuple[str, float]]:
        """Most likely (univers / sous-catégorie) classes of a photo: classifier + zero-shot,
        SigLIP 2. A catalogue product (`row`) gets its out-of-fold prediction."""
        q = None if row is not None else self._image_encoder("siglip2_image")([flatten_on_white(image)])
        return self.category_predictor.predict(q, row=row, top=top)

    @cached_property
    def missing_rows(self) -> np.ndarray:
        return np.setdiff1d(np.arange(len(self.products)), self.image_rows)

    @cached_property
    def attribute_texts(self) -> list[str]:
        return (self.products.url_name.fillna("") + ", " + self.products.title_clean.fillna("")).tolist()

    def _text_encoder(self, method: str):
        if method not in self._text_enc:
            self._text_enc[method] = load_encoder(method, variant_dir(self.variant))
        return self._text_enc[method]

    # ------------------------------------------------------------------ scoring
    def image_scores(self, image: Image.Image, method: str | None = None) -> np.ndarray:
        """Cosine similarity of the query image to the 904 gallery images."""
        method = method or self.image_method
        if method in IMAGE_RRF:
            return rrf([self.image_scores(image, m) for m in IMAGE_RRF[method]])
        q = self._image_encoder(method)([flatten_on_white(image)])
        return cosine_matrix(q, self.image_embeddings(method))[0]

    def text_scores(self, text: str, method: str | None = None) -> np.ndarray:
        """Similarity of the query text to the 1 428 product texts."""
        return self.text_scores_batch([text], method)[0]

    def text_scores_batch(self, texts: list[str], method: str | None = None) -> np.ndarray:
        """(n_queries, 1 428) text scores. Plain encoders give cosines; a fused
        method standardises then averages (TEXT_FUSIONS) or fuses ranks (TEXT_RRF)."""
        method = method or self.text_method
        if method in TEXT_FUSIONS:
            a, b, w = TEXT_FUSIONS[method]
            return fuse(self.text_scores_batch(texts, a), self.text_scores_batch(texts, b), w, "zscore")
        if method in TEXT_RRF:
            return rrf([self.text_scores_batch(texts, m) for m in TEXT_RRF[method]])
        if method in MODERN_TEXT:
            from src.modern.extract import load_modern
            key, gallery = MODERN_TEXT[method]
            enc = self.modern(key)
            q = enc.encode_texts(list(texts)) if key == "siglip2" else enc.encode_queries(list(texts))
            if gallery not in self._text_emb:
                self._text_emb[gallery] = load_modern(gallery)
            return cosine_matrix(q, self._text_emb[gallery])
        q = self._text_encoder(method).encode(list(texts))
        return cosine_matrix(q, self.text_embeddings(method))

    # ------------------------------------------------------------------ search
    @cached_property
    def photo_twins(self) -> dict[int, tuple[int, str]]:
        """Preview for a product without photo: the photo of the same model in another colourway
        (identical name, same sub-category), else of a model of the same line (same first three
        words of the name, same sub-category); the closest text among candidates is chosen."""
        from src.modern.extract import load_modern
        p = self.products
        T = load_modern("siglip2_text")
        name = p.url_name.fillna("")
        line = name.str.split().str[:3].str.join(" ")
        has = np.zeros(len(p), bool)
        has[self.image_rows] = True
        out = {}
        for r in self.missing_rows:
            for key, kind in ((name, "même modèle, autre coloris"), (line, "modèle de la même ligne")):
                cand = np.flatnonzero(has & key.eq(key.iloc[r]).to_numpy() & p.category2_code.eq(p.category2_code.iloc[r]).to_numpy())
                if key.iloc[r] and len(cand):
                    out[int(r)] = (int(cand[np.argmax(T[cand] @ T[r])]), kind)
                    break
        return out

    def _results(self, rows: np.ndarray, scores: dict[str, np.ndarray]) -> pd.DataFrame:
        out = self.products.loc[rows, RESULT_COLUMNS].reset_index(names="row")
        out.insert(0, "rank", np.arange(1, len(rows) + 1))
        twins = [self.photo_twins.get(int(r)) if not isinstance(pth, str) else None
                 for r, pth in zip(out.row, out.image_path)]
        out["preview_path"] = [self.products.image_path[t[0]] if t else None for t in twins]
        out["preview_kind"] = [t[1] if t else None for t in twins]
        for name, s in scores.items():
            out[name] = s
        return out

    @staticmethod
    def _exclude(scores: np.ndarray, rows: np.ndarray, exclude_rows) -> np.ndarray:
        if exclude_rows is not None and len(exclude_rows):
            scores = scores.copy()
            scores[np.isin(rows, list(exclude_rows))] = -np.inf
        return scores

    @staticmethod
    def _check_text(text: str) -> str:
        if text is None or not str(text).strip():
            raise InvalidQuery("Le texte de la requête est vide.")
        return str(text).strip()

    def search_image(self, image: Image.Image, k: int | None = None, method: str | None = None,
                     exclude_rows=None, include_no_image: bool = False) -> SearchResult:
        """With include_no_image, the 524 products without a photo are ranked too:
        through SigLIP 2 text substitutes for SigLIP 2 (measured, notebook 3c), through
        virtual image embeddings for the other deep descriptors."""
        t0 = time.perf_counter()
        method = method or self.image_method
        rows = self.image_rows
        if include_no_image and method == "siglip2_image":
            q = self._image_encoder(method)([flatten_on_white(image)])
            s = cosine_matrix(q, self.image_embeddings(method))[0]
            s = np.concatenate([s, self.photo_proxies.missing_scores(q, s, exclude_rows)])
            rows = np.concatenate([self.image_rows, self.photo_proxies.missing])
            s = self._exclude(s, rows, exclude_rows)
            top = top_k(s[None, :], k or self.k)[0]
            res = self._results(rows[top], {"score": s[top]})
            return SearchResult(res, "image", {"image": method}, 1000 * (time.perf_counter() - t0),
                                {"include_no_image": True, "no_image": "substitut texte SigLIP 2"})
        s = self.image_scores(image, method)
        if include_no_image and method not in CLASSIC_METHODS and method not in IMAGE_RRF:
            q = self._image_encoder(method)([flatten_on_white(image)])
            virt = self.virtual_embeddings(method)
            if exclude_rows is not None and len(exclude_rows):
                # an excluded product (e.g. the catalogue example used as query) must not
                # survive inside the virtual images of its text neighbours
                keep = self.image_rows[~np.isin(self.image_rows, list(exclude_rows))]
                virt = virtual_image_embeddings(load_text_embeddings("fasttext", self.variant),
                                                self.image_embeddings(method), self.image_rows,
                                                self.missing_rows, k=5, allowed_rows=keep)
            virtual = cosine_matrix(q, virt)[0]
            s = np.concatenate([s, calibrate_virtual(virtual, self.virtual_calibration(method))])
            rows = np.concatenate([self.image_rows, self.missing_rows])
        s = self._exclude(s, rows, exclude_rows)
        top = top_k(s[None, :], k or self.k)[0]
        res = self._results(rows[top], {"score": s[top]})
        return SearchResult(res, "image", {"image": method}, 1000 * (time.perf_counter() - t0),
                            {"include_no_image": bool(include_no_image)})

    def search_text(self, text: str, k: int | None = None, method: str | None = None,
                    exclude_rows=None, attributes: bool | None = None,
                    rerank: bool | None = None, photos_only: bool = False) -> SearchResult:
        """photos_only: leave out the 524 products whose photo is missing from the dataset."""
        t0 = time.perf_counter()
        text = self._check_text(text)
        method = method or self.text_method
        rows = np.arange(len(self.products))
        s = self._exclude(self.text_scores(text, method), rows, exclude_rows)
        if photos_only:
            s = s.copy()
            s[self.missing_rows] = -np.inf
        kind = score_kind(method)
        if attributes is None:
            attributes = bool(self.cfg.get("text_attributes", True))
        if self._use_attributes(attributes):
            s = rerank_with_attributes(s, attribute_match(text, self.attribute_texts), self.attr_weight)
            kind = "reranked"
        if self.text_rerank if rerank is None else rerank:
            from src.modern.reranker import rerank as cross_rerank
            s = cross_rerank(s, text, self.products.text_enriched.fillna("").tolist(), self.reranker)
            kind = "cross-encoder"
        top = top_k(s[None, :], k or self.k)[0]
        res = self._results(rows[top], {"score": s[top]})
        return SearchResult(res, "text", {"text": method}, 1000 * (time.perf_counter() - t0),
                            {"text_score": kind})

    def search_combined(self, image: Image.Image, text: str, alpha: float = 0.5,
                        k: int | None = None, image_method: str | None = None,
                        text_method: str | None = None, exclude_rows=None,
                        attributes: bool | None = None) -> SearchResult:
        """Weighted fusion over the products that have an image, then optional
        attribute re-ranking (colour / material words of the text)."""
        t0 = time.perf_counter()
        text = self._check_text(text)
        im_m, tx_m = image_method or self.image_method, text_method or self.text_method
        if tx_m == JOINT:
            # one query vector for photo + text, against joint photo + text product documents
            from src.modern.extract import load_modern
            q = self.modern("qwen3vl").encode_queries([{"image": flatten_on_white(image), "text": text}])
            if "qwen3vl_product" not in self._text_emb:
                self._text_emb["qwen3vl_product"] = load_modern("qwen3vl_product")
            s_img = s_txt = cosine_matrix(q, self._text_emb["qwen3vl_product"][self.image_rows])[0]
            im_m = "qwen3vl (photo + texte)"
            s = self._exclude(s_img.copy(), self.image_rows, exclude_rows)
        else:
            s_img = self.image_scores(image, im_m)
            s_txt = self.text_scores(text, tx_m)[self.image_rows]
            s = self._exclude(fuse(s_img, s_txt, alpha, self.cfg["fusion_norm"]), self.image_rows, exclude_rows)
        if self._use_attributes(attributes):
            texts = [self.attribute_texts[r] for r in self.image_rows]
            s = rerank_with_attributes(s, attribute_match(text, texts), self.attr_weight)
        top = top_k(s[None, :], k or self.k)[0]
        res = self._results(self.image_rows[top], {
            "score": s[top],
            "sim_image": s_img[top], "sim_text": s_txt[top],
            "z_image": normalize_scores(s_img)[top], "z_text": normalize_scores(s_txt)[top]})
        return SearchResult(res, "combined", {"image": im_m, "text": tx_m}, 1000 * (time.perf_counter() - t0),
                            {"alpha": None if tx_m == JOINT else alpha,
                             "text_score": "joint" if tx_m == JOINT else score_kind(tx_m)})

    def _use_attributes(self, flag: bool | None) -> bool:
        """None = platform default (config `attribute_weight` > 0)."""
        return (self.attr_weight > 0) if flag is None else bool(flag) and self.attr_weight > 0

    @cached_property
    def examples(self) -> pd.DataFrame:
        """Catalogue products with an image, for the 'pick an example' option."""
        p = self.products.loc[self.image_rows]
        return p[["product_code", "category1_code", "category2_code", "url_name", "image_path"]]
