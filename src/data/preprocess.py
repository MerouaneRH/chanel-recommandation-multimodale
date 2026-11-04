"""Clean the raw dataset and build data/processed/products.parquet.

One row per product, with:
- cleaned text fields (`title_clean`, `url_name`, `text_enriched`, decision D2)
- image availability and image statistics (decision D3)
- a perceptual hash used to find visual duplicates

Usage:
    python -m src.data.preprocess
"""
from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
from PIL import Image

from src.config import ROOT, load_config, path
from src.data.images import load_rgb

MISSING_TITLES = {"", "n.a.", "na", "n/a", "none"}


# --------------------------------------------------------------------------- text
def clean_title(title: str | None) -> str:
    """Normalise a raw `title`: decode HTML, unify separators, lower-case.

    In the raw data, a double space separates attributes ("Samt  Schwarz")
    and some titles contain "<br>". Both become ", ". Returns "" for
    placeholders such as "n.a.".
    """
    if title is None:
        return ""
    text = html.unescape(str(title))
    text = re.sub(r"<br\s*/?>", "  ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\s{2,}", ", ", text.strip())
    text = re.sub(r"\s+", " ", text).strip(" ,").lower()
    return "" if text in MISSING_TITLES else text


def url_name(itemurl: str | None) -> str:
    """Product name from the item URL slug, e.g.
    https://www.chanel.com/de/uhren/p/H5201/boy-friend-tweed-uhr/ -> "boy friend tweed uhr".
    """
    if not itemurl:
        return ""
    m = re.search(r"/p/[^/]+/([^/?#]+)", str(itemurl))
    return m.group(1).replace("-", " ").strip().lower() if m else ""


def image_matches_item(itemurl: str | None, imageurl: str | None, prefix: int = 16) -> bool | None:
    """Check that the image belongs to the product: the item code from
    `itemurl` (/p/<code>/) must appear in the image file name. Eyewear file
    names truncate the code, hence the prefix. None if the image URL is "n.a."."""
    if not imageurl or str(imageurl).rstrip("/").lower().endswith("n.a."):
        return None
    m = re.search(r"/p/([^/]+)/", str(itemurl or ""))
    if not m:
        return False
    return m.group(1).lower()[:prefix] in str(imageurl).rsplit("/", 1)[-1].lower()


# German URL section of chanel.com -> category1_code it should belong to
URL_SECTION_CATEGORY = {
    "mode": "FASHION", "parfum": "FRAGRANCE", "schmuck": "JEWELRY", "brillen": "EYEWEAR",
    "make-up": "MAKEUP", "hautpflege": "SKINCARE", "uhren": "WATCHES",
}


def url_section(itemurl: str | None) -> str:
    """Site section of the product page, e.g. ".../de/uhren/p/H5201/..." -> "uhren"."""
    m = re.search(r"chanel\.com/[a-z]{2}/([^/]+)/p/", str(itemurl or ""))
    return m.group(1) if m else ""


def dedup_corpus(texts: pd.Series) -> tuple[list[str], np.ndarray]:
    """Unique non-empty texts and, for each row, the index of its text in
    that list (-1 for empty). Text models are fitted on the unique texts so
    that repeated titles do not skew IDF weights or word2vec training; every
    product keeps its own row and gets the vector of its text."""
    uniques = sorted(t for t in texts.unique() if t)
    pos = {t: i for i, t in enumerate(uniques)}
    return uniques, np.array([pos.get(t, -1) for t in texts], dtype=np.int64)


def enriched_text(title_clean: str, name: str) -> str:
    """Decision D2 variant (b): product name followed by the cleaned title."""
    return ", ".join(part for part in (name, title_clean) if part)


# -------------------------------------------------------------------------- image
def dhash(im: Image.Image, size: int = 8) -> int:
    """64-bit difference hash: robust to resizing and small colour changes."""
    g = np.asarray(im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS),
                   dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def image_stats(file: str) -> dict:
    """Mode, transparency, brightness, share of white background, and the
    3 dominant colours of the product itself (white background pixels excluded)."""
    with Image.open(ROOT / file) as im:
        mode = im.mode
        transparent = mode in ("RGBA", "LA") or "transparency" in im.info
    rgb = load_rgb(file)
    small = rgb.resize((64, 64))
    arr = np.asarray(small, dtype=np.uint8)
    is_white = arr.min(axis=2) > 235
    fg = arr[~is_white] if (~is_white).sum() >= 50 else arr.reshape(-1, 3)
    strip = Image.fromarray(fg.reshape(1, -1, 3))
    q = strip.quantize(colors=3, method=Image.Quantize.MEDIANCUT)
    palette = q.getpalette()
    counts = sorted(q.getcolors(), reverse=True)  # [(count, index), ...]
    dominant = ["#%02x%02x%02x" % tuple(palette[3 * i:3 * i + 3]) for _, i in counts]
    return {
        "img_mode": mode,
        "img_transparent": transparent,
        "img_brightness": float(arr.mean() / 255),
        "img_white_ratio": float(is_white.mean()),
        "img_dominant_colors": dominant,
        "img_dhash": f"{dhash(rgb):016x}",
    }


def find_visual_duplicates(hashes: pd.Series, max_distance: int) -> pd.Series:
    """For each row, the index of its first near-identical image (or <NA>)."""
    ints = {i: int(h, 16) for i, h in hashes.dropna().items()}
    keys = list(ints)
    group = pd.Series(pd.NA, index=hashes.index, dtype="Int64")
    for pos, i in enumerate(keys):
        if pd.notna(group[i]):
            continue
        for j in keys[pos + 1:]:
            if pd.isna(group[j]) and hamming(ints[i], ints[j]) <= max_distance:
                group[j] = i
    return group


def dup_distance(hashes: pd.Series, dup_of: pd.Series) -> pd.Series:
    """Hamming distance between each image and the image it duplicates (<NA> if none).
    0 = the same photo; 1 to max_distance = a near-identical image."""
    out = pd.Series(pd.NA, index=hashes.index, dtype="Int64")
    for j, i in dup_of.dropna().items():
        out[j] = hamming(int(hashes[j], 16), int(hashes[int(i)], 16))
    return out


# ------------------------------------------------------------------------ pipeline
def build_products() -> pd.DataFrame:
    cfg = load_config()
    raw = pd.read_parquet(path("raw_parquet"))
    manifest = pd.read_csv(path("image_manifest"))

    df = raw.drop(columns=["website_name", "country_code", "currency_code", "brand",
                           "competence_date", "category3_code", "flg_discount"])
    df["title_raw"] = df.pop("title")
    df["title_clean"] = df["title_raw"].map(clean_title)
    df["url_name"] = df["itemurl"].map(url_name)
    df["text_enriched"] = [enriched_text(t, n) for t, n in zip(df.title_clean, df.url_name)]
    df["title_missing"] = df["title_clean"].eq("")
    df["title_n_words"] = df["title_clean"].str.split().str.len().fillna(0).astype(int)
    df["title_dup_group"] = df.groupby("title_clean").ngroup()
    df["title_is_dup"] = df["title_clean"].ne("") & df.duplicated("title_clean", keep="first")
    df["imageurl_missing"] = df["imageurl"].str.rstrip("/").str.lower().str.endswith("n.a.")
    df["img_matches_item"] = [image_matches_item(i, u) for i, u in zip(df.itemurl, df.imageurl)]
    df["url_section"] = df["itemurl"].map(url_section)
    df["section_matches_category"] = (df["url_section"].map(URL_SECTION_CATEGORY)
                                      == df["category1_code"])
    # Several SKUs (distinct item codes) share the same name, title and price:
    # colour or size variants. They stay in the catalogue but are flagged.
    df["text_twin"] = df.duplicated(["url_name", "title_clean", "price"], keep=False)

    ok = manifest[manifest["status"] == "ok"][["imageurl", "file", "format", "width", "height"]]
    df = df.merge(ok.rename(columns={"file": "image_path", "format": "img_format",
                                     "width": "img_width", "height": "img_height"}),
                  on="imageurl", how="left")
    df["has_image"] = df["image_path"].notna()

    stats = {f: image_stats(f) for f in df.loc[df.has_image, "image_path"].unique()}
    stat_cols = ["img_mode", "img_transparent", "img_brightness", "img_white_ratio",
                 "img_dominant_colors", "img_dhash"]
    for col in stat_cols:
        df[col] = df["image_path"].map(lambda f, c=col: stats[f][c] if f in stats else None)
    df["img_dup_of"] = find_visual_duplicates(df["img_dhash"],
                                              cfg["image"]["dup_hash_max_distance"])
    df["img_is_dup"] = df["img_dup_of"].notna()
    df["img_dup_distance"] = dup_distance(df["img_dhash"], df["img_dup_of"])
    # Same photo (identical dHash) used for several products, e.g. one runway
    # look shown for both the jacket and the trousers. Image search cannot tell
    # these products apart.
    shared = df["img_dhash"].notna() & df.duplicated("img_dhash", keep=False)
    df["img_shared_photo"] = shared
    df["img_photo_group"] = df["img_dhash"].where(shared)
    # Near-duplicate = similar image but not a shared photo (distance 1..max_distance)
    df["img_near_dup"] = df["img_dup_distance"].fillna(0).gt(0) & ~shared
    return df.reset_index(drop=True)


def main() -> None:
    df = build_products()
    out = path("products")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{len(df)} products -> {out}")
    print(f"with image: {df.has_image.sum()} ({df.has_image.mean():.1%}); "
          f"shared photos: {df.img_shared_photo.sum()}; near-duplicates: {df.img_near_dup.sum()}")
    print(f"missing titles: {df.title_missing.sum()}; duplicate titles: {df.title_is_dup.sum()}")


if __name__ == "__main__":
    main()
