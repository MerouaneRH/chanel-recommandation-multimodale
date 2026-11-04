"""Download the Chanel dataset and cache its product images locally.

Image URLs die over time (37 % were already dead on 2026-11-05), so every
image is fetched once and kept in data/raw/images/. Images are untrusted
downloads: each one is size-capped and checked with PIL before it is kept.

Usage:
    python -m src.data.download            # dataset + images (skips cached files)
    python -m src.data.download --force    # re-download everything
"""
from __future__ import annotations

import argparse
import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from src.config import ROOT, load_config, path

EXT_BY_FORMAT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif"}
MANIFEST_COLUMNS = ["imageurl", "status", "file", "format", "width", "height",
                    "bytes", "sha256", "error"]


def url_key(url: str) -> str:
    """Stable file stem for an image URL (several products share one URL)."""
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def download_dataset(force: bool = False) -> Path:
    """Fetch the HF parquet file to data/raw/ and return its path."""
    cfg = load_config()
    out = path("raw_parquet")
    if out.exists() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(cfg["dataset"]["parquet_url"], timeout=cfg["download"]["timeout_s"])
    resp.raise_for_status()
    out.write_bytes(resp.content)
    return out


def validate_image_bytes(data: bytes) -> tuple[str, int, int]:
    """Return (format, width, height) or raise ValueError if not a sane image."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()  # structural check; the object is unusable afterwards
        with Image.open(io.BytesIO(data)) as im:
            im.load()    # full decode catches truncated files verify() misses
            fmt, (w, h) = im.format, im.size
    except Exception as exc:  # PIL raises many types for corrupt input
        raise ValueError(f"invalid image: {type(exc).__name__}: {exc}") from exc
    if fmt not in EXT_BY_FORMAT:
        raise ValueError(f"unsupported format {fmt}")
    if w < 16 or h < 16:
        raise ValueError(f"image too small: {w}x{h}")
    return fmt, w, h


def _existing_file(images_dir: Path, key: str) -> Path | None:
    for ext in EXT_BY_FORMAT.values():
        f = images_dir / f"{key}{ext}"
        if f.exists():
            return f
    return None


def fetch_image(url: str, images_dir: Path, cfg: dict, force: bool = False) -> dict:
    """Download one image, validate it, save it. Returns a manifest row."""
    row = dict.fromkeys(MANIFEST_COLUMNS)
    row["imageurl"] = url
    key = url_key(url)
    cached = None if force else _existing_file(images_dir, key)
    try:
        if cached is not None:
            data = cached.read_bytes()
        else:
            data = _get_with_retries(url, cfg)
        fmt, w, h = validate_image_bytes(data)
    except requests.HTTPError as exc:
        row.update(status=f"http_{exc.response.status_code}", error=str(exc)[:200])
        return row
    except (requests.RequestException, ValueError) as exc:
        row.update(status="error", error=f"{type(exc).__name__}: {exc}"[:200])
        return row
    target = images_dir / f"{key}{EXT_BY_FORMAT[fmt]}"
    if cached is None:
        target.write_bytes(data)
    row.update(status="ok", file=str(target.relative_to(ROOT)),
               format=fmt, width=w, height=h, bytes=len(data),
               sha256=hashlib.sha256(data).hexdigest())
    return row


def _get_with_retries(url: str, cfg: dict) -> bytes:
    dl = cfg["download"]
    last_exc: Exception | None = None
    for attempt in range(dl["retries"] + 1):
        try:
            with requests.get(url, timeout=dl["timeout_s"], stream=True,
                              headers={"User-Agent": dl["user_agent"]}) as resp:
                resp.raise_for_status()
                data = resp.raw.read(dl["max_image_bytes"] + 1, decode_content=True)
            if len(data) > dl["max_image_bytes"]:
                raise ValueError("image larger than max_image_bytes")
            return data
        except requests.HTTPError:
            raise  # 4xx/5xx are final: the image is gone
        except requests.RequestException as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def download_images(df: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    """Fetch every unique image URL in `df`; write and return the manifest."""
    cfg = load_config()
    images_dir = path("images_dir")
    images_dir.mkdir(parents=True, exist_ok=True)
    urls = sorted(df["imageurl"].dropna().unique())
    with ThreadPoolExecutor(cfg["download"]["workers"]) as ex:
        rows = list(ex.map(lambda u: fetch_image(u, images_dir, cfg, force), urls))
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest.to_csv(path("image_manifest"), index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="ignore the local cache")
    args = parser.parse_args()
    raw = download_dataset(force=args.force)
    df = pd.read_parquet(raw)
    print(f"dataset: {len(df)} rows -> {raw}")
    t0 = time.time()
    manifest = download_images(df, force=args.force)
    ok = manifest["status"].eq("ok")
    rows_ok = df["imageurl"].isin(manifest.loc[ok, "imageurl"]).sum()
    print(f"images: {ok.sum()}/{len(manifest)} unique URLs ok, "
          f"{rows_ok}/{len(df)} products ({rows_ok / len(df):.1%}) in {time.time() - t0:.0f}s")
    print(manifest["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
