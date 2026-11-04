"""Image loading, preprocessing and augmentation (Part 1.2).

Kept free of torch so Part 1 runs without deep learning dependencies.
Part 2 models reuse `load_rgb` and `preprocess`, or their own transforms.

- `load_rgb`: decode any cached image to RGB. Transparent PNGs (about 30 %
  of the images) are composited on white, otherwise their background turns black.
- `preprocess`: pad to square on white, resize, scale to [0, 1], normalise.
- `augment`: random rotation, horizontal flip and colour jitter.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from src.config import ROOT, load_config

WHITE = (255, 255, 255)


def load_rgb(file: str | Path) -> Image.Image:
    """Open an image and return it as RGB, flattening transparency onto white."""
    p = Path(file)
    with Image.open(p if p.is_absolute() else ROOT / p) as im:
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, WHITE)
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            return canvas
        return im.convert("RGB")


def pad_to_square(im: Image.Image, fill: tuple[int, int, int] = WHITE) -> Image.Image:
    """Centre the image on a white square so resizing keeps the aspect ratio."""
    side = max(im.size)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return canvas


def resize(im: Image.Image, size: int | None = None) -> Image.Image:
    size = size or load_config()["image"]["size"]
    return pad_to_square(im).resize((size, size), Image.Resampling.BICUBIC)


def normalize(im: Image.Image, mean=None, std=None) -> np.ndarray:
    """HWC uint8 image -> CHW float32 array, scaled to [0, 1] then standardised."""
    cfg = load_config()["image"]
    mean = np.asarray(cfg["mean"] if mean is None else mean, dtype=np.float32)
    std = np.asarray(cfg["std"] if std is None else std, dtype=np.float32)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return ((arr - mean) / std).transpose(2, 0, 1)


def preprocess(file: str | Path, size: int | None = None) -> np.ndarray:
    """Load, pad, resize and normalise one image. Returns a (3, size, size) array."""
    return normalize(resize(load_rgb(file), size))


_RNG: np.random.Generator | None = None


def _default_rng() -> np.random.Generator:
    """One generator per process, seeded once from config.yaml: successive
    calls draw different augmentations, and a run is still reproducible."""
    global _RNG
    if _RNG is None:
        _RNG = np.random.default_rng(load_config()["seed"])
    return _RNG


def augment(im: Image.Image, rng: np.random.Generator | None = None) -> Image.Image:
    """Random rotation, horizontal flip and colour jitter (brightness, contrast, saturation)."""
    cfg = load_config()["image"]["augment"]
    rng = rng if rng is not None else _default_rng()
    angle = rng.uniform(-cfg["rotation_deg"], cfg["rotation_deg"])
    out = im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=WHITE)
    if rng.random() < cfg["hflip_p"]:
        out = ImageOps.mirror(out)
    for name, enhancer in (("brightness", ImageEnhance.Brightness),
                           ("contrast", ImageEnhance.Contrast),
                           ("saturation", ImageEnhance.Color)):
        amount = cfg["jitter"][name]
        out = enhancer(out).enhance(rng.uniform(1 - amount, 1 + amount))
    return out
