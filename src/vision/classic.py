"""Handcrafted visual descriptors (Part 2, classic family).

Covers the three families the subject names (S p.2, D p.5-6):
- colour  : HSV histogram of the product pixels (white background excluded)
- texture : uniform LBP histograms on a 2x2 grid (whole image, or product pixels
            only), and Gabor filter-bank energies
- shape   : HOG on the grey image

Each function takes an RGB PIL image already padded to a white square
(src.data.images.resize) and returns a 1-D float32 vector. Histograms are
returned with the Hellinger mapping (L1 then square root) so that cosine
similarity on them behaves like the Bhattacharyya coefficient.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.feature import hog as sk_hog
from skimage.feature import local_binary_pattern
from skimage.filters import gabor

WHITE_THRESHOLD = 235


def _hellinger(h: np.ndarray) -> np.ndarray:
    h = h.astype(np.float64)
    s = h.sum()
    return np.sqrt(h / s).astype(np.float32) if s > 0 else h.astype(np.float32)


def foreground_mask(rgb: np.ndarray, min_pixels: int = 50) -> np.ndarray:
    """True where the pixel is not near-white background. Falls back to all
    pixels when the product itself is (almost) white."""
    mask = rgb.min(axis=2) <= WHITE_THRESHOLD
    return mask if mask.sum() >= min_pixels else np.ones(mask.shape, dtype=bool)


def color_hsv(im: Image.Image, bins=(8, 4, 4)) -> np.ndarray:
    """Joint HSV histogram of product pixels: 8*4*4 = 128 dims by default."""
    rgb = np.asarray(im.convert("RGB"))
    hsv = np.asarray(im.convert("HSV")).reshape(-1, 3)
    px = hsv[foreground_mask(rgb).ravel()]
    hist, _ = np.histogramdd(px, bins=bins, range=((0, 256), (0, 256), (0, 256)))
    return _hellinger(hist.ravel())


def lbp_grid(im: Image.Image, points: int = 8, radius: int = 1, grid: int = 2,
             foreground_only: bool = False) -> np.ndarray:
    """Uniform LBP histograms (points + 2 bins) per cell of a grid x grid
    layout, concatenated: 10 * 4 = 40 dims by default.

    With `foreground_only`, only product pixels are counted, as for the
    colour histogram. Without it (`lbp`), the white background adds a large
    "flat" bin whose size depends on how much of the frame the product fills,
    so the descriptor mixes texture with object size. Both variants are
    compared in the notebook."""
    rgb = np.asarray(im.convert("RGB"))
    gray = np.asarray(im.convert("L"))
    codes = local_binary_pattern(gray, points, radius, method="uniform")
    mask = foreground_mask(rgb) if foreground_only else np.ones(codes.shape, dtype=bool)
    n_bins = points + 2
    h, w = codes.shape
    feats = []
    for r in range(grid):
        for c in range(grid):
            rows = slice(r * h // grid, (r + 1) * h // grid)
            cols = slice(c * w // grid, (c + 1) * w // grid)
            cell = codes[rows, cols][mask[rows, cols]]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            feats.append(_hellinger(hist))
    return np.concatenate(feats) / np.sqrt(grid * grid)


def gabor_energy(im: Image.Image, frequencies=(0.1, 0.2, 0.3), orientations: int = 4) -> np.ndarray:
    """Mean and standard deviation of the Gabor magnitude for each
    (frequency, orientation) pair: 3 * 4 * 2 = 24 dims by default.
    Not normalised here: the extraction step standardises it across the dataset."""
    gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    feats = []
    for f in frequencies:
        for k in range(orientations):
            real, imag = gabor(gray, frequency=f, theta=np.pi * k / orientations)
            mag = np.hypot(real, imag)
            feats += [mag.mean(), mag.std()]
    return np.asarray(feats, dtype=np.float32)


def hog(im: Image.Image, orientations: int = 9, pixels_per_cell: int = 16,
        cells_per_block: int = 2) -> np.ndarray:
    """Histogram of oriented gradients; 1 764 dims for a 128 x 128 image."""
    gray = np.asarray(im.convert("L"))
    return sk_hog(gray, orientations=orientations,
                  pixels_per_cell=(pixels_per_cell, pixels_per_cell),
                  cells_per_block=(cells_per_block, cells_per_block),
                  block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def descriptor_fns(cfg: dict) -> dict:
    """Name -> function(image) for every classic descriptor, parameters from config."""
    c = cfg["vision"]["classic"]
    return {
        "color_hsv": lambda im: color_hsv(im, tuple(c["hsv_bins"])),
        "lbp": lambda im: lbp_grid(im, c["lbp"]["points"], c["lbp"]["radius"]),
        "lbp_fg": lambda im: lbp_grid(im, c["lbp"]["points"], c["lbp"]["radius"],
                                      foreground_only=True),
        "gabor": lambda im: gabor_energy(im, tuple(c["gabor"]["frequencies"]),
                                         c["gabor"]["orientations"]),
        "hog": lambda im: hog(im, c["hog"]["orientations"], c["hog"]["pixels_per_cell"],
                              c["hog"]["cells_per_block"]),
    }
