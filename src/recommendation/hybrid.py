"""Improvement wave: rank fusion, attribute re-ranking, image coverage.

1. Reciprocal rank fusion (RRF) of several text encoders. Each encoder wins
   on a different case in Part 3 (char TF-IDF: German attributes, FastText:
   short queries, CLIP / multilingual CLIP: free multilingual queries). RRF
   adds 1 / (k0 + rank) over encoders, so no score scale has to be matched.
   k0 = 60 is the usual constant (Cormack et al., 2009), fixed before measuring.

2. Attribute re-ranking. Colour and material words of the query (German,
   French or English) are mapped to the catalogue's German terms; candidates
   whose title or name contains them get a bonus. Targets the "black bag +
   rosa" failure of Part 4.

3. Image coverage. 524 products have no image. Each gets a "virtual" image
   embedding: the mean image embedding of its k nearest neighbours by text
   (FastText on the enriched text) among products that have an image. Image
   search can then rank all 1 428 products on one scale.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

from src.vision.deep import l2_normalize

RRF_K0 = 60


# ------------------------------------------------------------------ rank fusion
def ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of each item (best = 1); -inf items get rank len+1."""
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    r = np.empty(len(s), dtype=np.float64)
    r[order] = np.arange(1, len(s) + 1)
    r[~np.isfinite(s)] = len(s) + 1
    return r


def rrf(score_vectors: list[np.ndarray], k0: int = RRF_K0) -> np.ndarray:
    """Reciprocal rank fusion of 1-D score vectors (or row-wise for 2-D)."""
    first = np.asarray(score_vectors[0])
    if first.ndim == 2:
        return np.stack([rrf([v[i] for v in score_vectors], k0) for i in range(first.shape[0])])
    total = np.zeros(len(first))
    excluded = np.ones(len(first), dtype=bool)
    for s in score_vectors:
        finite = np.isfinite(s)
        total += np.where(finite, 1.0 / (k0 + ranks(s)), 0.0)
        excluded &= ~finite
    total[excluded] = -np.inf
    return total


# ------------------------------------------------------------------ attributes
# Canonical German term (as written in the catalogue) -> aliases in de / fr / en.
LEXICON: dict[str, tuple[str, ...]] = {
    # colours
    "schwarz": ("schwarz", "schwarze", "schwarzes", "black", "noir", "noire", "noirs"),
    "weiß": ("weiß", "weiss", "weisse", "white", "blanc", "blanche"),
    "rot": ("rot", "rote", "rotes", "red", "rouge", "rouges"),
    "rosa": ("rosa", "pink", "rose", "roses"),
    "blau": ("blau", "blaue", "blue", "bleu", "bleue", "marine", "navy"),
    "grün": ("grün", "gruen", "green", "vert", "verte"),
    "gelb": ("gelb", "yellow", "jaune"),
    "gold": ("gold", "goldfarben", "golden", "goldene", "doré", "dorée", "dore"),
    "silber": ("silber", "silberfarben", "silver", "argent", "argenté", "argente"),
    "beige": ("beige", "ecru", "écru"),
    "braun": ("braun", "brown", "marron", "brun"),
    "grau": ("grau", "grey", "gray", "gris", "grise"),
    "bordeaux": ("bordeaux", "burgundy"),
    "orange": ("orange",),
    "violett": ("violett", "lila", "purple", "violet", "violette", "mauve"),
    # materials
    "leder": ("leder", "leather", "cuir"),
    "lammleder": ("lammleder", "lambskin", "agneau"),
    "kalbsleder": ("kalbsleder", "calfskin", "veau"),
    "tweed": ("tweed",),
    "seide": ("seide", "silk", "soie"),
    "wolle": ("wolle", "wool", "laine"),
    "kaschmir": ("kaschmir", "cashmere", "cachemire"),
    "baumwolle": ("baumwolle", "cotton", "coton"),
    "denim": ("denim", "jean", "jeans"),
    "samt": ("samt", "velvet", "velours"),
    "diamant": ("diamant", "diamanten", "diamond", "diamonds", "diamants"),
    "perle": ("perle", "perlen", "pearl", "pearls", "perles"),
    "keramik": ("keramik", "ceramic", "céramique", "ceramique"),
    "edelstahl": ("edelstahl", "steel", "acier"),
    "acetat": ("acetat", "acetate", "acétate"),
    "metall": ("metall", "metal", "métal"),
}
_ALIAS = {a: canon for canon, aliases in LEXICON.items() for a in aliases}
_TOKEN = re.compile(r"[a-zäöüßéèêàâçôîï]+")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", str(text).lower())


def query_attributes(query: str) -> set[str]:
    """Canonical attributes mentioned in a free-text query (any of the three languages)."""
    return {_ALIAS[t] for t in _TOKEN.findall(_fold(query)) if t in _ALIAS}


def product_has(product_text: str, attribute: str) -> bool:
    """Substring match on the German catalogue text: 'schwarz' matches
    'schwarzes', 'leder' matches 'kalbsleder', 'gold' matches 'goldfarbenes'."""
    t = _fold(product_text)
    stems = {"weiß": ("weiß", "weiss")}.get(attribute, (attribute,))
    return any(s in t for s in stems)


def attribute_match(query: str, product_texts: list[str]) -> np.ndarray:
    """Share of the query's attributes found in each product text (0 if none parsed)."""
    attrs = query_attributes(query)
    if not attrs:
        return np.zeros(len(product_texts))
    return np.array([sum(product_has(t, a) for a in attrs) / len(attrs) for t in product_texts])


def rerank_with_attributes(scores: np.ndarray, match: np.ndarray, weight: float, top_n: int = 50) -> np.ndarray:
    """Add `weight * match` to the standardised scores of the top_n candidates.
    Items outside the top_n keep their order below the re-ranked ones."""
    s = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(s)
    if weight == 0 or not finite.any() or not np.any(match):
        return s
    z = np.full_like(s, -np.inf)
    z[finite] = (s[finite] - s[finite].mean()) / (s[finite].std() + 1e-12)
    top = np.argsort(-z)[:top_n]
    out = z.copy()
    out[top] = z[top] + weight * match[top]
    floor = out[top].min()
    rest = np.setdiff1d(np.flatnonzero(finite), top)
    out[rest] = np.minimum(z[rest], floor - 1e-6)
    return out


# ------------------------------------------------------------------ image coverage
def virtual_image_embeddings(text_emb, image_emb: np.ndarray, image_rows: np.ndarray,
                             target_rows: np.ndarray, k: int = 5,
                             allowed_rows: np.ndarray | None = None) -> np.ndarray:
    """For each target product (no image), the normalised mean image embedding of
    its k nearest products by text similarity among products that have an image.

    text_emb: (n_products, d) text embeddings (dense or sparse, L2-normalised)
    image_emb: (n_images, d') embeddings of the products in `image_rows`
    allowed_rows: restrict neighbours to these products (e.g. the train split)
    """
    from src.evaluation.retrieval import cosine_matrix

    pool = image_rows if allowed_rows is None else image_rows[np.isin(image_rows, allowed_rows)]
    pos = {r: i for i, r in enumerate(image_rows)}
    sim = cosine_matrix(text_emb[target_rows], text_emb[pool])
    for i, r in enumerate(target_rows):              # a product is never its own neighbour
        sim[i, pool == r] = -np.inf
    nn = np.argsort(-sim, axis=1)[:, :k]
    out = np.stack([image_emb[[pos[pool[j]] for j in row]].mean(0) for row in nn])
    return l2_normalize(out)


def fit_virtual_calibration(text_emb, image_emb: np.ndarray, image_rows: np.ndarray,
                            train_rows: np.ndarray, k: int = 5, n_quantiles: int = 201) -> tuple:
    """Quantile mapping from 'query vs virtual image' scores to 'query vs real
    image' scores. A virtual embedding is an average of k photos, so it sits
    closer to everything in its neighbourhood than any single photo: raw scores
    would push products without a photo to the top. Fitted on train products
    only: each one gets a virtual embedding built from the other train photos,
    and both score distributions are compared on the same query/item pairs."""
    sel = np.isin(image_rows, train_rows)
    virt = virtual_image_embeddings(text_emb, image_emb, image_rows, image_rows[sel], k=k, allowed_rows=train_rows)
    q = image_emb[sel]
    real, virtual = q @ image_emb[sel].T, q @ virt.T
    off = ~np.eye(len(q), dtype=bool)
    qs = np.linspace(0, 1, n_quantiles)
    return np.quantile(virtual[off], qs), np.quantile(real[off], qs)


def calibrate_virtual(scores: np.ndarray, calibration: tuple) -> np.ndarray:
    """Map raw virtual-image scores onto the real-image score scale (monotonic)."""
    q_virtual, q_real = calibration
    return np.interp(scores, q_virtual, q_real)
