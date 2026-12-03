"""Does fusing image and text help? Cross-validated ablation of multimodal fusion.

Task: product -> product recommendation. The query is a catalogue product with
its photo and its enriched text; the gallery is the catalogue. A query never
retrieves itself, a product that shares its photo, or one with the same text.

Compared for each pair (image descriptor, text descriptor):
- image only, text only (the two single modalities);
- weighted sum of the raw cosines, alpha * cos_img + (1 - alpha) * cos_txt.
  For L2-normalised vectors this is exactly early fusion: the cosine between
  concatenated vectors [sqrt(alpha) * v_img, sqrt(1 - alpha) * v_txt];
- weighted sum of z-scored similarities (late fusion; each modality's scores
  are standardised per query, since cosine scales differ between models);
- reciprocal rank fusion, RRF (Cormack et al. 2009), no weight to tune;
- a joint image + text embedding (Qwen3-VL-Embedding encodes photo and name
  together), i.e. fusion learnt by the model itself.
alpha is chosen per fold on the queries of the other folds (grid 0, 0.1 ... 1;
objective: mean P@10 on category1_code and category2_code), then applied to
the queries of the held-out fold. Nothing is tuned on the numbers reported.

Analyses: gain over the best single modality with a paired bootstrap
interval, complementarity (queries where image or text wins, oracle that picks
the better modality per query), gain per class-size bin and per category1_code,
and a missing-modality test on the full catalogue (1 428 products, 524 without
photo): a product without photo gets its text score in place of the missing
image score, so fusion can still rank it.

Usage:
    python -m src.evaluation.cv_fusion       # writes artifacts/metrics/cv_fusion.json
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, path
from src.evaluation.cv import fold_of, load_folds
from src.evaluation.retrieval import bootstrap_ci, cosine_matrix, per_query, size_bin
from src.evaluation.text_benchmark import same_text_groups
from src.evaluation.visual_benchmark import git_state, visual_meta
from src.modern.extract import load_modern, out_dir as modern_dir
from src.nlp.extract import load_text_embeddings
from src.vision.extract import artifacts_dir, image_index, load_embeddings

GRID = np.round(np.linspace(0, 1, 11), 1)
PAIRS = [("hog", "tfidf_char"),              # classic + classic
         ("clip_vit_b32", "clip_text"),      # one shared space
         ("resnet50_ft", "fasttext"),        # fine-tuned image + corpus text
         ("siglip2_image", "fasttext"),      # best image + best 2021-era product->product text
         ("siglip2_image", "qwen3vl_text"),  # best image + best text (recent models)
         ("siglip2ft_image", "qwen3vl_text")]  # SigLIP 2 fine-tuned on image-text pairs (one model per fold)
LABELS = ("category1_code", "category2_code", "line")


def product_line(df: pd.DataFrame) -> np.ndarray:
    """Finer relevance than the category: first two words of the product name."""
    return df.url_name.fillna("").str.split().str[:2].str.join(" ").to_numpy()


def exclusion(photo: np.ndarray, text_groups: np.ndarray) -> np.ndarray:
    """True where a pair is excluded: self, same shared photo, same exact text."""
    def same(g):
        s = pd.Series(g)
        has = s.notna().to_numpy()
        return (s.to_numpy()[:, None] == s.to_numpy()[None, :]) & has[:, None] & has[None, :]
    ex = same(photo) | same(text_groups)
    np.fill_diagonal(ex, True)
    return ex


def zrows(S: np.ndarray) -> np.ndarray:
    """Standardise each row over its finite entries; excluded entries stay -inf."""
    fin = np.isfinite(S)
    X = np.where(fin, S, np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # rows with no finite entry
        Z = (X - np.nanmean(X, 1, keepdims=True)) / (np.nanstd(X, 1, keepdims=True) + 1e-9)
    return np.where(fin, Z, -np.inf)


def wsum(a: float, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """a * A + (1 - a) * B where both are defined, -inf elsewhere (no 0 * inf)."""
    ok = np.isfinite(A) & np.isfinite(B)
    return np.where(ok, a * np.where(ok, A, 0) + (1 - a) * np.where(ok, B, 0), -np.inf)


def rrf(A: np.ndarray, B: np.ndarray, k0: int = 60) -> np.ndarray:
    def ranks(S):
        r = np.empty_like(S)
        r[np.arange(len(S))[:, None], np.argsort(-S, 1, kind="stable")] = np.arange(S.shape[1])
        return r
    out = 1 / (k0 + ranks(A)) + 1 / (k0 + ranks(B))
    return np.where(np.isfinite(A) & np.isfinite(B), out, -np.inf)


PER_FOLD = ("resnet50_ft", "siglip2ft_image")


def image_emb(name: str, fold: int | None) -> np.ndarray:
    if name == "resnet50_ft":
        return np.load(artifacts_dir() / "cv" / f"resnet50_ft_fold{fold}.npy")
    if name == "siglip2ft_image":
        return np.load(modern_dir() / "cv" / f"siglip2ft_image_fold{fold}.npy")
    if name in ("siglip2_image", "dinov2_image", "qwen3vl_image"):
        return load_modern(name)
    return load_embeddings(name)


def text_emb(name: str) -> np.ndarray:
    return load_modern(name) if name.startswith(("qwen3", "siglip2")) else load_text_embeddings(name, "text_enriched")


def hits_table(S: np.ndarray, labels: dict, queries: np.ndarray) -> dict:
    """P@10 per query for each label (arrays aligned on the query rows)."""
    return {lab: per_query(S, labels[lab], queries) for lab in LABELS}


def choose(curves: dict, folds_q: np.ndarray, fold: int) -> float:
    """alpha maximising mean P@10 (category1, category2) on the other folds' queries."""
    other = folds_q != fold
    obj = [np.mean([curves[a]["category1_code"].p_at_k.to_numpy()[other].mean(),
                    curves[a]["category2_code"].p_at_k.to_numpy()[other].mean()]) for a in GRID]
    return float(GRID[int(np.argmax(obj))])


def oof(curves: dict, folds_q: np.ndarray, alphas: dict) -> dict:
    """Out-of-fold per-query results: fold f uses the alpha chosen without f."""
    out = {}
    for lab in LABELS:
        parts = []
        for f, a in alphas.items():
            df = curves[a][lab]
            parts.append(df[folds_q == f])
        out[lab] = pd.concat(parts).sort_index()
    return out


def summary(res: dict, sizes: pd.Series, cat1: np.ndarray) -> dict:
    s = {lab: {"precision@k": float(r.p_at_k.mean()), "p_norm": float(r.p_norm.mean()),
               "macro_precision@k": float(r.groupby("label").p_at_k.mean().mean())}
         for lab, r in res.items()}
    r2 = res["category2_code"]
    s["category2_code"]["bins"] = {b: float(g.p_at_k.mean()) for b, g in r2.groupby(r2.label.map(sizes).map(size_bin))}
    s["by_category1"] = {c: float(g.p_at_k.mean()) for c, g in r2.groupby(cat1[r2.row.to_numpy()])}
    return s


def pair_study(img: str, txt: str, meta, labels, ex, queries, folds, clusters) -> dict:
    fq = folds[queries]
    cq = clusters[queries]          # leakage group of each query, for the cluster bootstrap
    T = cosine_matrix(text_emb(txt)[meta.row.to_numpy()]).astype(np.float64)
    T[ex] = -np.inf
    if img in PER_FOLD:                # one model per fold: the held-out fold's queries use their model
        I = np.full_like(T, -np.inf)
        for f in np.unique(folds):
            Sf = cosine_matrix(image_emb(img, f)).astype(np.float64)
            I[folds == f] = Sf[folds == f]
    else:
        I = cosine_matrix(image_emb(img, None)).astype(np.float64)
    I[ex] = -np.inf
    single = {"image": hits_table(I, labels, queries), "texte": hits_table(T, labels, queries)}
    zI, zT = zrows(I), zrows(T)
    curves = {"somme brute (= concaténation)": {a: hits_table(wsum(a, I, T), labels, queries) for a in GRID},
              "z-score": {a: hits_table(wsum(a, zI, zT), labels, queries) for a in GRID}}
    out = {"single": {}, "fusion": {}}
    sizes = meta.category2_code.value_counts()
    cat1 = meta.category1_code.to_numpy()
    for name, r in single.items():
        out["single"][name] = summary(r, sizes, cat1)
    fused = {}
    for name, cur in curves.items():
        alphas = {int(f): choose(cur, fq, f) for f in np.unique(fq)}
        fused[name] = oof(cur, fq, alphas)
        out["fusion"][name] = {**summary(fused[name], sizes, cat1), "alpha_per_fold": alphas,
                               "curve_all_queries": {lab: [float(cur[a][lab].p_at_k.mean()) for a in GRID]
                                                     for lab in LABELS}}
    fused["RRF"] = hits_table(rrf(I, T), labels, queries)
    out["fusion"]["RRF"] = summary(fused["RRF"], sizes, cat1)
    # gains over the best single modality, per label, with paired bootstrap intervals
    for lab in LABELS:
        si, st = single["image"][lab].p_at_k.to_numpy(), single["texte"][lab].p_at_k.to_numpy()
        best_name = "image" if si.mean() >= st.mean() else "texte"
        best = si if best_name == "image" else st
        oracle = np.maximum(si, st)
        comp = {"image_better": float((si > st).mean()), "text_better": float((st > si).mean()),
                "tie": float((si == st).mean()), "oracle": float(oracle.mean()), "best_single": best_name}
        for name, r in fused.items():
            fv = r[lab].p_at_k.to_numpy()
            g = bootstrap_ci(fv - best, clusters=cq)
            gap = oracle.mean() - best.mean()
            g["share_of_oracle_gap"] = float((fv.mean() - best.mean()) / gap) if gap > 0 else None
            out["fusion"][name].setdefault("vs_best_single", {})[lab] = g
        out.setdefault("complementarity", {})[lab] = comp
    # where does the z-score fusion help? gain over the best single modality by bin and by univers
    r = fused["z-score"]["category2_code"]
    best = max(("image", "texte"), key=lambda n: single[n]["category2_code"].p_at_k.mean())
    diff = r.p_at_k.to_numpy() - single[best]["category2_code"].p_at_k.to_numpy()
    lab2 = r.label.map(sizes).map(size_bin).to_numpy()
    out["gain_by_bin"] = {b: bootstrap_ci(diff[lab2 == b], clusters=cq[lab2 == b]) for b in np.unique(lab2)}
    c1 = cat1[r.row.to_numpy()]
    out["gain_by_category1"] = {c: bootstrap_ci(diff[c1 == c], clusters=cq[c1 == c]) for c in np.unique(c1)}
    return out


def joint_study(meta, labels, ex, queries, clusters) -> dict:
    """Qwen3-VL: image alone, text alone, photo + name in one vector."""
    rows = meta.row.to_numpy()
    sims = {"image": load_modern("qwen3vl_image"), "texte": load_modern("qwen3vl_text")[rows],
            "photo + texte (un vecteur)": load_modern("qwen3vl_product")[rows]}
    res = {}
    for name, E in sims.items():
        S = cosine_matrix(E).astype(np.float64)
        S[ex] = -np.inf
        res[name] = hits_table(S, labels, queries)
    sizes, cat1 = meta.category2_code.value_counts(), meta.category1_code.to_numpy()
    out = {n: summary(r, sizes, cat1) for n, r in res.items()}
    for lab in LABELS:
        best = max(("image", "texte"), key=lambda n: res[n][lab].p_at_k.mean())
        out["photo + texte (un vecteur)"].setdefault("vs_best_single", {})[lab] = bootstrap_ci(
            res["photo + texte (un vecteur)"][lab].p_at_k.to_numpy() - res[best][lab].p_at_k.to_numpy(),
            clusters=clusters[queries])
    return out


def calibrated_fusion(zI: np.ndarray, zT: np.ndarray, has: np.ndarray, alpha: float) -> np.ndarray:
    """Fused score for the whole catalogue when some items have no photo.

    Items with a photo get alpha * zI + (1 - alpha) * zT, an average of two
    z-scores with a smaller spread than a single z-score; items without photo
    only have zT. Compared raw, the latter would reach the extremes more often
    and be over-ranked. So, per query row, the fused score of the photo items
    is rescaled to the mean and spread of their own text score: both groups
    then sit on the text-score scale."""
    F = np.full_like(zT, -np.inf)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        combo = np.where(np.isfinite(zI) & np.isfinite(zT), alpha * zI + (1 - alpha) * zT, np.nan)[:, has]
        ref = np.where(np.isfinite(zT), zT, np.nan)[:, has]
        z = (combo - np.nanmean(combo, 1, keepdims=True)) / (np.nanstd(combo, 1, keepdims=True) + 1e-9)
        cal = z * np.nanstd(ref, 1, keepdims=True) + np.nanmean(ref, 1, keepdims=True)
    F[:, has] = np.where(np.isfinite(cal), cal, -np.inf)
    F[:, ~has] = zT[:, ~has]
    return F


def missing_modality(img: str, txt: str, products: pd.DataFrame, alphas: dict) -> dict:
    """Full catalogue (1 428). Queries: products with a photo (not shared).
    Image-only cannot rank the 524 products without photo; text-only and the
    fusion can (a missing image score is replaced by the item's text score,
    see calibrated_fusion). alphas: the alpha chosen without each fold."""
    idx = image_index()
    n = len(products)
    has = np.zeros(n, bool)
    has[idx.row.to_numpy()] = True
    T = cosine_matrix(text_emb(txt)).astype(np.float64)
    Iv = cosine_matrix(image_emb(img, None)).astype(np.float64)
    I = np.full((n, n), -np.inf)
    I[np.ix_(idx.row.to_numpy(), idx.row.to_numpy())] = Iv
    ex = exclusion(products.img_photo_group.to_numpy(), same_text_groups(products.text_enriched.fillna("")))
    T[ex], I[ex] = -np.inf, -np.inf
    queries = has & ~products.img_shared_photo.to_numpy()
    zT, zI = zrows(T), zrows(I)
    folds = fold_of(products.product_code)
    F = np.full((n, n), -np.inf)
    for f, a in alphas.items():                          # each fold uses the alpha chosen without it
        rows = folds == int(f)
        F[rows] = calibrated_fusion(zI[rows], zT[rows], has, a)
    F[ex] = -np.inf
    # image only: products without photo cannot be ranked; they stay relevant
    # (they count in R-precision over the catalogue) but come last
    I = np.where(ex, -np.inf, np.where(np.isfinite(I), I, -1e9))
    variants = {"image seule (904 produits)": I, "texte seul": T,
                "fusion, image manquante remplacée par le texte": F}
    y = products.category2_code.to_numpy()
    out = {}
    for name, S in variants.items():
        r = per_query(S, y, queries)
        r_photo = per_query(np.where(has[None, :], S, -np.inf), y, queries)   # ranking quality on the photo gallery
        top = np.argsort(-S[queries], 1, kind="stable")[:, :10]
        out[name] = {"precision@k": float(r.p_at_k.mean()), "r_prec": float(r.r_prec.mean()),
                     "r_prec_photo_gallery": float(r_photo.r_prec.mean()),
                     "share_top10_without_photo": float((~has[top]).mean()),
                     "by_category1_r_prec": {c: float(g.r_prec.mean()) for c, g in
                                             r.groupby(products.category1_code.to_numpy()[r.row.to_numpy()])}}
    return {"pair": [img, txt], "alpha_per_fold": alphas, "n_gallery": n, "n_without_photo": int((~has).sum()),
            "share_gallery_without_photo": float((~has).mean()), "n_queries": int(queries.sum()), "variants": out}


def main() -> None:
    state = git_state()
    products = pd.read_parquet(path("products"))
    meta = visual_meta()
    meta["row"] = image_index().row.to_numpy()
    folds = fold_of(meta.product_code)
    clusters = meta.product_code.map(load_folds().set_index("product_code").group).to_numpy()
    labels = {"category1_code": meta.category1_code.to_numpy(), "category2_code": meta.category2_code.to_numpy(),
              "line": product_line(products.loc[meta.row])}
    ex = exclusion(meta.img_photo_group.to_numpy(), same_text_groups(meta.text_enriched.fillna("")))
    queries = ~meta.img_shared_photo.to_numpy()
    report = {**state, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "protocol": {"task": "product -> product, query = photo + enriched text",
                           "n_gallery": int(len(meta)), "n_queries": int(queries.sum()),
                           "alpha": "chosen per fold on the other folds (mean P@10 category1/category2)",
                           "intervals": "95 % bootstrap resampling whole leakage groups (cv.py), not single queries",
                           "oracle": "per-query best of image and text: an optimistic upper bound",
                           "resnet50_ft": "alpha for fold f is chosen on queries scored by models that saw fold f "
                                          "(one scalar; negligible)",
                           "line": "same first two words of the product name (finer proxy)"},
              "pairs": {}}
    for img, txt in PAIRS:
        report["pairs"][f"{img} + {txt}"] = r = pair_study(img, txt, meta, labels, ex, queries, folds, clusters)
        z = r["fusion"]["z-score"]
        print(f"{img:14s} + {txt:11s}  image {r['single']['image']['category2_code']['precision@k']:.3f}  "
              f"texte {r['single']['texte']['category2_code']['precision@k']:.3f}  "
              f"z-score {z['category2_code']['precision@k']:.3f}  alphas {list(z['alpha_per_fold'].values())}")
    report["joint_qwen3vl"] = joint_study(meta, labels, ex, queries, clusters)
    best = report["pairs"]["siglip2_image + qwen3vl_text"]["fusion"]["z-score"]["alpha_per_fold"]
    report["missing_modality"] = missing_modality("siglip2_image", "qwen3vl_text", products, best)
    out = ROOT / "artifacts" / "metrics" / "cv_fusion.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
