"""Benchmark of the improvement wave against the Part 4 baseline.

Writes artifacts/metrics/improvements.json. Same split, seeds and exclusions
as Parts 2-4. Every weight is chosen on `train` queries; `test` numbers are
only read. Selection rules were fixed before measuring:

A. Text search. Candidates: clip_text (baseline), mclip_text, sbert_multilingual,
   fasttext, clip_text+fasttext, hybrid_rrf3, hybrid_rrf4, each with and without
   attribute re-ranking. Score = mean of four P@10: free queries (univers,
   sous-catégorie), product queries (sous-catégorie), queries cut to 2 words
   (sous-catégorie).

B. Combined search, two tasks on test image products:
   - category: query = image + its German title (as in fusion_benchmark)
   - attribute: query = image + a colour word the product does NOT have, chosen
     among colours of other products of the same category2_code; relevant =
     same category2_code AND that colour. Asked in German and in French.
   Score = mean of category P@10 (univers, sous-cat.) and attribute P@10 (de, fr).

C. Image coverage: test image products are hidden behind "virtual" embeddings
   built from train images only (text k-NN); P@10 with virtual vs real gallery.
   Then the full 1 428-product gallery as in the app: share of products without
   photo in the top 10 and P@10, with raw and with calibrated virtual scores.

Usage:
    python -m src.evaluation.improvements_benchmark
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluation.retrieval import masked_similarities, retrieval_metrics, top_k
from src.evaluation.text_benchmark import first_words, metrics_on, same_text_groups, text_meta
from src.evaluation.visual_benchmark import LABELS, git_state, visual_meta
from src.nlp.extract import load_text_embeddings
from src.recommendation.engine import Recommender
from src.recommendation.fusion import fuse
from src.recommendation.hybrid import (LEXICON, attribute_match, calibrate_virtual, fit_virtual_calibration,
                                       product_has, rerank_with_attributes, virtual_image_embeddings)

TEXT_CANDIDATES = ["clip_text", "mclip_text", "sbert_multilingual", "fasttext", "clip_text+fasttext",
                   "hybrid_rrf3", "hybrid_rrf4"]
COMBINED_TEXT = ["clip_text+fasttext", "hybrid_rrf3", "hybrid_rrf4"]
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]
ATTR_WEIGHTS = [0.0, 0.5, 1.0, 2.0, 4.0]
COLOURS = ["schwarz", "weiß", "rot", "rosa", "blau", "grün", "gold", "silber", "beige", "braun", "grau"]
FR = {"schwarz": "noir", "weiß": "blanc", "rot": "rouge", "rosa": "rose", "blau": "bleu", "grün": "vert",
      "gold": "doré", "silber": "argenté", "beige": "beige", "braun": "marron", "grau": "gris"}


def rerank_rows(S: np.ndarray, queries: list[str], texts: list[str], w: float) -> np.ndarray:
    if w == 0:
        return S
    return np.stack([rerank_with_attributes(S[i], attribute_match(q, texts), w) for i, q in enumerate(queries)])


def p_at_k_custom(S: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """Mean share of relevant items in each row's top k (relevant: bool matrix)."""
    idx = top_k(S, k)
    return float(np.take_along_axis(relevant, idx, axis=1).mean())


# ------------------------------------------------------------------------ A. text
def text_search(rec: Recommender, k: int, attr_w: float) -> dict:
    meta = text_meta()
    texts = meta.text_enriched.fillna("").tolist()
    groups = same_text_groups(meta.text_enriched.fillna(""))
    q = meta.is_query.to_numpy()
    qi = np.flatnonzero(q)
    excl = ~np.isfinite(masked_similarities(np.eye(len(texts), dtype=np.float32), groups))
    hm = pd.read_csv(ROOT / load_config()["nlp"]["queries_file"])
    out = {}
    for m in TEXT_CANDIDATES:
        prod = rec.text_scores_batch([texts[i] for i in qi], m)
        prod[excl[qi]] = -np.inf
        trunc = rec.text_scores_batch([first_words(texts[i]) for i in qi], m)
        trunc[np.arange(len(qi)), qi] = -np.inf
        free = rec.text_scores_batch(hm["query"].tolist(), m)
        for w in sorted({0.0, attr_w}):
            name = m if w == 0 else f"{m}+attributs"
            fr_ = rerank_rows(free, hm["query"].tolist(), texts, w)
            r = {"attr_weight": w}
            for lab in LABELS:
                y = meta[lab].to_numpy()
                exp = hm[f"expected_{lab.split('_')[0]}"].to_numpy()
                r[lab] = {
                    "products": metrics_on(prod, y, y[qi], k)["precision@k"],
                    "truncated": metrics_on(trunc, y, y[qi], k)["precision@k"],
                    "free": metrics_on(fr_, y, exp, k)["precision@k"],
                    "free_by_lang": {lg: metrics_on(fr_[hm.lang.eq(lg).to_numpy()], y, exp[hm.lang.eq(lg).to_numpy()], k)["precision@k"]
                                     for lg in ["de", "fr", "en"]}}
            r["score"] = float(np.mean([r[C1]["free"], r[C2]["free"], r[C2]["products"], r[C2]["truncated"]]))
            out[name] = r
            print(f"text {name:30s} score {r['score']:.3f}  free {r[C1]['free']:.3f}/{r[C2]['free']:.3f}  "
                  f"prod c2 {r[C2]['products']:.3f}  trunc c2 {r[C2]['truncated']:.3f}")
    return out


C1, C2 = LABELS


# ------------------------------------------------------------------------ B. combined
def attribute_queries(vmeta: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """One colour-change query per eligible image product."""
    txt = (vmeta.url_name.fillna("") + " " + vmeta.title_clean.fillna("")).tolist()
    has = {c: np.array([product_has(t, c) for t in txt]) for c in COLOURS}
    rows = []
    for i in range(len(vmeta)):
        if vmeta.img_shared_photo.iloc[i]:
            continue
        same = vmeta.category2_code.eq(vmeta.category2_code.iloc[i]).to_numpy().copy()
        same[i] = False
        options = [c for c in COLOURS if not has[c][i] and (has[c] & same).sum() >= 2]
        if options:
            rows.append({"pos": i, "colour": options[rng.integers(len(options))], "split": vmeta.split.iloc[i]})
    q = pd.DataFrame(rows)
    q["relevant"] = [has[c] & vmeta.category2_code.eq(vmeta.category2_code.iloc[p]).to_numpy()
                     for p, c in zip(q.pos, q.colour)]
    return q


def combined_search(rec: Recommender, k: int) -> tuple[dict, float]:
    vmeta = visual_meta()
    rows = rec.image_rows
    gal_texts = (rec.products.url_name.fillna("") + ", " + rec.products.title_clean.fillna("")).to_numpy()[rows].tolist()
    s_img = masked_similarities(rec.image_embeddings("clip_vit_b32"), vmeta.img_photo_group.to_numpy())
    enr_groups = same_text_groups(pd.Series(rec.products.text_enriched.fillna("").to_numpy()[rows]))
    excl = ~np.isfinite(s_img) | ~np.isfinite(masked_similarities(np.eye(len(rows), dtype=np.float32), enr_groups))
    cat_q = (vmeta.is_query | (vmeta.split.eq("train") & ~vmeta.img_shared_photo)).to_numpy() & ~vmeta.title_missing.to_numpy()
    split = vmeta.split.to_numpy()
    aq = attribute_queries(vmeta, np.random.default_rng(load_config()["seed"]))
    out, best_w_global = {}, 0.0
    for tm in COMBINED_TEXT:
        s_cat = rec.text_scores_batch(vmeta.title_clean.fillna("").tolist(), tm)[:, rows]
        s_attr = {lang: rec.text_scores_batch([c if lang == "de" else FR[c] for c in aq.colour], tm)[:, rows]
                  for lang in ["de", "fr"]}
        img_attr = s_img[aq.pos.to_numpy()]
        rel = np.stack(aq.relevant.to_numpy())
        grid = {}
        for a in ALPHAS:
            fc = fuse(np.where(excl, -np.inf, s_img), np.where(excl, -np.inf, s_cat), a)
            fc[excl] = -np.inf
            cat = {sp: {lab: retrieval_metrics(fc, vmeta[lab].to_numpy(), cat_q & (split == sp), k)["precision@k"]
                        for lab in LABELS} for sp in ["train", "test"]}
            for w in ATTR_WEIGHTS:
                attr = {}
                for lang in ["de", "fr"]:
                    fa = fuse(img_attr, s_attr[lang], a)
                    words = [c if lang == "de" else FR[c] for c in aq.colour]
                    fa = rerank_rows(fa, words, gal_texts, w)
                    attr[lang] = {sp: p_at_k_custom(fa[(aq.split == sp).to_numpy()], rel[(aq.split == sp).to_numpy()], k)
                                  for sp in ["train", "test"]}
                grid[(a, w)] = {"category": cat, "attribute": attr}
        def score(g, sp):
            return float(np.mean([g["category"][sp][C1], g["category"][sp][C2],
                                  g["attribute"]["de"][sp], g["attribute"]["fr"][sp]]))
        for with_attr in (False, True):
            keys = [kw for kw in grid if (kw[1] > 0) == with_attr]
            a_best, w_best = max(keys, key=lambda kw: score(grid[kw], "train"))
            g = grid[(a_best, w_best)]
            name = f"clip_vit_b32 + {tm}" + (" + attributs" if with_attr else "")
            out[name] = {"alpha": a_best, "attr_weight": w_best,
                         "test": {"category": g["category"]["test"],
                                  "attribute": {lg: g["attribute"][lg]["test"] for lg in ["de", "fr"]}},
                         "score": score(g, "test"), "train_score": score(g, "train")}
            if with_attr and tm == "hybrid_rrf4":
                best_w_global = w_best
            print(f"combined {name:45s} a={a_best} w={w_best} score {out[name]['score']:.3f}  "
                  f"cat {g['category']['test'][C1]:.3f}/{g['category']['test'][C2]:.3f}  "
                  f"attr de {g['attribute']['de']['test']:.3f} fr {g['attribute']['fr']['test']:.3f}")
    out["_attribute_queries"] = {"n_train": int((aq.split == "train").sum()), "n_test": int((aq.split == "test").sum()),
                                 "colours": aq.colour.value_counts().to_dict()}
    return out, best_w_global


# ------------------------------------------------------------------------ C. coverage
def coverage(rec: Recommender, k: int) -> dict:
    vmeta = visual_meta()
    rows = rec.image_rows
    img = rec.image_embeddings("clip_vit_b32")
    text = load_text_embeddings("fasttext", "text_enriched")
    test = vmeta.split.eq("test").to_numpy()
    train_rows = rows[~test]
    virt = img.copy()
    virt[test] = virtual_image_embeddings(text, img, rows, rows[test], k=5, allowed_rows=train_rows)
    q = vmeta.is_query.to_numpy()
    res = {}
    for name, gallery in (("real", img), ("virtual_for_test_items", virt)):
        S = img @ gallery.T
        S = np.where(np.isfinite(masked_similarities(img, vmeta.img_photo_group.to_numpy())), S, -np.inf)
        res[name] = {lab: retrieval_metrics(S, vmeta[lab].to_numpy(), q, k)["precision@k"] for lab in LABELS}
    # how well does a hidden item's virtual embedding stand in for its real one?
    res["virtual_vs_real_cos"] = float(np.mean(np.sum(virt[test] * img[test], axis=1)))
    # Full gallery as in the app (904 photos + 524 virtual), test queries.
    # Raw virtual scores vs scores calibrated on train products (quantile mapping).
    missing = rec.missing_rows
    # built from train photos only: a test query's own photo must not hide inside them
    virt_all = virtual_image_embeddings(text, img, rows, missing, k=5, allowed_rows=rows[~test])
    cal = fit_virtual_calibration(text, img, rows, rows[~test], k=5)
    qi = np.flatnonzero(q)
    labs = {lab: np.concatenate([vmeta[lab].to_numpy(), rec.products[lab].to_numpy()[missing]]) for lab in LABELS}
    for name, f in (("full_gallery_raw", lambda x: x), ("full_gallery_calibrated", lambda x: calibrate_virtual(x, cal))):
        S = np.concatenate([img[qi] @ img.T, f(img[qi] @ virt_all.T)], axis=1)
        S[np.arange(len(qi)), qi] = -np.inf
        top = top_k(S, k)
        res[name] = {lab: float((labs[lab][top] == vmeta[lab].to_numpy()[qi][:, None]).mean()) for lab in LABELS}
        res[name]["share_without_photo_in_top_k"] = float((top >= len(rows)).mean())
    res["gallery_share_without_photo"] = float(len(missing) / (len(rows) + len(missing)))
    res["n_products_reachable"] = {"before": int(len(rows)), "after": int(len(rec.products))}
    print("coverage", json.dumps(res))
    return res


def run() -> dict:
    state = git_state()  # snapshot before computing: files edited meanwhile must not count
    k = load_config()["evaluation"]["k"]
    rec = Recommender()
    comb, w = combined_search(rec, k)
    txt = text_search(rec, k, w if w > 0 else 1.0)
    cov = coverage(rec, k)
    best_text = max((m for m in txt), key=lambda m: txt[m]["score"])
    best_comb = max((m for m in comb if not m.startswith("_")), key=lambda m: comb[m]["score"])
    return {**state, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "protocol": {"k": k, "selection": "weights chosen on train queries; methods ranked by the "
                         "pre-registered test score described in the module docstring",
                         "text_score": "mean P@10 of free queries (univers, sous-cat.), product queries "
                                       "(sous-cat.), 2-word queries (sous-cat.)",
                         "combined_score": "mean P@10 of category task (univers, sous-cat.) and colour "
                                           "task (de, fr)"},
            "text": txt, "combined": comb, "coverage": cov,
            "best": {"text": best_text, "combined": best_comb}}


def main() -> None:
    report = run()
    out = ROOT / "artifacts" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "improvements.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("best:", report["best"])


if __name__ == "__main__":
    main()
