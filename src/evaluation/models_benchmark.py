"""Wave 3 benchmark: recent models vs the current best (artifacts/metrics/models.json).

Same split, seeds, exclusions and pre-registered scores as improvements_benchmark;
weights (alpha, attribute weight) chosen on train queries, test numbers only read.
The candidate list below was fixed before measuring.

A. Image search (photo -> photos, 904 gallery): clip_vit_b32 (current), resnet50_ft,
   siglip2_image, dinov2_image, qwen3vl_image, and their RRF ensemble.
   Score = mean(P@10 univers, P@10 sous-cat., strict P@10 sous-cat.).
B. Text search: current best hybrid_rrf4+attributs, qwen3_text, siglip2_text,
   qwen3vl_text, qwen3vl_product (text -> joint photo+text documents), hybrid_v3
   = RRF(tfidf_char, fasttext, qwen3_text, qwen3vl_product) with/without
   attributes, and Qwen3 cross-encoder re-ranking of the best two.
   Score = same four P@10 as wave 2.
C. Combined search (photo + text): current best (from improvements.json, same
   protocol and queries), qwen3vl_joint (one query vector for photo + text) with
   and without attributes, siglip2 image + hybrid_v3 text fusion with attributes.
   Score = same four P@10 as wave 2.

Query embeddings of the expensive models are cached in artifacts/modern/cache/.

Usage:
    python -m src.evaluation.models_benchmark
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data.images import load_rgb
from src.evaluation.improvements_benchmark import (ALPHAS, ATTR_WEIGHTS, FR, attribute_queries,
                                                   p_at_k_custom, rerank_rows)
from src.evaluation.retrieval import cosine_matrix, masked_similarities, retrieval_metrics
from src.evaluation.text_benchmark import first_words, metrics_on, same_text_groups, text_meta
from src.evaluation.visual_benchmark import LABELS, git_state, visual_meta
from src.modern.encoders import Qwen3Text, Qwen3VL, SigLIP2
from src.modern.extract import load_modern, out_dir
from src.modern.reranker import Qwen3Reranker, rerank
from src.recommendation.engine import Recommender
from src.recommendation.fusion import fuse
from src.recommendation.hybrid import rrf
from src.vision.extract import load_embeddings

C1, C2 = LABELS


def product_line(df: pd.DataFrame) -> np.ndarray:
    """Finer relevance proxy than the category: the first two words of the product
    name ('coco crush', 'boy friend', 'quadratische sonnenbrille')."""
    return df.url_name.fillna("").str.split().str[:2].str.join(" ").to_numpy()


def per_query_p10(S: np.ndarray, labels: np.ndarray, query_labels: np.ndarray, k: int) -> np.ndarray:
    idx = np.argsort(-S, axis=1)[:, :k]
    return (labels[idx] == query_labels[:, None]).mean(1)


def gain_ci(new: np.ndarray, base: np.ndarray, n: int = 2000) -> dict:
    """Paired bootstrap 95 % interval of the mean per-query gain."""
    d = new - base
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"gain": float(d.mean()), "ci95": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}


CACHE_VERSION = 2   # bump when query preparation changes


def cached(name: str, parts: list, fn) -> np.ndarray:
    """Cache keyed on the inputs AND everything that shapes the output: model ids,
    prompts, re-ranker settings and a cache version. Written atomically."""
    from src.modern import encoders, reranker
    context = [CACHE_VERSION, load_config()["modern"], encoders.QWEN3_QUERY_PROMPT,
               encoders.QWEN3VL_QUERY_PROMPT, reranker.INSTRUCTION]
    key = hashlib.sha256(json.dumps([name, context] + [str(p) for p in parts], default=str).encode()).hexdigest()[:16]
    f = out_dir() / "cache" / f"{name}_{key}.npy"
    f.parent.mkdir(exist_ok=True)
    if f.exists():
        return np.load(f)
    X = fn()
    tmp = f.with_suffix(".tmp.npy")
    np.save(tmp, X)
    os.replace(tmp, f)
    return X


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------------ A. image
def image_search(k: int) -> dict:
    vm = visual_meta()
    groups = vm.img_photo_group.to_numpy()
    q, strict = vm.is_query.to_numpy(), vm.is_query.to_numpy() & ~vm.has_near_twin.to_numpy()
    q_train = (vm.split.eq("train") & ~vm.img_shared_photo).to_numpy()
    strict_train = q_train & ~vm.has_near_twin.to_numpy()
    embs = {"clip_vit_b32": load_embeddings("clip_vit_b32"), "resnet50_ft": load_embeddings("resnet50_ft"),
            "siglip2_image": load_modern("siglip2_image"), "dinov2_image": load_modern("dinov2_image"),
            "qwen3vl_image": load_modern("qwen3vl_image")}
    sims = {m: masked_similarities(e, groups) for m, e in embs.items()}
    sims["ensemble_rrf"] = rrf([sims[m] for m in ("clip_vit_b32", "siglip2_image", "dinov2_image", "qwen3vl_image")])
    out = {}
    qi = np.flatnonzero(q)
    labs = {C1: vm[C1].to_numpy(), C2: vm[C2].to_numpy(), "line": product_line(vm)}
    base = {lab: per_query_p10(sims["clip_vit_b32"][qi], y, y[qi], k) for lab, y in labs.items()}
    for m, S in sims.items():
        r = {lab: retrieval_metrics(S, vm[lab].to_numpy(), q, k)["precision@k"] for lab in LABELS}
        r["line"] = float(per_query_p10(S[qi], labs["line"], labs["line"][qi], k).mean())
        r["vs_clip"] = {lab: gain_ci(per_query_p10(S[qi], y, y[qi], k), base[lab]) for lab, y in labs.items()}
        r["strict_" + C2] = retrieval_metrics(S, vm[C2].to_numpy(), strict, k)["precision@k"]
        r["score"] = float(np.mean([r[C1], r[C2], r["strict_" + C2]]))
        # selection score on train queries (resnet50_ft has seen the train images: excluded)
        r["train_score"] = float(np.mean([retrieval_metrics(S, vm[C1].to_numpy(), q_train, k)["precision@k"],
                                          retrieval_metrics(S, vm[C2].to_numpy(), q_train, k)["precision@k"],
                                          retrieval_metrics(S, vm[C2].to_numpy(), strict_train, k)["precision@k"]]))
        out[m] = r
        print(f"image {m:16s} score {r['score']:.3f}  P@10 {r[C1]:.3f}/{r[C2]:.3f}  strict {r['strict_' + C2]:.3f}", flush=True)
    return out


# ------------------------------------------------------------------------ B. text
def text_search(rec: Recommender, k: int, attr_w: float) -> dict:
    meta = text_meta()
    texts = meta.text_enriched.fillna("").tolist()
    excl = ~np.isfinite(masked_similarities(np.eye(len(texts), dtype=np.float32),
                                            same_text_groups(meta.text_enriched.fillna(""))))
    qi = np.flatnonzero(meta.is_query.to_numpy())
    hm = pd.read_csv(ROOT / load_config()["nlp"]["queries_file"])
    sets = {"products": [texts[i] for i in qi], "truncated": [first_words(texts[i]) for i in qi],
            "free": hm["query"].tolist()}
    q3, qvl, sig = Qwen3Text(), Qwen3VL(), SigLIP2()
    docs = {"qwen3_text": load_modern("qwen3_text"), "siglip2_text": load_modern("siglip2_text"),
            "qwen3vl_text": load_modern("qwen3vl_text"), "qwen3vl_product": load_modern("qwen3vl_product")}
    S = {}
    for sname, queries in sets.items():
        Q3 = cached("q3_text", queries, lambda: q3.encode_queries(queries))
        QVL = cached("qvl_text", queries, lambda: qvl.encode_queries(queries))
        QS = cached("sig_text", queries, lambda: sig.encode_texts(queries))
        S[sname] = {"hybrid_rrf4": rec.text_scores_batch(queries, "hybrid_rrf4"),
                    "qwen3_text": cosine_matrix(Q3, docs["qwen3_text"]),
                    "siglip2_text": cosine_matrix(QS, docs["siglip2_text"]),
                    "qwen3vl_text": cosine_matrix(QVL, docs["qwen3vl_text"]),
                    "qwen3vl_product": cosine_matrix(QVL, docs["qwen3vl_product"])}
        S[sname]["hybrid_v3"] = rrf([rec.text_scores_batch(queries, "tfidf_char"),
                                     rec.text_scores_batch(queries, "fasttext"),
                                     S[sname]["qwen3_text"], S[sname]["qwen3vl_product"]])
        for m in list(S[sname]):
            M = S[sname][m]
            if sname == "products":
                M[excl[qi]] = -np.inf
            elif sname == "truncated":
                M[np.arange(len(qi)), qi] = -np.inf
        for m in ("hybrid_rrf4", "hybrid_v3"):
            # as in wave 2, attribute re-ranking applies to free queries only (a product query
            # would otherwise get a bonus from its own colour and material words)
            S[sname][m + "+attributs"] = (rerank_rows(S[sname][m], queries, rec.attribute_texts, attr_w)
                                          if sname == "free" else S[sname][m])
    reranker = Qwen3Reranker()
    for m in ("hybrid_rrf4+attributs", "hybrid_v3+attributs"):
        for sname, queries in sets.items():
            S[sname][m + "+rerank"] = cached(f"rerank_{m}_{sname}", queries + [digest(S[sname][m]), attr_w], lambda: np.stack([
                rerank(S[sname][m][i], qtext, texts, reranker) for i, qtext in enumerate(queries)]))
    out = {}
    line = product_line(meta)
    base_rows = {lab: per_query_p10(S["products"]["hybrid_rrf4+attributs"], y, y[qi], k)
                 for lab, y in ((C2, meta[C2].to_numpy()), ("line", line))}
    for m in S["free"]:
        r = {"line_products": float(per_query_p10(S["products"][m], line, line[qi], k).mean()),
             "vs_current_products": {lab: gain_ci(per_query_p10(S["products"][m], y, y[qi], k), base_rows[lab])
                                     for lab, y in ((C2, meta[C2].to_numpy()), ("line", line))}}
        for lab in LABELS:
            y = meta[lab].to_numpy()
            exp = hm[f"expected_{lab.split('_')[0]}"].to_numpy()
            r[lab] = {"products": metrics_on(S["products"][m], y, y[qi], k)["precision@k"],
                      "truncated": metrics_on(S["truncated"][m], y, y[qi], k)["precision@k"],
                      "free": metrics_on(S["free"][m], y, exp, k)["precision@k"],
                      "free_by_lang": {lg: metrics_on(S["free"][m][hm.lang.eq(lg).to_numpy()], y,
                                                      exp[hm.lang.eq(lg).to_numpy()], k)["precision@k"]
                                       for lg in ("de", "fr", "en")}}
        r["score"] = float(np.mean([r[C1]["free"], r[C2]["free"], r[C2]["products"], r[C2]["truncated"]]))
        out[m] = r
        print(f"text {m:32s} score {r['score']:.3f}  free {r[C1]['free']:.3f}/{r[C2]['free']:.3f}  "
              f"prod {r[C2]['products']:.3f}  trunc {r[C2]['truncated']:.3f}", flush=True)
    return out


# ------------------------------------------------------------------------ C. combined
def combined_search(rec: Recommender, k: int) -> dict:
    vm = visual_meta()
    rows = rec.image_rows
    gal_texts = [rec.attribute_texts[r] for r in rows]
    s_img_clip = masked_similarities(load_embeddings("clip_vit_b32"), vm.img_photo_group.to_numpy())
    enr = same_text_groups(pd.Series(rec.products.text_enriched.fillna("").to_numpy()[rows]))
    excl = ~np.isfinite(s_img_clip) | ~np.isfinite(masked_similarities(np.eye(len(rows), dtype=np.float32), enr))
    cat_q = (vm.is_query | (vm.split.eq("train") & ~vm.img_shared_photo)).to_numpy() & ~vm.title_missing.to_numpy()
    split = vm.split.to_numpy()
    aq = attribute_queries(vm, np.random.default_rng(load_config()["seed"]))
    rel = np.stack(aq.relevant.to_numpy())
    images = [load_rgb(f) for f in vm.image_path]
    titles = vm.title_clean.fillna("").tolist()
    words = {"de": aq.colour.tolist(), "fr": [FR[c] for c in aq.colour]}
    qvl = Qwen3VL()
    prod = load_modern("qwen3vl_product")[rows]
    sig_img = load_modern("siglip2_image")

    def score(cat, attr, sp):
        return float(np.mean([cat[sp][C1], cat[sp][C2], attr["de"][sp], attr["fr"][sp]]))

    def evaluate(cat_scores, attr_scores, w):
        cat = {sp: {lab: retrieval_metrics(cat_scores, vm[lab].to_numpy(), cat_q & (split == sp), k)["precision@k"]
                    for lab in LABELS} for sp in ("train", "test")}
        attr = {lang: {sp: p_at_k_custom(rerank_rows(attr_scores[lang], words[lang], gal_texts, w)[(aq.split == sp).to_numpy()],
                                         rel[(aq.split == sp).to_numpy()], k) for sp in ("train", "test")}
                for lang in ("de", "fr")}
        return cat, attr

    out = {}
    # qwen3vl_joint: one query vector for photo + text, compared with joint product documents
    Qc = cached("qvl_joint_cat", list(vm.image_path) + titles,
                lambda: qvl.encode_queries([{"image": im, "text": t} for im, t in zip(images, titles)]))
    Sc = np.where(excl, -np.inf, cosine_matrix(Qc, prod))
    Sa = {lang: np.where(excl[aq.pos.to_numpy()], -np.inf, cosine_matrix(cached(
        f"qvl_joint_attr_{lang}", [f"{p}|{w}" for p, w in zip(aq.pos, words[lang])],
        lambda lang=lang: qvl.encode_queries([{"image": images[p], "text": w} for p, w in zip(aq.pos, words[lang])])), prod))
          for lang in ("de", "fr")}
    for with_attr in (False, True):
        grid = {w: evaluate(Sc, Sa, w) for w in (ATTR_WEIGHTS[1:] if with_attr else [0.0])}
        w_best = max(grid, key=lambda w: score(*grid[w], "train"))
        cat, attr = grid[w_best]
        name = "qwen3vl_joint" + (" + attributs" if with_attr else "")
        out[name] = {"alpha": None, "attr_weight": w_best, "score": score(cat, attr, "test"),
                     "train_score": score(cat, attr, "train"),
                     "test": {"category": cat["test"], "attribute": {lg: attr[lg]["test"] for lg in ("de", "fr")}}}
    # siglip2 image + hybrid_v3 text, score fusion as in wave 2
    q3 = Qwen3Text()
    def hv3(queries, tag):
        Q3 = cached("q3_text", queries, lambda: q3.encode_queries(queries))
        QVL = cached(f"qvl_text_{tag}", queries, lambda: qvl.encode_queries(queries))
        return rrf([rec.text_scores_batch(queries, "tfidf_char"), rec.text_scores_batch(queries, "fasttext"),
                    cosine_matrix(Q3, load_modern("qwen3_text")), cosine_matrix(QVL, load_modern("qwen3vl_product"))])[:, rows]
    s_img = masked_similarities(sig_img, vm.img_photo_group.to_numpy())
    t_cat = hv3(titles, "titles")
    t_attr = {lang: hv3(words[lang], f"attr_{lang}") for lang in ("de", "fr")}
    best = None
    for a in ALPHAS:
        fc = fuse(np.where(excl, -np.inf, s_img), np.where(excl, -np.inf, t_cat), a)
        fc[excl] = -np.inf
        fa = {lang: fuse(s_img[aq.pos.to_numpy()], t_attr[lang], a) for lang in ("de", "fr")}
        for w in ATTR_WEIGHTS[1:]:
            cat, attr = evaluate(fc, fa, w)
            if best is None or score(cat, attr, "train") > best[0]:
                best = (score(cat, attr, "train"), a, w, cat, attr)
    _, a, w, cat, attr = best
    out["siglip2_image + hybrid_v3 + attributs"] = {"alpha": a, "attr_weight": w, "score": score(cat, attr, "test"),
                                                    "train_score": score(cat, attr, "train"),
                                                    "test": {"category": cat["test"],
                                                             "attribute": {lg: attr[lg]["test"] for lg in ("de", "fr")}}}
    base = json.loads((ROOT / "artifacts/metrics/improvements.json").read_text())
    b = base["combined"][base["best"]["combined"]]
    out["current: " + base["best"]["combined"]] = {**b, "source": f"improvements.json @ {base['git_sha'][:7]}"}
    for name, r in out.items():
        print(f"combined {name:45s} score {r['score']:.3f}", flush=True)
    return out


def run() -> dict:
    state = git_state()  # snapshot before computing: files edited meanwhile must not count
    k = load_config()["evaluation"]["k"]
    rec = Recommender()
    img = image_search(k)
    comb = combined_search(rec, k)
    txt = text_search(rec, k, rec.attr_weight)
    # image and combined winners are chosen on train queries; text on test (the free
    # queries have no train split), which the report states
    best = {"image": max((m for m in img if m != "resnet50_ft"), key=lambda m: img[m]["train_score"]),
            "text": max(txt, key=lambda m: txt[m]["score"]),
            "combined": max(comb, key=lambda m: comb[m].get("train_score", -1))}
    return {**state, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "protocol": {"k": k, "same_as": "improvements_benchmark (split, exclusions, queries, scores)",
                         "image_score": "mean of P@10 univers, P@10 sous-cat., strict P@10 sous-cat.",
                         "selection": "image and combined: best train score; text: best test score "
                                      "(free queries have no train split)"},
            "image": img, "text": txt, "combined": comb, "best": best}


def main() -> None:
    report = run()
    (ROOT / "artifacts" / "metrics" / "models.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("best:", report["best"])


if __name__ == "__main__":
    main()
