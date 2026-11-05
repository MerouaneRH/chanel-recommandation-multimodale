"""Choose and evaluate the image/text weighting of the combined search.

Combined queries are simulated from catalogue products that have an image:
the query image is the product photo; two kinds of query text are tested:
- `title`  : the product's cleaned German title (material and colour,
             e.g. "kalbsleder, schwarz"), an attribute a user could type
- `name2`  : the first two words of its enriched text (start of the product name)

Gallery: the 904 products with an image. A query never retrieves itself, a
product with the same photo, or a product with the identical enriched text.

alpha (image weight) is chosen on queries from the `train` split and the
chosen value is then reported on `test` queries, so the platform default is
not tuned on the numbers it is judged by. For the fine-tuned ResNet50 the
train images were seen during fine-tuning, so its tuning is only indicative.

Also evaluates the text-only fusion clip_text+fasttext (fixed weight 0.5,
chosen before measuring) on test product queries and the hand-written queries.

Usage:
    python -m src.evaluation.fusion_benchmark
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.evaluation.retrieval import masked_similarities, retrieval_metrics
from src.evaluation.text_benchmark import first_words, metrics_on, same_text_groups, text_meta
from src.evaluation.visual_benchmark import LABELS, git_state, visual_meta
from src.recommendation.engine import TEXT_FUSIONS, Recommender
from src.recommendation.fusion import fuse

COMBOS = [("clip_vit_b32", "clip_text"), ("clip_vit_b32", "clip_text+fasttext"),
          ("resnet50_ft", "fasttext")]


def text_query_matrix(rec: Recommender, method: str, texts: list[str]) -> np.ndarray:
    """(n_queries, 1428) text scores; fused methods standardise each part per query."""
    if method in TEXT_FUSIONS:
        a, b, w = TEXT_FUSIONS[method]
        return fuse(text_query_matrix(rec, a, texts), text_query_matrix(rec, b, texts), w, "zscore")
    enc = rec._text_encoder(method)
    from src.evaluation.retrieval import cosine_matrix
    return cosine_matrix(enc.encode(texts), rec.text_embeddings(method))


def run() -> dict:
    cfg = load_config()
    k, grid = cfg["evaluation"]["k"], cfg["platform"]["alpha_grid"]
    rec = Recommender()
    vmeta = visual_meta()                                   # 904 image products, embedding order
    rows = rec.image_rows
    enriched = rec.products.text_enriched.fillna("").to_numpy()[rows]
    groups_text = same_text_groups(pd.Series(enriched))
    base_queries = vmeta.is_query.to_numpy() | (vmeta.split.eq("train") & ~vmeta.img_shared_photo).to_numpy()
    base_queries &= ~vmeta.title_missing.to_numpy()
    split = vmeta.split.to_numpy()
    q_texts = {"title": vmeta.title_clean.fillna("").tolist(),
               "name2": [first_words(t) for t in enriched]}
    # Stricter check for `title` queries: 455 of the 904 products share their exact
    # title with another product, which the text side then finds trivially.
    title_twins = same_text_groups(vmeta.title_clean.fillna(""))
    strict_groups = np.where(pd.Series(title_twins).notna(), title_twins, groups_text)

    results = {}
    for im_m, tx_m in COMBOS:
        s_img = masked_similarities(rec.image_embeddings(im_m), vmeta.img_photo_group.to_numpy())
        for tkind, texts in q_texts.items():
            s_txt = text_query_matrix(rec, tx_m, texts)[:, rows]
            # exclusions from both sides: self, same photo, identical enriched text
            excl = ~np.isfinite(s_img) | ~np.isfinite(masked_similarities(np.eye(len(rows), dtype=np.float32), groups_text))
            for norm in (["zscore", "raw"] if (im_m, tx_m) == COMBOS[0] else ["zscore"]):
                fused_by_alpha = {}
                for a in grid:
                    f = fuse(np.where(excl, -np.inf, s_img), np.where(excl, -np.inf, s_txt), a, norm)
                    f[excl] = -np.inf
                    fused_by_alpha[a] = f
                curve = {}
                for split_name in ("train", "test"):
                    qmask = base_queries & (split == split_name)
                    curve[split_name] = {
                        lab: [retrieval_metrics(fused_by_alpha[a], vmeta[lab].to_numpy(), qmask, k)["precision@k"]
                              for a in grid] for lab in LABELS}
                # alpha chosen on train, mean of the two labels' P@10
                train_score = np.mean([curve["train"][lab] for lab in LABELS], axis=0)
                best = float(grid[int(np.argmax(train_score))])
                bi = grid.index(best)
                results[f"{im_m}|{tx_m}|{tkind}|{norm}"] = {
                    "image_method": im_m, "text_method": tx_m, "query_text": tkind, "norm": norm,
                    "alpha_grid": grid, "curves": curve, "alpha_chosen_on_train": best,
                    "test_at_chosen": {lab: curve["test"][lab][bi] for lab in LABELS},
                    "test_image_only": {lab: curve["test"][lab][grid.index(1.0)] for lab in LABELS},
                    "test_text_only": {lab: curve["test"][lab][grid.index(0.0)] for lab in LABELS},
                    "n_train_queries": int((base_queries & (split == "train")).sum()),
                    "n_test_queries": int((base_queries & (split == "test")).sum()),
                }
                if tkind == "title" and norm == "zscore":
                    # same alpha, but products with the query's exact title are excluded too
                    ex2 = ~np.isfinite(s_img) | ~np.isfinite(masked_similarities(
                        np.eye(len(rows), dtype=np.float32), np.asarray(strict_groups, dtype=object)))
                    qmask = base_queries & (split == "test")
                    strict = {}
                    for name, a in (("at_chosen", best), ("image_only", 1.0), ("text_only", 0.0)):
                        f = fuse(np.where(ex2, -np.inf, s_img), np.where(ex2, -np.inf, s_txt), a, norm)
                        f[ex2] = -np.inf
                        strict[name] = {lab: retrieval_metrics(f, vmeta[lab].to_numpy(), qmask, k)["precision@k"]
                                        for lab in LABELS}
                    results[f"{im_m}|{tx_m}|{tkind}|{norm}"]["test_strict_title_twins"] = strict
                r = results[f"{im_m}|{tx_m}|{tkind}|{norm}"]
                print(f"{im_m:13s} {tx_m:19s} {tkind:5s} {norm:6s} alpha*={best:.1f} "
                      f"test cat1 {r['test_at_chosen']['category1_code']:.3f} "
                      f"(img {r['test_image_only']['category1_code']:.3f}, txt {r['test_text_only']['category1_code']:.3f}) "
                      f"cat2 {r['test_at_chosen']['category2_code']:.3f} "
                      f"(img {r['test_image_only']['category2_code']:.3f}, txt {r['test_text_only']['category2_code']:.3f})")

    # text-only fusion vs its parts (all 1 428 products, as in Part 3)
    tmeta = text_meta()
    texts = tmeta.text_enriched.fillna("")
    groups = same_text_groups(texts)
    q = tmeta.is_query.to_numpy()
    handmade = pd.read_csv(ROOT / cfg["nlp"]["queries_file"])
    text_fusion = {}
    for m in ["clip_text", "fasttext", "clip_text+fasttext"]:
        prod = text_query_matrix(rec, m, texts.tolist())
        prod = np.where(np.isfinite(masked_similarities(np.eye(len(texts), dtype=np.float32), groups)), prod, -np.inf)
        prod[np.arange(len(texts)), np.arange(len(texts))] = -np.inf
        hm = text_query_matrix(rec, m, handmade["query"].tolist())
        tr = text_query_matrix(rec, m, [first_words(t) for t in texts[q]])
        tr[np.arange(q.sum()), np.flatnonzero(q)] = -np.inf
        text_fusion[m] = {}
        for lab in LABELS:
            y = tmeta[lab].to_numpy()
            text_fusion[m][lab] = {
                "products": retrieval_metrics(prod, y, q, k)["precision@k"],
                "truncated": metrics_on(tr, y, y[q], k)["precision@k"],
                "handmade": metrics_on(hm, y, handmade[f"expected_{lab.split('_')[0]}"].to_numpy(), k)["precision@k"],
                "handmade_by_lang": {lang: metrics_on(hm[handmade.lang.eq(lang).to_numpy()], y,
                                                      handmade.loc[handmade.lang.eq(lang), f"expected_{lab.split('_')[0]}"].to_numpy(), k)["precision@k"]
                                     for lang in handmade.lang.unique()}}
        print(m, {lab: {kk: round(v, 3) for kk, v in d.items() if kk != "handmade_by_lang"} for lab, d in text_fusion[m].items()})

    return {**git_state(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "protocol": {"k": k, "gallery": "904 products with an image",
                         "alpha": "image weight; chosen on train queries (mean P@10 of both labels), reported on test",
                         "exclusions": "self, same photo, identical enriched text",
                         "strict_title_twins": "title queries only: products with the identical title are excluded too",
                         "query_texts": {"title": "cleaned German title of the query product",
                                         "name2": "first two words of its enriched text"}},
            "combined": results, "text_fusion": text_fusion}


def main() -> None:
    report = run()
    out = ROOT / "artifacts" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fusion.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
