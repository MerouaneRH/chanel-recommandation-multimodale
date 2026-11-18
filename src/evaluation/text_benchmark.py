"""Compare all text descriptors and write artifacts/metrics/text.json.

For each method x text variant (decision D2), and both labels (D1):
- retrieval from product texts: Precision@10, mAP@10, random baseline
- robustness (S p.4): the same metrics on short titles, on ambiguous titles
  (one exact title used in several category1_code), and with queries cut to
  their first two words
- hand-written free-text queries (data/queries/text_queries.csv: German,
  French, English): Precision@10 against the expected category
- class structure on test products: intra/inter cosine, silhouette
- cost: dimension, encoding time per text, latency of one free-text query
- a variant where identical texts are allowed as results (only the query is excluded)

Protocol:
- queries = `test` split products with a non-empty title (same queries for
  both variants, so the variants are comparable)
- gallery = all 1 428 products; a query never retrieves itself nor a product
  with exactly the same text (identical texts get identical vectors, which
  would reward every method equally and hide the differences)
- relevant = same label as the query (proxy, no human judgements)

Usage:
    python -m src.evaluation.text_benchmark
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, path
from src.evaluation.retrieval import (class_separation, cosine_matrix, masked_similarities,
                                      retrieval_metrics, top_k)
from src.evaluation.split import load_split
from src.evaluation.visual_benchmark import LABELS, git_state
from src.nlp.encoders import ALL_TEXT_METHODS, SPARSE, load_encoder
from src.nlp.extract import load_text_embeddings, variant_dir


def text_meta() -> pd.DataFrame:
    cfg = load_config()
    meta = pd.read_parquet(path("products"))
    meta["split"] = meta.product_code.map(load_split())
    meta["is_query"] = meta.split.eq("test") & ~meta.title_missing
    meta["is_short"] = meta.title_n_words <= cfg["nlp"]["short_title_words"]
    # ambiguous: the exact same title is used in several category2_code
    # (e.g. "18 karat gelbgold, diamanten" for rings, earrings and necklaces);
    # no title is shared across category1_code
    n_cat = meta[~meta.title_missing].groupby("title_clean").category2_code.nunique()
    meta["is_ambiguous"] = meta.title_clean.map(n_cat).fillna(0).gt(1)
    return meta


def same_text_groups(texts: pd.Series) -> np.ndarray:
    """Group id for texts used by more than one product, else None."""
    dup = texts.ne("") & texts.duplicated(keep=False)
    return np.where(dup.to_numpy(), texts.to_numpy(dtype=object), None)


def first_words(text: str, n: int = 2) -> str:
    return " ".join(text.replace(",", " ").split()[:n])


def query_sim(enc, queries: list[str], gallery) -> np.ndarray:
    return cosine_matrix(enc.encode(queries), gallery)


def metrics_on(sim_rows: np.ndarray, gallery_labels: np.ndarray, query_labels: np.ndarray, k: int) -> dict:
    """P@k / mAP@k for external queries (rows) against the gallery."""
    idx = top_k(sim_rows, k)
    rel = gallery_labels[idx] == query_labels[:, None]
    n_rel = (gallery_labels[None, :] == query_labels[:, None]).sum(1)
    prec_i = np.cumsum(rel, 1) / np.arange(1, k + 1)
    ap = (prec_i * rel).sum(1) / np.maximum(np.minimum(n_rel, k), 1)
    return {"precision@k": float(rel.mean()), "map@k": float(ap.mean()), "n_queries": int(len(idx))}


def run() -> dict:
    state = git_state()  # snapshot before computing: files edited meanwhile must not count
    cfg = load_config()
    k = cfg["evaluation"]["k"]
    meta = text_meta()
    q = meta.is_query.to_numpy()
    test = meta.split.eq("test").to_numpy() & ~meta.title_missing.to_numpy()
    handmade = pd.read_csv(ROOT / cfg["nlp"]["queries_file"])
    results = {}
    for variant in cfg["nlp"]["variants"]:
        texts = meta[variant].fillna("")
        groups = same_text_groups(texts)
        for m in ALL_TEXT_METHODS:
            emb = load_text_embeddings(m, variant)
            info = json.loads((variant_dir(variant) / f"{m}.json").read_text())
            sim = masked_similarities(emb, groups)
            enc = load_encoder(m, variant_dir(variant))
            r = {"family": info["family"], "dim": info["dim"], "ms_per_text": info["ms_per_text"],
                 "fit_seconds": info["fit_seconds"]}
            # truncated queries: first two words of each query text, scored against the gallery
            qi = np.flatnonzero(q)
            trunc_sim = query_sim(enc, [first_words(t) for t in texts.iloc[qi]], emb)
            trunc_sim[np.arange(len(qi)), qi] = -np.inf          # never the query itself
            for row, i in enumerate(qi):
                if groups[i] is not None:
                    trunc_sim[row, groups == groups[i]] = -np.inf
            # hand-written queries
            hm_sim = query_sim(enc, handmade["query"].tolist(), emb)
            # latency as in the platform: one query at a time (encode + score + top k)
            t0 = time.perf_counter()
            for text in handmade["query"]:
                top_k(query_sim(enc, [text], emb), k)
            r["query_ms"] = round(1000 * (time.perf_counter() - t0) / len(handmade), 3)
            sim_dup = masked_similarities(emb)  # only the query itself excluded
            for lab in LABELS:
                y = meta[lab].to_numpy()
                r[lab] = {
                    **retrieval_metrics(sim, y, q, k),
                    "with_duplicates": retrieval_metrics(sim_dup, y, q, k),
                    "short": retrieval_metrics(sim, y, q & meta.is_short.to_numpy(), k),
                    "long": retrieval_metrics(sim, y, q & ~meta.is_short.to_numpy(), k),
                    "ambiguous": retrieval_metrics(sim, y, q & meta.is_ambiguous.to_numpy(), k),
                    "truncated": metrics_on(trunc_sim, y, y[qi], k),
                    "handmade": metrics_on(hm_sim, y, handmade[f"expected_{lab.split('_')[0]}"].to_numpy(), k),
                    "handmade_by_lang": {
                        lang: metrics_on(hm_sim[handmade.lang.eq(lang).to_numpy()], y,
                                         handmade.loc[handmade.lang.eq(lang), f"expected_{lab.split('_')[0]}"].to_numpy(), k)
                        for lang in handmade.lang.unique()},
                    **class_separation(emb[test], meta.loc[test, lab].to_numpy()),
                }
            results[f"{m}|{variant}"] = {"method": m, "variant": variant, **r}
            print(f"{variant:14s} {m:20s} P@10 cat1 {r['category1_code']['precision@k']:.3f} "
                  f"cat2 {r['category2_code']['precision@k']:.3f} "
                  f"handmade cat1 {r['category1_code']['handmade']['precision@k']:.3f}")
    return {**state, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "protocol": {"k": k, "n_gallery": int(len(meta)), "n_queries": int(q.sum()),
                         "n_short_queries": int((q & meta.is_short).sum()),
                         "n_ambiguous_queries": int((q & meta.is_ambiguous).sum()),
                         "n_handmade_queries": int(len(handmade)),
                         "queries": "test split, non-empty title; same for both variants",
                         "exclusions": "the query itself and products with the identical text "
                                       "(with_duplicates: the query itself only)",
                         "fitting": "sparse and FastText models are fitted without labels on the "
                                    "texts of all products, test queries included (transductive)",
                         "relevance": "same label as the query",
                         "class_structure": "test products with a non-empty title"},
            "methods": results}


def to_frame(report: dict, label: str, variant: str | None = None) -> pd.DataFrame:
    rows = []
    for key, r in report["methods"].items():
        if variant and r["variant"] != variant:
            continue
        x = r[label]
        rows.append({"méthode": r["method"], "variante": r["variant"], "famille": r["family"],
                     "dim": r["dim"], "P@10": x["precision@k"], "mAP@10": x["map@k"],
                     "hasard P@10": x["random_precision"],
                     "P@10 avec doublons": x["with_duplicates"]["precision@k"],
                     "P@10 courts": x["short"]["precision@k"], "P@10 longs": x["long"]["precision@k"],
                     "P@10 ambigus": x["ambiguous"]["precision@k"],
                     "P@10 tronqués": x["truncated"]["precision@k"],
                     "P@10 requêtes libres": x["handmade"]["precision@k"],
                     "cos intra": x["intra_cos"], "cos inter": x["inter_cos"],
                     "écart": x["gap"], "silhouette": x["silhouette"],
                     "ms/texte": r["ms_per_text"], "ms/requête": r["query_ms"]})
    f = pd.DataFrame(rows)
    return f.set_index("méthode") if variant else f.set_index(["méthode", "variante"])


def main() -> None:
    report = run()
    out = ROOT / "artifacts" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "text.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
