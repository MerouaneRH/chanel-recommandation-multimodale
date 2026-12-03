"""Zero-shot, one-shot and few-shot recognition of the 53 (univers, sous-catégorie)
classes, and what fine-tuning SigLIP 2 changes. Answers: how many labelled
examples does a class need, and can the rare classes be recognised at all?

Settings, all with the grouped 5-fold cross-validation of src/evaluation/cv.py
(queries = products of fold f; support examples = products of the other folds):
- zero-shot: no example at all. Each class is described in words
  (src/evaluation/prompts.py, 3 prompts per class, averaged) and a product is
  assigned to the closest description: image -> text prompts (cross-modal),
  or product text -> text prompts.
- k-shot (k = 1, 2, 5): k labelled photos per class drawn from the other folds
  (5 random draws). Prototype = mean of the k photos (prototypical networks,
  Snell et al., 2017). Hybrid = equal-weight sum of the z-scored zero-shot and
  prototype scores, in the spirit of Tip-Adapter (Zhang et al., 2022): the
  words help when the photos are few. A class with no photo in the other
  folds keeps its zero-shot score.
- full supervision: logistic regression on every photo of the other folds,
  plain and with class weights inversely proportional to class size;
  combined with zero-shot: equal-weight sum of the z-scored scores of the
  class-weighted classifier and of the zero-shot classifier (weight fixed
  before measuring). Photos teach the frequent classes, words the rare ones.
Models: CLIP ViT-B/32, SigLIP 2 frozen, SigLIP 2 fine-tuned on image-text
pairs of the other folds (src/modern/finetune_siglip.py, no class label used).

Measures: accuracy, balanced accuracy (mean recall per class, insensitive to
class size) and accuracy per class-size bin.

Usage:
    python -m src.evaluation.shots      # writes artifacts/metrics/shots.json
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import ROOT, load_config, path
from src.evaluation.cv import fold_of
from src.evaluation.prompts import TEMPLATES, class_labels, prompts
from src.evaluation.retrieval import size_bin
from src.evaluation.visual_benchmark import git_state, visual_meta
from src.modern.extract import load_modern, out_dir as modern_dir
from src.nlp.extract import load_text_embeddings
from src.vision.deep import l2_normalize
from src.vision.extract import image_index, load_embeddings

SHOTS = (1, 2, 5)
DRAWS = 5


# ------------------------------------------------------------------ embeddings
def prompt_embeddings(model: str) -> np.ndarray:
    """Class prompts encoded by the text tower of `model` (cached)."""
    import hashlib
    key = hashlib.sha256("\n".join(prompts()).encode()).hexdigest()[:10]
    f = modern_dir() / f"{model}_prompts_{key}.npy"           # new wording -> new file
    if f.exists():
        return np.load(f)
    if model == "siglip2":
        from src.modern.encoders import SigLIP2
        P = SigLIP2().encode_texts(prompts())
    elif model == "clip":
        from src.nlp.encoders import build_encoder
        P = l2_normalize(build_encoder("clip_text").encode(prompts()))
    else:
        raise ValueError(model)
    np.save(f, P.astype(np.float32))
    return P


def class_matrix(P: np.ndarray) -> np.ndarray:
    """One vector per class: mean of its prompt vectors, normalised."""
    return l2_normalize(P.reshape(len(class_labels()), len(TEMPLATES), -1).mean(axis=1))


def ft_file(kind: str, fold: int) -> np.ndarray:
    return np.load(modern_dir() / "cv" / f"siglip2ft_{kind}_fold{fold}.npy")


def sources(folds: np.ndarray) -> dict:
    """model -> (image embeddings per fold, text embeddings per fold, class matrix per fold).
    Frozen models give the same arrays for every fold."""
    rows = image_index().row.to_numpy()
    out = {}
    fs = np.unique(folds)
    clip_c = class_matrix(prompt_embeddings("clip"))
    out["CLIP ViT-B/32"] = ({f: load_embeddings("clip_vit_b32") for f in fs},
                            {f: load_text_embeddings("clip_text", "text_enriched") for f in fs}, {f: clip_c for f in fs})
    sig_c = class_matrix(prompt_embeddings("siglip2"))
    out["SigLIP 2"] = ({f: load_modern("siglip2_image") for f in fs}, {f: load_modern("siglip2_text") for f in fs},
                       {f: sig_c for f in fs})
    if all((modern_dir() / "cv" / f"siglip2ft_prompts_fold{f}.npy").exists() for f in fs):
        out["SigLIP 2 fine-tuné"] = ({f: ft_file("image", f) for f in fs}, {f: ft_file("text", f) for f in fs},
                                     {f: class_matrix(ft_file("prompts", f)) for f in fs})
    out["_rows"] = rows
    return out


# --------------------------------------------------------------------- scoring
def zrows(S: np.ndarray) -> np.ndarray:
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def scores(pred: np.ndarray, y: np.ndarray, sizes: pd.Series) -> dict:
    ok = pred == y
    per_class = pd.Series(ok).groupby(y).mean()
    b = pd.Series(y).map(sizes).map(size_bin).to_numpy()
    return {"accuracy": float(ok.mean()), "balanced_accuracy": float(per_class.mean()),
            "n_classes": int(per_class.size),          # classes present among the queries
            "bins": {k: float(ok[b == k].mean()) for k in np.unique(b)}, "n": int(len(y))}


def prototypes(E: np.ndarray, y: np.ndarray, pool: np.ndarray, k: int, rng, classes: list[str]) -> np.ndarray:
    """Mean of k random photos per class from `pool` (row positions); NaN row if none."""
    C = np.full((len(classes), E.shape[1]), np.nan, dtype=np.float64)
    for ci, c in enumerate(classes):
        cand = pool[y[pool] == c]
        if len(cand):
            pick = rng.choice(cand, size=min(k, len(cand)), replace=False)
            C[ci] = E[pick].mean(axis=0)
    ok = ~np.isnan(C[:, 0])
    C[ok] = l2_normalize(C[ok])
    return C


def few_shot_scores(Eq: np.ndarray, C: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(prototype scores, hybrid scores). Classes without a prototype: prototype
    score -inf; in the hybrid their prototype part is the row mean of the
    others (0 after z-scoring), so every class is on the same scale."""
    zs = zrows(Eq @ T.T)
    has = ~np.isnan(C[:, 0])
    proto = np.full((len(Eq), len(C)), -np.inf)
    proto[:, has] = Eq @ C[has].T
    zp = np.zeros_like(proto)
    zp[:, has] = zrows(proto[:, has])
    return proto, 0.5 * zs + 0.5 * zp


def evaluate_model(name: str, src: tuple, meta: pd.DataFrame, y: np.ndarray, folds: np.ndarray,
                   queries: np.ndarray, sizes: pd.Series, classes: list[str], seed: int) -> dict:
    imgs, _, cls = src
    res = {"zero-shot": [], "linear": [], "linear (classes pondérées)": [], "linear + zero-shot": []}
    res.update({f"{k}-shot prototype": [] for k in SHOTS})
    res.update({f"{k}-shot hybride": [] for k in SHOTS})
    order = []
    for f in np.unique(folds):
        E, T = imgs[f], cls[f]
        q = np.flatnonzero(queries & (folds == f))
        pool = np.flatnonzero(folds != f)
        order.append(q)
        res["zero-shot"].append(np.array(classes)[np.argmax(E[q] @ T.T, 1)])
        for k in SHOTS:
            pp, ph = [], []
            for d in range(DRAWS):
                rng = np.random.default_rng(seed + 1000 * k + d)
                proto, hybrid = few_shot_scores(E[q], prototypes(E, y, pool, k, rng, classes), T)
                pp.append(np.array(classes)[np.argmax(proto, 1)])
                ph.append(np.array(classes)[np.argmax(hybrid, 1)])
            res[f"{k}-shot prototype"].append(np.stack(pp))
            res[f"{k}-shot hybride"].append(np.stack(ph))
        for key, weight in (("linear", None), ("linear (classes pondérées)", "balanced")):
            clf = LogisticRegression(max_iter=2000, C=10.0, class_weight=weight).fit(E[pool], y[pool])
            res[key].append(clf.predict(E[q]))
            if weight == "balanced":        # words for the classes the photos teach badly
                lin = np.zeros((len(q), len(classes)))           # classes absent from training: 0 (row mean)
                lin[:, [classes.index(c) for c in clf.classes_]] = zrows(clf.decision_function(E[q]))
                zs = zrows(E[q] @ T.T)
                res["linear + zero-shot"].append(np.array(classes)[np.argmax(0.5 * lin + 0.5 * zs, 1)])
    q_all = np.concatenate(order)
    yq = y[q_all]
    out = {}
    for key, parts in res.items():
        if parts[0].ndim == 2:              # several random draws: mean and spread of the scores
            pred = np.concatenate(parts, axis=1)
            runs = [scores(pred[d], yq, sizes) for d in range(DRAWS)]
            out[key] = {**{m: float(np.mean([r[m] for r in runs])) for m in ("accuracy", "balanced_accuracy")},
                        "accuracy_std_draws": float(np.std([r["accuracy"] for r in runs])),
                        "bins": {b: float(np.mean([r["bins"][b] for r in runs])) for b in runs[0]["bins"]},
                        "n": runs[0]["n"]}
        else:
            out[key] = scores(np.concatenate(parts), yq, sizes)
        print(f"{name:20s} {key:28s} acc {out[key]['accuracy']:.3f}  balanced {out[key]['balanced_accuracy']:.3f}  "
              f"rare {out[key]['bins'].get('rare', float('nan')):.3f}")
    return out


def text_zero_shot(name: str, src: tuple, y_all: np.ndarray, folds_all: np.ndarray, q_all: np.ndarray,
                   sizes: pd.Series, classes: list[str]) -> dict:
    """Product text -> class description, every product with a title."""
    _, texts, cls = src
    preds, ys = [], []
    for f in np.unique(folds_all):
        q = np.flatnonzero(q_all & (folds_all == f))
        preds.append(np.array(classes)[np.argmax(texts[f][q] @ cls[f].T, 1)])
        ys.append(y_all[q])
    return scores(np.concatenate(preds), np.concatenate(ys), sizes)


def main() -> None:
    state = git_state()
    seed = load_config()["seed"]
    classes = class_labels()
    meta = visual_meta()
    y = (meta.category1_code + "/" + meta.category2_code).to_numpy()
    folds = fold_of(meta.product_code)
    queries = ~meta.img_shared_photo.to_numpy()
    sizes = pd.Series(y).value_counts()
    products = pd.read_parquet(path("products"))
    y_all = (products.category1_code + "/" + products.category2_code).to_numpy()
    folds_all = fold_of(products.product_code)
    q_text = ~products.title_missing.to_numpy()
    sizes_all = pd.Series(y_all).value_counts()
    src = sources(np.unique(folds))
    report = {**state, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "protocol": {"classes": len(classes), "image_queries": int(queries.sum()), "text_queries": int(q_text.sum()),
                           "shots": SHOTS, "draws": DRAWS, "folds": int(len(np.unique(folds))),
                           "bins": "class size in the image gallery (text: catalogue): rare <= 10, moyenne 11-50, fréquente > 50",
                           "hybrid": "0.5 z(zero-shot) + 0.5 z(prototype), weight fixed before measuring",
                           "linear": "logistic regression C=10 on all photos of the other folds"},
              "image": {}, "text_zero_shot": {}}
    for name, s in src.items():
        if name.startswith("_"):
            continue
        report["image"][name] = evaluate_model(name, s, meta, y, folds, queries, sizes, classes, seed)
        report["text_zero_shot"][name] = text_zero_shot(name, s, y_all, folds_all, q_text, sizes_all, classes)
        print(f"{name:20s} texte zero-shot acc {report['text_zero_shot'][name]['accuracy']:.3f}")
    out = ROOT / "artifacts" / "metrics" / "shots.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
