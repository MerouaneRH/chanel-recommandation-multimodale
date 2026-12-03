"""Learned fusion (course "Fusion multimodale"): gated fusion and a multimodal
autoencoder with modality dropout, against the fixed-weight late fusion.

1. Gated fusion at the score level. The late fusion of cv_fusion.py uses one
   weight alpha for every query. Yet for some queries the photo is the better
   cue, for others the text. A gate g = sigmoid(w . x + b) (the course's gated
   fusion) predicts, from label-free statistics x of the query's two score
   distributions (how high and how separated the top results are), the weight
   of the image for that query: fused = g * z_img + (1 - g) * z_txt. The gate
   is a logistic regression trained on the queries of the other folds to
   predict whether the image beats the text for that query.

2. Multimodal autoencoder with modality dropout (Ngiam et al., 2011, cited in
   the course). Each product's image vector (SigLIP 2) and text vector
   (Qwen3-VL) are encoded by two small networks into one shared code, from
   which both are reconstructed. During training one modality is randomly
   blanked, so the network learns to rebuild it from the other. Products
   without a photo are used as text-only examples. The shared code is a joint
   representation for retrieval, and the image decoder translates a text into
   an image vector: a learned substitute for a missing photo. Trained per fold
   on the products of the other folds only (no label used).

Usage:
    python -m src.evaluation.learned_fusion   # writes artifacts/metrics/learned_fusion.json
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from src.config import ROOT, load_config, path
from src.evaluation.cv import fold_of, load_folds
from src.evaluation.cv_fusion import (GRID, LABELS, calibrated_fusion, choose, cosine_matrix, exclusion, hits_table,
                                      image_emb, oof, product_line, text_emb, wsum, zrows)
from src.evaluation.retrieval import bootstrap_ci, per_query
from src.evaluation.text_benchmark import same_text_groups
from src.evaluation.visual_benchmark import git_state, visual_meta
from src.modern.extract import load_modern
from src.vision.deep import l2_normalize
from src.vision.extract import image_index

PAIRS = [("clip_vit_b32", "clip_text"), ("siglip2_image", "qwen3vl_text")]
LATE_ALPHA = 0.3            # median alpha chosen by cv_fusion for SigLIP 2 + Qwen3-VL text


# ------------------------------------------------------------------ gated fusion
def score_features(Z: np.ndarray) -> np.ndarray:
    """Label-free statistics of each query's standardised score row."""
    top = -np.sort(-np.where(np.isfinite(Z), Z, -1e9), axis=1)[:, :11]
    return np.column_stack([top[:, 0], top[:, :10].mean(1), top[:, 0] - top[:, 9], top[:, 9] - top[:, 10]])


def gated_pair(img: str, txt: str, meta, labels, ex, queries, folds, clusters) -> dict:
    rows = meta.row.to_numpy()
    T = cosine_matrix(text_emb(txt)[rows]).astype(np.float64)
    I = cosine_matrix(image_emb(img, None)).astype(np.float64)
    T[ex], I[ex] = -np.inf, -np.inf
    zI, zT = zrows(I), zrows(T)
    fq, cq = folds[queries], clusters[queries]
    single = {"image": hits_table(I, labels, queries), "texte": hits_table(T, labels, queries)}
    curves = {a: hits_table(wsum(a, zI, zT), labels, queries) for a in GRID}
    alphas = {int(f): choose(curves, fq, f) for f in np.unique(fq)}
    fixed = oof(curves, fq, alphas)
    # gate: P(image beats text on category2) from the score statistics, trained on the other folds
    X = np.column_stack([score_features(zI[queries]), score_features(zT[queries])])
    si = single["image"]["category2_code"].hits.to_numpy()
    st = single["texte"]["category2_code"].hits.to_numpy()
    g = np.zeros(len(X))
    for f in np.unique(fq):
        train = (fq != f) & (si != st)
        clf = LogisticRegression(max_iter=1000).fit(X[train], (si > st)[train])
        g[fq == f] = clf.predict_proba(X[fq == f])[:, 1]
    qrows = np.flatnonzero(queries)
    Zg = np.full_like(zI, -np.inf)
    ok = np.isfinite(zI[qrows]) & np.isfinite(zT[qrows])
    Zg[qrows] = np.where(ok, g[:, None] * np.where(ok, zI[qrows], 0) + (1 - g[:, None]) * np.where(ok, zT[qrows], 0),
                         -np.inf)
    gated = hits_table(Zg, labels, queries)
    out = {"alpha_per_fold": alphas, "gate_mean": float(g.mean()), "gate_std": float(g.std())}
    for lab in LABELS:
        a = single["image"][lab].p_at_k.to_numpy()
        b = single["texte"][lab].p_at_k.to_numpy()
        fx = fixed[lab].p_at_k.to_numpy()
        gt = gated[lab].p_at_k.to_numpy()
        out[lab] = {"image": float(a.mean()), "texte": float(b.mean()), "alpha fixe": float(fx.mean()),
                    "porte (gated)": float(gt.mean()), "oracle": float(np.maximum(a, b).mean()),
                    "gated_vs_fixed": bootstrap_ci(gt - fx, clusters=cq)}
    print(f"gated {img} + {txt}: fixe {out['category2_code']['alpha fixe']:.3f}  porte "
          f"{out['category2_code']['porte (gated)']:.3f}  oracle {out['category2_code']['oracle']:.3f}")
    return out


# --------------------------------------------------------- multimodal autoencoder
class MultimodalAE(nn.Module):
    def __init__(self, d_img: int, d_txt: int, d: int = 256):
        super().__init__()
        self.enc_i = nn.Sequential(nn.Linear(d_img, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, d))
        self.enc_t = nn.Sequential(nn.Linear(d_txt, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, d))
        self.dec_i = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, d_img))
        self.dec_t = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, d_txt))

    def encode(self, xi, xt, mi, mt):
        """Shared code: mean of the codes of the modalities present (mask 1 = present)."""
        return (self.enc_i(xi) * mi + self.enc_t(xt) * mt) / (mi + mt).clamp(min=1)

    def forward(self, xi, xt, mi, mt):
        z = self.encode(xi, xt, mi, mt)
        return z, self.dec_i(z), self.dec_t(z)


def train_ae(Xi, Xt, has_img, train_rows, seed, epochs=300, p_drop=0.3) -> MultimodalAE:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xi, xt = torch.tensor(Xi, dtype=torch.float32), torch.tensor(Xt, dtype=torch.float32)
    hi = torch.tensor(has_img, dtype=torch.float32)[:, None]
    model = MultimodalAE(Xi.shape[1], Xt.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    cos = nn.CosineSimilarity(dim=1)
    for _ in range(epochs):
        model.train()
        for b in np.array_split(rng.permutation(train_rows), max(1, len(train_rows) // 128)):
            b = torch.tensor(b)
            mi, mt = hi[b].clone(), torch.ones(len(b), 1)
            drop = torch.tensor(rng.random(len(b)) < p_drop, dtype=torch.float32)[:, None]
            which = torch.tensor(rng.random(len(b)) < 0.5, dtype=torch.float32)[:, None]
            both = mi * mt
            mi = mi * (1 - both * drop * which)                 # blank the image ...
            mt = mt * (1 - both * drop * (1 - which))           # ... or the text, never both
            _, ri, rt = model(xi[b] * mi, xt[b] * mt, mi, mt)
            loss = (((1 - cos(ri, xi[b])) * hi[b][:, 0]).sum() / hi[b].sum().clamp(min=1)
                    + (1 - cos(rt, xt[b])).mean())               # rebuild both, image only where it exists
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def autoencoder_study(products: pd.DataFrame, seed: int) -> dict:
    idx = image_index()
    n = len(products)
    has = np.zeros(n, bool)
    has[idx.row.to_numpy()] = True
    Xi = np.zeros((n, 768), np.float32)
    Xi[idx.row.to_numpy()] = load_modern("siglip2_image")
    Xt = load_modern("qwen3vl_text")
    folds = fold_of(products.product_code)
    clusters = products.product_code.map(load_folds().set_index("product_code").group).to_numpy()
    ex = exclusion(products.img_photo_group.to_numpy(), same_text_groups(products.text_enriched.fillna("")))
    y = products.category2_code.to_numpy()
    q = has & ~products.img_shared_photo.to_numpy()
    per_fold = {}                    # fold -> (joint codes of every product, image vectors rebuilt from text)
    for f in np.unique(folds):
        model = train_ae(Xi, Xt, has, np.flatnonzero(folds != f), seed + int(f))
        with torch.no_grad():
            xi, xt = torch.tensor(Xi), torch.tensor(Xt)
            mi = torch.tensor(has, dtype=torch.float32)[:, None]
            ones, zeros = torch.ones_like(mi), torch.zeros_like(mi)
            codes = model.encode(xi * mi, xt, mi, ones).numpy()
            rebuilt = model.dec_i(model.encode(xi * 0, xt, zeros, ones)).numpy()
        per_fold[int(f)] = (l2_normalize(codes), l2_normalize(rebuilt))

    def evaluate(score_fn) -> tuple[pd.DataFrame, float]:
        parts, shares = [], []
        for f in np.unique(folds):
            qq = q & (folds == f)
            full = np.full((n, n), -np.inf)
            full[qq] = score_fn(int(f), qq)
            full[ex] = -np.inf
            parts.append(per_query(full, y, qq))
            shares.append((~has[np.argsort(-full[qq], 1, kind="stable")[:, :10]]).mean())
        return pd.concat(parts).sort_values("row"), float(np.mean(shares))

    Xin = l2_normalize(Xi)

    def late(f, qq):
        I = np.full((qq.sum(), n), -np.inf)
        I[:, has] = Xin[qq] @ Xin[has].T
        # photo-less items get their text score, on the same scale (calibrated_fusion of cv_fusion.py)
        return calibrated_fusion(zrows(I), zrows(Xt[qq] @ Xt.T), has, LATE_ALPHA)

    variants = {
        "fusion tardive z-score (référence)": late,
        "code joint de l'autoencodeur": lambda f, qq: per_fold[f][0][qq] @ per_fold[f][0].T,
        "image seule, photo manquante traduite du texte": lambda f, qq: Xin[qq] @ np.where(
            has[:, None], Xin, per_fold[f][1]).T,
    }
    out, pqs = {}, {}
    for name, fn in variants.items():
        pq, share = evaluate(fn)
        pqs[name] = pq
        out[name] = {"precision@k": float(pq.p_at_k.mean()), "r_prec": float(pq.r_prec.mean()),
                     "share_top10_without_photo": share}
        print(f"autoencodeur {name:48s} P@10 {out[name]['precision@k']:.3f}  R-prec {out[name]['r_prec']:.3f}  "
              f"top10 sans photo {share:.3f}")
    ref = pqs["fusion tardive z-score (référence)"]
    for name in list(variants)[1:]:
        out[name]["vs_late_r_prec"] = bootstrap_ci(pqs[name].r_prec.to_numpy() - ref.r_prec.to_numpy(),
                                                  clusters=clusters[ref.row.to_numpy()])
    return out


def main() -> None:
    state = git_state()
    seed = load_config()["seed"]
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
              "protocol": {"gate": "logistic regression on 8 label-free score statistics, trained on the other folds",
                           "autoencoder": "SigLIP 2 image + Qwen3-VL text, code 256, modality dropout 0.3, 300 epochs, "
                                          "trained on the other folds (photo-less products as text-only examples)",
                           "catalogue": "1 428 products, queries = products with a photo, relevance = category2_code",
                           "late_fusion_reference": f"alpha {LATE_ALPHA}, photo-less items get their calibrated text score"},
              "gated": {f"{i} + {t}": gated_pair(i, t, meta, labels, ex, queries, folds, clusters) for i, t in PAIRS},
              "autoencoder": autoencoder_study(products, seed)}
    out = ROOT / "artifacts" / "metrics" / "learned_fusion.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
