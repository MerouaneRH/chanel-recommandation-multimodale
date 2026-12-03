"""Platform side of notebook 3c: photo substitutes and category prediction with SigLIP 2.

- PhotoProxies: a product without a photo is represented, in image search,
  by its SigLIP 2 text vector shifted into the image region of the shared
  space (modality gap); for each query, the substitute scores are mapped to
  the mean and spread of the photo scores (moment matching). Measured in
  src/evaluation/proxies.py: 72 % of a real photo's value in simulation.
- CategoryPredictor: class-weighted logistic regression on the SigLIP 2
  photo vectors + zero-shot class descriptions (equal-weight sum of z-scores),
  the best accuracy of src/evaluation/shots.py (0.857). For a catalogue
  product the prediction comes from the model trained without its fold, so
  the platform never shows a better score than the measured one.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluation.cv import fold_of
from src.evaluation.prompts import class_labels
from src.evaluation.proxies import gap_shift, moment_match
from src.evaluation.shots import class_matrix, prompt_embeddings, zrows
from src.modern.extract import load_modern
from src.vision.deep import l2_normalize


class PhotoProxies:
    def __init__(self, image_rows: np.ndarray, n_products: int):
        self.image_rows = image_rows
        self.missing = np.setdiff1d(np.arange(n_products), image_rows)
        I, T = load_modern("siglip2_image"), load_modern("siglip2_text")
        self.P = l2_normalize(T + gap_shift(I, T[image_rows]))          # substitutes for every product

    def missing_scores(self, q: np.ndarray, photo_scores: np.ndarray, exclude_rows=None) -> np.ndarray:
        """Scores of the products without a photo, on the scale of `photo_scores` (904)."""
        SP = (q @ self.P.T)[0]
        ref_photo = photo_scores.astype(np.float64).copy()
        ref_proxy = SP[self.image_rows].astype(np.float64)
        if exclude_rows is not None and len(exclude_rows):
            out = np.isin(self.image_rows, list(exclude_rows))          # the query itself is not a reference
            ref_photo[out], ref_proxy[out] = np.nan, np.nan
        return moment_match(SP[self.missing][None, :], ref_photo[None, :], ref_proxy[None, :])[0]


class CategoryPredictor:
    def __init__(self, products: pd.DataFrame, image_rows: np.ndarray, seed: int = 42):
        self.classes = class_labels()
        self.E = load_modern("siglip2_image")
        meta = products.loc[image_rows]
        self.y = (meta.category1_code + "/" + meta.category2_code).to_numpy()
        self.folds = fold_of(meta.product_code.reset_index(drop=True))
        self.row_pos = {int(r): i for i, r in enumerate(image_rows)}
        self.T = class_matrix(prompt_embeddings("siglip2"))

    def _fit(self, mask: np.ndarray) -> LogisticRegression:
        return LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced").fit(self.E[mask], self.y[mask])

    def _combined(self, clf: LogisticRegression, Q: np.ndarray) -> np.ndarray:
        lin = np.zeros((len(Q), len(self.classes)))
        lin[:, [self.classes.index(c) for c in clf.classes_]] = zrows(clf.decision_function(Q))
        return 0.5 * lin + 0.5 * zrows(Q @ self.T.T)

    @cached_property
    def full_model(self) -> LogisticRegression:
        return self._fit(np.ones(len(self.y), bool))

    @cached_property
    def out_of_fold(self) -> np.ndarray:
        """Scores of every catalogue photo from the model trained without its fold."""
        S = np.zeros((len(self.y), len(self.classes)))
        for f in np.unique(self.folds):
            rows = self.folds == f
            S[rows] = self._combined(self._fit(~rows), self.E[rows])
        return S

    def predict(self, q: np.ndarray, row: int | None = None, top: int = 3) -> list[tuple[str, float]]:
        """Top classes for a query vector; `row` (products row) for a catalogue product."""
        if row is not None and int(row) in self.row_pos:
            s = self.out_of_fold[self.row_pos[int(row)]]
        else:
            s = self._combined(self.full_model, q)[0]
        order = np.argsort(-s)[:top]
        return [(self.classes[i], float(s[i])) for i in order]
