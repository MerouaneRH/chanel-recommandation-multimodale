"""Tests for zero/few-shot classification, photo proxies and the SigLIP 2 fine-tuning loss."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.prompts import CLASS_TEXT, TEMPLATES, class_labels, prompts
from src.evaluation.proxies import gap_shift, moment_match
from src.evaluation.shots import class_matrix, few_shot_scores, prototypes, scores
from src.modern.finetune_siglip import sigmoid_loss


def test_prompts_cover_every_class_in_order():
    assert len(CLASS_TEXT) == 53 and len(prompts()) == 53 * len(TEMPLATES)
    assert prompts()[len(TEMPLATES)] == TEMPLATES[0].format(CLASS_TEXT[class_labels()[1]])
    P = np.random.default_rng(0).normal(size=(len(prompts()), 8))
    C = class_matrix(P)
    assert C.shape == (53, 8) and np.allclose(np.linalg.norm(C, axis=1), 1)


def test_prototypes_use_only_the_pool_and_mark_missing_classes():
    E = np.eye(4)
    y = np.array(["a", "a", "b", "c"])
    C = prototypes(E, y, pool=np.array([0, 1, 2]), k=5, rng=np.random.default_rng(0), classes=["a", "b", "c"])
    assert np.allclose(C[0], [2 ** -0.5, 2 ** -0.5, 0, 0])        # mean of rows 0 and 1, normalised
    assert np.isnan(C[2]).all()                                     # class c is only in row 3, outside the pool


def test_few_shot_hybrid_falls_back_to_zero_shot_without_prototype():
    Eq = np.array([[1.0, 0.0], [0.0, 1.0]])
    T = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    C = np.array([[1.0, 0.0], [np.nan, np.nan], [0.0, 1.0]])
    proto, hybrid = few_shot_scores(Eq, C, T)
    assert np.isneginf(proto[:, 1]).all() and np.isfinite(hybrid).all()


def test_scores_balanced_accuracy_weights_classes_equally():
    y = np.array(["big"] * 9 + ["small"])
    pred = np.array(["big"] * 10)
    s = scores(pred, y, pd.Series({"big": 60, "small": 2}))
    assert s["accuracy"] == pytest.approx(0.9) and s["balanced_accuracy"] == pytest.approx(0.5)
    assert s["bins"] == {"fréquente": 1.0, "rare": 0.0}


def test_gap_shift_and_moment_matching():
    rng = np.random.default_rng(0)
    I, T = rng.normal(1, 1, (50, 4)), rng.normal(-1, 1, (50, 4))
    assert np.allclose(gap_shift(I, T), I.mean(0) - T.mean(0))
    S_photo, S_proxy = rng.normal(0.6, 0.1, (3, 40)), rng.normal(0.1, 0.02, (3, 40))
    out = moment_match(S_proxy, S_photo, S_proxy)
    assert np.allclose(out.mean(1), S_photo.mean(1)) and np.allclose(out.std(1), S_photo.std(1), rtol=1e-4)
    assert np.array_equal(np.argsort(out, 1), np.argsort(S_proxy, 1))   # order within a row is kept


def test_sigmoid_loss_prefers_matching_pairs_and_counts_same_text_as_positive():
    img = torch.nn.functional.normalize(torch.eye(3), dim=-1)
    good = sigmoid_loss(img, img, torch.tensor(2.0), torch.tensor(-1.0), torch.eye(3, dtype=torch.bool))
    bad = sigmoid_loss(img, img.roll(1, 0), torch.tensor(2.0), torch.tensor(-1.0), torch.eye(3, dtype=torch.bool))
    assert good < bad
    same = torch.ones(3, 3, dtype=torch.bool)                       # all the same text: all positives
    assert sigmoid_loss(img, img, torch.tensor(2.0), torch.tensor(-1.0), same) > good
