"""Fine-tune ResNet50 on category2_code, then extract embeddings (S p.3).

- Training data: products of the `train` split that have an image (631).
  `test` products are never seen, so they stay valid retrieval queries.
- Labels: category2_code; classes with fewer than `min_class_size` training
  images merge into OTHER_<category1_code>.
- Only `layer4` and a new classification head are trained; earlier layers
  stay frozen (small dataset). Augmentations from src.data.images.augment.
- Embeddings: the 2 048-d pooled features before the head, as for the
  pretrained ResNet50, so "before" and "after" are directly comparable.

Outputs in artifacts/vision/: resnet50_ft.pt (weights), resnet50_ft.npy/.json
(embeddings), resnet50_ft_history.json (loss and accuracy per epoch).

Cross-validation (--cv): one model per fold of src/evaluation/cv.py, trained
on the images of the other folds; the embeddings of fold k come from the model
that never saw fold k. Outputs in artifacts/vision/cv/.

Usage:
    python -m src.vision.finetune          # single split (train / test)
    python -m src.vision.finetune --cv     # one model per fold
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torchvision.models as tvm
from torch import nn

from src.config import load_config, path
from src.data.images import augment, load_rgb, normalize, resize
from src.evaluation.cv import fold_of
from src.evaluation.split import load_split
from src.vision.deep import build_extractor, encode_images, get_device
from src.vision.extract import artifacts_dir, image_index, input_hash

NAME = "resnet50_ft"


def make_labels(meta: pd.DataFrame, train_mask: np.ndarray, min_size: int) -> pd.Series:
    """category2_code, with classes rare in the training set merged into OTHER_<category1_code>."""
    counts = meta.loc[train_mask, "category2_code"].value_counts()
    keep = set(counts[counts >= min_size].index)
    return meta.apply(lambda r: r.category2_code if r.category2_code in keep
                      else f"OTHER_{r.category1_code}", axis=1)


def build_model(n_classes: int, unfreeze: str) -> nn.Module:
    cfg = load_config()["vision"]["deep"]["resnet50"]
    model = tvm.resnet50(weights=cfg["weights"])
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(unfreeze)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def set_train_mode(model: nn.Module, unfreeze: str) -> None:
    """train() for the trainable blocks only. Frozen blocks stay in eval()
    so their BatchNorm running statistics are not updated either; otherwise
    the "frozen" layers would still drift towards the Chanel batches."""
    model.train()
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and not name.startswith(unfreeze):
            module.eval()


def _batch(images, rng, train: bool) -> torch.Tensor:
    arrs = []
    for im in images:
        im = resize(im, 224)
        if train:
            im = augment(im, rng)
        arrs.append(normalize(im))
    return torch.from_numpy(np.stack(arrs))


def evaluate_acc(model, images, y, device, bs) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(images), bs):
            x = _batch(images[i:i + bs], None, train=False).to(device)
            correct += (model(x).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return correct / max(len(images), 1)


def cv_dir():
    d = artifacts_dir() / "cv"
    d.mkdir(parents=True, exist_ok=True)
    return d


def train(fold: int | None = None) -> dict:
    """Fine-tune on the train split (fold None) or on every fold but `fold`."""
    cfg = load_config()
    ft = cfg["vision"]["finetune"]
    bs = cfg["vision"]["batch_size"]
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = get_device()

    idx = image_index()
    products = pd.read_parquet(path("products"))
    meta = products.loc[idx.row].reset_index(drop=True)
    if fold is None:
        is_train = meta.product_code.map(load_split()).eq("train").to_numpy()
        out, name = artifacts_dir(), NAME
    else:
        is_train = fold_of(meta.product_code) != fold
        out, name = cv_dir(), f"{NAME}_fold{fold}"
    labels = make_labels(meta, is_train, ft["min_class_size"])
    classes = sorted(labels[is_train].unique())
    cls_id = {c: i for i, c in enumerate(classes)}
    # -1 marks a test label absent from training: excluded from test accuracy
    y_all = labels.map(lambda c: cls_id.get(c, -1)).to_numpy()

    images = [load_rgb(f) for f in idx.image_path]
    tr = np.flatnonzero(is_train)
    te = np.flatnonzero(~is_train & (y_all >= 0))
    model = build_model(len(classes), ft["unfreeze"]).to(device)
    params = [{"params": model.fc.parameters(), "lr": ft["lr_head"]},
              {"params": [p for n, p in model.named_parameters()
                          if p.requires_grad and not n.startswith("fc")], "lr": ft["lr_backbone"]}]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft["epochs"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    y_t = torch.from_numpy(y_all.copy())

    history = []
    t0 = time.perf_counter()
    for epoch in range(ft["epochs"]):
        set_train_mode(model, ft["unfreeze"])
        order = rng.permutation(tr)
        total, n = 0.0, 0
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            x = _batch([images[j] for j in b], rng, train=True).to(device)
            y = y_t[b].to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
            n += len(b)
        sched.step()
        rec = {"epoch": epoch + 1, "train_loss": round(total / n, 4),
               "train_acc": round(evaluate_acc(model, [images[j] for j in tr], y_t[tr], device, bs), 4),
               "test_acc": round(evaluate_acc(model, [images[j] for j in te], y_t[te], device, bs), 4),
               "seconds": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        print(rec)

    state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("fc.")}
    if fold is None:
        torch.save(state, out / f"{NAME}.pt")
    (out / f"{name}_history.json").write_text(json.dumps(
        {"classes": classes, "n_train": int(len(tr)), "n_test": int(len(te)),
         "test_unseen_label": int((~is_train & (y_all < 0)).sum()), "history": history}, indent=2))

    t1 = time.perf_counter()
    ext = build_extractor("resnet50", device, state_dict=state)
    feats = encode_images(ext, images)
    seconds = time.perf_counter() - t1
    np.save(out / f"{name}.npy", feats)
    meta_json = {"method": name, "fold": fold, "family": "deep", "n": int(feats.shape[0]),
                 "dim": int(feats.shape[1]), "extract_seconds": round(seconds, 2),
                 "ms_per_image": round(1000 * seconds / len(images), 2),
                 "train_seconds": history[-1]["seconds"], "device": str(device),
                 "input_hash": input_hash(NAME, idx.image_path.tolist())}
    (out / f"{name}.json").write_text(json.dumps(meta_json, indent=2))
    return meta_json


if __name__ == "__main__":
    if "--cv" in sys.argv:
        for k in range(load_config()["cv"]["n_splits"]):
            print(train(fold=k))
    else:
        print(train())
