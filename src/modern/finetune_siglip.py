"""Contrastive fine-tuning of SigLIP 2 on Chanel image <-> text pairs, one model per fold.

Why: SigLIP 2 is the best image descriptor here, but it was trained on web
images, not on Chanel catalogue photos and German product names. Fine-tuning
it on the catalogue's own (photo, enriched text) pairs adapts both towers to
the domain. No label column is used: the model only learns to match a photo
with its own description. The descriptions do contain category words (the
product name says "jacke" or "eau de toilette"), so category information
enters indirectly, as it would for any text a shop already has; unlike the
ResNet50 fine-tuned on category2_code, the evaluation labels are never the
training target.

Protocol (no leakage, src/evaluation/cv.py):
- for fold f, train on the products with a photo of the other folds only;
- embeddings of every product are then extracted with the model of fold f;
  the evaluation of fold f uses only those.

Training:
- SigLIP sigmoid loss on in-batch pairs (Zhai et al., 2023): +1 for a photo
  and its text, -1 otherwise; pairs with the same exact text are positives too
  (same product in another colour), so they are not pushed apart;
- only the last `unfreeze` blocks of each tower, their final norms and heads,
  and the logit scale / bias are trained: ~720 pairs per fold cannot re-train
  the whole model;
- light augmentation (random crop 85-100 %, horizontal flip); fixed epochs
  and learning rate, chosen before measuring; the last epoch is kept.

Outputs in artifacts/modern/cv/: siglip2ft_image_fold{f}.npy (904 x 768,
image_index order), siglip2ft_text_fold{f}.npy (1428 x 768, product order),
siglip2ft_prompts_fold{f}.npy (zero-shot class prompts of
src/evaluation/prompts.py, encoded by the fine-tuned text tower),
siglip2ft_fold{f}.json (losses, timings).

Usage:
    python -m src.modern.finetune_siglip            # all folds
    python -m src.modern.finetune_siglip --fold 0   # one fold
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from src.config import load_config, path
from src.data.images import load_rgb, pad_to_square
from src.evaluation.cv import fold_of
from src.evaluation.prompts import prompts
from src.modern.extract import out_dir, product_texts
from src.vision.deep import get_device, l2_normalize
from src.vision.extract import image_index

CFG = {"epochs": 6, "batch_size": 32, "lr": 2e-5, "lr_heads": 1e-4, "unfreeze": 2, "weight_decay": 0.01}


def cv_dir():
    d = out_dir() / "cv"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_model(device):
    from transformers import AutoModel, AutoProcessor
    hf_id = load_config()["modern"]["siglip2"]["hf_id"]
    processor = AutoProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id, use_safetensors=True).to(device)
    return model, processor


def trainable_parameters(model, unfreeze: int) -> tuple[list, list]:
    """Freeze everything, then open the last `unfreeze` blocks of both towers,
    their final norms, the heads and the logit scale / bias."""
    for p in model.parameters():
        p.requires_grad = False
    blocks, heads = [], []
    for tower, final_norm in ((model.vision_model, model.vision_model.post_layernorm),
                              (model.text_model, model.text_model.final_layer_norm)):
        for layer in tower.encoder.layers[-unfreeze:]:
            blocks += list(layer.parameters())
        heads += list(final_norm.parameters()) + list(tower.head.parameters())
    heads += [model.logit_scale, model.logit_bias]
    for p in blocks + heads:
        p.requires_grad = True
    return blocks, heads


AUGMENT = T.Compose([T.RandomResizedCrop(256, scale=(0.85, 1.0), ratio=(0.9, 1.1)), T.RandomHorizontalFlip()])


def image_batch(processor, images: list[Image.Image], train: bool, device) -> torch.Tensor:
    ims = [pad_to_square(im.convert("RGB")) for im in images]
    if train:
        ims = [AUGMENT(im) for im in ims]
    return processor(images=ims, return_tensors="pt")["pixel_values"].to(device)


def text_batch(processor, texts: list[str], device) -> dict:
    return processor(text=[(t or " ").lower() for t in texts], padding="max_length", max_length=64,
                     truncation=True, return_tensors="pt").to(device)


def _features(out):
    return getattr(out, "pooler_output", out)


def sigmoid_loss(img: torch.Tensor, txt: torch.Tensor, scale, bias, same_text: torch.Tensor) -> torch.Tensor:
    """SigLIP loss: every (image, text) pair of the batch is a binary problem."""
    logits = img @ txt.T * scale.exp() + bias
    labels = 2 * same_text.float() - 1                    # +1 for matching pairs, -1 otherwise
    return -F.logsigmoid(labels * logits).sum() / len(img)


@torch.no_grad()
def encode_all(model, processor, images, texts, device, bs: int = 32) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    I, X = [np.zeros((0, model.config.vision_config.hidden_size), np.float32)], []
    for i in range(0, len(images), bs):
        I.append(_features(model.get_image_features(pixel_values=image_batch(processor, images[i:i + bs], False, device)))
                 .float().cpu().numpy())
    for i in range(0, len(texts), 64):
        X.append(_features(model.get_text_features(**text_batch(processor, texts[i:i + 64], device))).float().cpu().numpy())
    return l2_normalize(np.concatenate(I)), l2_normalize(np.concatenate(X))


def train_fold(fold: int, images, texts_all, idx, products, seed: int) -> dict:
    device = get_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, processor = load_model(device)
    blocks, heads = trainable_parameters(model, CFG["unfreeze"])
    opt = torch.optim.AdamW([{"params": blocks, "lr": CFG["lr"]}, {"params": heads, "lr": CFG["lr_heads"]}],
                            weight_decay=CFG["weight_decay"])
    folds = fold_of(products.loc[idx.row, "product_code"].reset_index(drop=True))
    train = np.flatnonzero(folds != fold)                 # positions in image_index order
    pair_texts = np.array([texts_all[r] for r in idx.row])
    steps = CFG["epochs"] * int(np.ceil(len(train) / CFG["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[CFG["lr"], CFG["lr_heads"]], total_steps=steps,
                                                pct_start=0.1)
    history, t0 = [], time.perf_counter()
    for epoch in range(CFG["epochs"]):
        model.train()
        order = rng.permutation(train)
        total, n = 0.0, 0
        for i in range(0, len(order), CFG["batch_size"]):
            b = order[i:i + CFG["batch_size"]]
            if len(b) < 2:
                sched.step()
                continue
            bt = pair_texts[b]
            same = torch.from_numpy(bt[:, None] == bt[None, :]).to(device)
            img = F.normalize(_features(model.get_image_features(
                pixel_values=image_batch(processor, [images[j] for j in b], True, device))), dim=-1)
            txt = F.normalize(_features(model.get_text_features(**text_batch(processor, list(bt), device))), dim=-1)
            loss = sigmoid_loss(img, txt, model.logit_scale, model.logit_bias, same)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
            n += len(b)
        history.append({"epoch": epoch + 1, "loss": round(total / n, 4), "seconds": round(time.perf_counter() - t0, 1)})
        print(f"fold {fold} {history[-1]}", flush=True)
    t1 = time.perf_counter()
    I, X = encode_all(model, processor, images, texts_all, device)
    _, P = encode_all(model, processor, [], prompts(), device)
    out = cv_dir()
    np.save(out / f"siglip2ft_prompts_fold{fold}.npy", P.astype(np.float32))
    np.save(out / f"siglip2ft_image_fold{fold}.npy", I.astype(np.float32))
    np.save(out / f"siglip2ft_text_fold{fold}.npy", X.astype(np.float32))
    meta = {"fold": fold, "n_train_pairs": int(len(train)), "config": CFG, "history": history,
            "train_seconds": history[-1]["seconds"], "encode_seconds": round(time.perf_counter() - t1, 1),
            "trainable_millions": round(sum(p.numel() for p in blocks + heads) / 1e6, 1)}
    (out / f"siglip2ft_fold{fold}.json").write_text(json.dumps(meta, indent=2))
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config()
    products = pd.read_parquet(path("products"))
    idx = image_index()
    images = [load_rgb(f) for f in idx.image_path]
    texts = product_texts(products)
    folds = [args.fold] if args.fold is not None else range(cfg["cv"]["n_splits"])
    for f in folds:
        print(train_fold(f, images, texts, idx, products, cfg["seed"]))


if __name__ == "__main__":
    main()
