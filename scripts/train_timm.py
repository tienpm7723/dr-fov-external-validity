#!/usr/bin/env python
"""Unified CPU training for binary DR classification with timm backbones.

Same protocol for every architecture: train on train/, early-stop on valid/ AUC,
predict P(DR) on valid/ and test/ (optionally with horizontal-flip TTA).
Positive class = DR (label 1); No_DR = 0.

Outputs in --out/<run_name>/: best.pt, history.tsv, pred_valid.csv, pred_test.csv, config.json
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

import preprocess as pp

CLASSES = {"No_DR": 0, "DR": 1}


class FundusDS(Dataset):
    def __init__(self, root, split, tf, preproc):
        self.items = []
        for c, y in CLASSES.items():
            d = os.path.join(root, split, c)
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), y))
        self.tf, self.preproc = tf, preproc

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        img = pp.apply(img, self.preproc)
        return self.tf(img), y, os.path.basename(p)


class OwnerCNN(nn.Module):
    """Dataset owner's Kaggle CNN ('Diagnosis of Diabetic Retinopathy by CNN PyTorch'):
    4 x [conv3x3 (no padding) -> ReLU -> maxpool2], filters 8/16/32/64, FC(100), dropout, FC.
    Single logit + BCE here (equivalent to the 2-way log_softmax + NLL in the notebook).
    Fixes vs the notebook: dropout honours eval mode; no augmentation at evaluation."""

    def __init__(self, img_size=255, f0=8, fc=100, drop=0.15):
        super().__init__()
        layers, c = [], 3
        for k in range(4):
            layers += [nn.Conv2d(c, f0 * 2 ** k, 3), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c = f0 * 2 ** k
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            n = self.features(torch.zeros(1, 3, img_size, img_size)).numel()
        self.fc1 = nn.Linear(n, fc)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(fc, 1)

    def get_classifier(self):
        return self.fc2

    def forward(self, x):
        x = torch.flatten(self.features(x), 1)
        return self.fc2(self.drop(torch.relu(self.fc1(x))))


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def build_tf(img_size, aug, mean, std, train):
    from torchvision import transforms as T
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    if not train or aug == "none":
        return T.Compose([T.Resize((img_size, img_size))] + norm)
    if aug == "owner":  # owner's notebook: flips + RandomRotation(30)
        ops = [T.Resize((img_size, img_size)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(30)]
    elif aug == "basic":  # typical Kaggle-notebook level: flips + small rotation/zoom
        ops = [T.Resize((img_size, img_size)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
               T.RandomRotation(15), T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.95, 1.05))]
    elif aug == "strong":
        ops = [T.Resize((img_size, img_size)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
               T.RandomAffine(degrees=180, translate=(0.05, 0.05), scale=(0.9, 1.1)),
               T.ColorJitter(0.2, 0.2, 0.1, 0.02), T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1))]
    else:
        raise ValueError(aug)
    return T.Compose(ops + norm)


@torch.no_grad()
def predict(model, loader, tta):
    model.eval()
    ps, ys, fs = [], [], []
    for x, y, f in loader:
        logit = model(x).squeeze(1)
        if tta:
            logit = 0.5 * (logit + model(torch.flip(x, dims=[3])).squeeze(1))
        ps.append(torch.sigmoid(logit).numpy())
        ys.append(y.numpy())
        fs += list(f)
    return np.concatenate(ps), np.concatenate(ys), fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--model", required=True, help="timm model name")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head_lr_mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=1)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--aug", default="basic", choices=["none", "owner", "basic", "strong"])
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "adam"])
    ap.add_argument("--sched", default="cosine", choices=["cosine", "none", "step"])
    ap.add_argument("--step_gamma", type=float, default=0.7, help="per-epoch lr decay for --sched step")
    ap.add_argument("--select", default="auc", choices=["auc", "loss"], help="checkpoint selection on valid")
    ap.add_argument("--preproc", default="none", choices=pp.CHOICES)
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--drop_rate", type=float, default=0.2)
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    seed_all(a.seed)
    od = os.path.join(a.out, a.run_name)
    os.makedirs(od, exist_ok=True)
    json.dump(vars(a), open(os.path.join(od, "config.json"), "w"), indent=2)

    if a.model == "owner_cnn":
        model = OwnerCNN(img_size=a.img_size, drop=a.drop_rate)
    else:
        model = timm.create_model(a.model, pretrained=bool(a.pretrained), num_classes=1, drop_rate=a.drop_rate,
                                  **({"img_size": a.img_size} if any(k in a.model for k in ("vit", "deit", "swin")) else {}))
    cfg = getattr(model, "pretrained_cfg", {}) or {}
    mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    ds_tr = FundusDS(a.data, "train", build_tf(a.img_size, a.aug, mean, std, True), a.preproc)
    ds_va = FundusDS(a.data, "valid", build_tf(a.img_size, a.aug, mean, std, False), a.preproc)
    ds_te = FundusDS(a.data, "test", build_tf(a.img_size, a.aug, mean, std, False), a.preproc)
    g = torch.Generator().manual_seed(a.seed)
    dl_tr = DataLoader(ds_tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, generator=g, drop_last=True,
                       persistent_workers=a.workers > 0)
    dl_va = DataLoader(ds_va, batch_size=64, num_workers=a.workers)
    dl_te = DataLoader(ds_te, batch_size=64, num_workers=a.workers)

    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    lr_body = a.lr if a.pretrained else a.lr * a.head_lr_mult
    Opt = torch.optim.AdamW if a.optimizer == "adamw" else torch.optim.Adam
    opt = Opt([{"params": body_params, "lr": lr_body},
               {"params": head_params, "lr": a.lr * a.head_lr_mult}], weight_decay=a.wd)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    steps_per_epoch = len(dl_tr)
    total = a.epochs * steps_per_epoch
    warm = a.warmup_epochs * steps_per_epoch

    def set_lr(step):
        if a.sched == "none":
            f = 1.0
        elif a.sched == "step":
            f = a.step_gamma ** (step // steps_per_epoch)
        else:
            f = step / max(warm, 1) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
        for pg, b in zip(opt.param_groups, base_lrs):
            pg["lr"] = b * f

    crit = nn.BCEWithLogitsLoss()
    best_score, best_auc, best_ep, bad, hist, step = -1e9, -1, -1, 0, [], 0
    t0 = time.time()
    print(f"[{a.run_name}] {a.model} params={n_params:.1f}M train={len(ds_tr)} valid={len(ds_va)} test={len(ds_te)}",
          flush=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        te, tl, n = time.time(), 0.0, 0
        for x, y, _ in dl_tr:
            set_lr(step)
            step += 1
            yt = y.float()
            if a.label_smoothing > 0:
                yt = yt * (1 - a.label_smoothing) + 0.5 * a.label_smoothing
            loss = crit(model(x).squeeze(1), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            n += len(y)
        pv, yv, _ = predict(model, dl_va, tta=False)
        auc = roc_auc_score(yv, pv)
        acc = ((pv >= 0.5) == yv).mean()
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6),
                                                         torch.tensor(yv).float()))
        hist.append({"epoch": ep, "train_loss": tl / n, "valid_loss": vloss, "valid_auc": auc, "valid_acc": acc,
                     "sec": time.time() - te})
        print(f"[{a.run_name}] ep{ep:02d} loss={tl/n:.4f} vloss={vloss:.4f} vAUC={auc:.4f} vACC={acc:.4f} "
              f"({time.time()-te:.0f}s)", flush=True)
        score = auc if a.select == "auc" else -vloss
        if score > best_score + 1e-4:
            best_score, best_auc, best_ep, bad = score, auc, ep, 0
            torch.save(model.state_dict(), os.path.join(od, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"[{a.run_name}] early stop at ep{ep} (best ep{best_ep})", flush=True)
                break
    pd.DataFrame(hist).to_csv(os.path.join(od, "history.tsv"), sep="\t", index=False)

    model.load_state_dict(torch.load(os.path.join(od, "best.pt"), map_location="cpu"))
    for nm, dl in (("valid", dl_va), ("test", dl_te)):
        p, y, f = predict(model, dl, tta=bool(a.tta))
        pd.DataFrame({"file": f, "label": y, "prob_dr": p}).to_csv(os.path.join(od, f"pred_{nm}.csv"), index=False)
    meta = {"run_name": a.run_name, "model": a.model, "params_M": n_params, "best_epoch": best_ep,
            "best_valid_auc": best_auc, "train_minutes": (time.time() - t0) / 60}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=2)
    print(f"[{a.run_name}] done {meta}", flush=True)


if __name__ == "__main__":
    main()
