"""Shared code for the proposal experiments (p3): data, augmentation, models, metrics."""
import math
import os

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset

cv2.setNumThreads(1)
P3 = "/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark/p3"
CACHE = f"{P3}/cache"
WEIGHTS = "/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark/weights"


# ----------------------------------------------------------------------------- metrics
def within_camera_auc(y, s, cam, min_each=5):
    """Pair-weighted mean of per-camera AUCs: AUC over positive/negative pairs that share a camera."""
    num = den = 0.0
    per = {}
    for c in np.unique(cam):
        m = cam == c
        npos, nneg = int(y[m].sum()), int((1 - y[m]).sum())
        if npos == 0 or nneg == 0:
            continue
        a = roc_auc_score(y[m], s[m])
        num += a * npos * nneg
        den += npos * nneg
        if npos >= min_each and nneg >= min_each:
            per[c] = a
    return (num / den if den > 0 else float("nan")), per


def safe_auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


# ----------------------------------------------------------------------------- data
def shared_mask(S, band):
    yy, xx = np.mgrid[:S, :S]
    c = (S - 1) / 2
    return ((yy - c) ** 2 + (xx - c) ** 2 <= (0.48 * S) ** 2) & (np.abs(yy - c) <= band * S / 2)


def input_mask(inp, band):
    """Mask for an input name: raw*/crop* none; fovc* circle only; fov*/fovhm* circle and band. Returns bool array or None."""
    kind = "".join(ch for ch in inp if not ch.isdigit())
    S = int("".join(ch for ch in inp if ch.isdigit()))
    if kind in ("raw", "crop"):
        return None
    return shared_mask(S, 2.0 if kind == "fovc" else band)


def load_table(ds):
    """meta + split/camera columns written by p3_02_audit.py"""
    return pd.read_csv(f"{P3}/splits/{ds}.tsv", sep="\t")


class FundusArr(Dataset):
    """Images come from cached uint8 arrays. inp: raw224 | fov224 | fovhm224 | raw512 | fov512 | raw384 | fov384"""

    def __init__(self, ds, rows, inp, train, aug="basic", two_views=False):
        self.ds, self.rows, self.train, self.aug, self.two = ds, rows.reset_index(drop=True), train, aug, two_views
        kind = "".join(ch for ch in inp if not ch.isdigit())
        self.S = int("".join(ch for ch in inp if ch.isdigit()))
        self.fov = kind.startswith("fov")
        src = self.S if self.S in (224, 512) else 512
        name = {"raw": f"raw{src}", "fov": f"fov{src}u", "fovhm": f"fovhm{src}u", "crop": f"fov{src}u", "fovc": f"fov{src}u"}[kind]
        self.path = f"{CACHE}/{ds}/{name}.npy"
        self.arr = None
        self.idx = self.rows.idx.values
        self.y = (self.rows.grade.values >= 2).astype(np.int64)
        self.grade = self.rows.grade.values.astype(np.int64)
        self.cam = self.rows.cam_idx.values.astype(np.int64)
        self.rng = np.random.default_rng()
        self.offset = 0

    def __len__(self):
        return len(self.rows)

    def _img(self, i):
        if self.arr is None:
            self.arr = np.load(self.path, mmap_mode="r")
            # from 2026-12-22 (Round 4) on; earlier runs drew this seed from os.urandom. In a worker, initial_seed() is
            # base_seed + worker id, with base_seed drawn from the loader's seeded generator.
            self.rng = np.random.default_rng([torch.initial_seed() % 2**63, len(self.rows)])
        im = np.asarray(self.arr[self.idx[i]])
        if im.shape[0] != self.S:
            im = cv2.resize(im, (self.S, self.S), interpolation=cv2.INTER_AREA)
        return im

    def _augment(self, im):
        r, S = self.rng, self.S
        if self.aug == "none":
            return im
        ang = r.uniform(-15, 15) if self.aug == "basic" else r.uniform(-180, 180)
        sc = 1 / math.sqrt(r.uniform(0.85, 1.0)) if self.aug == "basic" else r.uniform(0.9, 1.2)
        M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, sc)
        M[:, 2] += r.uniform(-0.03, 0.03, 2) * S
        im = cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
        if r.random() < 0.5:
            im = im[:, ::-1]
        if r.random() < 0.5:
            im = im[::-1]
        if self.aug == "fundus":
            im = fundus_aug(np.ascontiguousarray(im), r)
        return np.ascontiguousarray(im)

    def __getitem__(self, i):
        im = self._img(i)
        if not self.train:
            return torch.from_numpy(np.array(im)), self.y[i], self.grade[i], self.cam[i], i
        a = torch.from_numpy(self._augment(im))
        if self.two:
            a = torch.stack([a, torch.from_numpy(self._augment(im))])
        return a, self.y[i], self.grade[i], self.cam[i], i + self.offset


def fundus_aug(im, r):
    """GDRNet-style fundus augmentation: colour, blur/sharpen, halo, hole, spot, and image degradation."""
    S = im.shape[0]
    x = im.astype(np.float32) / 255.0
    fov = x.max(axis=2, keepdims=True) > 0.04
    yy, xx = np.mgrid[:S, :S].astype(np.float32)
    if r.random() < 0.8:  # brightness / contrast / saturation / per-channel gain (hue-like)
        x = x * r.uniform(0.75, 1.25)
        m = x.mean()
        x = (x - m) * r.uniform(0.75, 1.25) + m
        g = x.mean(axis=2, keepdims=True)
        x = (x - g) * r.uniform(0.7, 1.3) + g
        x = x * r.uniform(0.9, 1.1, (1, 1, 3)).astype(np.float32)
        x = np.clip(x, 0, 1) ** r.uniform(0.8, 1.25)
    if r.random() < 0.3:  # halo: bright ring towards the rim
        cx, cy = S / 2 + r.uniform(-0.1, 0.1) * S, S / 2 + r.uniform(-0.1, 0.1) * S
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / S
        ring = np.exp(-((d - r.uniform(0.35, 0.5)) ** 2) / (2 * r.uniform(0.03, 0.08) ** 2))
        x = x + r.uniform(0.1, 0.35) * ring[..., None] * np.array([1.0, 0.9, 0.7], np.float32)
    if r.random() < 0.3:  # hole: dark blob
        cx, cy = r.uniform(0.2, 0.8, 2) * S
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        x = x * (1 - r.uniform(0.3, 0.7) * np.exp(-d2 / (2 * (r.uniform(0.08, 0.2) * S) ** 2)))[..., None]
    if r.random() < 0.3:  # spots: dust-like bright or dark specks
        for _ in range(r.integers(3, 12)):
            cx, cy = r.uniform(0.1, 0.9, 2) * S
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            x = x + r.uniform(-0.25, 0.3) * np.exp(-d2 / (2 * (r.uniform(0.006, 0.02) * S) ** 2))[..., None]
    k = r.random()
    if k < 0.25:
        x = cv2.GaussianBlur(x, (0, 0), r.uniform(0.3, 1.6) * S / 224)
    elif k < 0.4:
        x = np.clip(x + r.uniform(0.5, 1.5) * (x - cv2.GaussianBlur(x, (0, 0), 1.5 * S / 224)), 0, 1)
    x = np.clip(x, 0, 1) * fov
    out = (x * 255).astype(np.uint8)
    if r.random() < 0.3:  # JPEG degradation
        ok, enc = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(25, 75))])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    if r.random() < 0.2:
        out = np.clip(out.astype(np.float32) + r.normal(0, r.uniform(2, 8), out.shape), 0, 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- models
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


class Net(nn.Module):
    """body -> embedding -> head. n_out: 1 (bce), 4 (ordinal cumulative logits), 5 (grades)."""

    def __init__(self, arch, n_out, img_size, n_cam=0, lora=0, drop=0.2):
        super().__init__()
        self.arch, self.clip = arch, arch.startswith("clip:")
        if arch.startswith("yolo:"):
            from ultralytics import YOLO
            seq = YOLO(f"{WEIGHTS}/{arch[5:]}-cls.pt").model.model
            for p in seq.parameters():
                p.requires_grad_(True)
            self.body_seq, cls = seq[:-1], seq[-1]
            self.yconv, self.ypool = cls.conv, cls.pool
            dim = cls.linear.in_features
            self.mean, self.std = (0, 0, 0), (1, 1, 1)
        elif self.clip:
            import open_clip
            m, _, _ = open_clip.create_model_and_transforms(arch[5:], pretrained="openai")
            self.clipm = m.float()
            self.tok = open_clip.get_tokenizer(arch[5:])
            if img_size != 224:
                raise ValueError("CLIP runs at 224 px")
            dim = m.visual.output_dim
            self.mean, self.std = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
            names = ["no diabetic retinopathy", "mild diabetic retinopathy", "moderate diabetic retinopathy",
                     "severe diabetic retinopathy", "proliferative diabetic retinopathy"]
            tmpl = ["a fundus photograph with {}.", "a retinal image showing {}.", "a photo of a retina with {}.",
                    "fundus image, {}."]
            self.register_buffer("prompts", torch.stack([self.tok([t.format(n) for n in names]) for t in tmpl]))
        else:
            import timm
            kw = {"img_size": img_size} if any(k in arch for k in ("vit", "deit", "swin")) else {}
            self.body = timm.create_model(arch, pretrained=True, num_classes=0, **kw)
            dim = getattr(self.body, "head_hidden_size", None) or self.body.num_features
            cfg = self.body.pretrained_cfg
            self.mean, self.std = cfg["mean"], cfg["std"]
            if lora:
                for p in self.body.parameters():
                    p.requires_grad_(False)
                for blk in self.body.blocks:
                    blk.attn.qkv = LoRALinear(blk.attn.qkv, lora, 2 * lora)
        self.dim, self.n_out = dim, n_out
        self.drop = nn.Dropout(drop)
        self.head = None if self.clip else nn.Linear(dim, n_out)
        self.cam_head = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, n_cam)) if n_cam else None
        self.proj = None
        self.register_buffer("m_", torch.tensor(self.mean).view(1, 3, 1, 1))
        self.register_buffer("s_", torch.tensor(self.std).view(1, 3, 1, 1))

    def prep(self, xb, mask=None):
        """uint8 NHWC -> normalised NCHW float; mask = shared FOV mask (1,1,S,S) or None"""
        x = xb.permute(0, 3, 1, 2).float() / 255.0
        if mask is not None:
            x = x * mask
        return (x - self.m_) / self.s_

    def embed(self, x):
        if self.arch.startswith("yolo:"):
            return self.ypool(self.yconv(self.body_seq(x))).flatten(1)
        if self.clip:
            return F.normalize(self.clipm.encode_image(x), dim=-1)
        return self.body(x)

    def text_emb(self, k=None):
        k = np.random.randint(len(self.prompts)) if k is None else k
        return F.normalize(self.clipm.encode_text(self.prompts[k]), dim=-1)

    def logits(self, e):
        if self.clip:
            t = self.text_emb() if self.training else torch.stack(
                [self.text_emb(k) for k in range(len(self.prompts))]).mean(0)
            return self.clipm.logit_scale.exp().clamp(max=100) * e @ F.normalize(t, dim=-1).T
        return self.head(self.drop(e))

    def forward(self, x):
        e = self.embed(x)
        return self.logits(e), e

    def body_params(self):
        hid = {id(p) for m in (self.head, self.cam_head, self.proj) if m is not None for p in m.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in hid]

    def head_params(self):
        return [p for m in (self.head, self.cam_head, self.proj) if m is not None for p in m.parameters()]


def ref_score(logits):
    """Referable-DR score (log-odds like) from any head type."""
    if logits.shape[1] == 1:
        return logits[:, 0]
    if logits.shape[1] == 4:
        return logits[:, 1]
    lp = F.log_softmax(logits, 1)
    return torch.logsumexp(lp[:, 2:], 1) - torch.logsumexp(lp[:, :2], 1)


def dcor2(x, c):
    """Squared sample distance correlation between embeddings x (n,d) and one-hot cameras c (n,k)."""
    def cen(a):
        d = torch.cdist(a, a)
        return d - d.mean(0, keepdim=True) - d.mean(1, keepdim=True) + d.mean()
    A, B = cen(x), cen(c)
    return (A * B).mean() / torch.sqrt((A * A).mean() * (B * B).mean() + 1e-12)


def supcon(z, labels, T=0.1):
    z = F.normalize(z, dim=1)
    sim = z @ z.T / T
    eye = torch.eye(len(z), dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    lp = sim - torch.logsumexp(sim, 1, keepdim=True)
    n = pos.sum(1).clamp(min=1)
    return -((lp * pos).sum(1) / n)[pos.sum(1) > 0].mean()


TTA_VIEWS = ("id", "h", "v", "hv", "r+", "r-")


def tta_view(x, v):
    if v == "h":
        return torch.flip(x, dims=[3])
    if v == "v":
        return torch.flip(x, dims=[2])
    if v == "hv":
        return torch.flip(x, dims=[2, 3])
    if v in ("r+", "r-"):
        import torchvision.transforms.functional as TF
        return TF.rotate(x, 10.0 if v == "r+" else -10.0, interpolation=TF.InterpolationMode.BILINEAR)
    return x


@torch.no_grad()
def predict(model, loader, mask=None, tta=False):
    """Returns dict(score, score_tta, emb, y, grade, cam, pos) for one evaluation set."""
    model.eval()
    out = {k: [] for k in ("score", "score_tta", "emb", "y", "grade", "cam", "pos")}
    for xb, y, g, c, i in loader:
        x8 = xb.permute(0, 3, 1, 2).float() / 255.0
        views = TTA_VIEWS if tta else ("id",)
        sc = []
        for v in views:
            x = tta_view(x8, v)
            if mask is not None:
                x = x * mask
            lg, e = model((x - model.m_) / model.s_)
            sc.append(ref_score(lg))
            if v == "id":
                out["emb"].append(e.numpy().astype(np.float16))
        out["score"].append(sc[0].numpy())
        out["score_tta"].append(torch.stack(sc).mean(0).numpy())
        for k, v in (("y", y), ("grade", g), ("cam", c), ("pos", i)):
            out[k].append(v.numpy())
    return {k: np.concatenate(v) for k, v in out.items()}
