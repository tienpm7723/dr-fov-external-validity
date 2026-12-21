#!/usr/bin/env python
"""Trials that act after training.

  dfr   T9   refit the linear head on camera-by-label balanced subsets of the held-out 20% (base run: --holdout 0.2)
  soup  T13  greedy model soup over runs that share one initialisation (ranked and accepted on validation)
  wise  T14  WiSE-FT: interpolate fine-tuned CLIP weights with the zero-shot weights, alpha chosen on validation
Each writes a run folder with pred_<set>.npz + meta.json in the same format as p3_train.py.
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

import p3_lib as L

RUNS = f"{L.P3}/runs"


def loaders(cfg, sets):
    t = L.load_table("aptos")
    ev = {}
    for s in sets:
        if s in ("valid", "test"):
            ev[s] = DataLoader(L.FundusArr("aptos", t[t.split == s], cfg["input"], False), batch_size=64, num_workers=2)
        else:
            ev[s] = DataLoader(L.FundusArr(s, L.load_table(s), cfg["input"], False), batch_size=64, num_workers=2)
    return ev


def build(cfg):
    S = int("".join(ch for ch in cfg["input"] if ch.isdigit()))
    n_out = {"bce": 1, "ordinal": 4, "dah": 5, "ce5": 5}[cfg["loss"]]
    geo = json.load(open(f"{L.P3}/splits/geometry.json"))
    mask = L.input_mask(cfg["input"], geo["band"])
    mask = torch.from_numpy(mask).float().view(1, 1, S, S) if mask is not None else None
    return L.Net(cfg["arch"], n_out, S, lora=cfg.get("lora", 0)), mask


def finish(od, model, mask, ev, meta):
    for name, dl in ev.items():
        r = L.predict(model, dl, mask, tta=True)
        np.savez_compressed(os.path.join(od, f"pred_{name}.npz"), **r)
        meta[f"{name}_wc_auc"] = L.within_camera_auc(r["y"], r["score"], r["cam"])[0]
        meta[f"{name}_auc"] = L.safe_auc(r["y"], r["score"])
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=2)
    print(meta, flush=True)


def val_wc(model, mask, dl):
    r = L.predict(model, dl, mask)
    return L.within_camera_auc(r["y"], r["score"], r["cam"])[0]


def cmd_dfr(a):
    base = os.path.join(RUNS, a.base)
    od = os.path.join(RUNS, a.out); os.makedirs(od, exist_ok=True)
    hs = [np.load(os.path.join(base, f)) for f in ("pred_hold.npz", "pred_ddrhold.npz") if os.path.exists(os.path.join(base, f))]
    X = np.concatenate([h["emb"].astype(np.float32) for h in hs])
    y, cam = np.concatenate([h["y"] for h in hs]), np.concatenate([h["cam"] for h in hs])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    cell = cam * 2 + y
    ids, cnt = np.unique(cell, return_counts=True)
    use = ids[cnt >= a.min_cell]
    # only cameras that have both labels can be balanced
    use = np.array([c for c in use if (c ^ 1) in use])
    n = int(min(cnt[np.isin(ids, use)]))
    rng = np.random.default_rng(0)
    W, B = [], []
    for _ in range(a.reps):
        idx = np.concatenate([rng.choice(np.where(cell == c)[0], n, replace=False) for c in use])
        clf = LogisticRegression(C=a.C, max_iter=3000).fit((X[idx] - mu) / sd, y[idx])
        W.append(clf.coef_[0]); B.append(clf.intercept_[0])
    w, b = np.mean(W, 0), np.mean(B)
    meta = dict(run_name=a.out, base=a.base, cells=len(use), n_per_cell=n)
    for f in sorted(os.listdir(base)):
        if f.startswith("pred_") and "hold" not in f:
            r = dict(np.load(os.path.join(base, f)))
            r["score"] = ((r["emb"].astype(np.float32) - mu) / sd) @ w + b
            r["score_tta"] = r["score"]
            np.savez_compressed(os.path.join(od, f), **r)
            nm = f[5:-4]
            meta[f"{nm}_wc_auc"] = L.within_camera_auc(r["y"], r["score"], r["cam"])[0]
            meta[f"{nm}_auc"] = L.safe_auc(r["y"], r["score"])
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=2)
    print(meta)


def cmd_soup(a):
    names = a.runs.split(",")
    cfg = json.load(open(os.path.join(RUNS, names[0], "config.json")))
    torch.set_num_threads(a.threads)
    model, mask = build(cfg)
    ev = loaders(cfg, a.eval_sets.split(","))
    vals = {n: json.load(open(os.path.join(RUNS, n, "meta.json")))["valid_wc_auc"] for n in names}
    order = sorted(names, key=lambda n: -vals[n])
    sds = {n: torch.load(os.path.join(RUNS, n, "best.pt"), map_location="cpu") for n in order}

    def mean_sd(members):
        out = {}
        for k, v in sds[members[0]].items():
            st = torch.stack([sds[m][k].float() for m in members]).mean(0)
            out[k] = st.to(v.dtype)
        return out
    soup, best = [order[0]], vals[order[0]]
    model.load_state_dict(sds[order[0]]); best = val_wc(model, mask, ev["valid"])
    for n in order[1:]:
        model.load_state_dict(mean_sd(soup + [n]))
        v = val_wc(model, mask, ev["valid"])
        print("try", n, round(v, 4), "current", round(best, 4), flush=True)
        if v >= best:
            soup, best = soup + [n], v
    model.load_state_dict(mean_sd(soup))
    od = os.path.join(RUNS, a.out); os.makedirs(od, exist_ok=True)
    json.dump(cfg, open(os.path.join(od, "config.json"), "w"), indent=2)
    torch.save(model.state_dict(), os.path.join(od, "best.pt"))
    finish(od, model, mask, ev, dict(run_name=a.out, members=soup, candidates=order))


def mix(zs, ft, al):
    """Interpolate floating-point tensors only; integer buffers (e.g. the tokenised prompts) are copied unchanged.
    (Fixed 2026-12-20: integer buffers were interpolated and truncated before, which corrupted alpha = 0.1 and 0.9.)"""
    return {k: ((1 - al) * zs[k] + al * ft[k].to(zs[k].dtype)) if zs[k].is_floating_point() else ft[k].clone() for k in zs}


def cmd_wise(a):
    cfg = json.load(open(os.path.join(RUNS, a.base, "config.json")))
    torch.set_num_threads(a.threads)
    model, mask = build(cfg)
    ev = loaders(cfg, a.eval_sets.split(","))
    zs = {k: v.clone() for k, v in model.state_dict().items()}
    ft = torch.load(os.path.join(RUNS, a.base, "best.pt"), map_location="cpu")
    res = {}
    for al in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        model.load_state_dict(mix(zs, ft, al))
        res[al] = val_wc(model, mask, ev["valid"])
        print("alpha", al, round(res[al], 4), flush=True)
    al = max(res, key=res.get)
    model.load_state_dict(mix(zs, ft, al))
    od = os.path.join(RUNS, a.out); os.makedirs(od, exist_ok=True)
    json.dump(cfg, open(os.path.join(od, "config.json"), "w"), indent=2)
    finish(od, model, mask, ev, dict(run_name=a.out, base=a.base, alpha=al, valid_by_alpha=res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dfr", "soup", "wise"])
    ap.add_argument("--base"); ap.add_argument("--runs"); ap.add_argument("--out", required=True)
    ap.add_argument("--eval_sets", default="valid")
    ap.add_argument("--min_cell", type=int, default=8); ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--C", type=float, default=0.1); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    {"dfr": cmd_dfr, "soup": cmd_soup, "wise": cmd_wise}[a.cmd](a)
