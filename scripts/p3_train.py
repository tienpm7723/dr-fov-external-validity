#!/usr/bin/env python
"""Proposal experiments: one training script for the baseline and the sixteen trials.

Label: referable DR (grade >= 2). Checkpoint selection: within-camera AUC on the APTOS validation split
(the rule fixed in the proposal). Stage 1 runs pass --eval_sets valid so that no test data are read.

Trial -> flags
  T1 --input fov224          T2 --input fovhm224        T3 --input raw512       T4 --aug fundus
  T5 --loss ordinal | dah    T6 --reweight 1            T7 --balanced 1 --dcor 1
  T8 --dann 1 | --gdro 1     T9 --holdout 0.2 (then p3_dfr.py)   T10 --train_sets aptos,ddr
  T11 score_tta column       T12 --lpft_epochs 5        T13 p3_soup.py | --swad 1
  T14 --arch clip:ViT-B-16 --loss ce5 (then p3_wise.py) T15 --opt gsam          T16 --lora 8 --input raw384
"""
import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Sampler

import p3_lib as L


class CellSampler(Sampler):
    """Camera-by-label balanced batches: draw a cell uniformly, then an image within it."""

    def __init__(self, cells, n, seed):
        self.groups = [np.where(cells == c)[0] for c in np.unique(cells)]
        self.n, self.rng = n, np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __iter__(self):
        g = self.rng.integers(len(self.groups), size=self.n)
        return iter(int(self.rng.choice(self.groups[k])) for k in g)


class Repeat(Sampler):
    """Every image k times per epoch (step-matched control for the two-source runs)."""

    def __init__(self, n, k, seed):
        self.n, self.k, self.rng = n, k, np.random.default_rng(seed)

    def __len__(self):
        return self.n * self.k

    def __iter__(self):
        return iter(np.concatenate([self.rng.permutation(self.n) for _ in range(self.k)]).tolist())


class TwoSource(Sampler):
    """All APTOS images plus an equally large random draw from the second source, reshuffled every epoch."""

    def __init__(self, n_first, n_total, seed):
        self.a, self.n, self.rng = n_first, n_total, np.random.default_rng(seed)

    def __len__(self):
        return 2 * self.a

    def __iter__(self):
        idx = np.concatenate([np.arange(self.a), self.rng.choice(np.arange(self.a, self.n), self.a, replace=False)])
        self.rng.shuffle(idx)
        return iter(idx.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out", default=f"{L.P3}/runs")
    ap.add_argument("--arch", default="resnet18.a1_in1k")
    ap.add_argument("--input", default="raw224")
    ap.add_argument("--train_sets", default="aptos")
    ap.add_argument("--eval_sets", default="valid", help="comma list of: valid,test,idrid,messidor2")
    ap.add_argument("--aug", default="basic", choices=["none", "basic", "fundus"])
    ap.add_argument("--loss", default="bce", choices=["bce", "ordinal", "dah", "ce5"])
    ap.add_argument("--reweight", type=int, default=0)
    ap.add_argument("--balanced", type=int, default=0)
    ap.add_argument("--dcor", type=float, default=0.0)
    ap.add_argument("--dann", type=float, default=0.0)
    ap.add_argument("--gdro", type=int, default=0)
    ap.add_argument("--min_cell", type=int, default=30)
    ap.add_argument("--holdout", type=float, default=0.0)
    ap.add_argument("--aptos_repeat", type=int, default=1, help="single source: see every image k times per epoch")
    ap.add_argument("--ddr_frac", type=float, default=1.0, help="fixed random share of the DDR training images")
    ap.add_argument("--lpft_epochs", type=int, default=0)
    ap.add_argument("--swad", type=int, default=0)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "gsam"])
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--lora", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head_lr_mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=1)
    ap.add_argument("--select", default="wc_auc", choices=["wc_auc", "auc"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save_weights", type=int, default=1)
    ap.add_argument("--full_schedule", type=int, default=0,
                    help="1: apply the early-stopping rule to best.pt but train all epochs and also keep last.pt")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    od = os.path.join(a.out, a.run_name)
    os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "meta.json")):
        print("already done"); return
    json.dump(vars(a), open(os.path.join(od, "config.json"), "w"), indent=2)

    S = int("".join(ch for ch in a.input if ch.isdigit()))
    geo = json.load(open(f"{L.P3}/splits/geometry.json"))
    mask = L.input_mask(a.input, geo["band"])
    mask = torch.from_numpy(mask).float().view(1, 1, S, S) if mask is not None else None

    # ---- data
    ap_t = L.load_table("aptos")
    tr_rows = ap_t[ap_t.split == "train"]
    hold_rows = None
    if a.holdout > 0:  # T9: keep part of the training split aside for last-layer retraining (fixed, seed-free)
        h = tr_rows.hold == 1
        hold_rows, tr_rows = tr_rows[h], tr_rows[~h]
    two = a.loss == "dah"
    dsets = [L.FundusArr("aptos", tr_rows, a.input, True, a.aug, two)]
    if "ddr" in a.train_sets:
        dd = L.load_table("ddr")
        dd_tr = dd[dd.split == "train"]
        if a.ddr_frac < 1:  # the same subset for every seed
            dd_tr = dd_tr.sample(frac=a.ddr_frac, random_state=0).sort_values("idx")
        dsets.append(L.FundusArr("ddr", dd_tr, a.input, True, a.aug, two))
        dsets[1].offset = len(dsets[0])
    y_tr = np.concatenate([d.y for d in dsets]); g_tr = np.concatenate([d.grade for d in dsets])
    cam_tr = np.concatenate([d.cam for d in dsets])
    n_cam = int(max(cam_tr.max(), ap_t.cam_idx.max())) + 1
    cell = cam_tr * 2 + y_tr
    cnt = np.bincount(cell, minlength=2 * n_cam).astype(float)
    # T6 weights: P(c)P(y)/P(c,y), clipped
    pc, py = np.bincount(cam_tr, minlength=n_cam) / len(y_tr), np.bincount(y_tr, minlength=2) / len(y_tr)
    w_cell = np.array([pc[c // 2] * py[c % 2] / max(cnt[c] / len(y_tr), 1e-9) for c in range(2 * n_cam)])
    w_s = np.clip(w_cell[cell], 0, 10.0); w_s = torch.tensor(w_s / w_s.mean(), dtype=torch.float32)
    # per-camera grade priors for the domain-aware logit adjustment in "dah"
    prior = np.ones((n_cam, 5))
    np.add.at(prior, (cam_tr, g_tr), 1.0)
    logprior = torch.tensor(np.log(prior / prior.sum(1, keepdims=True)), dtype=torch.float32)
    train_ds = ConcatDataset(dsets) if len(dsets) > 1 else dsets[0]
    n_train = len(train_ds)
    sampler = None
    n_ap = len(dsets[0])
    n_epoch = n_ap if len(dsets) == 1 else 2 * n_ap  # two sources: every epoch = all APTOS + as many DDR draws
    if a.balanced:  # cells below --min_cell are pooled per label so that tiny cells are not over-sampled
        cells_s = np.where(cnt[cell] >= a.min_cell, cell, 2 * n_cam + y_tr)
        sampler = CellSampler(cells_s, n_epoch, a.seed)
    elif len(dsets) > 1:
        sampler = TwoSource(n_ap, n_train, a.seed)
    elif a.aptos_repeat > 1:
        sampler = Repeat(n_ap, a.aptos_repeat, a.seed)
    g = torch.Generator().manual_seed(a.seed)
    dl_tr = DataLoader(train_ds, batch_size=a.batch, shuffle=sampler is None, sampler=sampler, num_workers=a.workers,
                       generator=g, drop_last=True, persistent_workers=a.workers > 0)

    def ev_loader(ds, rows):
        return DataLoader(L.FundusArr(ds, rows, a.input, False), batch_size=64, num_workers=min(2, a.workers))
    ev = {"valid": ev_loader("aptos", ap_t[ap_t.split == "valid"])}
    for s in a.eval_sets.split(","):
        if s == "test":
            ev["test"] = ev_loader("aptos", ap_t[ap_t.split == "test"])
        elif s in ("idrid", "messidor2"):
            ev[s] = ev_loader(s, L.load_table(s))
    if hold_rows is not None:
        ev["hold"] = ev_loader("aptos", hold_rows)
        if "ddr" in a.train_sets:
            ev["ddrhold"] = ev_loader("ddr", dd[dd.split == "hold"])

    # ---- model
    n_out = {"bce": 1, "ordinal": 4, "dah": 5, "ce5": 5}[a.loss]
    model = L.Net(a.arch, n_out, S, n_cam=n_cam if a.dann > 0 else 0, lora=a.lora)
    if a.loss == "dah":
        model.proj = torch.nn.Sequential(torch.nn.Linear(model.dim, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128))
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    body, head = model.body_params(), model.head_params()
    groups = [{"params": body, "lr": a.lr}]
    if head:
        groups.append({"params": head, "lr": a.lr * a.head_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    spe = len(dl_tr)
    ft_epochs = a.epochs
    total, warm = ft_epochs * spe, a.warmup_epochs * spe

    def lr_factor(step):
        if a.swad:
            return min(1.0, step / max(warm, 1))
        return step / max(warm, 1) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))

    gdro_q = torch.ones(2 * n_cam + 2) / (2 * n_cam + 2)
    cell_t = torch.tensor(cell)

    def loss_fn(xb, y, gr, cam, pos, step):
        """returns the loss for one batch (closure over the model, used twice per step by GSAM)"""
        if two:
            xb = torch.cat([xb[:, 0], xb[:, 1]]); y2 = torch.cat([y, y]); gr2 = torch.cat([gr, gr]); cam2 = torch.cat([cam, cam])
        else:
            y2, gr2, cam2 = y, gr, cam
        x = model.prep(xb, mask)
        e = model.embed(x)
        lg = model.logits(e)
        if a.loss == "bce":
            per = F.binary_cross_entropy_with_logits(lg[:, 0], y2.float(), reduction="none")
        elif a.loss == "ordinal":
            tgt = (gr2[:, None] > torch.arange(4)[None, :]).float()
            per = F.binary_cross_entropy_with_logits(lg, tgt, reduction="none").mean(1)
        elif a.loss == "ce5":
            per = F.cross_entropy(lg, gr2, reduction="none")
        else:  # dah: domain-aware (per-camera prior) logit-adjusted CE + class-aware alignment of the two views
            per = F.cross_entropy(lg + logprior[cam2], gr2, reduction="none")
        if a.reweight:
            per = per * w_s[pos]
        if a.gdro:
            cb = cell_t[pos]
            gl = torch.zeros(len(gdro_q)).index_add_(0, cb, per) / torch.bincount(cb, minlength=len(gdro_q)).clamp(min=1)
            present = torch.bincount(cb, minlength=len(gdro_q)) > 0
            with torch.no_grad():
                gdro_q[present] *= torch.exp(0.01 * gl[present].detach())
                gdro_q.div_(gdro_q.sum())
            loss = (gdro_q * gl).sum() / gdro_q[present].sum().clamp(min=1e-6)
        else:
            loss = per.mean()
        if a.loss == "dah":
            loss = loss + 0.5 * L.supcon(model.proj(e), gr2)
        if a.dcor > 0:
            loss = loss + a.dcor * L.dcor2(e, F.one_hot(cam2, n_cam).float())
        if a.dann > 0:
            p = step / max(total, 1)
            lam = a.dann * (2 / (1 + math.exp(-10 * p)) - 1)
            loss = loss + F.cross_entropy(model.cam_head(L.GradReverse.apply(e, lam)), cam2)
        return loss

    def evaluate(name, tta=False):
        r = L.predict(model, ev[name], mask, tta)
        wc, _ = L.within_camera_auc(r["y"], r["score"], r["cam"])
        return r, wc, L.safe_auc(r["y"], r["score"])

    trainable = [p for p in model.parameters() if p.requires_grad]
    hist, step, best, best_ep, bad = [], 0, -1e9, -1, 0
    stopped = False  # --full_schedule: the early-stopping rule has fired, best.pt is final
    swad_states, t0 = [], time.time()
    print(f"[{a.run_name}] {a.arch} params={n_params:.1f}M trainable={n_trainable:.2f}M train={n_train} "
          f"valid={len(ev['valid'].dataset)}", flush=True)

    # ---- T12: linear probe first (backbone frozen, eval mode), then fine-tune from that head
    for ep in range(1, a.lpft_epochs + 1):
        model.eval()
        for xb, y, gr, cam, pos in dl_tr:
            with torch.no_grad():
                e = model.embed(model.prep(xb, mask))
            lg = model.head(e)
            if a.loss == "bce":
                loss = F.binary_cross_entropy_with_logits(lg[:, 0], y.float())
            else:
                loss = F.binary_cross_entropy_with_logits(lg, (gr[:, None] > torch.arange(4)[None, :]).float())
            for pg, b in zip(opt.param_groups, base_lrs):
                pg["lr"] = base_lrs[-1]
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        _, wc, auc = evaluate("valid")
        print(f"[{a.run_name}] probe ep{ep} vWC={wc:.4f} vAUC={auc:.4f}", flush=True)
    if a.lpft_epochs:  # fine-tune stage: one learning rate for body and head
        base_lrs = [a.lr for _ in base_lrs]

    for ep in range(1, ft_epochs + 1):
        model.train()
        te, tl, n = time.time(), 0.0, 0
        ep_avg, k = None, 0
        for xb, y, gr, cam, pos in dl_tr:
            f = lr_factor(step)
            for pg, b in zip(opt.param_groups, base_lrs):
                pg["lr"] = b * f
            loss = loss_fn(xb, y, gr, cam, pos, step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if a.opt == "gsam":  # surrogate-gap guided SAM (Zhuang et al. 2022), alpha = 0.4, rho follows the lr schedule
                rho = a.rho * (0.1 + 0.9 * f)
                g0 = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in trainable]
                gn = torch.sqrt(sum((g_ ** 2).sum() for g_ in g0)) + 1e-12
                with torch.no_grad():
                    for p, g_ in zip(trainable, g0):
                        p.add_(g_ * (rho / gn))
                opt.zero_grad(set_to_none=True)
                loss_fn(xb, y, gr, cam, pos, step).backward()
                with torch.no_grad():
                    for p, g_ in zip(trainable, g0):
                        p.sub_(g_ * (rho / gn))
                    gp = [p.grad if p.grad is not None else torch.zeros_like(p) for p in trainable]
                    dot = sum((x_ * y_).sum() for x_, y_ in zip(g0, gp))
                    pn = sum((x_ ** 2).sum() for x_ in gp) + 1e-12
                    for p, g_, gq in zip(trainable, g0, gp):  # g_perp = part of g orthogonal to g_p
                        if p.grad is not None:
                            p.grad.copy_(gq - 0.4 * (g_ - dot / pn * gq))
            opt.step()
            step += 1
            tl += loss.item() * len(y); n += len(y)
            if a.swad:
                with torch.no_grad():
                    sd = {kk: v.detach().float().clone() for kk, v in model.state_dict().items()}
                    if ep_avg is None:
                        ep_avg = sd
                    else:
                        for kk in ep_avg:
                            ep_avg[kk] += sd[kk]
                    k += 1
        r, wc, auc = evaluate("valid")
        vloss = float(F.binary_cross_entropy_with_logits(torch.tensor(r["score"]), torch.tensor(r["y"]).float()))
        hist.append(dict(epoch=ep, train_loss=tl / n, valid_loss=vloss, valid_auc=auc, valid_wc_auc=wc, sec=time.time() - te))
        print(f"[{a.run_name}] ep{ep:02d} loss={tl/n:.4f} vloss={vloss:.4f} vAUC={auc:.4f} vWC={wc:.4f} ({time.time()-te:.0f}s)",
              flush=True)
        if a.swad:
            swad_states.append({kk: v / k for kk, v in ep_avg.items()})
        score = wc if a.select == "wc_auc" else auc
        if stopped:
            continue
        if score > best + 1e-4:
            best, best_ep, bad = score, ep, 0
            torch.save(model.state_dict(), os.path.join(od, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"[{a.run_name}] early stop at ep{ep} (best ep{best_ep})", flush=True)
                if not a.full_schedule:
                    break
                stopped = True
    pd.DataFrame(hist).to_csv(os.path.join(od, "history.tsv"), sep="\t", index=False)

    last_meta = {}
    if a.full_schedule:  # score the final-epoch weights first, then fall through to the selected checkpoint
        torch.save(model.state_dict(), os.path.join(od, "last.pt"))
        for name in ev:
            r, wc, auc = evaluate(name)
            np.savez_compressed(os.path.join(od, f"predlast_{name}.npz"), **{k: v for k, v in r.items() if k != "emb"})
            last_meta[f"last_{name}_wc_auc"], last_meta[f"last_{name}_auc"] = wc, auc
    model.load_state_dict(torch.load(os.path.join(od, "best.pt"), map_location="cpu"))
    meta = dict(run_name=a.run_name, arch=a.arch, params_M=n_params, trainable_M=n_trainable, best_epoch=best_ep,
                best_valid_score=best, epochs_run=len(hist), **last_meta)
    if a.swad:  # average the per-epoch mean weights over the window where validation loss is within 1.2x of its minimum
        vl = np.array([h["valid_loss"] for h in hist])
        kbest = int(vl.argmin()); lo = hi = kbest
        while lo > 0 and vl[lo - 1] <= 1.2 * vl[kbest]:
            lo -= 1
        while hi < len(vl) - 1 and vl[hi + 1] <= 1.2 * vl[kbest]:
            hi += 1
        avg = copy.deepcopy(swad_states[lo])
        for st in swad_states[lo + 1:hi + 1]:
            for kk in avg:
                avg[kk] += st[kk]
        ref = model.state_dict()
        model.load_state_dict({kk: (v / (hi - lo + 1)).to(ref[kk].dtype) for kk, v in avg.items()})
        torch.save(model.state_dict(), os.path.join(od, "best.pt"))
        meta.update(swad_window=[lo + 1, hi + 1])
        del swad_states
    for name in ev:
        r, wc, auc = evaluate(name, tta=True)
        np.savez_compressed(os.path.join(od, f"pred_{name}.npz"), **r)
        meta[f"{name}_wc_auc"], meta[f"{name}_auc"] = wc, auc
    if not a.save_weights:
        os.remove(os.path.join(od, "best.pt"))
    meta["train_minutes"] = (time.time() - t0) / 60
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=2)
    print(f"[{a.run_name}] done {meta}", flush=True)


if __name__ == "__main__":
    main()
