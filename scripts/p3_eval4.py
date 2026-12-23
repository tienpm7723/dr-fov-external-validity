#!/usr/bin/env python
"""Round 4 analysis, as fixed in p3/PLAN_external_validation.md (written before the external data were downloaded).
Usage: p3_eval4.py <out_name> [--root DIR]   (--root: alternative p3 directory, used for the simulation test)"""
import multiprocessing as mp
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import p3_lib as L

out = sys.argv[1]
P3 = sys.argv[sys.argv.index("--root") + 1] if "--root" in sys.argv else L.P3
NEW = ["eyepacs", "deepdrid", "sustech", "paraguay", "fdr26"]
OLD = ["messidor2", "idrid"]
ARMS = ["T0", "Fcrop", "D", "FDcrop"]
CON = {"crop+DDR": dict(FDcrop=1, T0=-1), "crop alone": dict(Fcrop=1, T0=-1), "DDR alone": dict(D=1, T0=-1),
       "crop, given DDR": dict(FDcrop=1, D=-1), "interaction": dict(FDcrop=1, D=-1, Fcrop=-1, T0=1),
       "crop, mean effect": dict(FDcrop=.5, D=-.5, Fcrop=.5, T0=-.5)}
# retina width strata: thirds in EyePACS (plan, mechanism a); narrow and wide cameras in FDR26 (exploratory, added 2026-12-23)
SPLIT = {"eyepacs": lambda w: pd.qcut(w.rank(method="first"), 3, labels=False).values,
         "fdr26": lambda w: (w.values > 0.85).astype(int)}
NB = 1000
PROCS = int(os.environ.get("PROCS", 16))
reg = pd.read_csv(f"{P3}/registry/stage6.tsv", sep="\t")
T = {d: pd.read_csv(f"{P3}/splits/{d}.tsv", sep="\t") for d in NEW + OLD}


def wauc(s, y, W, block=64):
    """AUC for each row of the weight matrix W (B x n); ties count one half. Agrees with scikit-learn to 1e-15."""
    o = np.argsort(s, kind="stable"); s = s[o]; p = y[o] == 1
    ps, ns = o[p], o[~p]  # positives and negatives in score order
    lo, hi = np.searchsorted(s[~p], s[p], "left"), np.searchsorted(s[~p], s[p], "right")
    r = np.empty(len(W))
    for k in range(0, len(W), block):
        w = W[k:k + block]; wp = w[:, ps]
        c = np.zeros((len(w), len(ns) + 1)); np.cumsum(w[:, ns], 1, dtype=np.float64, out=c[:, 1:])
        r[k:k + block] = (wp * (c[:, lo] + c[:, hi])).sum(1) / 2 / (wp.sum(1, dtype=np.float64) * c[:, -1])
    return r


def _one(i):
    return wauc(JOB[0][i], *JOB[1:])


def stack(S, y, W):
    """wauc for every run, in parallel (forked workers share W)."""
    global JOB
    JOB = (S, y, W)
    with mp.get_context("fork").Pool(PROCS) as pool:
        return np.stack(pool.map(_one, range(len(S)), chunksize=1))


def boot_weights(t, rng):
    """First row = the sample itself; other rows = bootstrap counts of clusters (patients where known, else images)."""
    cl = pd.factorize(t["patient"])[0] if "patient" in t else np.arange(len(t))
    k = cl.max() + 1
    W = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(NB)])[:, cl]
    return np.vstack([np.ones(len(t)), W]).astype(np.float32)


def scores(run, d, ck):
    if d in NEW:
        return np.load(f"{P3}/runs/{run}/ext_{d}_{ck}.npy")
    return np.load(f"{P3}/runs/{run}/{'pred' if ck == 'best' else 'predlast'}_{d}.npz")["score"]


def summarise(A, idx, con):
    """A: runs x (1+B) metric values; idx: DataFrame(backbone, seed) x arm -> row of A. Mean paired contrast with CI."""
    D = sum(w * A[idx[arm].values] for arm, w in con.items())
    e, bb = D[:, 0], idx.index.get_level_values(0)
    v, dof = 0.0, 0
    nb = len(set(bb))
    for b in sorted(set(bb)):
        x = e[bb == b]
        v += x.var(ddof=1) / len(x) / nb ** 2
        dof += len(x) - 1
    m = np.mean([e[bb == b].mean() for b in sorted(set(bb))])
    B = np.mean([D[bb == b].mean(0) for b in sorted(set(bb))], 0)[1:]
    se = np.sqrt(v + B.var(ddof=1))
    return dict(est=m, se_run=np.sqrt(v), se_img=B.std(ddof=1), se=se, lo=m - 1.96 * se, hi=m + 1.96 * se,
                p=2 * stats.norm.sf(abs(m) / se), n=len(e), n_pos=int((e > 0).sum()),
                **{f"est_{b}": e[bb == b].mean() for b in sorted(set(bb))})


def holm(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p))
    q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return q


rows, runs = [], []
idx = None
for ck in ("best", "last"):
    A, Aall, Ast = {}, {}, {}
    for d in NEW + OLD:
        t = T[d]; keep = t.keep.values == 1
        rng = np.random.default_rng([20261222, len(t)])
        tk = t[keep]; y = (tk.grade.values >= 2).astype(np.float32); W = boot_weights(tk, rng)
        S = {r: scores(r, d, ck).astype(np.float64) for r in reg.run}
        A[d] = stack([S[r][keep] for r in reg.run], y, W)
        if ck == "best" and d in NEW:
            ya = (t.grade.values >= 2).astype(np.float32)
            Aall[d] = stack([S[r] for r in reg.run], ya, np.ones((1, len(t)), np.float32))
            if "keep_strict" in t:  # added 2026-12-22 before scoring: duplicates confirmed on the central retina
                ks = t.keep_strict.values == 1; ws = np.ones((1, ks.sum()), np.float32)
                Ast[d] = stack([S[r][ks] for r in reg.run], ya[ks], ws)
        if ck == "best" and d in SPLIT:
            q = SPLIT[d](tk.bbox_w)
            for g in range(q.max() + 1):
                m = q == g
                A[f"{d}|width{g + 1}"] = stack([S[r][keep][m] for r in reg.run], y[m], W[:, m])
        for i, r in enumerate(reg.itertuples()):
            s = S[r.run][keep]; neg, pos = s[y == 0], s[y == 1]
            thr = np.quantile(neg, 0.90)
            v = np.load(f"{P3}/runs/{r.run}/{'pred' if ck == 'best' else 'predlast'}_valid.npz")
            tv = np.quantile(v["score"][v["y"] == 0], 0.90)
            runs.append(dict(run=r.run, trial=r.trial, backbone=r.backbone, seed=r.seed, ckpt=ck, dataset=d, auc=A[d][i, 0],
                             sens_at_spec90=(pos > thr).mean(), sens_aptos_thr=(pos > tv).mean(),
                             spec_aptos_thr=(neg <= tv).mean()))
        print(ck, d, "n", len(tk), "referable", int(y.sum()), flush=True)
    idx = reg.assign(i=np.arange(len(reg))).pivot(index=["backbone", "seed"], columns="trial", values="i")
    assert not idx.isna().any().any(), "incomplete factorial"
    A["mean of new"] = np.mean([A[d] for d in NEW], 0)
    if Aall:  # no duplicate removal: point estimates and run-level se only
        A["mean of new, duplicates kept"] = np.repeat(np.mean([Aall[d] for d in NEW], 0), 3, 1)
    if len(Ast) == len(NEW):
        A["mean of new, strict duplicate rule"] = np.repeat(np.mean([Ast[d] for d in NEW], 0), 3, 1)
    for d, M in A.items():
        for c, w in CON.items():
            rows.append(dict(ckpt=ck, dataset=d, contrast=c, **summarise(M, idx, w)))
    if ck == "best":  # mechanism (a): crop effect in the narrowest minus the widest third
        for d in SPLIT:
            hi = max(k for k in A if k.startswith(f"{d}|width"))
            rows.append(dict(ckpt=ck, dataset=f"{d}|narrow-wide", contrast="crop, mean effect",
                             **summarise(A[f"{d}|width1"] - A[hi], idx, CON["crop, mean effect"])))
R = pd.DataFrame(rows)
R["median_width"] = R.dataset.map({d: T[d][T[d].keep == 1].bbox_w.median() for d in T})  # mechanism (b)
sel = (R.ckpt == "best") & (R.contrast == "crop+DDR") & R.dataset.isin(NEW)
R.loc[sel, "p_holm"] = holm(R[sel].p.values)
# random-effects meta-analysis over the new datasets (DerSimonian-Laird tau2, Hartung-Knapp interval)
meta = []
for ck in ("best", "last"):
    for c in CON:
        x = R[(R.ckpt == ck) & (R.contrast == c) & R.dataset.isin(NEW)]
        e, v, k = x.est.values, x.se.values ** 2, len(x)
        w = 1 / v; m0 = (w * e).sum() / w.sum(); Q = (w * (e - m0) ** 2).sum()
        tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        w = 1 / (v + tau2); m = (w * e).sum() / w.sum()
        se = np.sqrt(max(1, (w * (e - m) ** 2).sum() / (k - 1)) / w.sum()); tq = stats.t.ppf(.975, k - 1)
        meta.append(dict(ckpt=ck, contrast=c, k=k, est=m, lo=m - tq * se, hi=m + tq * se, tau=np.sqrt(tau2),
                         p=2 * stats.t.sf(abs(m) / se, k - 1)))
res = f"{P3}/results"; os.makedirs(res, exist_ok=True)
R.to_csv(f"{res}/{out}_contrasts.tsv", sep="\t", index=False)
pd.DataFrame(meta).to_csv(f"{res}/{out}_meta.tsv", sep="\t", index=False)
U = pd.DataFrame(runs); U.to_csv(f"{res}/{out}_runs.tsv", sep="\t", index=False)
U.groupby(["ckpt", "dataset", "trial"])[["auc", "sens_at_spec90", "sens_aptos_thr", "spec_aptos_thr"]].mean().to_csv(
    f"{res}/{out}_means.tsv", sep="\t")
pr = R[(R.ckpt == "best") & (R.dataset == "mean of new") & (R.contrast == "crop+DDR")].iloc[0]
print(f"\nPRIMARY: {pr.est:+.4f} (95% CI {pr.lo:.4f} to {pr.hi:.4f}); positive in {pr.n_pos}/{pr.n} pairs ->",
      "CONFIRMED" if pr.lo > 0 else "NOT CONFIRMED")
print(R[~R.dataset.str.contains(r"width[123]$")][["ckpt", "dataset", "contrast", "est", "lo", "hi", "p", "p_holm", "n_pos", "n"]].round(4).to_string())
print(pd.DataFrame(meta).round(4).to_string())
