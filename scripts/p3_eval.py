#!/usr/bin/env python
"""Confirmation-stage evaluation (proposal section 5). This is the only script that reads test predictions.

Registry p3/registry/<name>.tsv: run, trial, label, backbone, seed[, use_tta]. Trial "T0" is the baseline.
For each trial: every endpoint as the mean over seeds (and backbones), and the paired difference from the
baseline on the same backbone and seed. CIs: 2,000 bootstrap resamples of the test images (stratified by
camera x label on APTOS, by label elsewhere); in every resample the metric is recomputed for every run and
averaged over seeds, so the CI is for the seed-averaged difference. Holm correction over the two primary
endpoints of all non-baseline trials in the registry.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import p3_lib as L

name = sys.argv[1]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
reg = pd.read_csv(f"{L.P3}/registry/{name}.tsv", sep="\t")
if "use_tta" not in reg:
    reg["use_tta"] = 0
rng = np.random.default_rng(2026)


def auc_fast(y, s):
    """rank AUC (ties averaged)"""
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def wc_fast(y, s, cam):
    num = den = 0.0
    for c in np.unique(cam):
        m = cam == c
        n1 = y[m].sum(); n0 = m.sum() - n1
        if n1 and n0:
            num += auc_fast(y[m], s[m]) * n1 * n0; den += n1 * n0
    return num / den


def worst_cam(y, s, cam, cams):
    return min(auc_fast(y[cam == c], s[cam == c]) for c in cams if 0 < y[cam == c].sum() < (cam == c).sum())


KEEP = {st: (L.load_table(st).split == "test").values for st in ("idrid", "messidor2")}  # near-duplicates are scored but not used


def load(run, tta, st):
    p = np.load(f"{L.P3}/runs/{run}/pred_{st}.npz")
    p = {k: p[k] for k in p.files}
    if st in KEEP:
        assert len(p["y"]) == len(KEEP[st]) and (p["pos"] == np.arange(len(KEEP[st]))).all()
        p = {k: v[KEEP[st]] for k, v in p.items()}
    return p["score_tta" if tta else "score"].astype(np.float64), p


sets = {}
for st in ("test", "messidor2", "idrid"):
    _, p = load(reg.run.iloc[0], 0, st)
    sets[st] = dict(y=p["y"], grade=p["grade"], cam=p["cam"])
S = {st: {r.run + ("#tta" if r.use_tta else ""): load(r.run, r.use_tta, st)[0] for r in reg.itertuples()} for st in sets}
reg["key"] = reg.run + np.where(reg.use_tta == 1, "#tta", "")
t = sets["test"]
big = [c for c in np.unique(t["cam"]) if min(t["y"][t["cam"] == c].sum(), (1 - t["y"][t["cam"] == c]).sum()) >= 5]

# specificity (on grade 0) of each baseline run at its validation Youden threshold -> matched threshold for every trial
base_spec = {}
for r in reg[reg.trial == "T0"].itertuples():
    v = np.load(f"{L.P3}/runs/{r.run}/pred_valid.npz")
    sv, yv = v["score"], v["y"]
    th = np.unique(sv)
    j = [((sv >= x) & (yv == 1)).sum() / yv.sum() + ((sv < x) & (yv == 0)).sum() / (1 - yv).sum() for x in th]
    thr = th[int(np.argmax(j))]
    s = S["test"][r.key]
    base_spec[(r.backbone, r.seed)] = float((s[t["grade"] == 0] < thr).mean())


def metrics(key, bb, seed, ix):
    """ix: dict set -> resampled indices"""
    out = {}
    i = ix["test"]; y, g, cam, s = t["y"][i], t["grade"][i], t["cam"][i], S["test"][key][i]
    out["wc_auc"] = wc_fast(y, s, cam)
    out["auc"] = auc_fast(y, s)
    out["worst_cam_auc"] = worst_cam(y, s, cam, big)
    sp = base_spec.get((bb, seed), np.mean(list(base_spec.values())))
    thr = np.quantile(s[g == 0], sp)
    out["g1_sens"] = float((s[g == 1] > thr).mean())
    for st in ("messidor2", "idrid"):
        i = ix[st]
        out[f"{st}_auc"] = auc_fast(sets[st]["y"][i], S[st][key][i])
    return out


def resample():
    ix = {}
    for st, d in sets.items():
        strata = d["cam"] * 2 + d["y"] if st == "test" else d["y"]
        ix[st] = np.concatenate([rng.choice(np.where(strata == k)[0], (strata == k).sum()) for k in np.unique(strata)])
    return ix


EP = ["wc_auc", "messidor2_auc", "auc", "idrid_auc", "worst_cam_auc", "g1_sens"]
full = {st: np.arange(len(d["y"])) for st, d in sets.items()}
point = {r.key: metrics(r.key, r.backbone, r.seed, full) for r in reg.itertuples()}
boot = {k: {e: np.zeros(B) for e in EP} for k in reg.key}
for b in range(B):
    ix = resample()
    for r in reg.itertuples():
        m = metrics(r.key, r.backbone, r.seed, ix)
        for e in EP:
            boot[r.key][e][b] = m[e]

# camera-probe accuracy on test embeddings
probe = {}
for r in reg.itertuples():
    p = load(r.run, 0, "test")[1]
    keep = np.isin(p["cam"], [c for c in np.unique(p["cam"]) if (p["cam"] == c).sum() >= 10])
    pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
                           p["emb"].astype(np.float32)[keep], p["cam"][keep], cv=StratifiedKFold(5, shuffle=True, random_state=0))
    probe[r.key] = float((pr == p["cam"][keep]).mean())

runs = reg.assign(**{e: [point[k][e] for k in reg.key] for e in EP}, cam_probe_acc=[probe[k] for k in reg.key])
runs.to_csv(f"{L.P3}/results/{name}_runs.tsv", sep="\t", index=False)

base = reg[reg.trial == "T0"].set_index(["backbone", "seed"]).key
rows = []
for scope in ["all"] + sorted(reg.backbone.unique()):
    sub = reg if scope == "all" else reg[reg.backbone == scope]
    for (trial, label), g in sub.groupby(["trial", "label"]):
        pairs = [(k, base.get((bb, sd))) for k, bb, sd in zip(g.key, g.backbone, g.seed)]
        row = dict(scope=scope, trial=trial, label=label, n_runs=len(g), cam_probe_acc=np.mean([probe[k] for k in g.key]))
        for e in EP:
            row[e] = np.mean([point[k][e] for k in g.key])
            bs = np.mean([boot[k][e] for k in g.key], axis=0)
            row[e + "_lo"], row[e + "_hi"] = np.percentile(bs, [2.5, 97.5])
            if trial != "T0" and all(b is not None for _, b in pairs):
                d0 = np.mean([point[k][e] - point[b][e] for k, b in pairs])
                db = np.mean([boot[k][e] - boot[b][e] for k, b in pairs], axis=0)
                row["d_" + e], row["d_" + e + "_lo"], row["d_" + e + "_hi"] = d0, *np.percentile(db, [2.5, 97.5])
                row["p_" + e] = min(1.0, 2 * min((db <= 0).mean() + 1 / B, (db >= 0).mean() + 1 / B))
                per_seed = [point[k][e] - point[b][e] for k, b in pairs]
                row["d_" + e + "_seed_sd"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan
                row["frac_runs_up_" + e] = float(np.mean(np.array(per_seed) > 0))
        rows.append(row)
res = pd.DataFrame(rows)
# Holm over the two primary endpoints of all trials (scope = all)
m = res[(res.scope == "all") & (res.trial != "T0")]
ps = [(i, e, m.loc[i, "p_" + e]) for i in m.index for e in ("wc_auc", "messidor2_auc") if "p_" + e in m and pd.notna(m.loc[i, "p_" + e])]
ps.sort(key=lambda x: x[2])
run_max = 0.0
for k, (i, e, p) in enumerate(ps):
    run_max = max(run_max, min(1.0, (len(ps) - k) * p))
    res.loc[i, "holm_p_" + e] = run_max
res.to_csv(f"{L.P3}/results/{name}_trials.tsv", sep="\t", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
show = ["scope", "trial", "label", "n_runs", "wc_auc", "d_wc_auc", "d_wc_auc_lo", "d_wc_auc_hi", "holm_p_wc_auc", "messidor2_auc",
        "d_messidor2_auc", "d_messidor2_auc_lo", "d_messidor2_auc_hi", "holm_p_messidor2_auc", "auc", "idrid_auc", "g1_sens",
        "d_g1_sens", "cam_probe_acc"]
print(res[[c for c in show if c in res]].round(4).to_string(index=False))
