#!/usr/bin/env python
"""Validation-only summary of a set of runs (proposal Stage 1 and the benchmark step).

Reads p3/registry/<name>.tsv (run, trial, label, backbone, seed) and writes p3/results/<name>_runs.tsv and
<name>_trials.tsv. Ranking number = within-camera AUC on the APTOS validation split; ties within 0.002 go to
the lower camera-probe accuracy (5-fold logistic regression on validation embeddings). No test data are read.
"""
import json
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
reg = pd.read_csv(f"{L.P3}/registry/{name}.tsv", sep="\t")
rows = []
for r in reg.itertuples():
    d = f"{L.P3}/runs/{r.run}"
    if not os.path.exists(f"{d}/meta.json"):
        rows.append(dict(run=r.run, done=0)); continue
    p = np.load(f"{d}/pred_valid.npz")
    col = "score_tta" if getattr(r, "use_tta", 0) == 1 else "score"
    y, s, cam, g = p["y"], p[col], p["cam"], p["grade"]
    wc, per = L.within_camera_auc(y, s, cam)
    keep = np.isin(cam, [c for c in np.unique(cam) if (cam == c).sum() >= 10])
    X = p["emb"].astype(np.float32)[keep]
    probe = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)), X, cam[keep],
                              cv=StratifiedKFold(5, shuffle=True, random_state=0))
    m = json.load(open(f"{d}/meta.json"))
    # grade-1 sensitivity at 90% specificity on grade 0 (validation), a secondary read-out
    thr = np.quantile(s[g == 0], 0.90)
    rows.append(dict(run=r.run, done=1, valid_wc_auc=wc, valid_auc=L.safe_auc(y, s), worst_cam_auc=min(per.values()),
                     cam_probe_acc=float((probe == cam[keep]).mean()), g1_sens_at_spec90=float((s[g == 1] > thr).mean()),
                     best_epoch=m.get("best_epoch"), minutes=m.get("train_minutes")))
runs = pd.concat([reg.reset_index(drop=True), pd.DataFrame(rows).drop(columns="run")], axis=1)
runs.to_csv(f"{L.P3}/results/{name}_runs.tsv", sep="\t", index=False)
d = runs[runs.done == 1]
key = ["trial", "label", "backbone"]
t = d.groupby(key).agg(n=("run", "size"), valid_wc_auc=("valid_wc_auc", "mean"), wc_sd=("valid_wc_auc", "std"),
                       valid_auc=("valid_auc", "mean"), worst_cam_auc=("worst_cam_auc", "mean"),
                       cam_probe_acc=("cam_probe_acc", "mean"), g1_sens=("g1_sens_at_spec90", "mean"),
                       minutes=("minutes", "mean")).reset_index()
base = t[t.trial == "T0"].set_index("backbone").valid_wc_auc
t["d_wc_vs_baseline"] = t.valid_wc_auc - t.backbone.map(base)
# paired per-seed difference vs the baseline on the same backbone and seed
b = d[d.trial == "T0"].set_index(["backbone", "seed"]).valid_wc_auc
dd = d.assign(diff=d.valid_wc_auc - pd.Series(list(zip(d.backbone, d.seed))).map(b).values)
t = t.merge(dd.groupby(key)["diff"].agg(paired_d_mean="mean", paired_d_sd="std").reset_index(), on=key, how="left")
t = t.sort_values(["valid_wc_auc"], ascending=False)
t.to_csv(f"{L.P3}/results/{name}_trials.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
print(t.round(4).to_string(index=False))
print("not finished:", runs[runs.done == 0].run.tolist())
