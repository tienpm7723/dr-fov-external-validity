#!/usr/bin/env python
"""Quantify the acquisition shortcut: how well does FOV geometry alone predict DR?
Defines the acquisition strata used later for shortcut-controlled evaluation."""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
out = sys.argv[1]
d = pd.read_csv(os.path.join(out, "results/eda/features_all.csv"))
d["frame_shape"] = d.fov_w.astype(str) + "x" + d.fov_h.astype(str)
d["stratum"] = np.where((d.fov_w >= 222) & (d.fov_h >= 222), "full_frame_224", "other_frame")
geo = ["fov_w", "fov_h", "fov_aspect", "fov_area_frac", "fov_cx", "fov_cy", "fov_cropped_tb", "fov_cropped_lr"]
tr = d[d.split == "train"]
rows = []
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[geo], tr.label)
# per-image geometry score (model fitted on train only) for the incremental-value evaluation
sc = d[d.split.isin(["valid", "test"])][["split", "file", "label"]].copy()
sc["prob_geo"] = m.predict_proba(d.loc[sc.index, geo])[:, 1]
sc.to_csv(os.path.join(out, "results/eda/geometry_scores.csv"), index=False)
for s in ("valid", "test"):
    e = d[d.split == s]; p = m.predict_proba(e[geo])[:, 1]
    rows.append({"features": "FOV geometry only (8)", "split": s, "subset": "all", "n": len(e),
                 "pct_DR": 100 * e.label.mean(), "AUC": roc_auc_score(e.label, p), "accuracy": accuracy_score(e.label, p >= .5)})
    for st in ("full_frame_224", "other_frame"):
        k = (e.stratum == st).values
        rows.append({"features": "FOV geometry only (8)", "split": s, "subset": st, "n": int(k.sum()),
                     "pct_DR": 100 * e.label[k].mean(),
                     "AUC": roc_auc_score(e.label[k], p[k]) if e.label[k].nunique() > 1 else np.nan,
                     "accuracy": accuracy_score(e.label[k], p[k] >= .5)})
r = pd.DataFrame(rows)
r.to_csv(os.path.join(out, "results/eda/shortcut_geometry_only.tsv"), sep="\t", index=False)
print(r.round(3).to_string(index=False))
st = d.groupby(["split", "stratum"]).agg(n=("label", "size"), pct_DR=("label", lambda x: 100 * x.mean())).round(1)
print(st)
d[["split", "file", "label", "frame_shape", "stratum"]].to_csv(os.path.join(out, "results/eda/acquisition_strata.csv"), index=False)
