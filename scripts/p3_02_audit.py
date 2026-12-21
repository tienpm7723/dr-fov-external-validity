#!/usr/bin/env python
"""Proposal steps 1-2: data audit and acquisition audit (RQ1).

- camera label from native resolution (APTOS publishes none); small groups merged into "other"
- near-duplicate groups (FOV-aligned, high-pass, 64 px correlation); one image kept per group
- APTOS split 70/15/15 stratified by camera x referable label, duplicates removed first;
  a fixed 20% of train is flagged hold=1 (used only by T9)
- shared mask band from the most clipped frames; histogram-matched arrays for T2
- frame-only AUC (logistic regression, gradient boosting; no retinal pixels) per dataset
- camera-by-label cell counts
Outputs: p3/splits/{aptos,ddr,idrid,messidor2}.tsv, geometry.json, p3/results/audit_*.tsv
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import p3_lib as L

RES = f"{L.P3}/results"
os.makedirs(RES, exist_ok=True)
os.makedirs(f"{L.P3}/splits", exist_ok=True)
FRAME = ["native_w", "native_h", "aspect", "fov_area", "bbox_w", "bbox_h", "cx", "cy", "radius", "vis_v", "vis_h",
         "fill", "touch_top", "touch_bot", "touch_left", "touch_right"]
DATASETS = [d for d in ("aptos", "ddr", "idrid", "messidor2") if os.path.exists(f"{L.CACHE}/{d}/meta.tsv")]
rng = np.random.default_rng(2026)

meta = {d: pd.read_csv(f"{L.CACHE}/{d}/meta.tsv", sep="\t") for d in DATASETS}
for d, m in meta.items():
    m["dataset"] = d
    m["res"] = m.native_w.astype(str) + "x" + m.native_h.astype(str)
    m["ref"] = (m.grade >= 2).astype(int)
    m["any"] = (m.grade >= 1).astype(int)

# ---- shared mask band: visible vertical fraction of the most clipped frames (1st percentile over all sets)
vis = np.concatenate([m.vis_v.values for m in meta.values()])
band = float(np.floor(np.percentile(vis, 1) * 100) / 100 - 0.02)
json.dump({"band": band}, open(f"{L.P3}/splits/geometry.json", "w"))
print("band", band, "vis_v percentiles", np.percentile(vis, [0, 1, 5, 50]).round(3))

# ---- near-duplicates within each dataset
def dup_groups(d, thr=0.90):
    arr = np.load(f"{L.CACHE}/{d}/fov224u.npy", mmap_mode="r")
    mk = cv2.resize(L.shared_mask(224, band).astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST).astype(bool)
    X = np.zeros((len(arr), int(mk.sum())), np.float32)
    for i in range(len(arr)):
        g = arr[i][..., 1].astype(np.float32)
        hp = cv2.resize(g - cv2.GaussianBlur(g, (0, 0), 10), (64, 64), interpolation=cv2.INTER_AREA)[mk]
        hp = hp - hp.mean()
        X[i] = hp / (np.linalg.norm(hp) + 1e-6)
    parent = np.arange(len(X))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    nn_best = np.zeros(len(X), np.float32)
    for s in range(0, len(X), 1024):
        C = X[s:s + 1024] @ X.T
        C[np.arange(C.shape[0]), np.arange(s, s + C.shape[0])] = -1
        nn_best[s:s + 1024] = C.max(1)
        for i, j in zip(*np.where(C > thr)):
            a, b = find(s + i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(len(X))]), nn_best


for d, m in meta.items():
    grp, nnb = dup_groups(d)
    m["dup_group"], m["nn_corr"] = grp, nnb
    m["keep"] = (~m.duplicated("dup_group")).astype(int)
    # groups whose members disagree on the referable label are dropped completely
    bad = m.groupby("dup_group").ref.nunique()
    m.loc[m.dup_group.isin(bad[bad > 1].index), "keep"] = 0
    print(d, "images", len(m), "kept", int(m.keep.sum()), "dup groups", int((m.groupby("dup_group").size() > 1).sum()),
          "label-conflict groups", int((bad > 1).sum()),
          "nn_corr quantiles", np.quantile(nnb, [0.5, 0.9, 0.95, 0.99]).round(3))

# ---- camera labels: native resolution; groups with < 40 kept images are merged into "other"
cams = {}
for d, m in meta.items():
    n = m[m.keep == 1].res.value_counts()
    m["camera"] = np.where(m.res.map(n).fillna(0) >= 40, d + ":" + m.res, d + ":other")
    for c in sorted(m.camera.unique()):
        cams.setdefault(c, len(cams))
    m["cam_idx"] = m.camera.map(cams)

# ---- splits
def strat_split(m, fr, seed):
    out = pd.Series("drop", index=m.index)
    k = m[m.keep == 1]
    for _, g in k.groupby(["camera", "ref"]):
        idx = g.index.values.copy()
        np.random.default_rng(seed + len(idx)).shuffle(idx)
        n1, n2 = int(round(fr[0] * len(idx))), int(round((fr[0] + fr[1]) * len(idx)))
        out[idx[:n1]], out[idx[n1:n2]], out[idx[n2:]] = "train", "valid", "test"
    return out


a = meta["aptos"]
a["split"] = strat_split(a, (0.70, 0.15), 11)
a["hold"] = 0
tr = a[a.split == "train"]
for _, g in tr.groupby(["camera", "ref"]):
    idx = g.index.values.copy()
    np.random.default_rng(77 + len(idx)).shuffle(idx)
    a.loc[idx[:int(round(0.2 * len(idx)))], "hold"] = 1
if "ddr" in meta:
    dd = meta["ddr"]  # 85% for training (T10), 15% kept aside for last-layer retraining (T9)
    dd["split"] = np.where(dd.keep == 1, "train", "drop")
    for _, g in dd[dd.keep == 1].groupby(["camera", "ref"]):
        idx = g.index.values.copy()
        np.random.default_rng(55 + len(idx)).shuffle(idx)
        dd.loc[idx[:int(round(0.15 * len(idx)))], "split"] = "hold"
for d in ("idrid", "messidor2"):
    meta[d]["split"] = np.where(meta[d].keep == 1, "test", "drop")
for d, m in meta.items():
    m.to_csv(f"{L.P3}/splits/{d}.tsv", sep="\t", index=False)
print(a.split.value_counts().to_dict(), "hold", int(a.hold.sum()))

# ---- camera-by-label table (kept images)
rows = []
for d, m in meta.items():
    k = m[m.keep == 1]
    t = k.groupby("camera").agg(n=("ref", "size"), ref_pos=("ref", "sum"), any_pos=("any", "sum"),
                                g0=("grade", lambda g: (g == 0).sum()), g1=("grade", lambda g: (g == 1).sum())).reset_index()
    t["ref_neg"] = t.n - t.ref_pos
    t["min_cell_ref"] = t[["ref_pos", "ref_neg"]].min(axis=1)
    t["dataset"] = d
    rows.append(t)
cam_tab = pd.concat(rows)
cam_tab.to_csv(f"{RES}/audit_camera_by_label.tsv", sep="\t", index=False)
print(cam_tab.to_string())

# ---- frame-only AUC (RQ1)
rows = []
for d, m in meta.items():
    k = m[m.keep == 1]
    for lab in ("any", "ref"):
        y = k[lab].values
        if y.min() == y.max():
            continue
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        gb = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05)
        for nm, clf in (("logreg", lr), ("gboost", gb)):
            p = cross_val_predict(clf, k[FRAME].values, y, cv=cv, method="predict_proba")[:, 1]
            b = [roc_auc_score(y[i], p[i]) for i in (rng.integers(len(y), size=len(y)) for _ in range(500))
                 if 0 < y[i].sum() < len(i)]
            rows.append(dict(dataset=d, label=lab, model=nm, n=len(y), prevalence=y.mean(), frame_auc=roc_auc_score(y, p),
                             lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5)))
        single = k.groupby("camera")[lab].transform(lambda s: s.min() == s.max()).mean()
        rows.append(dict(dataset=d, label=lab, model="share_single_class_camera", n=len(y), frame_auc=single))
fa = pd.DataFrame(rows)
fa.to_csv(f"{RES}/audit_frame_only.tsv", sep="\t", index=False)
print(fa.round(3).to_string())

# ---- T2 arrays: per-channel histogram matching inside the shared mask to one reference image
if "--hm" in sys.argv and not os.path.exists(f"{L.CACHE}/messidor2/fovhm224u.npy"):
    from skimage.exposure import match_histograms
    for S in (224,):
        mk = L.shared_mask(S, band)
        ap = np.load(f"{L.CACHE}/aptos/fov{S}u.npy", mmap_mode="r")
        tr_idx = a[a.split == "train"].idx.values
        bright = np.array([ap[i][mk].mean() for i in tr_idx])
        ref_i = int(tr_idx[np.argsort(bright)[len(bright) // 2]])
        ref = np.asarray(ap[ref_i])[mk]
        for d in meta:
            src = np.load(f"{L.CACHE}/{d}/fov{S}u.npy", mmap_mode="r")
            out = np.lib.format.open_memmap(f"{L.CACHE}/{d}/fovhm{S}u.npy", mode="w+", dtype=np.uint8, shape=src.shape)
            for i in range(len(src)):
                im = np.asarray(src[i]).copy()
                im[mk] = np.clip(match_histograms(im[mk], ref, channel_axis=-1), 0, 255).astype(np.uint8)
                out[i] = im
            out.flush()
        print("histogram matching done; reference idx", ref_i)
