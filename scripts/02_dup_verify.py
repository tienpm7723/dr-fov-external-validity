#!/usr/bin/env python
"""Same-photograph duplicate detection, robust to camera/FOV shape.

Each image: crop to the FOV bounding box, resize to 96x96, take the green-channel high-pass
(subtract Gaussian blur), keep only the central disc (radius 0.40 of the box) so the FOV rim
and camera notch do not contribute, z-score. All-pairs Pearson correlation via a matrix product.
Also tries the horizontally-flipped version (some re-uploads are mirrored).
Pairs above --thr are written with labels/splits and a montage for visual checks.
"""
import os, sys
import cv2, numpy as np, pandas as pd
from joblib import Parallel, delayed
data, out = sys.argv[1], sys.argv[2]
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
S = 96
feat = pd.read_csv(os.path.join(out, "results/eda/features_all.csv"))
paths = [os.path.join(data, r.split, r.label_name, r.file) for r in feat.itertuples()]
yy, xx = np.mgrid[:S, :S]
central = ((yy - S / 2 + .5) ** 2 + (xx - S / 2 + .5) ** 2) <= (0.40 * S) ** 2

def vec(p):
    im = cv2.imread(p)
    m = im.max(2) > 15
    ys, xs = np.where(m)
    crop = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1, 1].astype(np.float32)
    crop = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
    hp = crop - cv2.GaussianBlur(crop, (0, 0), 4)
    out_ = []
    for h in (hp, hp[:, ::-1]):
        v = h[central]
        out_.append((v - v.mean()) / (v.std() + 1e-6) / np.sqrt(v.size))
    return out_
V = Parallel(n_jobs=16)(delayed(vec)(p) for p in paths)
A = np.stack([v[0] for v in V]); F = np.stack([v[1] for v in V])
C = np.maximum(A @ A.T, A @ F.T)
np.fill_diagonal(C, -1)
iu = np.triu_indices(len(A), 1)
allc = C[iu]
print("all-pairs corr percentiles:", np.percentile(allc, [50, 99, 99.9, 99.99]).round(3), "max", allc.max().round(3))
print("nearest-neighbour corr per image percentiles:", np.percentile(C.max(1), [50, 90, 95, 99]).round(3))
for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    print(f"pairs corr>={t}: {(allc >= t).sum()}")
ii, jj = np.where(np.triu(C >= thr, 1))
d = pd.DataFrame({"file_a": feat.file.values[ii], "split_a": feat.split.values[ii], "label_a": feat.label_name.values[ii],
                  "file_b": feat.file.values[jj], "split_b": feat.split.values[jj], "label_b": feat.label_name.values[jj],
                  "corr": C[ii, jj]}).sort_values("corr", ascending=False)
d["cross_split"] = d.split_a != d.split_b
d["label_conflict"] = d.label_a != d.label_b
d.to_csv(os.path.join(out, "results/eda/duplicates_verified.tsv"), sep="\t", index=False)
print(f"thr={thr}: pairs={len(d)}, images={len(set(d.file_a)|set(d.file_b))}, cross_split={int(d.cross_split.sum())}, "
      f"label_conflict={int(d.label_conflict.sum())}")
if len(d): print(d.groupby(["split_a", "split_b", "label_conflict"]).size())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
loc = dict(zip(feat.file, paths))
qs = np.linspace(0, len(d) - 1, 12).astype(int) if len(d) >= 12 else np.arange(len(d))
fig, axes = plt.subplots(2, max(len(qs), 1), figsize=(2 * max(len(qs), 1), 4.6))
axes = np.atleast_2d(axes)
for k, q in enumerate(qs):
    r = d.iloc[q]
    for rr, (f, lab, sp) in enumerate(((r.file_a, r.label_a, r.split_a), (r.file_b, r.label_b, r.split_b))):
        ax = axes[rr, k]; ax.axis("off")
        ax.imshow(cv2.cvtColor(cv2.imread(loc[f]), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{sp}/{lab}" + ("\nr=%.3f" % r["corr"] if rr == 0 else ""), fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(out, "figures/eda_duplicate_verified.png"), dpi=150)
