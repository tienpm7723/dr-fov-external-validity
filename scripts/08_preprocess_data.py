#!/usr/bin/env python
"""Phase 2 preprocessing support.

1. Write preprocessed copies of every image (ben, clahe, fovnorm, fovnorm_ben) for Ultralytics YOLO,
   which reads images from disk. Same functions as the timm loader (scripts/preprocess.py), same file
   names, JPEG quality 100 with 4:4:4 chroma so the copies are visually lossless.
2. Shortcut check: recompute the 8 FOV-geometry features (same definition as 01_eda_features.py) on the
   frame-normalised images and refit the geometry-only HGB model. If frame normalisation removes the
   frame-shape shortcut, test AUC should fall from 0.958 towards 0.5.
3. Example figure: one image per class under each preprocessing option.

usage: 08_preprocess_data.py <data_root> <project_dir> [n_jobs]
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess as pp  # noqa: E402

MODES = ["ben", "clahe", "fovnorm", "fovnorm_ben"]
CLASSES = {"No_DR": 0, "DR": 1}
GEO = ["fov_w", "fov_h", "fov_aspect", "fov_area_frac", "fov_cx", "fov_cy", "fov_cropped_tb", "fov_cropped_lr"]


def fov_mask(rgb):  # identical to 01_eda_features.fov_mask (channel order does not matter for max())
    m = (rgb.max(axis=2) > 15).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return m.astype(bool)


def geometry(arr):
    m = fov_mask(arr)
    ys, xs = np.where(m)
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    return {"fov_w": w, "fov_h": h, "fov_aspect": w / h, "fov_area_frac": m.mean(), "fov_cx": xs.mean(),
            "fov_cy": ys.mean(), "fov_cropped_tb": int(m[0, :].any() and m[-1, :].any()),
            "fov_cropped_lr": int(m[:, 0].any() and m[:, -1].any())}


def process(src, rel, out_root):
    img = Image.open(src).convert("RGB")
    rec = {"split": rel[0], "label": CLASSES[rel[1]], "file": rel[2]}
    rec.update({f"none:{k}": v for k, v in geometry(np.asarray(img)).items()})
    for mode in MODES:
        dst = os.path.join(out_root, mode, *rel)
        out = pp.apply(img, mode)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            out.save(dst, quality=100, subsampling=0)
        if mode.startswith("fovnorm"):
            rec.update({f"{mode}:{k}": v for k, v in geometry(np.asarray(out)).items()})
    return rec


def main():
    data, proj = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    out_root = os.path.join(proj, "data_preproc")
    items = []
    for split in ("train", "valid", "test"):
        for c in CLASSES:
            d = os.path.join(data, split, c)
            items += [(os.path.join(d, f), (split, c, f)) for f in sorted(os.listdir(d))
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    recs = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(process)(s, r, out_root) for s, r in items)
    df = pd.DataFrame(recs)
    strata = pd.read_csv(os.path.join(proj, "results/eda/acquisition_strata.csv"))[["split", "file", "stratum"]]
    df = df.merge(strata, on=["split", "file"])
    df.to_csv(os.path.join(proj, "results/eda/preproc_geometry_features.csv"), index=False)
    print(f"wrote {len(df)} images x {len(MODES)} modes to {out_root}")

    rows = []
    for mode in ("none", "fovnorm", "fovnorm_ben"):
        cols = [f"{mode}:{g}" for g in GEO]
        tr = df[df.split == "train"]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], tr.label)
        for s in ("valid", "test"):
            e = df[df.split == s]
            p = m.predict_proba(e[cols])[:, 1]
            for sub, k in (("all", np.ones(len(e), bool)), ("full_frame_224", (e.stratum == "full_frame_224").values)):
                rows.append({"preprocessing": mode, "split": s, "subset": sub, "n": int(k.sum()),
                             "geometry_only_AUC": roc_auc_score(e.label.values[k], p[k]),
                             "n_distinct_frame_shapes": e[k].groupby([f"{mode}:fov_w", f"{mode}:fov_h"]).ngroups})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(proj, "results/eda/preproc_geometry_check.tsv"), sep="\t", index=False)
    print(r.round(3).to_string(index=False))

    # example figure: a DR image with a cropped frame and a No_DR full-frame image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = df[df.split == "train"]
    ex = [tr[(tr.label == 1) & (tr.stratum == "other_frame")].iloc[0],
          tr[(tr.label == 0) & (tr.stratum == "full_frame_224")].iloc[0]]
    names = {"none": "Original", "ben": "Ben Graham", "clahe": "CLAHE", "fovnorm": "Frame-normalised",
             "fovnorm_ben": "Frame-norm. + Ben"}
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.2))
    for i, r_ in enumerate(ex):
        cls = "DR" if r_.label == 1 else "No_DR"
        for j, mode in enumerate(names):
            p = os.path.join(data if mode == "none" else os.path.join(out_root, mode), "train", cls, r_.file)
            axes[i, j].imshow(Image.open(p))
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for s in axes[i, j].spines.values():
                s.set_visible(False)
            if i == 0:
                axes[i, j].set_title(names[mode], fontsize=7)
        axes[i, 0].set_ylabel(f"{cls.replace('_', ' ')}\n{int(r_['none:fov_w'])}x{int(r_['none:fov_h'])} FOV", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(proj, f"figures/preproc_examples.{ext}"), dpi=600, bbox_inches="tight")


if __name__ == "__main__":
    main()
