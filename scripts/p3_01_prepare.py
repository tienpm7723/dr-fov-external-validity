#!/usr/bin/env python
"""Proposal step 1 (data audit), pass 1: read every native image once and cache fixed-size arrays.

Per dataset writes to <cache>/<dataset>/:
  meta.tsv         one row per image: id, grade, native w/h, frame features (no retinal pixels)
  raw224.npy       whole image squashed to 224x224 (baseline input, as in the Kaggle derivative)
  fov224u.npy      circle-centred square crop of the field of view, 224 px, not yet masked
  raw512.npy, fov512u.npy   same at 512 px (not for DDR)

Images are untrusted downloads: they are only decoded with OpenCV, never executed.
"""
import argparse
import glob
import io
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)
EXT = "/mnt/nas/earth/TienPM/Data/CV/DR_external"


def fov_geometry(img):
    """FOV mask on a <=1024 px working copy. Returns features (fractions of the frame) and the circle."""
    h, w = img.shape[:2]
    s = 1024.0 / max(h, w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    s = small.shape[1] / w
    g = small.max(axis=2)
    thr = max(10, 0.08 * float(np.percentile(g, 99)))
    m = (g > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    hh, ww = m.shape
    if n <= 1:
        x0, y0, bw, bh, area = 0, 0, ww, hh, ww * hh
    else:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x0, y0, bw, bh, area = st[k, 0], st[k, 1], st[k, 2], st[k, 3], st[k, 4]
    # the widest row gives the diameter unless the image is clipped left/right as well
    r = max(bw, bh) / 2.0
    cx, cy = x0 + bw / 2.0, y0 + bh / 2.0
    feat = dict(aspect=w / h, fov_area=area / (ww * hh), bbox_w=bw / ww, bbox_h=bh / hh,
                cx=cx / ww, cy=cy / hh, radius=r / ww, vis_v=bh / (2 * r), vis_h=bw / (2 * r),
                fill=area / (np.pi * r * r), touch_top=float(y0 <= 1), touch_bot=float(y0 + bh >= hh - 1),
                touch_left=float(x0 <= 1), touch_right=float(x0 + bw >= ww - 1))
    return feat, (cx / s, cy / s, r / s)


def square_crop(img, cx, cy, r):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(round(cx - r)), int(round(cy - r)), int(round(cx + r)), int(round(cy + r))
    pad = [max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w)]
    crop = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if any(pad):
        crop = cv2.copyMakeBorder(crop, pad[0], pad[1], pad[2], pad[3], cv2.BORDER_CONSTANT, value=0)
    return crop


def process(job):
    i, src, sizes = job
    try:
        if isinstance(src, bytes):
            img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(src, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        feat, (cx, cy, r) = fov_geometry(img)
        crop = square_crop(img, cx, cy, r)
        out = {}
        for S in sizes:
            out[f"raw{S}"] = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
            out[f"fov{S}u"] = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
        feat.update(native_w=w, native_h=h, ok=1)
        return i, feat, out
    except Exception as e:  # unreadable file
        return i, {"ok": 0, "err": str(e)[:80]}, None


def items(ds):
    """Yield (id, grade, source) with source = path or encoded bytes."""
    import pyarrow.parquet as pq
    if ds == "aptos":
        df = pd.read_csv(f"{EXT}/aptos2019/train.csv")
        for r in df.itertuples():
            yield r.id_code, int(r.diagnosis), f"{EXT}/aptos2019/train_images/{r.id_code}.png"
    elif ds == "ddr":  # Kaggle copy (mariaherrerot/ddrdataset): 12,522 gradable images, reduced resolution
        df = pd.read_csv(f"{EXT}/kaggle_ddr/DR_grading.csv")
        for r in df.itertuples():
            yield r.id_code, int(r.diagnosis), f"{EXT}/kaggle_ddr/DR_grading/DR_grading/{r.id_code}"
    elif ds in ("idrid", "messidor2"):
        for f in sorted(glob.glob(f"{EXT}/{ds}/data/*.parquet")):
            pf = pq.ParquetFile(f)
            base = os.path.basename(f).split("-")[0] + os.path.basename(f).split("-")[1]
            k = 0
            for rg in range(pf.num_row_groups):
                for row in pf.read_row_group(rg).to_pylist():
                    yield f"{base}_{k:05d}", int(row["label"]), row["image"]["bytes"]
                    k += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["aptos", "ddr", "idrid", "messidor2"])
    ap.add_argument("--cache", default="/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark/p3/cache")
    ap.add_argument("--procs", type=int, default=24)
    a = ap.parse_args()
    sizes = (224,) if a.dataset == "ddr" else (224, 512)
    od = os.path.join(a.cache, a.dataset)
    os.makedirs(od, exist_ok=True)
    its = list(items(a.dataset)) if a.dataset in ("aptos", "ddr") else None
    if its is None:  # parquet: stream, bytes are large
        its = list(items(a.dataset))
    if a.dataset == "ddr":
        its = [t for t in its if t[1] <= 4]  # grade 5 = ungradable
    n = len(its)
    arrs = {f"{k}{S}{u}": np.lib.format.open_memmap(os.path.join(od, f"{k}{S}{u}.npy"), mode="w+", dtype=np.uint8,
                                                    shape=(n, S, S, 3))
            for S in sizes for k, u in (("raw", ""), ("fov", "u"))}
    rows = [None] * n
    with ProcessPoolExecutor(a.procs) as ex:
        for done, (i, feat, out) in enumerate(ex.map(process, ((i, t[2], sizes) for i, t in enumerate(its)),
                                                     chunksize=4)):
            rows[i] = dict(id=its[i][0], grade=its[i][1], **feat)
            if out is not None:
                for k, v in out.items():
                    arrs[k][i] = v
            if done % 500 == 0:
                print(a.dataset, done, n, flush=True)
    for v in arrs.values():
        v.flush()
    df = pd.DataFrame(rows)
    df.insert(0, "idx", np.arange(n))
    df.to_csv(os.path.join(od, "meta.tsv"), sep="\t", index=False)
    print(a.dataset, "done", n, "unreadable", int((df.ok == 0).sum()))


if __name__ == "__main__":
    main()
