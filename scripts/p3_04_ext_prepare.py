#!/usr/bin/env python
"""Round 4: decode one external dataset, cache the model inputs, and apply the exclusions fixed in the plan.
Usage: p3_04_ext_prepare.py <eyepacs|deepdrid|sustech|paraguay|fdr26> [--procs 8]
Same geometry code as the other datasets (p3_01_prepare.py) and the same mask band (p3/splits/geometry.json).
Writes p3/cache/<ds>/{raw224,fov224u,fov512u}.npy and p3/splits/<ds>.tsv. No model is involved.
Downloads are untrusted: images are only decoded with OpenCV; archives are unpacked member by member."""
import argparse
import glob
import json
import os
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import cv2
import numpy as np
import pandas as pd
import p3_01_prepare as P1
import p3_lib as L

E = P1.EXT
IMG = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def unzip(ds, files):
    """Unpack image and label members only, flat inside <ds>/images, keeping the folder path in the file name."""
    od = f"{E}/{ds}/images"
    if os.path.exists(f"{od}/.done"):
        return od
    os.makedirs(od, exist_ok=True)
    for f in files:
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                if n.lower().endswith(IMG + (".csv",)) and "__MACOSX" not in n:
                    with open(f"{od}/" + re.sub(r"[^\w.\-() ]", "_", n.replace("/", "__")), "wb") as o:
                        o.write(z.read(n))
    open(f"{od}/.done", "w").close()
    return od


def items(ds):
    """List of (id, patient or None, grade, path)."""
    if ds == "sustech":
        od = unzip(ds, [f"{E}/sustech/zip/sustech.zip"])
        g = "DR_grade(International_Clinical_DR_Severity_Scale)"
        t = pd.read_csv(f"{od}/originalImages__drLabels.csv").set_index("Fundus_images")[g]
        c5 = pd.read_csv(f"{od}/originalImages__c5_DR_reclassified.csv").set_index("Fundus_images")[g]
        assert set(t[t == 5].index) == set(c5.index)
        t.update(c5)  # laser-treated eyes: the authors' own grade on the same scale
        return [(k, None, int(v), f"{od}/originalImages__{k}") for k, v in t.items()]
    if ds == "deepdrid":
        b, out = f"{E}/deepdrid/repo/regular_fundus_images", []
        for part in ("training", "validation"):
            d = f"{b}/regular-fundus-{part}"
            for r in pd.read_csv(f"{d}/regular-fundus-{part}.csv").to_dict("records"):
                eye = "left" if "_l" in r["image_id"] else "right"
                out.append((r["image_id"], str(r["patient_id"]), r[f"{eye}_eye_DR_Level"],
                            f"{d}/Images/{r['patient_id']}/{r['image_id']}.jpg"))
        d = f"{b}/Online-Challenge1&2-Evaluation"
        t = pd.read_excel(f"{d}/Challenge1_labels.xlsx")
        for i, g in zip(t.iloc[:, 0].astype(str), t.iloc[:, 1]):
            out.append((i, i.split("_")[0], g, f"{d}/Images/{i.split('_')[0]}/{i}.jpg"))
        return out
    if ds == "paraguay":  # folder names carry the category: 1 none, 2 mild, 3 moderate, 4 severe, 5 very severe, 6-7 PDR
        od = unzip(ds, glob.glob(f"{E}/paraguay/zip/*.zip"))
        gm = {1: 0, 2: 1, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4}
        out = []
        for f in sorted(glob.glob(f"{od}/*")):
            if f.lower().endswith(IMG):
                out.append((os.path.basename(f), None, gm[int(os.path.basename(f)[0])], f))  # "<k>. <name>__<n>.jpg"
        return out
    if ds == "fdr26":
        od = unzip(ds, [f"{E}/fdr26/zip/Fundus_FDR26.zip"])
        t = pd.read_excel(f"{E}/fdr26/zip/metadata_classification_DR.xlsx")
        # image_id = 8-character patient code + 2-digit image number (sex, age and diabetes type agree within a code)
        return [(i, i[:-2], g, f"{od}/images__{i}.jpg") for i, g in zip(t.image_id, t.classe)]
    if ds == "eyepacs":
        t = pd.read_csv(f"{E}/eyepacs/zip/trainLabels.csv.zip")
        return [(r.image, r.image.split("_")[0], int(r.level), ("zip", f"train/{r.image}.jpeg")) for r in t.itertuples()]


ZF = None


def process(job):
    """EyePACS images are read straight from the archive (35,126 small files are slow to unpack on the NAS)."""
    global ZF
    i, src, sizes = job
    if isinstance(src, tuple):
        if ZF is None:
            ZF = zipfile.ZipFile(f"{E}/eyepacs/zip/train.zip")
        try:
            src = ZF.read(src[1])
        except Exception as e:
            return i, {"ok": 0, "err": str(e)[:80]}, None
    return P1.process((i, src, sizes))


def signature(ds, rows, band):
    """High-pass 64 px signature used for the duplicate rule of p3_02_audit.py."""
    arr = np.load(f"{L.CACHE}/{ds}/fov224u.npy", mmap_mode="r")
    mk = cv2.resize(L.shared_mask(224, band).astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST).astype(bool)
    X = np.zeros((len(rows), int(mk.sum())), np.float32)
    for k, i in enumerate(rows):
        g = arr[i][..., 1].astype(np.float32)
        hp = cv2.resize(g - cv2.GaussianBlur(g, (0, 0), 10), (64, 64), interpolation=cv2.INTER_AREA)[mk]
        hp = hp - hp.mean()
        X[k] = hp / (np.linalg.norm(hp) + 1e-6)
    return X


def groups(X, X2=None, t=0.90, step=1024):
    """Connected groups of images whose signatures correlate > t (and, if X2 is given, > t on X2 too).
    Returns the smallest index in each image's group and the largest correlation with another image."""
    n = len(X); nn = np.zeros(n, np.float32); I, J = [], []
    for s in range(0, n, step):
        C = X[s:s + step] @ X.T
        C[np.arange(C.shape[0]), np.arange(s, s + C.shape[0])] = -1
        nn[s:s + step] = C.max(1)
        i, j = np.where(C > t); i = i + s
        o = i < j; i, j = i[o], j[o]
        if X2 is not None and len(i):
            o = np.concatenate([(X2[i[q:q + 100000]] * X2[j[q:q + 100000]]).sum(1) for q in range(0, len(i), 100000)]) > t
            i, j = i[o], j[o]
        I.append(i); J.append(j)
    I, J = np.concatenate(I), np.concatenate(J)
    _, lab = connected_components(coo_matrix((np.ones(len(I), np.int8), (I, J)), shape=(n, n)), directed=False)
    first = np.full(lab.max() + 1, n); np.minimum.at(first, lab, np.arange(n))
    return first[lab], nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds"); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    its = items(a.ds)
    n0 = len(its)
    valid = [t for t in its if pd.notna(t[2]) and float(t[2]) in (0, 1, 2, 3, 4)]
    log = dict(dataset=a.ds, listed=n0, label_outside_scale=n0 - len(valid))
    its = valid; n = len(its)
    od = f"{L.CACHE}/{a.ds}"; os.makedirs(od, exist_ok=True)
    names = {"raw224": 224, "fov224u": 224, "fov512u": 512}
    arrs = {k: np.lib.format.open_memmap(f"{od}/{k}.npy", mode="w+", dtype=np.uint8, shape=(n, S, S, 3)) for k, S in names.items()}
    rows = []
    with ProcessPoolExecutor(a.procs) as ex:
        for i, feat, out in ex.map(process, ((i, t[3], (224, 512)) for i, t in enumerate(its)), chunksize=8):
            r = dict(idx=i, id=its[i][0], grade=int(its[i][2]), **feat)
            if its[i][1] is not None:
                r["patient"] = its[i][1]
            rows.append(r)
            if out is not None:
                for k in names:
                    arrs[k][i] = out[k]
    for v in arrs.values():
        v.flush()
    pd.DataFrame(rows).to_pickle(f"{od}/rows.pkl")
    finish(a.ds, rows, log)


def finish(ds, rows, log):
    n = len(rows); od = f"{L.CACHE}/{ds}"
    m = pd.DataFrame(rows)
    m["ref"] = (m.grade >= 2).astype(int); m["cam_idx"] = 0; m["dataset"] = ds
    ok = m.ok.values == 1
    log["unreadable"] = int((~ok).sum())
    band = json.load(open(f"{L.P3}/splits/geometry.json"))["band"]
    X = signature(ds, m.idx.values, band); X[~ok] = 0
    m["dup_group"], m["nn_corr"] = groups(X)
    first = ~m.duplicated("dup_group")
    bad = m.groupby("dup_group").ref.transform("nunique") > 1
    tm = np.zeros(n, np.float32)
    for d in ("aptos", "ddr"):
        Y = signature(d, L.load_table(d).idx.values, band)
        for s in range(0, len(Y), 2048):
            tm = np.maximum(tm, (X @ Y[s:s + 2048].T).max(1))
    m["train_corr"] = tm
    m["keep"] = (ok & first & ~bad & (tm <= 0.90)).astype(int)
    m["split"] = np.where(m.keep == 1, "test", "drop")
    k = m[m.keep == 1]
    log.update(duplicates=int((ok & ~first & ~bad).sum()), label_conflict=int((ok & bad).sum()),
               matches_training=int((tm > 0.90).sum()), kept=len(k), referable=int(k.ref.sum()),
               median_width_fraction=round(float(k.bbox_w.median()), 3), native=k.groupby(["native_w", "native_h"]).size().nlargest(3).to_dict())
    m.to_csv(f"{L.P3}/splits/{ds}.tsv", sep="\t", index=False)
    log = {q: str(v) if isinstance(v, dict) else v for q, v in log.items()}
    json.dump(log, open(f"{od}/prepare.json", "w"), indent=1)
    print(json.dumps(log, indent=1), "\ngrades", k.grade.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
