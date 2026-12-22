#!/usr/bin/env python
"""Sensitivity rule for duplicates (added 2026-12-22, before any external score; see the log in the plan).
The pre-specified rule also links different low-contrast eyes that share the frame outline. Here a match must pass the
original rule (correlation > 0.90) AND correlate > 0.90 on the central retina alone (radius 0.40, no rim).
Adds the column keep_strict to p3/splits/<ds>.tsv. Usage: p3_04b_strict_dups.py ds1 [ds2 ...]"""
import json, os, sys
import cv2
import numpy as np
import p3_lib as L
from p3_04_ext_prepare import signature

band = json.load(open(f"{L.P3}/splits/geometry.json"))["band"]


def central(ds, rows):
    arr = np.load(f"{L.CACHE}/{ds}/fov224u.npy", mmap_mode="r")
    yy, xx = np.mgrid[:64, :64]
    mk = ((yy - 31.5) ** 2 + (xx - 31.5) ** 2 <= 25.6 ** 2) & (np.abs(yy - 31.5) <= band * 32)
    X = np.zeros((len(rows), int(mk.sum())), np.float32)
    for k, i in enumerate(rows):
        g = arr[i][..., 1].astype(np.float32)
        h = cv2.resize(g - cv2.GaussianBlur(g, (0, 0), 10), (64, 64), interpolation=cv2.INTER_AREA)[mk]
        h -= h.mean(); X[k] = h / (np.linalg.norm(h) + 1e-6)
    return X


def sigs(ds):
    f = f"{L.CACHE}/{ds}/dupsig.npz"
    if not os.path.exists(f):
        r = L.load_table(ds).idx.values
        np.savez(f, full=signature(ds, r, band), mid=central(ds, r))
    z = np.load(f); return z["full"], z["mid"]


train = [sigs(d) for d in ("aptos", "ddr")]
for ds in sys.argv[1:]:
    m = L.load_table(ds); F, C = sigs(ds); n = len(m); ok = m.ok.values == 1
    par = np.arange(n)

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for s in range(0, n, 1024):
        for i, j in zip(*np.where(F[s:s + 1024] @ F.T > .90)):
            if s + i < j and C[s + i] @ C[j] > .90:
                a, b = find(s + i), find(j)
                if a != b:
                    par[max(a, b)] = min(a, b)
    leak = np.zeros(n, bool)
    for TF, TC in train:
        for s in range(0, len(TF), 2048):
            for i, j in zip(*np.where(F @ TF[s:s + 2048].T > .90)):
                leak[i] |= C[i] @ TC[s + j] > .90
    g = np.array([find(i) for i in range(n)]); m["dup_strict"] = g
    bad = m.groupby("dup_strict").ref.transform("nunique").values > 1
    first = ~m.duplicated("dup_strict").values
    m["keep_strict"] = (ok & first & ~bad & ~leak).astype(int)
    m.to_csv(f"{L.P3}/splits/{ds}.tsv", sep="\t", index=False)
    sz = np.bincount(g); sz = sz[sz > 1]
    print(ds, "n", n, "| kept, plan rule", int(m.keep.sum()), "| kept, strict rule", int(m.keep_strict.sum()), "| strict groups", len(sz),
          "largest", sz.max(initial=0), "| label conflicts", int(bad.sum()), "| true training matches", int(leak.sum()), flush=True)
