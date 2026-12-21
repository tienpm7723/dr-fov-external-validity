#!/usr/bin/env python
"""Add the 512 px FOV crop for DDR (fov512u.npy), same row order as p3/cache/ddr/meta.tsv."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import p3_01_prepare as P1

od = "/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark/p3/cache/ddr"
its = [t for t in P1.items("ddr") if t[1] <= 4]
meta = pd.read_csv(f"{od}/meta.tsv", sep="\t")
assert len(meta) == len(its) and (meta.id.values == np.array([t[0] for t in its])).all()
arr = np.lib.format.open_memmap(f"{od}/fov512u.npy", mode="w+", dtype=np.uint8, shape=(len(its), 512, 512, 3))
with ProcessPoolExecutor(8) as ex:
    for done, (i, feat, out) in enumerate(ex.map(P1.process, ((i, t[2], (512,)) for i, t in enumerate(its)), chunksize=8)):
        if out is not None:
            arr[i] = out["fov512u"]
        if done % 2000 == 0:
            print(done, len(its), flush=True)
arr.flush(); print("done")
