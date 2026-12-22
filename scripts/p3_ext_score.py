#!/usr/bin/env python
"""Score stored Round 4 weights on the external datasets.
Usage: p3_ext_score.py --runs r1,r2 [--sets a,b] [--threads 6]
Writes p3/runs/<run>/ext_<dataset>_<best|last>.npy: one referable-DR score per row of p3/splits/<dataset>.tsv."""
import argparse
import json
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import p3_lib as L

EXT = "eyepacs,deepdrid,sustech,paraguay,fdr26"
ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--sets", default=EXT)
ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
torch.set_num_threads(a.threads)
band = json.load(open(f"{L.P3}/splits/geometry.json"))["band"]
for run in a.runs.split(","):
    od = f"{L.P3}/runs/{run}"
    c = json.load(open(f"{od}/config.json"))
    assert os.path.exists(f"{od}/meta.json"), f"{run} is not finished"
    S = int("".join(ch for ch in c["input"] if ch.isdigit()))
    mk = L.input_mask(c["input"], band)
    mk = torch.from_numpy(mk).float().view(1, 1, S, S) if mk is not None else None
    model = L.Net(c["arch"], 1, S)
    for ck in ("best", "last"):
        if not os.path.exists(f"{od}/{ck}.pt"):
            continue
        todo = [d for d in a.sets.split(",") if not os.path.exists(f"{od}/ext_{d}_{ck}.npy")]
        if not todo:
            continue
        model.load_state_dict(torch.load(f"{od}/{ck}.pt", map_location="cpu"))
        model.eval()
        for d in todo:
            t = L.load_table(d)
            sc = []
            with torch.no_grad():
                for xb, *_ in DataLoader(L.FundusArr(d, t, c["input"], False), batch_size=64, num_workers=2):
                    sc.append(L.ref_score(model(model.prep(xb, mk))[0]).numpy())
            sc = np.concatenate(sc).astype(np.float32)
            assert len(sc) == len(t) and np.isfinite(sc).all()
            np.save(f"{od}/ext_{d}_{ck}.tmp.npy", sc)
            os.replace(f"{od}/ext_{d}_{ck}.tmp.npy", f"{od}/ext_{d}_{ck}.npy")
            print(run, ck, d, len(sc), flush=True)
