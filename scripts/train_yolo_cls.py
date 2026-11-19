#!/usr/bin/env python
"""Train an Ultralytics YOLO classification model (e.g. yolo26s-cls.pt) on CPU and
write pred_valid.csv / pred_test.csv in the same format as train_timm.py.

Ultralytics needs train/ val/ test/ folders; we build a symlink view of the original
data (valid -> val) so no images are copied.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd


def link_view(data, view):
    os.makedirs(view, exist_ok=True)
    for src, dst in (("train", "train"), ("valid", "val"), ("test", "test")):
        p = os.path.join(view, dst)
        if not os.path.islink(p):
            os.symlink(os.path.join(data, src), p)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--view", required=True, help="where to create the symlinked train/val/test view")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--weights", required=True, help="e.g. yolo26s-cls.pt")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    import torch
    torch.set_num_threads(a.threads)
    from ultralytics import YOLO

    view = link_view(a.data, a.view)
    od = os.path.join(a.out, a.run_name)
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    model = YOLO(a.weights)
    model.train(data=view, epochs=a.epochs, imgsz=a.img_size, batch=a.batch, device="cpu", workers=a.workers,
                patience=a.patience, seed=a.seed, deterministic=True, project=od, name="ultra", exist_ok=True,
                flipud=0.5, fliplr=0.5, plots=True, verbose=True)
    best = os.path.join(od, "ultra", "weights", "best.pt")
    model = YOLO(best)
    names = model.names
    dr_idx = [k for k, v in names.items() if v == "DR"][0]
    n_params = sum(p.numel() for p in model.model.parameters()) / 1e6
    for split, folder in (("valid", "valid"), ("test", "test")):
        rows = []
        for c, y in (("No_DR", 0), ("DR", 1)):
            d = os.path.join(a.data, folder, c)
            fs = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
            for i in range(0, len(fs), 64):
                chunk = [os.path.join(d, f) for f in fs[i:i + 64]]
                res = model.predict(chunk, imgsz=a.img_size, device="cpu", verbose=False)
                for f, r in zip(fs[i:i + 64], res):
                    p = r.probs.data.cpu().numpy()
                    # horizontal-flip TTA to match the timm protocol
                    rows.append({"file": f, "label": y, "prob_dr_noflip": float(p[dr_idx])})
        df = pd.DataFrame(rows)
        # flip TTA
        import cv2
        flips = []
        for _, r in df.iterrows():
            folder_c = "DR" if r.label == 1 else "No_DR"
            im = cv2.imread(os.path.join(a.data, folder, folder_c, r.file))[:, ::-1]
            flips.append(np.ascontiguousarray(im))
        pf = []
        for i in range(0, len(flips), 64):
            res = model.predict(flips[i:i + 64], imgsz=a.img_size, device="cpu", verbose=False)
            pf += [float(r.probs.data.cpu().numpy()[dr_idx]) for r in res]
        df["prob_dr"] = 0.5 * (df.prob_dr_noflip + np.array(pf))
        df[["file", "label", "prob_dr", "prob_dr_noflip"]].to_csv(os.path.join(od, f"pred_{split}.csv"), index=False)
    hist = pd.read_csv(os.path.join(od, "ultra", "results.csv"))
    hist.columns = [c.strip() for c in hist.columns]
    best_ep = int(hist.loc[hist["metrics/accuracy_top1"].idxmax(), "epoch"]) if "metrics/accuracy_top1" in hist else None
    from sklearn.metrics import roc_auc_score
    va = pd.read_csv(os.path.join(od, "pred_valid.csv"))
    meta = {"run_name": a.run_name, "model": a.weights, "params_M": n_params, "best_epoch": best_ep,
            "best_valid_auc": roc_auc_score(va.label, va.prob_dr), "train_minutes": (time.time() - t0) / 60}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=2)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
