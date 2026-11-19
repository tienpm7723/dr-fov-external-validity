#!/usr/bin/env python
"""Phase 2 finalist selection — VALID set only (test is never read here).

Pre-registered rule (user-confirmed 2026-11-07): for each backbone, rank its Phase 1 baseline and its
Phase 2 arms by VALID full-frame (224x224) AUC; arms within 0.001 of the best are tied and the tie is
broken by overall VALID AUC. The winner and the baseline are re-run with seeds 43 and 44 (seed 42 exists).

Writes results/phase2/selection_valid.tsv and scripts/jobs_phase2_seeds.tsv (queue_runner format).
"""
import argparse
import json
import os

import pandas as pd
from sklearn.metrics import roc_auc_score

BACKBONES = {  # backbone -> (Phase 1 baseline run, Phase 2 arm runs)
    "resnet18": ("resnet18", [f"p2_resnet18_{m}" for m in ("ben", "clahe", "fovnorm", "fovnorm_ben", "strongls", "384")]),
    "vit_s16": ("vit_s16", [f"p2_vit_s16_{m}" for m in ("ben", "clahe", "fovnorm", "fovnorm_ben", "strongls", "384")]),
    "yolo26m": ("yolo26m_cls", [f"p2_yolo26m_{m}" for m in ("ben", "clahe", "fovnorm", "fovnorm_ben", "384")]),
}
TIE = 0.001


def timm_cmd(py, script, cfg, run_name, seed):
    cfg = dict(cfg, run_name=run_name, seed=seed, threads="{threads}")
    return f"{py} {script} " + " ".join(f"--{k} {v}" for k, v in cfg.items())


def yolo_cmd(py, script, P, D, run, run_name, seed):
    arm = run.replace("p2_yolo26m_", "") if run.startswith("p2_") else "none"
    data, view, img = (D, f"{P}/data_yolo_view", 224)
    if arm == "384":
        img = 384
    elif arm != "none":
        data, view = f"{P}/data_preproc/{arm}", f"{P}/data_yolo_view_{arm}"
    return (f"{py} {script} --out {P}/runs --epochs 50 --patience 10 --batch 32 --seed {seed} --threads {{threads}} "
            f"--weights {P}/weights/yolo26m-cls.pt --run_name {run_name} --data {data} --view {view} --img_size {img}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--python", required=True)
    a = ap.parse_args()
    P = a.project
    strata = pd.read_csv(os.path.join(P, "results/eda/acquisition_strata.csv"))
    ffv = set(strata[(strata.split == "valid") & (strata.stratum == "full_frame_224")].file)
    rows = []
    for bb, (base, arms) in BACKBONES.items():
        for r in [base] + arms:
            f = os.path.join(P, "runs", r, "pred_valid.csv")
            if not os.path.exists(f):
                rows.append({"backbone": bb, "run_name": r, "status": "missing"})
                continue
            v = pd.read_csv(f)
            k = v.file.isin(ffv)
            rows.append({"backbone": bb, "run_name": r, "status": "ok", "arm": "baseline" if r == base else r.split(bb + "_")[1],
                         "valid_AUC": roc_auc_score(v.label, v.prob_dr),
                         "valid_ff_AUC": roc_auc_score(v.label[k], v.prob_dr[k]), "valid_ff_n": int(k.sum())})
    s = pd.DataFrame(rows)
    out = []
    jobs = []
    for bb, g in s[s.status == "ok"].groupby("backbone", sort=False):
        best_ff = g.valid_ff_AUC.max()
        tied = g[g.valid_ff_AUC >= best_ff - TIE]
        win = tied.sort_values("valid_AUC", ascending=False).iloc[0].run_name
        g = g.assign(tied_on_ff=g.run_name.isin(tied.run_name), selected=g.run_name == win)
        out.append(g)
        base = BACKBONES[bb][0]
        for r in dict.fromkeys([base, win]):
            for seed in (43, 44):
                rn = f"{r}_s{seed}"
                if bb == "yolo26m":
                    cmd = yolo_cmd(a.python, f"{P}/scripts/train_yolo_cls.py", P, a.data, r, rn, seed)
                else:
                    cfg = json.load(open(os.path.join(P, "runs", r, "config.json")))
                    cfg.pop("run_name"); cfg.pop("seed"); cfg.pop("threads")
                    cmd = timm_cmd(a.python, f"{P}/scripts/train_timm.py", cfg, rn, seed)
                heavy = bb == "yolo26m" or "384" in r
                jobs.append((rn, "0" if heavy else "1", cmd))
    res = pd.concat(out + [s[s.status != "ok"]], ignore_index=True)
    os.makedirs(os.path.join(P, "results/phase2"), exist_ok=True)
    res.to_csv(os.path.join(P, "results/phase2/selection_valid.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    jobs.sort(key=lambda j: j[1])  # heavy (0) first so they land on primary slots
    with open(os.path.join(P, "scripts/jobs_phase2_seeds.tsv"), "w") as fh:
        for j in jobs:
            fh.write("\t".join(j) + "\n")
    print(f"\n{len(jobs)} seed jobs written to scripts/jobs_phase2_seeds.tsv:", [j[0] for j in jobs])


if __name__ == "__main__":
    main()
