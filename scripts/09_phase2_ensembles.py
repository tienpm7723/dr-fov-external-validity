#!/usr/bin/env python
"""Phase 2, step after the seeds round: build mean-probability ensembles and the final evaluation registry.

Configs = each backbone's Phase 1 baseline and its VALID-selected arm (results/phase2/selection_valid.tsv).
Ensembles (pred_valid / pred_test = arithmetic mean of member prob_dr; no weights, nothing fitted):
  ens3_<config>   : seeds 42, 43, 44 of one config
  ens_finalists   : the selected arm of every backbone x 3 seeds (9 members)
  ens_baselines   : the Phase 1 baseline of every backbone x 3 seeds (9 members) - control for the effect of ensembling
Paired references (registry column ref_run, used by evaluate.py):
  single-seed arm     -> its backbone baseline, same seed
  ens3 of selected arm -> ens3 of the baseline (arm effect, ensembling held fixed)
  ens3 of a baseline, ens_finalists, ens_baselines -> DenseNet121 (Phase 1 reference, chosen on VALID)
usage: 09_phase2_ensembles.py <project_dir>
"""
import json
import os
import sys

import pandas as pd

P = sys.argv[1]
RUNS = os.path.join(P, "runs")
SEEDS = (42, 43, 44)
PHASE1_REF = "densenet121"


def seed_run(cfg, s):
    return cfg if s == 42 else f"{cfg}_s{s}"


def load(run, split):
    return pd.read_csv(os.path.join(RUNS, run, f"pred_{split}.csv")).sort_values("file").reset_index(drop=True)


def has(run):
    return all(os.path.exists(os.path.join(RUNS, run, f"pred_{s}.csv")) for s in ("valid", "test"))


def build(name, members):
    missing = [m for m in members if not has(m)]
    if missing:
        print(f"skip {name}: missing {missing}")
        return False
    os.makedirs(os.path.join(RUNS, name), exist_ok=True)
    for split in ("valid", "test"):
        ds = [load(m, split) for m in members]
        for m, d in zip(members, ds):
            assert (d.file.values == ds[0].file.values).all() and (d.label.values == ds[0].label.values).all(), m
        out = ds[0][["file", "label"]].copy()
        out["prob_dr"] = sum(d.prob_dr.values for d in ds) / len(ds)
        out.to_csv(os.path.join(RUNS, name, f"pred_{split}.csv"), index=False)
    metas = [json.load(open(os.path.join(RUNS, m, "meta.json"))) for m in members]
    json.dump({"run_name": name, "members": members, "params_M": sum(x.get("params_M") or 0 for x in metas),
               "train_minutes": sum(x.get("train_minutes") or 0 for x in metas), "best_epoch": None},
              open(os.path.join(RUNS, name, "meta.json"), "w"), indent=1)
    print(f"built {name} from {len(members)} members")
    return True


reg = pd.read_csv(os.path.join(P, "results/registry_phase2.tsv"), sep="\t")
sel = pd.read_csv(os.path.join(P, "results/phase2/selection_valid.tsv"), sep="\t")
p1 = pd.read_csv(os.path.join(P, "results/registry_phase1.tsv"), sep="\t")
info = reg.set_index("run_name")
base_of = reg[reg.arm == "baseline"].set_index("backbone").run_name.to_dict()
win_of = sel[sel.selected.astype(str) == "True"].set_index("backbone").run_name.to_dict()
print("baselines:", base_of, "\nselected:", win_of)

rows = []
r0 = p1.set_index("run_name").loc[PHASE1_REF]
rows.append(dict(run_name=PHASE1_REF, display_name=f"{r0.display_name} (Phase 1 reference)", family=r0.family,
                 group=r0.group, backbone="phase1_ref", arm="reference", ref_run=None, kind="phase1_ref",
                 config=PHASE1_REF, seed=42, selected=False))
for _, r in reg.iterrows():  # 20 single-seed rows (seed 42), arms vs their baseline
    rows.append(dict(r, kind="single", config=r.run_name, seed=42,
                     selected=win_of.get(r.backbone) == r.run_name))

for bb, base in base_of.items():
    win = win_of[bb]
    for cfg in dict.fromkeys([base, win]):
        c = info.loc[cfg]
        for s in SEEDS[1:]:
            rn = seed_run(cfg, s)
            if has(rn):
                rows.append(dict(run_name=rn, display_name=f"{c.display_name} (seed {s})", family=c.family, group=c.group,
                                 backbone=bb, arm=c.arm, ref_run=None if cfg == base else seed_run(base, s),
                                 kind="seed", config=cfg, seed=s, selected=cfg == win))
            else:
                print(f"missing seed run {rn}")
    for cfg in dict.fromkeys([base, win]):
        c = info.loc[cfg]
        if build(f"ens3_{cfg}", [seed_run(cfg, s) for s in SEEDS]):
            rows.append(dict(run_name=f"ens3_{cfg}", display_name=f"{c.display_name} (3-seed ensemble)", family=c.family,
                             group=c.group, backbone=bb, arm=c.arm,
                             ref_run=PHASE1_REF if cfg == base else f"ens3_{base}",
                             kind="ens3", config=cfg, seed=None, selected=cfg == win))

for name, cfgs, disp in (("ens_finalists", list(win_of.values()), "Ensemble of selected arms (3 backbones x 3 seeds)"),
                         ("ens_baselines", list(base_of.values()), "Ensemble of baselines (3 backbones x 3 seeds)")):
    if build(name, [seed_run(c, s) for c in cfgs for s in SEEDS]):
        rows.append(dict(run_name=name, display_name=disp, family="Ensemble", group="Improved (Phase 2)",
                         backbone="ensemble", arm=name, ref_run=PHASE1_REF, kind="ens_cross", config=name, seed=None,
                         selected=name == "ens_finalists"))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(P, "results/registry_phase2_final.tsv"), sep="\t", index=False)
print(out[["run_name", "kind", "config", "seed", "ref_run", "selected"]].to_string(index=False))
