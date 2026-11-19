#!/usr/bin/env python
"""Phase 2 summary: arm effects (seed 42), seed variability and ensembles -> figures + TSVs for the report.

Inputs : <res>/comparison_test.tsv from evaluate.py run on <registry> (registry_phase2_final.tsv),
         results/phase2/selection_valid.tsv, runs/*/pred_valid.csv (for the VALID full-frame deltas).
Outputs: <res>/p2_arm_effects.tsv, p2_seed_summary.tsv, p2_seed_paired.tsv, p2_ensembles.tsv, p2_extra_tests.tsv
         <figdir>/p2_arm_effects.{png,pdf}, p2_seeds.{png,pdf}
usage: 10_phase2_summary.py <project_dir> [res_dir] [registry] [figdir]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import GRID, GROUP_COLORS, INK, INK2, _save, _style, delong_diff, mcnemar_exact  # noqa: E402

P = sys.argv[1]
RES = sys.argv[2] if len(sys.argv) > 2 else os.path.join(P, "results/phase2")
REG = sys.argv[3] if len(sys.argv) > 3 else os.path.join(P, "results/registry_phase2_final.tsv")
FIGDIR = sys.argv[4] if len(sys.argv) > 4 else os.path.join(P, "figures/phase2")
os.makedirs(FIGDIR, exist_ok=True)
REF1 = "densenet121"
ARMS = ["fovnorm", "fovnorm_ben", "ben", "clahe", "strongls", "384"]
ARM_LABEL = {"baseline": "Baseline", "fovnorm": "Frame-norm", "fovnorm_ben": "Frame-norm + Ben", "ben": "Ben Graham",
             "clahe": "CLAHE", "strongls": "Strong aug + LS", "384": "384 px"}
BB = {"resnet18": ("ResNet18", "Kaggle benchmark"), "vit_s16": ("ViT-S/16", "Transformer (pretrained)"),
      "yolo26m": ("YOLO26m-cls", "YOLO26")}

res = pd.read_csv(os.path.join(RES, "comparison_test.tsv"), sep="\t")
reg = pd.read_csv(REG, sep="\t")
if "kind" not in reg:
    reg["kind"], reg["seed"], reg["config"] = "single", 42, reg.run_name
res = res.drop(columns=[c for c in ("kind", "seed", "config", "selected") if c in res]).merge(
    reg[["run_name", "kind", "seed", "config"]], on="run_name", how="left")
sel = pd.read_csv(os.path.join(P, "results/phase2/selection_valid.tsv"), sep="\t")
selected = set(sel[sel.selected.astype(str) == "True"].run_name)
R = res.set_index("run_name")

# ---------- VALID full-frame deltas (the selection signal), seed 42 ----------
st = pd.read_csv(os.path.join(P, "results/eda/acquisition_strata.csv"))
ffv = set(st[(st.split == "valid") & (st.stratum == "full_frame_224")].file)


def vpred(r):
    return pd.read_csv(os.path.join(P, "runs", r, "pred_valid.csv")).sort_values("file").reset_index(drop=True)


rows = []
for bb, (bbl, grp) in BB.items():
    single = res[(res.kind == "single") & (res.backbone == bb)]
    base = single[single.arm == "baseline"].iloc[0]
    vb = vpred(base.run_name)
    k = vb.file.isin(ffv).values
    for arm in ["baseline"] + ARMS:
        s = single[single.arm == arm]
        if not len(s):
            continue
        r = s.iloc[0]
        va = vpred(r.run_name)
        assert (va.file.values == vb.file.values).all()
        row = {"backbone": bb, "Backbone": bbl, "arm": arm, "Arm": ARM_LABEL[arm], "run_name": r.run_name,
               "group": grp, "selected": r.run_name in selected,
               "valid_ff_AUC": sel.set_index("run_name").loc[r.run_name, "valid_ff_AUC"],
               "valid_AUC": r.valid_AUC, "AUC": r.AUC, "AUC_lo": r.AUC_lo, "AUC_hi": r.AUC_hi,
               "ff_AUC": r.ff_AUC, "ff_AUC_lo": r.ff_AUC_lo, "ff_AUC_hi": r.ff_AUC_hi,
               "dAUC_geo": r.dAUC_geo, "sens_g1@youden": r["sens_g1@youden"],
               "accuracy@0.5": r["accuracy@0.5"], "accuracy@youden": r["accuracy@youden"]}
        if arm != "baseline":
            (row["v_ff_d"], row["v_ff_lo"], row["v_ff_hi"], row["v_ff_p"]) = delong_diff(
                va.label.values[k], va.prob_dr.values[k], vb.prob_dr.values[k])
            for c in ("dAUC_ref", "dAUC_ref_lo", "dAUC_ref_hi", "delong_p_vs_ref", "ff_dAUC_ref", "ff_dAUC_ref_lo",
                      "ff_dAUC_ref_hi", "ff_delong_p_vs_ref", "mcnemar_p_vs_ref"):
                row[c] = r[c]
        rows.append(row)
arms = pd.DataFrame(rows)
arms.to_csv(os.path.join(RES, "p2_arm_effects.tsv"), sep="\t", index=False)
# does the VALID selection signal agree with the TEST effects? (Spearman over all arms of all backbones)
from scipy import stats  # noqa: E402

aa = arms[arms.arm != "baseline"]
agree = pd.DataFrame([{"test_effect": k, "n_arms": len(aa),
                       "spearman_rho": stats.spearmanr(aa.v_ff_d, aa[k]).statistic,
                       "p": stats.spearmanr(aa.v_ff_d, aa[k]).pvalue} for k in ("dAUC_ref", "ff_dAUC_ref")])
agree.to_csv(os.path.join(RES, "p2_selection_agreement.tsv"), sep="\t", index=False)
print(agree.round(4).to_string(index=False))
print(arms[["run_name", "selected", "v_ff_d", "dAUC_ref", "delong_p_vs_ref", "ff_dAUC_ref", "ff_delong_p_vs_ref"]]
      .round(4).to_string(index=False))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_style(plt)

# ---------- figure: arm effects ----------
d = arms[arms.arm != "baseline"].copy()
ypos, ticks, labels, heads = [], [], [], []
y = 0
for bb in BB:
    head = BB[bb][0] + ("" if d[d.backbone == bb].selected.any() else "  (baseline selected)")
    heads.append((y, head))
    ticks.append(y)
    labels.append(head)
    y += 1
    for _, r in d[d.backbone == bb].iterrows():
        ypos.append(y)
        ticks.append(y)
        labels.append(r.Arm + ("  (selected)" if r.selected else ""))
        y += 1
    y += 0.4
d["y"] = ypos
panels = [("v_ff_d", "v_ff_lo", "v_ff_hi", f"(a) VALID full-frame AUC\n(selection criterion, n={len(ffv)})"),
          ("dAUC_ref", "dAUC_ref_lo", "dAUC_ref_hi", f"(b) TEST AUC, all images\n(n={int(res.n_test.iloc[0])})"),
          ("ff_dAUC_ref", "ff_dAUC_ref_lo", "ff_dAUC_ref_hi", f"(c) TEST AUC, full-frame\n(n={int(res.ff_n.iloc[0])})")]
H = 0.2 * y + 1.0
fig, axes = plt.subplots(1, 3, figsize=(7.2, H), sharey=True)
for ax, (kk, lo, hi, title) in zip(axes, panels):
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, lw=0.7)
    for _, r in d.iterrows():
        c = GROUP_COLORS[r.group]
        ax.plot([r[lo], r[hi]], [r.y, r.y], color=c, lw=1.0, solid_capstyle="round")
        ax.plot(r[kk], r.y, "D" if r.selected else "o", ms=4.2 if r.selected else 3.6, color=c, mec="white", mew=0.5)
    ax.set_title(title, fontsize=7, color=INK, loc="left")
    ax.set_xlabel("Difference in AUC vs baseline (paired DeLong 95% CI)" if kk == "dAUC_ref" else "", fontsize=6.5)
axes[0].set_yticks(ticks)
axes[0].set_yticklabels(labels)
for t, lab in zip(axes[0].get_yticklabels(), labels):
    if lab in [h[1] for h in heads]:
        t.set_fontweight("bold")
        t.set_color(INK)
for ax in axes:
    ax.tick_params(axis="y", length=0)
axes[0].set_ylim(y - 0.6, -0.6)
fig.tight_layout()
_save(fig, FIGDIR, "p2_arm_effects")
plt.close(fig)

# ---------- seeds and ensembles ----------
if not (res.kind == "seed").any():
    print("no seed runs yet -> stop after arm effects")
    sys.exit(0)

cfgs = []  # (backbone, config run, is_selected)
for bb in BB:
    base = arms[(arms.backbone == bb) & (arms.arm == "baseline")].run_name.iloc[0]
    win = arms[(arms.backbone == bb) & arms.selected].run_name
    win = win.iloc[0] if len(win) else base
    for c in dict.fromkeys([base, win]):
        cfgs.append((bb, c, c == win))
METRIC = {"AUC": "Test AUC", "ff_AUC": "Full-frame AUC", "accuracy@0.5": "Accuracy @0.5",
          "accuracy@youden": "Accuracy @Youden", "dAUC_geo": "dAUC over geometry", "sens_g1@youden": "Sens. grade 1"}
srows, prows = [], []
for bb, c, is_win in cfgs:
    m = res[(res.config == c) & res.kind.isin(["single", "seed"])].sort_values("seed")
    row = {"backbone": bb, "config": c, "label": R.loc[c, "display_name"], "selected": is_win,
           "is_baseline": R.loc[c, "arm"] == "baseline", "n_seeds": len(m), "seeds": ",".join(str(int(s)) for s in m.seed)}
    for k in METRIC:
        row[f"{k}_mean"], row[f"{k}_sd"] = m[k].mean(), m[k].std(ddof=1)
        row[f"{k}_min"], row[f"{k}_max"] = m[k].min(), m[k].max()
    e = f"ens3_{c}"
    if e in R.index:
        for k in ("AUC", "AUC_lo", "AUC_hi", "ff_AUC", "accuracy@0.5", "accuracy@youden", "dAUC_geo"):
            row[f"ens3_{k}"] = R.loc[e, k]
    srows.append(row)
    if R.loc[c, "arm"] != "baseline":  # paired arm - baseline, per seed
        for _, r in m.iterrows():
            prows.append({"config": c, "seed": int(r.seed), "ref": r.ref, "dAUC": r.dAUC_ref, "p": r.delong_p_vs_ref,
                          "ff_dAUC": r.ff_dAUC_ref, "ff_p": r.ff_delong_p_vs_ref})
        if e in R.index:
            r = R.loc[e]
            prows.append({"config": c, "seed": "ens3", "ref": r.ref, "dAUC": r.dAUC_ref, "p": r.delong_p_vs_ref,
                          "ff_dAUC": r.ff_dAUC_ref, "ff_p": r.ff_delong_p_vs_ref})
seeds = pd.DataFrame(srows)
seeds.to_csv(os.path.join(RES, "p2_seed_summary.tsv"), sep="\t", index=False)
paired = pd.DataFrame(prows)
paired.to_csv(os.path.join(RES, "p2_seed_paired.tsv"), sep="\t", index=False)
print(seeds[["config", "n_seeds", "AUC_mean", "AUC_sd", "ff_AUC_mean", "ff_AUC_sd", "ens3_AUC", "ens3_ff_AUC"]]
      .round(4).to_string(index=False))
print(paired.round(4).to_string(index=False))

ens_rows = [REF1] + [f"ens3_{c}" for _, c, _ in cfgs] + ["ens_baselines", "ens_finalists"]
ens = res[res.run_name.isin(ens_rows)].set_index("run_name").loc[[r for r in ens_rows if r in R.index]].reset_index()
ens.to_csv(os.path.join(RES, "p2_ensembles.tsv"), sep="\t", index=False)

# extra paired test: ensemble of selected arms vs ensemble of baselines (ensembling held fixed)
y = pd.read_csv(os.path.join(RES, "test_predictions_all_models.csv"))
extra = []
if {"ens_finalists", "ens_baselines"} <= set(y.columns):
    ff = (y.stratum == "full_frame_224").values
    a, b, yy = y.ens_finalists.values, y.ens_baselines.values, y.label.values
    dd, lo, hi, p = delong_diff(yy, a, b)
    fd, flo, fhi, fp = delong_diff(yy[ff], a[ff], b[ff])
    extra.append({"comparison": "ens_finalists vs ens_baselines", "dAUC": dd, "lo": lo, "hi": hi, "p": p,
                  "ff_dAUC": fd, "ff_lo": flo, "ff_hi": fhi, "ff_p": fp,
                  "mcnemar_p@0.5": mcnemar_exact(yy, (a >= 0.5).astype(int), (b >= 0.5).astype(int))})
pd.DataFrame(extra).to_csv(os.path.join(RES, "p2_extra_tests.tsv"), sep="\t", index=False)
print(pd.DataFrame(extra).round(4).to_string(index=False))

# ---------- figure: seeds + ensembles ----------
rowsfig = [(R.loc[c, "display_name"], bb, c, BB[bb][1]) for bb, c, _ in cfgs]
for e, lab in (("ens_baselines", "Ensemble of baselines (9 models)"),
               ("ens_finalists", "Ensemble of selected arms (9 models)")):
    if e in R.index:
        rowsfig.append((lab, "ensemble", e, "Improved (Phase 2)"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.3 * len(rowsfig) + 1.2), sharey=True)
for ax, (k, title) in zip(axes, (("AUC", f"(a) Test AUC, all images (n={int(res.n_test.iloc[0])})"),
                                  ("ff_AUC", f"(b) Test AUC, full-frame (n={int(res.ff_n.iloc[0])})"))):
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.axvline(R.loc[REF1, k], color=GROUP_COLORS["Baseline"], ls="--", lw=0.8)
    for i, (lab, bb, c, grp) in enumerate(rowsfig):
        col = GROUP_COLORS[grp]
        if bb != "ensemble":
            m = res[(res.config == c) & res.kind.isin(["single", "seed"])]
            ax.plot(m[k], [i] * len(m), "o", ms=3.6, mfc="none", mec=col, mew=0.9)
            if f"ens3_{c}" in R.index:
                ax.plot(R.loc[f"ens3_{c}", k], i, "D", ms=4.6, color=col, mec="white", mew=0.5)
        else:  # CIs are in the ensemble table; omitted here so the axis shows the seed spread
            ax.plot(R.loc[c, k], i, "D", ms=4.6, color=col, mec="white", mew=0.5)
    ax.set_title(title, fontsize=7, color=INK, loc="left")
axes[0].set_yticks(range(len(rowsfig)))
axes[0].set_yticklabels([r[0] for r in rowsfig])
axes[0].set_ylim(len(rowsfig) - 0.5, -0.6)
handles = [plt.Line2D([], [], marker="o", ls="", ms=3.6, mfc="none", mec=INK2, label="Single run (seeds 42, 43, 44)"),
           plt.Line2D([], [], marker="D", ls="", ms=4.6, color=INK2, label="Mean-probability ensemble"),
           plt.Line2D([], [], ls="--", lw=0.8, color=GROUP_COLORS["Baseline"], label="DenseNet121 (Phase 1 reference)")]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.5,
           bbox_to_anchor=(0.55, 1.0 + 0.3 / (0.3 * len(rowsfig) + 1.2)))
fig.tight_layout()
_save(fig, FIGDIR, "p2_seeds")
plt.close(fig)
print("done")
