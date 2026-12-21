#!/usr/bin/env python
"""Figures and derived tables for the manuscript (reads p3/results/round3_* and per-run predictions).
Output: paper/figures/*.{png,pdf,tiff}, paper/tables/*.tsv. Colours: Okabe-Ito (colour-vision-deficiency safe)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Rectangle
from sklearn.metrics import roc_curve
import p3_lib as L

P = "/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark"
R = f"{P}/p3/results"
OUT, TAB = f"{P}/paper/figures", f"{P}/paper/tables"
os.makedirs(OUT, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 600})
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00", sky="#56B4E9", purple="#CC79A7", black="#000000", grey="#777777")
BBCOL = {"effnet_b0": OI["blue"], "resnet50": OI["orange"], "swin_t": OI["green"]}
BBMARK = {"effnet_b0": "o", "resnet50": "s", "swin_t": "^"}
BBNAME = {"effnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50", "swin_t": "Swin-T"}


def save(fig, name):
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=600, bbox_inches="tight", **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    plt.close(fig)


runs = pd.read_csv(f"{R}/round3_runs.tsv", sep="\t")
con = pd.read_csv(f"{R}/round3_contrasts.tsv", sep="\t")

# ------------------------------------------------------------------ Figure 1: geometry
meta = {d: pd.read_csv(f"{P}/p3/cache/{d}/meta.tsv", sep="\t") for d in ("aptos", "ddr", "idrid", "messidor2")}
DN = {"aptos": "APTOS 2019", "ddr": "DDR", "idrid": "IDRiD", "messidor2": "Messidor-2"}
geo = []
for d, m in meta.items():
    m = m[m.ok == 1]
    geo.append(dict(dataset=DN[d], n=len(m), aspect_median=m.aspect.median(), width_fraction_median=m.bbox_w.median(),
                    width_fraction_q1=m.bbox_w.quantile(.25), width_fraction_q3=m.bbox_w.quantile(.75),
                    height_fraction_median=m.bbox_h.median(), vertical_visible_median=m.vis_v.median(),
                    retina_px_across_224_whole_frame=224 * m.bbox_w.median(),
                    pct_truncated_top_or_bottom=100 * ((m.touch_top > 0) | (m.touch_bot > 0)).mean()))
pd.DataFrame(geo).to_csv(f"{TAB}/geometry.tsv", sep="\t", index=False)

fig = plt.figure(figsize=(7.2, 3.3))
gs = fig.add_gridspec(2, 5, width_ratios=[1.5, 1, 1, 0.55, 1.7], wspace=0.25, hspace=0.45)
for r, d in enumerate(("aptos", "messidor2")):
    m = meta[d][meta[d].ok == 1]
    a, rad, cx, cy = m.aspect.median(), m.radius.median(), m.cx.median(), m.cy.median()
    # native frame (width 1, height 1/a); circle radius in width units
    ax = fig.add_subplot(gs[r, 0]); ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), 1, 1 / a, fc="black", ec="black"))
    c = Circle((cx, cy / a), rad, fc=OI["orange"], ec="none"); ax.add_patch(c); c.set_clip_path(Rectangle((0, 0), 1, 1 / a, transform=ax.transData))
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1 / a + 0.02); ax.axis("off")
    ax.set_title(f"{DN[d]}\nnative frame", fontsize=7)
    # whole frame resized to a square: x scale 1, y scale a
    ax = fig.add_subplot(gs[r, 1]); ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="black", ec="black"))
    e = Ellipse((cx, cy), 2 * rad, 2 * rad * a, fc=OI["orange"], ec="none"); ax.add_patch(e); e.set_clip_path(Rectangle((0, 0), 1, 1, transform=ax.transData))
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.axis("off")
    ax.set_title("Whole frame\nresized", fontsize=7)
    ax.text(0.5, -0.1, f"{224 * m.bbox_w.median():.0f} of 224 px", ha="center", va="top", fontsize=7, transform=ax.transAxes)
    # crop to the retinal circle
    ax = fig.add_subplot(gs[r, 2]); ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="black", ec="black"))
    vis = m.vis_v.median()
    c = Circle((0.5, 0.5), 0.5, fc=OI["orange"], ec="none"); ax.add_patch(c)
    c.set_clip_path(Rectangle((0, 0.5 - vis / 2), 1, vis, transform=ax.transData))
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.axis("off")
    ax.set_title("Field-of-view\ncrop", fontsize=7)
    ax.text(0.5, -0.1, "224 of 224 px", ha="center", va="top", fontsize=7, transform=ax.transAxes)
ax = fig.add_subplot(gs[:, 4])
order = ["aptos", "ddr", "idrid", "messidor2"]
bp = ax.boxplot([meta[d][meta[d].ok == 1].bbox_w.values for d in order], widths=0.6, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1), boxprops=dict(fc=OI["sky"], ec="black", lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
ax.set_xticks(range(1, 5)); ax.set_xticklabels([DN[d].replace(" 2019", "") for d in order], rotation=30, ha="right")
ax.set_ylabel("Fraction of frame width\noccupied by the retina"); ax.set_ylim(0.4, 1.02)
fig.text(0.09, 0.97, "A", fontsize=11, fontweight="bold"); fig.text(0.63, 0.97, "B", fontsize=11, fontweight="bold")
save(fig, "fig1_geometry")

# ------------------------------------------------------------------ Figure 2: forest plot of all trials vs baseline
LAB = {"Fcrop": "Crop", "Fcirc": "Crop + circle mask", "T3": "512 px (EfficientNet-B0)", "T0x2": "Baseline, doubled steps",
       "FD25": "Crop + circle and band mask + 25% DDR", "FD50": "Crop + circle and band mask + 50% DDR", "FDaug": "Crop + circle and band mask + DDR + augmentation",
       "FDcrop": "Crop + DDR", "FDcirc": "Crop + circle mask + DDR", "FD512": "Crop + circle and band mask + DDR, 512 px (EfficientNet-B0)",
       "T2": "Histogram matching", "T5a": "Ordinal loss", "T5b": "DahLoss (simplified)", "T7a": "Balanced sampling + dCor",
       "T7b": "Balanced sampling + dCor + DDR", "T8a": "DANN + DDR", "T8b": "GroupDRO + DDR", "T9": "Last-layer retraining + DDR",
       "T13a": "Model soup (EfficientNet-B0)", "T13b": "SWAD", "T15": "GSAM"}
r2 = pd.read_csv(f"{R}/round2_trials.tsv", sep="\t")
r2 = r2[(r2.registry == "stage3") & r2.trial.isin(["F", "D", "FD"])]
rows = []
for _, r in r2.iterrows():
    rows.append(dict(key=r.trial, label={"F": "Crop + circle and band mask", "D": "DDR", "FD": "Crop + circle and band mask + DDR"}[r.trial], n=r.n, group="data",
                     **{f"{s}_{e}": r[f"d_{e}{'_' + s if s != 'd' else ''}"] if s != "d" else r[f"d_{e}"] for e in ("wc_auc", "messidor2_auc") for s in ("d", "lo", "hi")},
                     holm_wc_auc=np.nan, holm_messidor2_auc=np.nan))
c = con[con.family == "confirmatory"].copy(); c["key"] = c.contrast.str.replace(" - T0", "")
for _, r in c.iterrows():
    if r.key not in LAB:
        continue
    rows.append(dict(key=r.key, label=LAB[r.key], n=r.n, group="data" if r.key[0] == "F" or r.key in ("T3", "T0x2") else "algo",
                     **{f"{s}_{e}": r[f"{s}_{e}"] for e in ("wc_auc", "messidor2_auc") for s in ("d", "lo", "hi")},
                     holm_wc_auc=r.holm_wc_auc, holm_messidor2_auc=r.holm_messidor2_auc))
F = pd.DataFrame(rows)
order_data = ["T0x2", "T3", "Fcrop", "Fcirc", "F", "D", "FD25", "FD50", "FD", "FDaug", "FDcrop", "FDcirc", "FD512"]
order_algo = ["T2", "T5a", "T5b", "T7a", "T7b", "T8a", "T8b", "T13b", "T15"]
F = F.set_index("key").loc[[k for k in order_data + order_algo if k in F.key.values]].reset_index()
F.to_csv(f"{TAB}/forest_data.tsv", sep="\t", index=False)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 5.0), sharey=True, gridspec_kw=dict(wspace=0.08))
y = np.arange(len(F))[::-1]
for ax, e, ttl in zip(axes, ("wc_auc", "messidor2_auc"), ("Within-camera AUC, APTOS test", "AUC, Messidor-2")):
    for yi, (_, r) in zip(y, F.iterrows()):
        col = OI["blue"] if r.group == "data" else OI["verm"]
        ax.plot([r[f"lo_{e}"], r[f"hi_{e}"]], [yi, yi], color=col, lw=1.1)
        ax.plot(r[f"d_{e}"], yi, "o" if r.group == "data" else "s", color=col, ms=3.5)
    ax.axvline(0, color="black", lw=0.6); ax.axvline(-0.01, color=OI["grey"], lw=0.6, ls=":")
    ax.set_title(ttl, fontsize=8); ax.set_xlabel("Difference from baseline (95% CI)")
    ax.axhline(y[len([k for k in order_data if k in F.key.values]) - 1] - 0.5, color=OI["grey"], lw=0.4)
axes[0].set_yticks(y); axes[0].set_yticklabels([f"{l} (n = {int(n)})" for l, n in zip(F.label, F.n)], fontsize=7)
axes[0].plot([], [], "o-", color=OI["blue"], ms=3.5, lw=1.1, label="Input, data, or training length")
axes[0].plot([], [], "s-", color=OI["verm"], ms=3.5, lw=1.1, label="Loss, optimizer, or generalization method")
axes[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=1)
save(fig, "fig2_forest")

# ------------------------------------------------------------------ Figure 3: per-run Messidor-2 AUC by configuration
conf = [("T0", "Baseline"), ("T0x2", "Baseline,\ndoubled\nsteps"), ("Fcrop", "Crop"), ("D", "DDR"), ("FD", "Crop + circle\nand band mask\n+ DDR"),
        ("FDcrop", "Crop\n+ DDR"), ("FDcirc", "Crop +\ncircle mask\n+ DDR"), ("T3", "Whole\nframe"), ("FD512", "Crop + circle\nand band mask\n+ DDR"),
        ("FDcrop512", "Crop\n+ DDR")]
fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.2), sharex=True, gridspec_kw=dict(hspace=0.12))
rng = np.random.default_rng(0)
for ax, e, yl in zip(axes, ("messidor2_auc", "wc_auc"), ("AUC, Messidor-2", "Within-camera AUC, APTOS test")):
    for i, (t, _) in enumerate(conf):
        g = runs[runs.trial == t]
        for bb, gb in g.groupby("backbone"):
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(gb)), gb[e], s=9, marker=BBMARK[bb], color=BBCOL[bb], alpha=0.75, lw=0)
        ax.plot([i - 0.3, i + 0.3], [g[e].mean()] * 2, color="black", lw=1.2)
    ax.axhline(runs[runs.trial == "T0"][e].mean(), color=OI["grey"], lw=0.5, ls=":")
    ax.set_ylabel(yl); ax.axvline(6.5, color=OI["grey"], lw=0.4)
axes[1].set_xticks(range(len(conf))); axes[1].set_xticklabels([l for _, l in conf], fontsize=6.5)
for bb in BBCOL:
    axes[0].scatter([], [], s=12, marker=BBMARK[bb], color=BBCOL[bb], label=BBNAME[bb])
axes[0].plot([], [], color="black", lw=1.2, label="Mean of runs")
axes[0].legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
axes[0].text(3.0, 0.955, "224 px", ha="center", fontsize=7); axes[0].text(8.0, 0.955, "512 px", ha="center", fontsize=7)
axes[0].set_ylim(top=0.965)
save(fig, "fig3_runs")

# ------------------------------------------------------------------ Figure 4: Messidor-2 ROC (mean over runs) + operating points
KEEP = (L.load_table("messidor2").split == "test").values


def m2(run):
    p = np.load(f"{L.P3}/runs/{run}/pred_messidor2.npz")
    return p["y"][KEEP], p["score"][KEEP].astype(float), p["grade"][KEEP]


grid = np.linspace(0, 1, 201)
curves = [("T0", "Baseline", OI["black"], "-"), ("Fcrop", "Crop", OI["sky"], "--"), ("D", "DDR", OI["orange"], "--"),
          ("FDcirc", "Crop + circle mask + DDR", OI["blue"], "-"), ("FDcrop512", "Crop + DDR, 512 px", OI["verm"], "-")]
op = []
fig, ax = plt.subplots(figsize=(3.4, 3.4))
for t, lab, col, ls in curves:
    tprs = []
    for run in runs[runs.trial == t].run:
        yy, ss, gg = m2(run)
        fpr, tpr, _ = roc_curve(yy, ss)
        tprs.append(np.interp(grid, fpr, tpr))
    tprs = np.array(tprs)
    ax.plot(grid, tprs.mean(0), color=col, ls=ls, lw=1.2, label=f"{lab} (n = {len(tprs)})")
for t in sorted(runs.trial.unique()):
    for _, r in runs[runs.trial == t].iterrows():
        yy, ss, gg = m2(r.run)
        fpr, tpr, thr = roc_curve(yy, ss)
        o = dict(trial=t, backbone=r.backbone, seed=r.seed)
        for spec in (0.90, 0.80):
            th = thr[np.searchsorted(fpr, 1 - spec, side="right") - 1]
            o[f"sens_at_spec{int(spec * 100)}"] = np.interp(1 - spec, fpr, tpr)
            pos = ss >= th
            for gr in (2, 3, 4):
                o[f"sens_g{gr}_at_spec{int(spec * 100)}"] = pos[gg == gr].mean()
        op.append(o)
ax.plot([0, 1], [0, 1], color=OI["grey"], lw=0.5, ls=":")
ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity"); ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=6.5, loc="lower right")
save(fig, "fig4_roc_messidor2")
op = pd.DataFrame(op)
op.to_csv(f"{TAB}/messidor2_operating_points_runs.tsv", sep="\t", index=False)
op.groupby("trial").mean(numeric_only=True).drop(columns="seed").round(4).to_csv(f"{TAB}/messidor2_operating_points.tsv", sep="\t")
print(pd.read_csv(f"{TAB}/geometry.tsv", sep="\t").round(3).to_string(index=False))
print(op.groupby("trial").mean(numeric_only=True).drop(columns="seed").round(3).loc[["T0", "Fcrop", "D", "FD", "FDcrop", "FDcirc", "T3", "FD512", "FDcrop512", "T15"]].to_string())
