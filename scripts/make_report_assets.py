#!/usr/bin/env python
"""Build the Overleaf assets: report/figures/* (copied, PDF preferred) and report/tables/*.tex
(generated from the result TSVs, so no number in a table is typed by hand).

usage: make_report_assets.py <project_dir> <data_root>
"""
import os
import shutil
import sys

import numpy as np
import pandas as pd

P, D = sys.argv[1], sys.argv[2]
FIG, TAB = os.path.join(P, "report/figures"), os.path.join(P, "report/tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
GSHORT = {"Kaggle benchmark": "Kaggle", "YOLO26": "YOLO26", "Transformer (pretrained)": "Transformer",
          "Improved (Phase 2)": "Phase 2", "Baseline": "Baseline"}
GORDER = list(GSHORT)


def esc(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def pfmt(p):
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def tabular(df, colspec, path, raw_cols=(), groups=None):
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule",
             " & ".join(rf"\textbf{{{c if ('$' in c or chr(92) in c) else esc(c)}}}" for c in df.columns) + r" \\",
             r"\midrule"]
    prev = None
    for i, (_, r) in enumerate(df.iterrows()):
        if groups is not None and groups[i] != prev:
            if prev is not None:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{{df.shape[1]}}}{{l}}{{\textit{{{esc(groups[i])}}}}} \\")
            prev = groups[i]
        cells = [str(v) if c in raw_cols else esc(v) for c, v in r.items()]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, path), "w").write("\n".join(lines) + "\n")
    print("table", path, df.shape)


def copy_fig(src_dir, name, dst=None):
    for ext in ("pdf", "png"):
        s = os.path.join(src_dir, f"{name}.{ext}")
        if os.path.exists(s):
            shutil.copy(s, os.path.join(FIG, f"{dst or name}.{ext}"))
            return f"{dst or name}.{ext}"
    print("MISSING figure", name)


def order(res):
    res = res.copy()
    res["_g"] = res.group.map({g: i for i, g in enumerate(GORDER)}).fillna(99)
    return res.sort_values(["_g", "AUC"], ascending=[True, False])


def sci(v):
    m, e = f"{v:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def ci(r, k, d=3):
    return f"{r[k]:.{d}f} ({r[k + '_lo']:.{d}f}--{r[k + '_hi']:.{d}f})"


# ---------------- figures ----------------
for n in ("eda_class_balance", "eda_top_features_train", "eda_effect_sizes_train", "eda_fov_aspect_train",
          "eda_sample_grid_train", "eda_duplicate_verified", "preproc_examples"):
    copy_fig(os.path.join(P, "figures"), n)
for n in ("fig_forest_auc", "fig_roc_best_by_group", "fig_grade_sensitivity"):
    copy_fig(os.path.join(P, "figures/phase1"), n, n.replace("fig_", "p1_"))
if os.path.exists(os.path.join(P, "figures/phase2")):  # p2_arm_effects, p2_seeds (scripts/10_phase2_summary.py)
    for n in os.listdir(os.path.join(P, "figures/phase2")):
        if n.startswith("p2_") and n.endswith((".pdf", ".png")):
            shutil.copy(os.path.join(P, "figures/phase2", n), FIG)

# ---------------- dataset tables ----------------
g = pd.read_csv(os.path.join(P, "results/eda/grade_by_split.tsv"), sep="\t").set_index("split")
c = pd.read_csv(os.path.join(P, "results/eda/split_class_counts.tsv"), sep="\t").set_index("split")
st = pd.read_csv(os.path.join(P, "results/eda/acquisition_strata.csv"))
ffc = st.groupby("split").apply(lambda x: pd.Series({"ff": (x.stratum == "full_frame_224").sum(),
                                                     "ff_dr": ((x.stratum == "full_frame_224") & (x.label == 1)).sum()}))
rows = []
for s in ("train", "valid", "test"):
    rows.append({"Split": s.capitalize(), "Images": int(c.loc[s, "total"]), "No DR (grade 0)": int(g.loc[s, "0"]),
                 "Grade 1": int(g.loc[s, "1"]), "Grade 2": int(g.loc[s, "2"]), "Grade 3": int(g.loc[s, "3"]),
                 "Grade 4": int(g.loc[s, "4"]), "DR (\\%)": f"{c.loc[s, 'pct_DR']:.1f}",
                 "Full-frame (DR)": f"{int(ffc.loc[s, 'ff'])} ({int(ffc.loc[s, 'ff_dr'])})"})
rows.append({"Split": "Total", "Images": int(c.total.sum()), "No DR (grade 0)": int(g.loc["All", "0"]),
             "Grade 1": int(g.loc["All", "1"]), "Grade 2": int(g.loc["All", "2"]), "Grade 3": int(g.loc["All", "3"]),
             "Grade 4": int(g.loc["All", "4"]), "DR (\\%)": f"{100 * c.DR.sum() / c.total.sum():.1f}",
             "Full-frame (DR)": f"{int(ffc.ff.sum())} ({int(ffc.ff_dr.sum())})"})
tabular(pd.DataFrame(rows), "lrrrrrrrr", "tab_dataset.tex", raw_cols=("DR (\\%)",))
# fix the escaped header for DR (%)
t = open(os.path.join(TAB, "tab_dataset.tex")).read().replace(r"DR (\textbackslash{}\%)", r"DR (\%)")
open(os.path.join(TAB, "tab_dataset.tex"), "w").write(t)

# feature dictionary + univariate train tests (longtable, appendix)
fd = pd.read_csv(os.path.join(P, "results/eda/feature_dictionary.tsv"), sep="\t")
ft = pd.read_csv(os.path.join(P, "results/eda/train_feature_tests.tsv"), sep="\t")
m = fd.merge(ft[["feature", "median_DR", "median_NoDR", "AUC_DR_vs_NoDR", "cliffs_delta", "FDR_q"]], on="feature")
m["_g"] = m.group.map({k: i for i, k in enumerate(["acquisition", "colour", "quality", "anatomy", "lesion_proxy"])})
m = m.sort_values(["_g", "AUC_DR_vs_NoDR"], key=lambda s: s if s.name == "_g" else -abs(s - 0.5))


def num(v):
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


lines = [r"\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{>{\raggedright\arraybackslash}p{3.1cm}>{\raggedright\arraybackslash}p{1.6cm}>{\raggedright\arraybackslash}p{3.9cm}rrrrr}",
         r"\caption{The 34 image features extracted for every image, with the univariate DR vs No DR comparison on the "
         r"training split ($n=2{,}076$). AUC $>0.5$ means higher values in DR. $\delta$ = Cliff's delta; "
         r"$q$ = Benjamini--Hochberg FDR-adjusted Mann--Whitney $p$.}\label{tab:features}\\",
         r"\toprule", r"\textbf{Feature} & \textbf{Group} & \textbf{Definition} & \textbf{Med. DR} & \textbf{Med. No DR} & "
         r"\textbf{AUC} & $\boldsymbol{\delta}$ & $\boldsymbol{q}$ \\", r"\midrule", r"\endfirsthead",
         r"\toprule", r"\textbf{Feature} & \textbf{Group} & \textbf{Definition} & \textbf{Med. DR} & \textbf{Med. No DR} & "
         r"\textbf{AUC} & $\boldsymbol{\delta}$ & $\boldsymbol{q}$ \\", r"\midrule", r"\endhead",
         r"\bottomrule", r"\endfoot"]
for _, r in m.iterrows():
    q = "$<10^{-4}$" if r.FDR_q < 1e-4 else f"{r.FDR_q:.3f}"
    lines.append(rf"\texttt{{{esc(r.feature)}}} & {esc(r.group.replace('_', ' '))} & {esc(r.description)} & "
                 rf"{num(r.median_DR)} & {num(r.median_NoDR)} & {r.AUC_DR_vs_NoDR:.3f} & {r.cliffs_delta:+.2f} & {q} \\")
lines.append(r"\end{longtable}")
open(os.path.join(TAB, "tab_features.tex"), "w").write("\n".join(lines) + "\n")

# handcrafted-feature baselines + geometry-only shortcut + frame-normalisation check
fb = pd.read_csv(os.path.join(P, "results/eda/feature_baselines.tsv"), sep="\t")
sg = pd.read_csv(os.path.join(P, "results/eda/shortcut_geometry_only.tsv"), sep="\t")
pc = pd.read_csv(os.path.join(P, "results/eda/preproc_geometry_check.tsv"), sep="\t")
NAMES = {"acquisition+colour+quality": "Acquisition + colour + quality", "anatomy+lesion_proxy": "Anatomy + lesion proxies",
         "all": "All features"}
rows = []
for fs in NAMES:
    for mdl in ("logreg", "hgb"):
        v = fb[(fb.feature_set == fs) & (fb.model == mdl)].set_index("split")
        rows.append({"Feature set": NAMES[fs], "n": int(v.n_features.iloc[0]),
                     "Model": "Logistic regression" if mdl == "logreg" else "Gradient boosting",
                     "Valid AUC": f"{v.loc['valid', 'AUC']:.3f}", "Test AUC": f"{v.loc['test', 'AUC']:.3f}",
                     "Test accuracy": f"{v.loc['test', 'accuracy']:.3f}"})
v = sg[sg.subset == "all"].set_index("split")
rows.append({"Feature set": "FOV geometry only", "n": 8, "Model": "Gradient boosting",
             "Valid AUC": f"{v.loc['valid', 'AUC']:.3f}", "Test AUC": f"{v.loc['test', 'AUC']:.3f}",
             "Test accuracy": f"{v.loc['test', 'accuracy']:.3f}"})
tabular(pd.DataFrame(rows), "lrlrrr", "tab_feature_baselines.tex")

rows = []
for mode, lab in (("none", "Original images"), ("fovnorm", "Frame-normalised"), ("fovnorm_ben", "Frame-normalised + Ben")):
    v = pc[pc.preprocessing == mode].set_index(["split", "subset"])
    rows.append({"Input": lab, "Valid, all": f"{v.loc[('valid', 'all'), 'geometry_only_AUC']:.3f}",
                 "Test, all": f"{v.loc[('test', 'all'), 'geometry_only_AUC']:.3f}",
                 "Test, full-frame": f"{v.loc[('test', 'full_frame_224'), 'geometry_only_AUC']:.3f}",
                 "Frame shapes (test)": int(v.loc[('test', 'all'), 'n_distinct_frame_shapes'])})
tabular(pd.DataFrame(rows), "lrrrr", "tab_fovnorm_check.tex")

# Kaggle notebook survey
af = pd.read_csv(os.path.join(P, "external/kaggle_notebooks/architecture_frequency.tsv"), sep="\t")
rerun = {"Custom CNN (scratch)": "owner CNN", "MobileNet(V1/V2/V3)": "MobileNetV2", "VGG16": "yes", "VGG19": "yes",
         "InceptionV3": "yes", "ResNet50": "yes", "ResNet18": "yes", "ResNet101/152": "ResNet152",
         "EfficientNetB0": "yes", "EfficientNetB1-B7": "EfficientNet-B3", "DenseNet121": "yes",
         "ViT": "ViT-B/16 (scratch)", "Xception": "yes"}
af["Re-run here"] = af.family.map(rerun).fillna("no (0--1 votes)")
af["Most-voted notebook"] = af.top_notebook.str.split("/").str[0] + " (" + af.top_votes.astype(str) + ")"
tabular(af.rename(columns={"family": "Architecture family", "n_notebooks": "Notebooks", "votes_sum": "Votes"})[
    ["Architecture family", "Notebooks", "Votes", "Most-voted notebook", "Re-run here"]], "lrrll", "tab_kaggle_survey.tex")


# ---------------- model results ----------------
def result_tables(tag, res_dir, ref_name):
    res = order(pd.read_csv(os.path.join(res_dir, "comparison_test.tsv"), sep="\t"))
    std = pd.DataFrame([{
        "Model": r.display_name, "AUC (95\\% CI)": ci(r, "AUC"), "Accuracy": f"{r['accuracy@0.5']:.3f}",
        "Sensitivity": f"{r['sensitivity@0.5']:.3f}", "Specificity": f"{r['specificity@0.5']:.3f}",
        "F1": f"{r['F1@0.5']:.3f}", "MCC": f"{r['MCC@0.5']:.3f}",
        "$p_\\mathrm{DeLong}$": "ref." if r.run_name == ref_name else pfmt(r.get("delong_p_vs_ref")),
        "$p_\\mathrm{McNemar}$": "ref." if r.run_name == ref_name else pfmt(r.get("mcnemar_p_vs_ref")),
    } for _, r in res.iterrows()])
    grp = list(res.group)
    tabular(std, "llrrrrrrr", f"tab_{tag}_standard.tex",
            raw_cols=("AUC (95\\% CI)", "$p_\\mathrm{DeLong}$", "$p_\\mathrm{McNemar}$"), groups=grp)
    sc = pd.DataFrame([{
        "Model": r.display_name, "Full-frame AUC (95\\% CI)": ci(r, "ff_AUC"),
        "Sens.": f"{r['ff_sensitivity@youden']:.3f}", "Spec.": f"{r['ff_specificity@youden']:.3f}",
        "$\\Delta$AUC over geometry (95\\% CI)": "--" if pd.isna(r.get("dAUC_geo")) else
        f"{r.dAUC_geo:+.3f} ({r.dAUC_geo_lo:+.3f} to {r.dAUC_geo_hi:+.3f})",
        "$p$": pfmt(r.get("dAUC_geo_p")),
        "AUC excl. dup.": f"{r.nodup_AUC:.3f}",
    } for _, r in res.iterrows()])
    tabular(sc, "llrrlrr", f"tab_{tag}_shortcut.tex",
            raw_cols=("Full-frame AUC (95\\% CI)", "$\\Delta$AUC over geometry (95\\% CI)", "$p$"), groups=grp)
    gr = pd.DataFrame([{
        "Model": r.display_name, "Youden thr.": f"{r.youden_thr_valid:.2f}", "Accuracy": f"{r['accuracy@youden']:.3f}",
        "Grade 1": f"{r['sens_g1@youden']:.2f}", "Grade 2": f"{r['sens_g2@youden']:.2f}",
        "Grade 3": f"{r['sens_g3@youden']:.2f}", "Grade 4": f"{r['sens_g4@youden']:.2f}",
        "Specificity (grade 0)": f"{r['spec_g0@youden']:.2f}"} for _, r in res.iterrows()])
    tabular(gr, "lrrrrrrr", f"tab_{tag}_grade.tex", groups=grp)
    return res


p1 = result_tables("p1", os.path.join(P, "results/phase1"), "densenet121")

# model / training summary (Phase 1)
cfgs = {}
for r in p1.run_name:
    f = os.path.join(P, "runs", r, "config.json")
    if os.path.exists(f):
        import json
        cfgs[r] = json.load(open(f))
rows = []
for _, r in p1[p1.run_name != "geometry_only"].iterrows():
    cf = cfgs.get(r.run_name, {})
    if r.run_name.startswith("yolo"):
        w, opt = f"Ultralytics {r.run_name.split('_')[0]}-cls.pt (ImageNet)", "Ultralytics default (auto), 224 px"
    elif r.run_name == "owner_cnn":
        w, opt = "none (from scratch)", "Adam $1\\times10^{-4}$, 60 ep., 255 px, loss-based selection"
    elif r.run_name == "vit_b16_scratch":
        w, opt = "none (from scratch)", "Adam $3\\times10^{-5}$, step decay 0.7/epoch, 25 ep., batch 8"
    else:
        w = cf.get("model", "")
        opt = f"AdamW {sci(cf.get('lr'))} (head $\\times${cf.get('head_lr_mult'):g}), wd {sci(cf.get('wd'))}"
    rows.append({"Model": r.display_name, "Weights / init.": f"\\texttt{{{esc(w)}}}" if "." in w and " " not in w else esc(w),
                 "Optimiser": opt, "Params (M)": f"{r.params_M:.1f}",
                 "Best epoch": "--" if pd.isna(r.best_epoch) else int(r.best_epoch),
                 "CPU time (min)": f"{r.train_minutes:.0f}"})
tabular(pd.DataFrame(rows), "lllrrr", "tab_p1_models.tex", raw_cols=("Weights / init.", "Optimiser"),
        groups=list(p1[p1.run_name != "geometry_only"].group))

# hard cases figure (images misclassified by >= 90% of pretrained Phase 1 models)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

tp = pd.read_csv(os.path.join(P, "results/phase1/test_predictions_all_models.csv"))
cmp1 = pd.read_csv(os.path.join(P, "results/phase1/comparison_test.tsv"), sep="\t").set_index("run_name")
pre = [r for r in cmp1.index if r not in ("geometry_only", "owner_cnn", "vit_b16_scratch")]
wrong = np.column_stack([((tp[r] >= cmp1.loc[r, "youden_thr_valid"]).astype(int) != tp.label) for r in pre])
tp["frac_wrong"] = wrong.mean(1)
tp["mean_p"] = tp[pre].mean(axis=1)
hard = tp[tp.frac_wrong >= 0.9].sort_values(["label", "grade"])
open(os.path.join(TAB, "hard_cases_n.tex"), "w").write(f"{len(hard)}%\n")
hard[["file", "label", "grade", "stratum", "frac_wrong", "mean_p", "geometry_only"]].to_csv(
    os.path.join(P, "results/phase1/hard_cases.tsv"), sep="\t", index=False)
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, len(hard), figsize=(1.5 * len(hard), 2.0))
for ax, (_, r) in zip(np.atleast_1d(axes), hard.iterrows()):
    cls = "DR" if r.label == 1 else "No_DR"
    ax.imshow(Image.open(os.path.join(D, "test", cls, r.file)))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    lab = f"DR, grade {r.grade}" if r.label == 1 else "No DR"
    frame = "full frame" if r.stratum == "full_frame_224" else "cropped frame"
    ax.set_title(f"{lab}\n{frame}\nmean P(DR) {r.mean_p:.2f}", fontsize=6.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"p1_hard_cases.{ext}"), dpi=600, bbox_inches="tight")
print("hard cases:", len(hard))

# Phase 2 tables (only when scripts/10_phase2_summary.py has run)
p2dir = os.path.join(P, "results/phase2")


def dci(r, k, lo, hi):
    return "--" if pd.isna(r.get(k)) else f"{r[k]:+.3f} ({r[lo]:+.3f} to {r[hi]:+.3f})".replace("-", "$-$")


def msd(r, k):
    return f"{r[k + '_mean']:.3f} $\\pm$ {r[k + '_sd']:.3f}"


if os.path.exists(os.path.join(p2dir, "p2_arm_effects.tsv")):
    a = pd.read_csv(os.path.join(p2dir, "p2_arm_effects.tsv"), sep="\t")
    t = pd.DataFrame([{
        "Arm": esc(r.Arm) + (r"\textsuperscript{$\ast$}" if r.selected else ""),
        "Valid FF AUC": f"{r.valid_ff_AUC:.4f}",
        "Test AUC (95\\% CI)": ci(r, "AUC"),
        "$\\Delta$AUC (95\\% CI)": "ref." if r.arm == "baseline" else dci(r, "dAUC_ref", "dAUC_ref_lo", "dAUC_ref_hi"),
        "$p$": "" if r.arm == "baseline" else pfmt(r.delong_p_vs_ref),
        "Test FF AUC": f"{r.ff_AUC:.3f}",
        "$\\Delta$FF AUC (95\\% CI)": "ref." if r.arm == "baseline" else
        dci(r, "ff_dAUC_ref", "ff_dAUC_ref_lo", "ff_dAUC_ref_hi"),
        "$p_\\mathrm{FF}$": "" if r.arm == "baseline" else pfmt(r.ff_delong_p_vs_ref),
        "Sens. g1": f"{r['sens_g1@youden']:.2f}",
    } for _, r in a.iterrows()])
    tabular(t, "lrlllrlrr", "tab_p2_arms.tex", raw_cols=tuple(t.columns), groups=list(a.Backbone))
if os.path.exists(os.path.join(p2dir, "p2_seed_summary.tsv")):
    s = pd.read_csv(os.path.join(p2dir, "p2_seed_summary.tsv"), sep="\t")
    BBL = {"resnet18": "ResNet18", "vit_s16": "ViT-S/16", "yolo26m": "YOLO26m-cls"}
    t = pd.DataFrame([{
        "Configuration": esc(r.label) + (r"\textsuperscript{$\ast$}" if r.selected else ""),
        "Seeds": int(r.n_seeds),
        "Test AUC": msd(r, "AUC"), "FF AUC": msd(r, "ff_AUC"),
        "Acc. @0.5": msd(r, "accuracy@0.5"), "Acc. @Youden": msd(r, "accuracy@youden"),
        "Ens. AUC": "--" if pd.isna(r.get("ens3_AUC")) else f"{r.ens3_AUC:.3f}",
        "Ens. FF AUC": "--" if pd.isna(r.get("ens3_ff_AUC")) else f"{r.ens3_ff_AUC:.3f}",
    } for _, r in s.iterrows()])
    tabular(t, "lrllllrr", "tab_p2_seeds.tex", raw_cols=tuple(t.columns), groups=[BBL[b] for b in s.backbone])
if os.path.exists(os.path.join(p2dir, "p2_ensembles.tsv")):
    e = pd.read_csv(os.path.join(p2dir, "p2_ensembles.tsv"), sep="\t")
    t = pd.DataFrame([{
        "Model": esc(r.display_name), "AUC (95\\% CI)": ci(r, "AUC"),
        "Acc.": f"{r['accuracy@0.5']:.3f}", "Sens.": f"{r['sensitivity@0.5']:.3f}",
        "Spec.": f"{r['specificity@0.5']:.3f}",
        "Thr.": f"{r.youden_thr_valid:.2f}", "Acc. ": f"{r['accuracy@youden']:.3f}",
        "Sens. ": f"{r['sensitivity@youden']:.3f}", "Spec. ": f"{r['specificity@youden']:.3f}",
        "FF AUC": f"{r.ff_AUC:.3f}",
        "$p_\\mathrm{DeLong}$": "ref." if r.run_name == "densenet121" else
        (pfmt(r.delong_p_vs_ref) if r.get("ref") == "densenet121" else f"{pfmt(r.delong_p_vs_ref)}$^\\dagger$"),
    } for _, r in e.iterrows()])
    tabular(t, "llrrrrrrrrl", "tab_p2_ensembles.tex", raw_cols=tuple(t.columns))
    # two-level header: threshold 0.5 vs VALID-Youden threshold
    f = os.path.join(TAB, "tab_p2_ensembles.tex")
    txt = open(f).read().replace(
        r"\toprule" + "\n",
        r"\toprule" + "\n" + r" & & \multicolumn{3}{c}{Threshold 0.5} & \multicolumn{4}{c}{VALID Youden threshold} & & \\"
        + "\n" + r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}" + "\n", 1)
    open(f, "w").write(txt)
print("done")
