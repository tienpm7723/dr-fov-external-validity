#!/usr/bin/env python
"""LaTeX tables for the manuscript, generated from the result files so that no number is typed by hand.
Also writes paper/refs.tex: the reference list in order of first citation in paper/main.tex (AMA style strings from
paper/references_ama.py)."""
import os
import re
import sys
import numpy as np
import pandas as pd

P = "/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark"
R, PAPER = f"{P}/p3/results", f"{P}/paper"
TAB = f"{PAPER}/tables"
os.makedirs(TAB, exist_ok=True)
con = pd.read_csv(f"{R}/round3_contrasts.tsv", sep="\t").set_index("contrast")
means = pd.read_csv(f"{R}/round3_means.tsv", sep="\t")
runs = pd.read_csv(f"{R}/round3_runs.tsv", sep="\t")
r2 = pd.read_csv(f"{R}/round2_trials.tsv", sep="\t")
op = pd.read_csv(f"{TAB}/messidor2_operating_points.tsv", sep="\t").set_index("trial")
geo = pd.read_csv(f"{TAB}/geometry.tsv", sep="\t").set_index("dataset")
fa = pd.read_csv(f"{R}/audit_frame_only.tsv", sep="\t")


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def sg(x):
    return "--" if pd.isna(x) else (f"+{x:.3f}" if x >= 0 else f"$-${abs(x):.3f}")


def ci(r, e, tot=False):
    lo, hi = (r[f"lo_tot_{e}"], r[f"hi_tot_{e}"]) if tot else (r[f"lo_{e}"], r[f"hi_{e}"])
    if pd.isna(lo):
        return f"{sg(r['d_' + e])}"
    return f"{sg(r['d_' + e])} ({sg(lo).replace('+', '')} to {sg(hi).replace('+', '')})"


def pv(x):
    if pd.isna(x):
        return "--"
    return "<.001" if x < 0.001 else (f"{x:.3f}".lstrip("0") if x < 0.9995 else "1.00")


def write(name, body):
    open(f"{TAB}/{name}.tex", "w").write(body)
    print(f"--- {name}\n{body}")


# ---------------------------------------------------------------- Table 1: datasets
DS = [("APTOS 2019", "aptos", "Training, validation, internal test"), ("DDR", "ddr", "Second training source"),
      ("Messidor-2", "messidor2", "External test"), ("IDRiD", "idrid", "External test")]
sp = {d: pd.read_csv(f"{P}/p3/splits/{d}.tsv", sep="\t") for _, d, _ in DS}
rows = []
for name, d, role in DS:
    m = sp[d]; k = m[m.split != "drop"]
    used = {"aptos": "2455 / 525 / 526*", "ddr": f"{(m.split == 'train').sum()}", "messidor2": f"{len(k)}", "idrid": f"{len(k)}"}[d]
    g = fa[(fa.dataset == d) & (fa.label == "ref") & (fa.model == "gboost")].iloc[0]
    rows.append(f"{name} & {role} & {len(m)} & {used} & {100 * (k.grade >= 2).mean():.1f} & {geo.loc[name, 'width_fraction_median']:.2f} "
                f"({geo.loc[name, 'width_fraction_q1']:.2f}--{geo.loc[name, 'width_fraction_q3']:.2f}) & {geo.loc[name, 'pct_truncated_top_or_bottom']:.0f} & "
                f"{g.frame_auc:.2f} ({g.lo:.2f}--{g.hi:.2f}) \\\\")
write("table1", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 2: input, data and resolution
T2 = [("Whole frame, doubled training steps", "T0x2 - T0", "T0x2"), ("Crop", "Fcrop - T0", "Fcrop"), ("Crop + circle mask", "Fcirc - T0", "Fcirc"),
      ("Crop + circle and band mask", "F - T0", "F"), ("DDR", "D - T0", "D"),
      ("Crop + circle and band mask + DDR", "FD(all seeds) - T0", "FD"),
      ("Crop + DDR", "FDcrop - T0", "FDcrop"), ("Crop + circle mask + DDR", "FDcirc - T0", "FDcirc"),
      ("Crop (either variant) + DDR, new runs only\\textdagger", "FDnbRep - T0", None),
      ("Whole frame, 512 px\\textdaggerdbl", "T3 - T0", "T3"), ("Crop + circle and band mask + DDR, 512 px\\textdaggerdbl", "FD512 - T0", "FD512"),
      ("Crop + DDR, 512 px\\textdaggerdbl", "FDcrop512 - T0", "FDcrop512")]
holm_r2 = r2[r2.registry == "stage3"].set_index("trial")
rows = []
b = runs[runs.trial == "T0"]
rows.append(f"Baseline (whole frame, APTOS only) & {len(b)} & {b.messidor2_auc.mean():.3f} & Reference & & {b.wc_auc.mean():.3f} & Reference & {b.idrid_auc.mean():.3f} \\\\")
for lab, c, t in T2:
    if c not in con.index:
        print("MISSING", c); continue
    r = con.loc[c]
    mm = runs[runs.trial == t] if t else None
    if t:
        m2, wc, idr = f3(mm.messidor2_auc.mean()), f3(mm.wc_auc.mean()), sg(r.d_idrid_auc)
    else:
        fam = runs[runs.trial.isin(["FDcrop", "FDcirc"]) & (runs.seed >= 21)]
        m2, wc, idr = f3(fam.messidor2_auc.mean()), f3(fam.wc_auc.mean()), sg(r.d_idrid_auc)
    holm = r.get("holm_messidor2_auc", np.nan)
    if pd.isna(holm) and t in holm_r2.index:
        holm = holm_r2.loc[t, "holm_messidor2_auc"]
    rows.append(f"{lab} & {int(r.n)} & {m2} & {ci(r, 'messidor2_auc', tot=True)} & {pv(holm)} & {wc} & {ci(r, 'wc_auc', tot=True)} & {idr} \\\\")
write("table2", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 3: loss, optimizer, generalization methods
T3 = [("Histogram matching to a reference image (with crop and masks)", "T2 - T0"), ("Ordinal (cumulative-link) loss", "T5a - T0"),
      ("Severity-aware loss (simplified DahLoss)", "T5b - T0"), ("Camera-balanced sampling + distance-correlation penalty", "T7a - T0"),
      ("Same, with DDR", "T7b - T0"), ("Domain-adversarial training (DANN), with DDR", "T8a - T0"),
      ("Group distributionally robust optimization, with DDR", "T8b - T0"), ("Stochastic weight averaging (SWAD)", "T13b - T0"),
      ("Sharpness-aware training (GSAM)", "T15 - T0")]
rows = []
for lab, c in T3:
    r = con.loc[c]
    rows.append(f"{lab} & {int(r.n)} & {ci(r, 'wc_auc', tot=True)} & {pv(r.holm_wc_auc)} & {ci(r, 'messidor2_auc', tot=True)} & {pv(r.holm_messidor2_auc)} & {sg(r.d_idrid_auc)} \\\\")
write("table3", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 4: operating points on Messidor-2
T4 = [("Baseline", "T0"), ("Crop", "Fcrop"), ("DDR", "D"), ("Crop + DDR", "FDcrop"), ("Crop + circle mask + DDR", "FDcirc"),
      ("Whole frame, 512 px\\textdagger", "T3"), ("Crop + DDR, 512 px\\textdagger", "FDcrop512")]
rows = []
for lab, t in T4:
    o = op.loc[t]; n = (runs.trial == t).sum()
    rows.append(f"{lab} & {n} & {o.sens_at_spec90:.2f} & {o.sens_g2_at_spec90:.2f} & {o.sens_g3_at_spec90:.2f} & {o.sens_g4_at_spec90:.2f} & {o.sens_at_spec80:.2f} & {o.sens_g2_at_spec80:.2f} \\\\")
write("table4", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Supplementary tables
# S1: every contrast with run-level and total intervals
rows = []
for c, r in con.iterrows():
    rows.append(f"{c.replace('_', ' ')} & {r.family[:4]}. & {int(r.n)} & {ci(r, 'wc_auc')} & {ci(r, 'wc_auc', tot=True) if not pd.isna(r.get('lo_tot_wc_auc')) else '--'} & {pv(r.get('holm_wc_auc'))} & "
                f"{ci(r, 'messidor2_auc')} & {ci(r, 'messidor2_auc', tot=True) if not pd.isna(r.get('lo_tot_messidor2_auc')) else '--'} & {pv(r.get('holm_messidor2_auc'))} & {sg(r.d_idrid_auc)} & {sg(r.d_auc)} \\\\")
write("tableS_contrasts", "\n".join(rows) + "\n")
# S2: trial means
rows = []
for _, r in means.iterrows():
    rows.append(f"{r.trial} & {r.label.replace('%', chr(92) + '%').replace('_', ' ')} & {int(r.n)} & {r.wc_auc:.3f} & {r.messidor2_auc:.3f} & {r.idrid_auc:.3f} & {r.auc:.3f} & {r.valid_wc_auc:.3f} \\\\")
write("tableS_means", "\n".join(rows) + "\n")
# S3: rounds 1-2
rows = []
for _, r in r2[r2.trial != "T0"].iterrows():
    rows.append(f"{'1' if r.registry == 'stage2' else '2'} & {r.label.replace('&', 'and')} & {int(r.n)} & {sg(r.d_wc_auc)} ({sg(r.d_wc_auc_lo).replace('+', '')} to {sg(r.d_wc_auc_hi).replace('+', '')}) & {pv(r.holm_wc_auc)} & "
                f"{sg(r.d_messidor2_auc)} ({sg(r.d_messidor2_auc_lo).replace('+', '')} to {sg(r.d_messidor2_auc_hi).replace('+', '')}) & {pv(r.holm_messidor2_auc)} \\\\")
write("tableS_rounds12", "\n".join(rows) + "\n")
# S4: per-camera AUC
pc = pd.read_csv(f"{R}/round3_per_camera.tsv", sep="\t")
aptos = sp["aptos"]; tst = aptos[aptos.split == "test"]
camname = {}
if "cam_idx" in tst:
    for c, g in tst.groupby("cam_idx"):
        camname[c] = f"{int(g.native_w.mode()[0])} x {int(g.native_h.mode()[0])}" if g.native_w.nunique() == 1 else "other"
piv = pc[pc.trial.isin(["T0", "FDcrop", "FDcirc", "T15", "T13b"])].pivot(index="cam", columns="trial", values="auc")
info = pc[pc.trial == "T0"].set_index("cam")
rows = []
for c in piv.index:
    if pd.isna(piv.loc[c, "T0"]):
        continue
    rows.append(f"{camname.get(c, c)} & {int(info.loc[c, 'n'])} & {int(info.loc[c, 'n_pos'])} & " + " & ".join(f3(piv.loc[c, t]) for t in ["T0", "FDcrop", "FDcirc", "T13b", "T15"]) + " \\\\")
write("tableS_camera", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- references in citation order
if os.path.exists(f"{PAPER}/main.tex"):
    sys.path.insert(0, PAPER)
    from references_ama import REFS
    tex = open(f"{PAPER}/main.tex").read()
    tex = re.sub(r"(?m)^%.*$", "", tex)
    order = []
    for m in re.finditer(r"\\cite\{([^}]*)\}", tex):
        for k in m.group(1).split(","):
            k = k.strip()
            if k not in order:
                order.append(k)
    missing = [k for k in order if k not in REFS]
    assert not missing, missing
    with open(f"{PAPER}/refs.tex", "w") as f:
        f.write("\\begin{thebibliography}{99}\n" + "\n".join(f"\\bibitem{{{k}}} {REFS[k]}" for k in order) + "\n\\end{thebibliography}\n")
    print(len(order), "references cited; unused:", sorted(set(REFS) - set(order)))
