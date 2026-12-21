#!/usr/bin/env python
"""Round 3 run-level analysis. First saved on 2026-12-17 (see the note on timing below).

Unit of inference = one trained run (backbone x seed label); every contrast is a difference between two runs with the same
backbone and seed label. The seed fixes head initialisation and batch order only (augmentation draws are not seeded), so
runs are not reproducible from the seed and the pairing in effect only stratifies by backbone. Differences are tested with a two-sided paired t-test (Wilcoxon signed-rank given as a sensitivity check).

CONFIRMATORY family (Holm, cumulative with the 20 tests of Rounds 1-2): each Round 3 trial against the baseline T0 on
the two primary endpoints (within-camera AUC on the APTOS test split, AUC on Messidor-2).
  * FDrep = FD on the five new seeds 21-25 only (replication of the Round 2 result on runs it has not seen).
  * FDens = 5-seed ensembles of FD (seeds 11-15, 16-20, 21-25 per backbone; unit = one ensemble) against the mean of
    the five baseline runs with the same backbone and seeds.
Pass rule (tightened after the second review): Holm p < 0.05, difference > 0, and on the other primary endpoint the
lower 95% confidence limit of the difference is >= -0.01 and no backbone has a mean difference below -0.01.
The earlier, weaker rule (pooled point estimate >= -0.01) is kept as pass_point for comparison.

DESCRIPTIVE contrasts (no multiplicity correction, unadjusted p): variants against FD, F or D, the step-matched
control, post-hoc methods against their base runs, and unpaired comparisons for trials on their own backbone.
Usage: p3_eval3.py <out_name> [--part B]     (runs without predictions yet are skipped and counted)

Honest note on timing: this file was saved on 2026-12-17 13:31, when 8 of the 413 Round 3 runs had finished; their logs
contain test metrics, which were not opened. The script is not under version control, so this cannot be proven.

Additions made on 2026-12-19 and 2026-12-20 after the third and fourth reviews. Part B scores had been seen; 19 part A runs
had finished when the 2026-12-19 version was saved (their scores had not been opened, which cannot be proven); the
2026-12-20 additions (family rows, extra descriptive contrasts, index fix) were made after all scores were seen:
  * stage5 runs (fresh-seed replication FDcropRep / FDcircRep on three backbones, step-matched control under cropping,
    crop + DDR at 512 px) and their contrasts; FDcropRep and FDcircRep join the confirmatory family.
  * image-level uncertainty: every run is re-scored on B common bootstrap resamples of the test images (within camera
    for the APTOS test split); se_img = SD over resamples of the mean paired difference; se_tot = sqrt(se_run^2+se_img^2)
    and lo_tot / hi_tot = normal 95% limits with se_tot. pass_tot_* applies the pass rule with lo_tot on the other
    endpoint (reported next to the pre-specified rule, not instead of it).
  * a like-for-like ensemble contrast (FD ensemble vs baseline ensemble of the same seeds), descriptive.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import p3_lib as L

out = sys.argv[1]
part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else None
KEEP = {st: (L.load_table(st).split == "test").values for st in ("idrid", "messidor2")}
SETS = ("test", "messidor2", "idrid")
EP = ["wc_auc", "messidor2_auc", "auc", "idrid_auc", "messidor2_g0v2_auc", "idrid_g0v2_auc", "valid_wc_auc"]
PRIM = ("wc_auc", "messidor2_auc")


def load(run, st):
    p = np.load(f"{L.P3}/runs/{run}/pred_{st}.npz")
    p = {k: p[k] for k in p.files}
    if st in KEEP:
        p = {k: v[KEEP[st]] for k, v in p.items()}
    return p["score"].astype(np.float64), p


def endpoints(sc):
    s, p = sc["test"]
    o = dict(wc_auc=L.within_camera_auc(p["y"], s, p["cam"])[0], auc=L.safe_auc(p["y"], s))
    for st in ("messidor2", "idrid"):
        s, p = sc[st]
        o[st + "_auc"] = L.safe_auc(p["y"], s)
        m = np.isin(p["grade"], [0, 2])
        o[st + "_g0v2_auc"] = L.safe_auc((p["grade"][m] == 2).astype(int), s[m])
    if "valid" in sc:
        s, p = sc["valid"]
        o["valid_wc_auc"] = L.within_camera_auc(p["y"], s, p["cam"])[0]
    return o


reg = []
for name in ("stage3", "stage4", "stage4_post", "stage5"):
    if not os.path.exists(f"{L.P3}/registry/{name}.tsv"):
        continue
    r = pd.read_csv(f"{L.P3}/registry/{name}.tsv", sep="\t")
    if "part" not in r:
        r["part"] = "R2"
    reg.append(r.assign(registry=name))
reg = pd.concat(reg, ignore_index=True)
if part:
    reg = reg[reg.part.isin(["R2"] + part.split(","))]
reg["done"] = [all(os.path.exists(f"{L.P3}/runs/{r}/pred_{st}.npz") for st in SETS) for r in reg.run]
print("runs without predictions (skipped):", (~reg.done).sum(), "of", len(reg))
print(reg[~reg.done].groupby(["trial", "backbone"]).size().to_string() if (~reg.done).any() else "")
reg = reg[reg.done].reset_index(drop=True)
SC = {}
for i, r in reg.iterrows():
    SC[i] = {st: load(r.run, st) for st in SETS}
    if os.path.exists(f"{L.P3}/runs/{r.run}/pred_valid.npz"):
        SC[i]["valid"] = load(r.run, "valid")
M = pd.DataFrame([endpoints(SC[i]) for i in reg.index], index=reg.index).reindex(columns=EP)
reg = pd.concat([reg, M], axis=1)
reg.to_csv(f"{L.P3}/results/{out}_runs.tsv", sep="\t", index=False)

# ---- image-level bootstrap: per-run metrics on B common resamples (cached per run) ---------------------------------
NB = 300
rng = np.random.default_rng(20261219)
_t = SC[reg.index[0]]["test"][1]; _m = SC[reg.index[0]]["messidor2"][1]
_cams = [np.flatnonzero(_t["cam"] == c) for c in np.unique(_t["cam"])]
IDX_T = [np.concatenate([rng.choice(ix, len(ix)) for ix in _cams]) for _ in range(NB)]
IDX_M = [rng.integers(0, len(_m["y"]), len(_m["y"])) for _ in range(NB)]
os.makedirs(f"{L.P3}/results/boot", exist_ok=True)
BOOT = {}
for i, r in reg.iterrows():
    f = f"{L.P3}/results/boot/{r.run}.npz"
    if os.path.exists(f):
        z = np.load(f); BOOT[i] = {"wc_auc": z["wc"], "messidor2_auc": z["m2"]}
        continue
    s, p = SC[i]["test"]; s2, p2 = SC[i]["messidor2"]
    wc = np.array([L.within_camera_auc(p["y"][ix], s[ix], p["cam"][ix])[0] for ix in IDX_T])
    m2 = np.array([L.safe_auc(p2["y"][ix], s2[ix]) for ix in IDX_M])
    np.savez(f, wc=wc, m2=m2); BOOT[i] = {"wc_auc": wc, "messidor2_auc": m2}
reg["ri"] = reg.index


def tab(trial):
    return reg[reg.trial == trial].set_index(["backbone", "seed"])


def paired(a, b):
    """a, b: frames indexed by (backbone, seed). Returns per-pair differences a - b on the shared index."""
    ix = a.index.intersection(b.index)
    d = a.loc[ix, EP] - b.loc[ix, EP]
    d["ia"] = a.loc[ix, "ri"].values
    d["ib"] = b.loc[ix, "ri"].values
    return d.reset_index()


def ensembles(trial, ref):
    """5-seed ensembles of `trial` per backbone, minus the mean metric of the `ref` runs with the same seeds."""
    rows = []
    t = reg[reg.trial == trial].sort_values("seed")
    rf = tab(ref)
    for bb, g in t.groupby("backbone"):
        for lo in (11, 16, 21):
            mem = g[g.seed.between(lo, lo + 4)]
            ok = [(bb, s) in rf.index for s in range(lo, lo + 5)]
            if len(mem) != 5 or not all(ok):
                continue
            e = {st: (np.mean([SC[i][st][0] for i in mem.index], axis=0), SC[mem.index[0]][st][1]) for st in SETS}
            ee = pd.Series(endpoints(e)).reindex(EP)
            rows.append({**(ee - rf.loc[[(bb, s) for s in range(lo, lo + 5)], EP].mean()).to_dict(), "backbone": bb, "seed": lo,
                         **{"abs_" + k: v for k, v in ee.items()}})
    return pd.DataFrame(rows)


def summarise(family, name, label, d, mean=None):
    if d is None or len(d) < 3:
        print(f"  [skipped: {name} has {0 if d is None else len(d)} pairs]")
        return None
    row = dict(family=family, contrast=name, label=label, n=len(d))
    for e in EP:
        x = d[e].dropna().values
        if len(x) < 3:
            continue
        se = x.std(ddof=1) / np.sqrt(len(x))
        row["d_" + e] = x.mean()
        row["lo_" + e], row["hi_" + e] = x.mean() + np.array([-1, 1]) * stats.t.ppf(0.975, len(x) - 1) * se
        row["p_" + e] = stats.ttest_1samp(x, 0).pvalue
        row["pw_" + e] = stats.wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        row["up_" + e] = f"{(x > 0).sum()}/{len(x)}"
        if mean is not None:
            row[e] = mean[e]
        if e in PRIM and "ia" in d and d.ia.notna().all() and d.ib.notna().all():
            bd = np.mean([BOOT[int(i)][e] - BOOT[int(j)][e] for i, j in zip(d.ia, d.ib)], axis=0)
            row["se_run_" + e], row["se_img_" + e] = se, np.nanstd(bd, ddof=1)
            tot = np.sqrt(se ** 2 + row["se_img_" + e] ** 2)
            row["lo_tot_" + e], row["hi_tot_" + e] = x.mean() - 1.96 * tot, x.mean() + 1.96 * tot
            row["z_tot_" + e] = x.mean() / tot
    for bb, gb in d.groupby("backbone"):
        for e in PRIM:
            row[f"d_{e}_{bb}"] = gb[e].mean()
    row["min_bb_wc_auc"] = d.groupby("backbone").wc_auc.mean().min()
    row["min_bb_messidor2_auc"] = d.groupby("backbone").messidor2_auc.mean().min()
    return row


T0, FD, F, D = tab("T0"), tab("FD"), tab("F"), tab("D")
rows = []
# ---------------- confirmatory: each Round 3 trial vs the baseline -------------------------------------------------
CONF = ["FD512", "FDcrop", "FDcirc", "Fcrop", "Fcirc", "T0x2", "FD25", "FD50", "FDaug",
        "T2", "T3", "T5a", "T5b", "T7a", "T7b", "T8a", "T8b", "T9", "T13a", "T13b", "T15"]
for t in CONF:
    a = tab(t)
    if len(a):
        rows.append(summarise("confirmatory", f"{t} - T0", a.label.iloc[0], paired(a, T0), a[EP].mean()))
fr = FD[FD.index.get_level_values("seed") >= 21]
for t in ("FDcrop", "FDcirc"):
    a = tab(t); a = a[a.index.get_level_values("seed") >= 21]
    rows.append(summarise("confirmatory", f"{t}Rep - T0", f"{t} on new seeds 21-25 only (replication, 3 backbones)", paired(a, T0), a[EP].mean() if len(a) else None))
    rows.append(summarise("descriptive", f"{t}Rep - FD", f"{t} vs FD on seeds 21-25", paired(a, FD)))
# family "crop without band mask + DDR" = mean of FDcrop and FDcirc per (backbone, seed); added after the fourth review
def family(seed_lo):
    a, b = tab("FDcrop"), tab("FDcirc")
    ix = a.index.intersection(b.index).intersection(T0.index); ix = ix[ix.get_level_values("seed") >= seed_lo]
    if len(ix) < 3:
        return None, None
    d = ((a.loc[ix, EP] + b.loc[ix, EP]) / 2 - T0.loc[ix, EP]).reset_index()
    bd = {e: np.mean([(BOOT[i][e] + BOOT[j][e]) / 2 - BOOT[k][e] for i, j, k in zip(a.loc[ix, "ri"], b.loc[ix, "ri"], T0.loc[ix, "ri"])], axis=0) for e in PRIM}
    return d, bd
for nm, lo_, lab in (("FDnbRep - T0", 21, "crop without band mask + DDR (mean of FDcrop and FDcirc), fresh seeds 21-25"), ("FDnb - T0", 11, "same, all seeds")):
    d, bd = family(lo_)
    r_ = summarise("descriptive", nm, lab, d)
    if r_ is not None:
        for e in PRIM:
            se = d[e].std(ddof=1) / np.sqrt(len(d)); si = np.nanstd(bd[e], ddof=1); tot = np.sqrt(se ** 2 + si ** 2)
            r_["se_run_" + e], r_["se_img_" + e] = se, si
            r_["lo_tot_" + e], r_["hi_tot_" + e], r_["z_tot_" + e] = d[e].mean() - 1.96 * tot, d[e].mean() + 1.96 * tot, d[e].mean() / tot
        rows.append(r_)
rows.append(summarise("descriptive", "FDcrop - FDcirc", "circle mask effect with DDR", paired(tab("FDcrop"), tab("FDcirc"))))
for t in ("T15", "T13b"):
    for lab_ in ("grid lr=0.001 wd=0.0001",):
        gg_ = reg[(reg.trial == "grid") & (reg.label == lab_)].set_index(["backbone", "seed"])
        rows.append(summarise("descriptive", f"{t} - {lab_}", "vs the baseline with a higher learning rate (EfficientNet-B0)", paired(tab(t), gg_)))
rows.append(summarise("descriptive", "T9base - T0", "two-source base of last-layer retraining vs baseline", paired(tab("T9base"), T0)))
rows.append(summarise("confirmatory", "FDrep - T0", "FD on new seeds 21-25 only (replication)", paired(fr, T0), fr[EP].mean() if len(fr) else None))
e = ensembles("FD", "T0")
rows.append(summarise("confirmatory", "FDens - T0", "5-seed ensemble of FD vs mean of 5 baseline runs", e if len(e) else None,
                      e[["abs_" + x for x in EP]].mean().rename(lambda x: x[4:]) if len(e) else None))
# ---------------- descriptive ----------------------------------------------------------------------------------------
rows.append(summarise("descriptive", "F - T0", "Round 2 contrast, recomputed with image-level uncertainty", paired(F, T0), F[EP].mean()))
rows.append(summarise("descriptive", "D - T0", "Round 2 contrast, recomputed with image-level uncertainty", paired(D, T0), D[EP].mean()))
rows.append(summarise("descriptive", "FD(all seeds) - T0", "FD, seeds 11-25 pooled", paired(FD, T0), FD[EP].mean()))
def ens_abs(trial):
    e = ensembles(trial, trial)
    return e.set_index(["backbone", "seed"])[["abs_" + x for x in EP]].rename(columns=lambda x: x[4:]) if len(e) else pd.DataFrame()
ea, eb = ens_abs("FD"), ens_abs("T0")
if len(ea) and len(eb):
    ix = ea.index.intersection(eb.index)
    rows.append(summarise("descriptive", "FDens - T0ens", "FD ensemble vs baseline ensemble of the same seeds", (ea.loc[ix] - eb.loc[ix]).reset_index()))
rows.append(summarise("descriptive", "FDcrop - Fcropx2", "DDR effect at matched steps, cropped input", paired(tab("FDcrop"), tab("Fcropx2"))))
rows.append(summarise("descriptive", "Fcropx2 - Fcrop", "doubling steps, cropped input", paired(tab("Fcropx2"), tab("Fcrop"))))
rows.append(summarise("descriptive", "FDcrop512 - FD512", "band mask effect at 512 px", paired(tab("FDcrop512"), tab("FD512"))))
rows.append(summarise("descriptive", "FDcrop512 - FDcrop", "resolution effect within crop + DDR", paired(tab("FDcrop512"), tab("FDcrop"))))
rows.append(summarise("descriptive", "FDcrop512 - T3", "crop + DDR at 512 px vs raw 512 px", paired(tab("FDcrop512"), tab("T3"))))
rows.append(summarise("descriptive", "FDcrop512 - T0", "crop + DDR at 512 px vs 224 px baseline", paired(tab("FDcrop512"), T0)))
e = ensembles("FD", "FD")
rows.append(summarise("descriptive", "FDens - FD", "5-seed ensemble of FD vs mean of its members", e if len(e) else None))
for t in ("FDcrop", "FDcirc", "FD25", "FD50", "FDaug", "FD512"):
    rows.append(summarise("descriptive", f"{t} - FD", "variant vs FD", paired(tab(t), FD)))
for t in ("Fcrop", "Fcirc", "T2"):
    rows.append(summarise("descriptive", f"{t} - F", "variant vs F", paired(tab(t), F)))
rows.append(summarise("descriptive", "FD - F", "DDR effect with cropped input", paired(FD, F)))
rows.append(summarise("descriptive", "FD - D", "crop effect with DDR", paired(FD, D)))
rows.append(summarise("descriptive", "D - T0x2", "DDR effect at matched optimiser steps", paired(D, tab("T0x2"))))
rows.append(summarise("descriptive", "FD - T0x2", "FD vs step-matched baseline", paired(FD, tab("T0x2"))))
rows.append(summarise("descriptive", "FD512 - T3", "FD at 512 px vs raw 512 px", paired(tab("FD512"), tab("T3"))))
for t in ("T7b", "T8a", "T8b", "T9base", "T9"):
    rows.append(summarise("descriptive", f"{t} - D", "two-source trial vs plain two-source model", paired(tab(t), D)))
rows.append(summarise("descriptive", "T9 - T9base", "last-layer retraining vs its base model", paired(tab("T9"), tab("T9base"))))
# soup vs the default-configuration grid member and vs the member with the best validation score
g = reg[reg.trial == "grid"]
if len(g) and len(tab("T13a")):
    best = g.loc[g.groupby("seed").valid_wc_auc.idxmax()].set_index(["backbone", "seed"])
    rows.append(summarise("descriptive", "T13a - best grid member", "soup vs member with best validation score", paired(tab("T13a"), best)))
    for lab, gg in g.groupby("label"):
        rows.append(summarise("descriptive", f"{lab} - T0", "tuning-grid member vs baseline", paired(gg.set_index(["backbone", "seed"]), T0)))
w, f_ = reg[reg.trial == "T14"].set_index("seed"), reg[reg.trial == "T14a"].set_index("seed")
if len(w) >= 3 and len(f_) >= 3:
    ix = w.index.intersection(f_.index)
    rows.append(summarise("descriptive", "T14 - T14a", "WiSE-FT vs FLYP", (w.loc[ix, EP] - f_.loc[ix, EP]).assign(backbone="clip_vitb16").reset_index()))
res = pd.DataFrame([r for r in rows if r is not None])

# unpaired (own backbone): Welch t-test against the Swin-T baseline and against all baseline runs
urows = []
for t in ("T14a", "T14", "T16"):
    a = reg[reg.trial == t]
    if len(a) < 3:
        continue
    for refname, ref in (("Swin-T baseline", reg[(reg.trial == "T0") & (reg.backbone == "swin_t")]), ("all baseline runs", reg[reg.trial == "T0"])):
        row = dict(trial=t, label=a.label.iloc[0], n=len(a), reference=refname, n_ref=len(ref))
        for e in ("wc_auc", "messidor2_auc", "auc", "idrid_auc"):
            row[e], row["ref_" + e] = a[e].mean(), ref[e].mean()
            row["d_" + e] = row[e] - row["ref_" + e]
            row["p_" + e] = stats.ttest_ind(a[e], ref[e], equal_var=False).pvalue
        urows.append(row)
pd.DataFrame(urows).to_csv(f"{L.P3}/results/{out}_unpaired.tsv", sep="\t", index=False)

# ---------------- Holm: cumulative with Rounds 1-2 ------------------------------------------------------------------
prev = pd.read_csv(f"{L.P3}/results/round2_trials.tsv", sep="\t")
prev = prev[prev.trial != "T0"]
old = [p for e in PRIM for p in prev["p_" + e].dropna().values]
c = res[res.family == "confirmatory"]
new = [(i, e, c.loc[i, "p_" + e]) for i in c.index for e in PRIM]
allp = sorted([(None, None, p) for p in old] + new, key=lambda x: x[2])
run_max = 0.0
for k, (i, e, p) in enumerate(allp):
    run_max = max(run_max, min(1.0, (len(allp) - k) * p))
    if i is not None:
        res.loc[i, "holm_" + e] = run_max
res["n_tests_in_family"] = len(allp)
for e, o in (("wc_auc", "messidor2_auc"), ("messidor2_auc", "wc_auc")):
    sig = (res["holm_" + e] < 0.05) & (res["d_" + e] > 0)
    res["pass_point_" + e] = sig & (res["d_" + o] >= -0.01)
    res["pass_" + e] = sig & (res["lo_" + o] >= -0.01) & (res["min_bb_" + o] >= -0.01)
    if "lo_tot_" + o in res:
        res["pass_tot_" + e] = sig & (res["lo_tot_" + o] >= -0.01) & (res["min_bb_" + o] >= -0.01)
res.to_csv(f"{L.P3}/results/{out}_contrasts.tsv", sep="\t", index=False)

# trial means (all trials, for tables)
means = reg.groupby(["trial", "label"]).agg(n=("run", "size"), **{e: (e, "mean") for e in EP}, **{"sd_" + e: (e, "std") for e in PRIM}).reset_index()
means.to_csv(f"{L.P3}/results/{out}_means.tsv", sep="\t", index=False)
bbmeans = reg.groupby(["trial", "backbone"]).agg(n=("run", "size"), **{e: (e, "mean") for e in EP}).reset_index()
cam_rows = []
for i, r in reg.iterrows():
    s_, p_ = SC[i]["test"]
    for c in np.unique(p_["cam"]):
        m_ = p_["cam"] == c
        cam_rows.append(dict(trial=r.trial, backbone=r.backbone, seed=r.seed, cam=c, n=int(m_.sum()), n_pos=int(p_["y"][m_].sum()), auc=L.safe_auc(p_["y"][m_], s_[m_])))
pd.DataFrame(cam_rows).groupby(["trial", "cam"]).agg(n=("n", "first"), n_pos=("n_pos", "first"), auc=("auc", "mean")).reset_index().to_csv(f"{L.P3}/results/{out}_per_camera.tsv", sep="\t", index=False)
bbmeans.to_csv(f"{L.P3}/results/{out}_means_by_backbone.tsv", sep="\t", index=False)

pd.set_option("display.width", 330); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 44); pd.set_option("display.max_rows", 300)
show = ["contrast", "n"]
for e in PRIM:
    show += ["d_" + e, "lo_" + e, "hi_" + e, "p_" + e, "holm_" + e, "up_" + e, "min_bb_" + e]
show += ["lo_tot_wc_auc", "lo_tot_messidor2_auc", "pass_wc_auc", "pass_messidor2_auc", "pass_tot_wc_auc", "pass_tot_messidor2_auc"]
print(f"\nHolm family size: {len(allp)} ({len(old)} from Rounds 1-2 + {len(new)} new)")
for fam in ("confirmatory", "descriptive"):
    print(f"\n== {fam} ==")
    print(res[res.family == fam][[s for s in show if s in res]].round(4).to_string(index=False))
print("\n== secondary endpoints ==")
print(res[["contrast", "n", "d_auc", "p_auc", "d_idrid_auc", "p_idrid_auc", "d_messidor2_g0v2_auc", "d_valid_wc_auc"]].round(4).to_string(index=False))
print("\n== trial means ==")
print(means.round(4).to_string(index=False))
if urows:
    print("\n== unpaired ==")
    print(pd.DataFrame(urows).round(4).to_string(index=False))
