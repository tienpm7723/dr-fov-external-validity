#!/usr/bin/env python
"""Evaluate every run (runs/<name>/pred_{valid,test}.csv) on the held-out test set (DR = positive).

Standard view
  AUC (DeLong 95% CI); accuracy, sensitivity, specificity, precision, F1, MCC, Cohen's kappa at
  0.5 and at the Youden-J threshold chosen on VALID; stratified bootstrap 95% CI; Brier score.
  Paired tests vs the reference (default: the Kaggle-benchmark model with the highest VALID AUC,
  so the reference is not chosen on test): DeLong (AUC) and exact McNemar (accuracy @0.5).
Shortcut-controlled views
  (a) full-frame 224x224 test subset (frame shape carries no information about the label there);
  (b) incremental value over FOV geometry: logistic stack logit(p_geometry) + logit(p_model) fitted on
      VALID, applied to TEST; delta AUC vs geometry alone (DeLong paired CI and p), overall and full-frame.
Clinical breakdown: sensitivity by APTOS grade 1-4, specificity on grade 0 (Youden threshold).
Leakage check: AUC / accuracy after removing test images that duplicate a training image.
A geometry-only baseline (HGB on 8 FOV-geometry features, scripts/03) is added as a pseudo-run.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

GROUP_ORDER = ["Kaggle benchmark", "YOLO26", "Transformer (pretrained)", "Improved (Phase 2)", "Baseline"]
# reference categorical palette slots 1-3 (validated all-pairs, light mode); slot 7 for Phase 2; neutral for baseline
GROUP_COLORS = {"Kaggle benchmark": "#2a78d6", "YOLO26": "#eb6834", "Transformer (pretrained)": "#1baf7a",
                "Improved (Phase 2)": "#6250d6", "Baseline": "#8a8985"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METRICS = ["accuracy", "sensitivity", "specificity", "precision", "F1", "MCC", "kappa"]
Z = stats.norm.ppf(0.975)


# ---------- DeLong (Sun & Xu 2014 fast implementation) ----------
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y, preds):
    """preds: (k, n). Returns aucs (k,), covariance (k,k)."""
    y = np.asarray(y).astype(bool)
    preds = np.atleast_2d(preds)
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01).reshape(k, k) / m + np.cov(v10).reshape(k, k) / n
    return aucs, s


def delong_ci(y, p):
    auc, s = delong(y, p[None, :])
    se = np.sqrt(max(s[0, 0], 0))
    return auc[0], max(0, auc[0] - Z * se), min(1, auc[0] + Z * se)


def delong_diff(y, p1, p2):
    """AUC(p1) - AUC(p2) with paired DeLong 95% CI and two-sided p."""
    aucs, s = delong(y, np.vstack([p1, p2]))
    d = aucs[0] - aucs[1]
    se = np.sqrt(max(s[0, 0] + s[1, 1] - 2 * s[0, 1], 0))
    p = 2 * stats.norm.sf(abs(d) / se) if se > 0 else 1.0
    return d, d - Z * se, d + Z * se, p


def mcnemar_exact(y, yh1, yh2):
    c1, c2 = (yh1 == y), (yh2 == y)
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    if b + c == 0:
        return 1.0
    return stats.binomtest(b, b + c, 0.5).pvalue


# ---------- threshold metrics (vectorised so the bootstrap is fast) ----------
def _from_counts(tp, tn, fp, fn):
    tp, tn, fp, fn = (np.asarray(v, float) for v in (tp, tn, fp, fn))
    n = tp + tn + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = (tp + tn) / n
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        kap = np.where(pe < 1, (acc - pe) / (1 - pe), 0.0)
    return dict(zip(METRICS, (acc, sens, spec, prec, f1, mcc, kap)))


def _counts(y, yh, axis=None):
    return (((yh == 1) & (y == 1)).sum(axis), ((yh == 0) & (y == 0)).sum(axis),
            ((yh == 1) & (y == 0)).sum(axis), ((yh == 0) & (y == 1)).sum(axis))


def thr_metrics(y, p, t):
    return {k: float(v) for k, v in _from_counts(*_counts(y, (p >= t).astype(int))).items()}


def boot_ci(y, p, t, B=2000, seed=0):
    """Stratified bootstrap (class sizes fixed); same seed for every model -> paired resamples."""
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    idx = np.hstack([rng.choice(i1, (B, len(i1))), rng.choice(i0, (B, len(i0)))])
    m = _from_counts(*_counts(y[idx], (p[idx] >= t).astype(int), axis=1))
    return ({k: float(np.nanquantile(v, 0.025)) for k, v in m.items()},
            {k: float(np.nanquantile(v, 0.975)) for k, v in m.items()})


def youden(y, p):
    f, t, th = roc_curve(y, p)
    return float(np.clip(th[np.argmax(t - f)], 0, 1))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------- figures ----------
def _style(plt):
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def _save(fig, figdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"{name}.{ext}"), dpi=600, bbox_inches="tight")


def fig_forest(res, figdir, plt):
    d = res.copy()
    d["g"] = d.group.map({g: i for i, g in enumerate(GROUP_ORDER)}).fillna(len(GROUP_ORDER))
    d = d.sort_values(["g", "AUC"], ascending=[False, True]).reset_index(drop=True)
    panels = [("AUC", "AUC_lo", "AUC_hi", f"(a) Test AUC\nall images (n={int(d.n_test.iloc[0])})"),
              ("ff_AUC", "ff_AUC_lo", "ff_AUC_hi", f"(b) Test AUC\nfull-frame 224x224 (n={int(d.ff_n.iloc[0])})"),
              ("dAUC_geo", "dAUC_geo_lo", "dAUC_geo_hi", "(c) AUC gain over\nFOV geometry (stacked)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.19 * len(d) + 1.0), sharey=True)
    geo = d[d.run_name == "geometry_only"]
    for ax, (k, lo, hi, title) in zip(axes, panels):
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for i, r in d.iterrows():
            if pd.isna(r[k]):
                continue
            c = GROUP_COLORS.get(r.group, INK2)
            ax.plot([r[lo], r[hi]], [i, i], color=c, lw=1.0, solid_capstyle="round")
            ax.plot(r[k], i, "o", ms=3.6, color=c, mec="white", mew=0.5)
        if k != "dAUC_geo" and len(geo):
            ax.axvline(geo[k].iloc[0], color=GROUP_COLORS["Baseline"], ls="--", lw=0.7)
        if k == "dAUC_geo":
            ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(title, fontsize=7, color=INK, loc="left")
    axes[0].set_yticks(range(len(d)))
    axes[0].set_yticklabels(d.display_name)
    axes[0].set_ylim(-0.6, len(d) - 0.4)
    handles = [plt.Line2D([], [], marker="o", ls="-", lw=1, ms=3.6, color=GROUP_COLORS[g], label=g)
               for g in GROUP_ORDER if g in set(d.group)]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.55, 1.0 + 0.35 / (0.19 * len(d) + 1.0)))
    fig.tight_layout()
    _save(fig, figdir, "fig_forest_auc")
    plt.close(fig)


def fig_roc(res, preds, y, ff, geo_te, figdir, plt):
    best = res[res.group != "Baseline"].sort_values("valid_AUC", ascending=False).groupby("group").head(1)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2))
    for ax, mask, title in ((axes[0], np.ones_like(y, bool), "All test images"),
                            (axes[1], ff, "Full-frame 224x224 test images")):
        ax.plot([0, 1], [0, 1], color=GRID, lw=0.8)
        f, t, _ = roc_curve(y[mask], geo_te[mask])
        ax.plot(f, t, color=GROUP_COLORS["Baseline"], ls="--", lw=1.2,
                label=f"FOV geometry only ({roc_auc_score(y[mask], geo_te[mask]):.3f})")
        for g in GROUP_ORDER:
            r = best[best.group == g]
            if not len(r):
                continue
            r = r.iloc[0]
            p = preds[r.run_name][1].prob_dr.values
            f, t, _ = roc_curve(y[mask], p[mask])
            ax.plot(f, t, color=GROUP_COLORS[g], lw=1.4,
                    label=f"{r.display_name} ({roc_auc_score(y[mask], p[mask]):.3f})")
        ax.set_xlabel("1 - specificity")
        ax.set_ylabel("Sensitivity")
        ax.set_title(title, fontsize=7, color=INK, loc="left")
        ax.legend(fontsize=6, loc="lower right", frameon=False)
        ax.set_aspect("equal")
    fig.tight_layout()
    _save(fig, figdir, "fig_roc_best_by_group")
    plt.close(fig)


def fig_grades(res, gcount, figdir, plt):
    from matplotlib.colors import LinearSegmentedColormap
    ramp = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # blue 100->700
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    d = res.copy()
    d["g"] = d.group.map({g: i for i, g in enumerate(GROUP_ORDER)}).fillna(len(GROUP_ORDER))
    d = d.sort_values(["g", "AUC"], ascending=[True, False]).reset_index(drop=True)
    cols = [f"sens_g{g}@youden" for g in (1, 2, 3, 4)] + ["spec_g0@youden"]
    labels = [f"Grade {g}\nmild" if g == 1 else f"Grade {g}" for g in (1, 2, 3, 4)]
    labels = [f"{l}\n(n={gcount[g]})" for l, g in zip(labels, (1, 2, 3, 4))] + [f"No DR\nspecificity\n(n={gcount[0]})"]
    M = d[cols].values.astype(float)
    fig, ax = plt.subplots(figsize=(4.4, 0.2 * len(d) + 1.1))
    ax.imshow(M, cmap=cmap, vmin=0.5, vmax=1, aspect="auto")  # scale starts at 0.5; cells are labelled
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if M[i, j] >= 0.8 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(labels, fontsize=6)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.display_name, fontsize=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(d)), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    _save(fig, figdir, "fig_grade_sensitivity")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory containing one sub-directory per run")
    ap.add_argument("--registry", required=True, help="TSV: run_name, display_name, family, group[, kaggle_reported_acc]")
    ap.add_argument("--eda", required=True, help="results/eda directory (strata, grades, geometry scores, duplicates)")
    ap.add_argument("--reference", default="auto", help="run_name for paired tests; 'auto' = best VALID AUC in Kaggle group")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figdir", required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.figdir, exist_ok=True)

    reg = pd.read_csv(a.registry, sep="\t")
    meta_df = pd.read_csv(os.path.join(a.eda, "image_metadata.csv"))
    geo_df = pd.read_csv(os.path.join(a.eda, "geometry_scores.csv"))
    dup = pd.read_csv(os.path.join(a.eda, "duplicates_verified.tsv"), sep="\t")

    preds = {}
    for r in reg.run_name:
        d = os.path.join(a.runs, r)
        if not os.path.exists(os.path.join(d, "pred_test.csv")):
            print(f"skip {r}: no predictions")
            continue
        te = pd.read_csv(os.path.join(d, "pred_test.csv")).sort_values("file").reset_index(drop=True)
        va = pd.read_csv(os.path.join(d, "pred_valid.csv")).sort_values("file").reset_index(drop=True)
        meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
        preds[r] = (va, te, meta)
    # geometry-only pseudo-run
    gva = geo_df[geo_df.split == "valid"].rename(columns={"prob_geo": "prob_dr"}).sort_values("file").reset_index(drop=True)
    gte = geo_df[geo_df.split == "test"].rename(columns={"prob_geo": "prob_dr"}).sort_values("file").reset_index(drop=True)
    preds["geometry_only"] = (gva, gte, {"params_M": np.nan})
    reg = pd.concat([reg, pd.DataFrame([{"run_name": "geometry_only", "display_name": "FOV geometry only (8 features)",
                                         "family": "Handcrafted", "group": "Baseline"}])], ignore_index=True)

    files_te, files_va = gte.file.values, gva.file.values
    for r, (va, te, _) in preds.items():
        assert (te.file.values == files_te).all(), f"test file set/order mismatch for {r}"
        assert (va.file.values == files_va).all(), f"valid file set/order mismatch for {r}"
    y = gte.label.values.astype(int)
    yva = gva.label.values.astype(int)
    for r, (va, te, _) in preds.items():
        assert (te.label.values == y).all() and (va.label.values == yva).all(), f"label mismatch for {r}"
    geo_te, geo_va = gte.prob_dr.values, gva.prob_dr.values

    mt = meta_df[meta_df.split == "test"].set_index("file").loc[files_te]
    ff = (mt.stratum.values == "full_frame_224")
    grade = mt.grade.values.astype(int)
    gcount = {g: int((grade == g).sum()) for g in range(5)}
    dup_te = set(dup[(dup.split_a == "train") & (dup.split_b == "test")].file_b) | \
        set(dup[(dup.split_b == "train") & (dup.split_a == "test")].file_a)
    keep = ~np.isin(files_te, list(dup_te))
    print(f"test n={len(y)} DR={y.sum()}; full-frame n={ff.sum()} DR={y[ff].sum()}; "
          f"duplicates of train removed in sensitivity analysis: {len(dup_te)}")

    ref = a.reference
    if ref == "auto":
        kag = [r for r in reg[reg.group == "Kaggle benchmark"].run_name if r in preds]
        ref = max(kag, key=lambda r: roc_auc_score(yva, preds[r][0].prob_dr.values))
    print(f"reference model for paired tests: {ref}")
    # optional per-row reference (registry column ref_run, e.g. each Phase 2 arm vs its own backbone baseline)
    ref_of = {}
    if "ref_run" in reg.columns:
        ref_of = {r: rr for r, rr in zip(reg.run_name, reg.ref_run) if isinstance(rr, str) and rr in preds}
        print(f"per-row references: {sorted(set(ref_of.values()))}")

    rows = []
    for r, (va, te, meta) in preds.items():
        p, pv = te.prob_dr.values, va.prob_dr.values
        auc, lo, hi = delong_ci(y, p)
        t_y = youden(yva, pv)
        row = {"run_name": r, "n_test": len(y), "AUC": auc, "AUC_lo": lo, "AUC_hi": hi,
               "valid_AUC": roc_auc_score(yva, pv), "brier": brier_score_loss(y, p), "youden_thr_valid": t_y,
               "params_M": meta.get("params_M"), "train_minutes": meta.get("train_minutes"),
               "best_epoch": meta.get("best_epoch")}
        for tag, t in (("@0.5", 0.5), ("@youden", t_y)):
            m = thr_metrics(y, p, t)
            lo_, hi_ = boot_ci(y, p, t, a.B)
            for k in METRICS:
                row[f"{k}{tag}"], row[f"{k}{tag}_lo"], row[f"{k}{tag}_hi"] = m[k], lo_[k], hi_[k]
        # (a) acquisition strata
        for pre, mask in (("ff", ff), ("of", ~ff)):
            row[f"{pre}_n"], row[f"{pre}_nDR"] = int(mask.sum()), int(y[mask].sum())
            row[f"{pre}_AUC"], row[f"{pre}_AUC_lo"], row[f"{pre}_AUC_hi"] = delong_ci(y[mask], p[mask])
            m = thr_metrics(y[mask], p[mask], t_y)
            for k in ("accuracy", "sensitivity", "specificity"):
                row[f"{pre}_{k}@youden"] = m[k]
        # (b) incremental value over geometry (stack fitted on valid only)
        if r != "geometry_only":
            lr = LogisticRegression(C=1e6, max_iter=2000).fit(np.c_[logit(geo_va), logit(pv)], yva)
            comb = lr.predict_proba(np.c_[logit(geo_te), logit(p)])[:, 1]
            row["stack_coef_geo"], row["stack_coef_model"] = lr.coef_[0]
            row["comb_AUC"] = roc_auc_score(y, comb)
            row["dAUC_geo"], row["dAUC_geo_lo"], row["dAUC_geo_hi"], row["dAUC_geo_p"] = delong_diff(y, comb, geo_te)
            row["ff_dAUC_geo"], row["ff_dAUC_geo_lo"], row["ff_dAUC_geo_hi"], row["ff_dAUC_geo_p"] = \
                delong_diff(y[ff], comb[ff], geo_te[ff])
        # clinical breakdown
        for g in (1, 2, 3, 4):
            k = grade == g
            row[f"sens_g{g}@youden"], row[f"sens_g{g}@0.5"] = (p[k] >= t_y).mean(), (p[k] >= 0.5).mean()
        k = grade == 0
        row["spec_g0@youden"], row["spec_g0@0.5"] = (p[k] < t_y).mean(), (p[k] < 0.5).mean()
        # leakage sensitivity analysis
        row["nodup_n"] = int(keep.sum())
        row["nodup_AUC"] = roc_auc_score(y[keep], p[keep])
        row["nodup_accuracy@0.5"] = thr_metrics(y[keep], p[keep], 0.5)["accuracy"]
        # paired tests vs reference
        # with a ref_run column, rows without one (e.g. the baselines themselves) get no paired test
        rr = ref_of.get(r, None if "ref_run" in reg.columns else ref)
        if rr is not None and r != rr:
            pref = preds[rr][1].prob_dr.values
            row["ref"] = rr
            row["dAUC_ref"], row["dAUC_ref_lo"], row["dAUC_ref_hi"], row["delong_p_vs_ref"] = delong_diff(y, p, pref)
            (row["ff_dAUC_ref"], row["ff_dAUC_ref_lo"], row["ff_dAUC_ref_hi"],
             row["ff_delong_p_vs_ref"]) = delong_diff(y[ff], p[ff], pref[ff])
            row["mcnemar_p_vs_ref"] = mcnemar_exact(y, (p >= 0.5).astype(int), (pref >= 0.5).astype(int))
        rows.append(row)

    res = reg.merge(pd.DataFrame(rows), on="run_name", how="inner").sort_values("AUC", ascending=False)
    res.to_csv(os.path.join(a.out, "comparison_test.tsv"), sep="\t", index=False)
    res.to_csv(os.path.join(a.out, "comparison_test.csv"), index=False)
    pd.DataFrame({"file": files_te, "label": y, "grade": grade, "stratum": mt.stratum.values,
                  **{r: preds[r][1].prob_dr.values for r in preds}}).to_csv(
        os.path.join(a.out, "test_predictions_all_models.csv"), index=False)

    # compact tables (for the report)
    def ci(r, k, d=3):
        return f"{r[k]:.{d}f} ({r[k + '_lo']:.{d}f}--{r[k + '_hi']:.{d}f})"

    std = pd.DataFrame([{
        "Model": r.display_name, "Group": r.group,
        "Params (M)": "" if pd.isna(r.params_M) else f"{r.params_M:.1f}",
        "AUC (95% CI)": ci(r, "AUC"), "Accuracy": ci(r, "accuracy@0.5"), "Sensitivity": ci(r, "sensitivity@0.5"),
        "Specificity": ci(r, "specificity@0.5"), "F1": f"{r['F1@0.5']:.3f}", "MCC": f"{r['MCC@0.5']:.3f}",
        "Accuracy (Youden)": f"{r['accuracy@youden']:.3f}", "Brier": f"{r.brier:.3f}",
        "p DeLong vs ref": "" if pd.isna(r.get("delong_p_vs_ref")) else f"{r.delong_p_vs_ref:.3g}",
        "p McNemar vs ref": "" if pd.isna(r.get("mcnemar_p_vs_ref")) else f"{r.mcnemar_p_vs_ref:.3g}",
    } for _, r in res.iterrows()])
    std.to_csv(os.path.join(a.out, "table_standard.tsv"), sep="\t", index=False)
    sc = pd.DataFrame([{
        "Model": r.display_name, "Group": r.group,
        "AUC all": f"{r.AUC:.3f}", "AUC full-frame (95% CI)": ci(r, "ff_AUC"),
        "Sens full-frame": f"{r['ff_sensitivity@youden']:.3f}", "Spec full-frame": f"{r['ff_specificity@youden']:.3f}",
        "AUC other-frame": f"{r.of_AUC:.3f}",
        "dAUC over geometry (95% CI)": "" if pd.isna(r.get("dAUC_geo")) else ci(r, "dAUC_geo"),
        "p": "" if pd.isna(r.get("dAUC_geo_p")) else f"{r.dAUC_geo_p:.2g}",
        "AUC excl. duplicates": f"{r.nodup_AUC:.3f}",
    } for _, r in res.iterrows()])
    sc.to_csv(os.path.join(a.out, "table_shortcut.tsv"), sep="\t", index=False)
    gr = res[["display_name", "group"] + [f"sens_g{g}@youden" for g in (1, 2, 3, 4)] + ["spec_g0@youden"]].round(3)
    gr.to_csv(os.path.join(a.out, "table_grade.tsv"), sep="\t", index=False)

    pd.set_option("display.width", 250)
    print(res[["run_name", "valid_AUC", "AUC", "accuracy@0.5", "sensitivity@0.5", "specificity@0.5",
               "accuracy@youden", "ff_AUC", "dAUC_geo", "dAUC_geo_p", "nodup_AUC"]].round(4).to_string(index=False))
    print(gr.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig_forest(res, a.figdir, plt)
    fig_roc(res, preds, y, ff, geo_te, a.figdir, plt)
    fig_grades(res, gcount, a.figdir, plt)


if __name__ == "__main__":
    main()
