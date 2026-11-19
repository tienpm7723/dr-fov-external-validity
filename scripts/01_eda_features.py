#!/usr/bin/env python
"""Dataset analysis: extract image-level features for every fundus image,
compare DR vs No_DR on the training set, check split shift and duplicate leakage.

Outputs (under --out):
  results/eda/features_all.csv          one row per image, all splits
  results/eda/feature_dictionary.tsv    what each feature means
  results/eda/train_feature_tests.tsv   DR vs No_DR on train (median, IQR, MWU p, FDR q, AUC, Cliff's delta)
  results/eda/split_shift_ks.tsv        train vs valid / test KS tests per feature
  results/eda/duplicates.tsv            near-duplicate pairs (pHash Hamming <= thr)
  results/eda/feature_baselines.tsv     handcrafted-feature classifiers (train -> valid/test)
  figures/eda_*.png/pdf                 600-dpi PNG + PDF
"""
import argparse
import os
import sys

import cv2
import imagehash
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from scipy import stats
from statsmodels.stats.multitest import multipletests

SPLITS = ["train", "valid", "test"]
CLASSES = {"No_DR": 0, "DR": 1}

FEATURE_DICT = {
    # file / acquisition
    "file_kb": ("acquisition", "JPEG file size (kB); proxy for texture/detail and compression"),
    "fov_area_frac": ("acquisition", "Fraction of the 224x224 frame inside the fundus field of view (FOV)"),
    "fov_w": ("acquisition", "FOV bounding-box width (px)"),
    "fov_h": ("acquisition", "FOV bounding-box height (px)"),
    "fov_aspect": ("acquisition", "FOV width/height; >1 means the original image was wider than tall and stretched to 224x224"),
    "fov_cx": ("acquisition", "FOV centroid x (px)"),
    "fov_cy": ("acquisition", "FOV centroid y (px)"),
    "fov_cropped_tb": ("acquisition", "1 if the FOV touches both top and bottom edges (circle cropped by the camera)"),
    "fov_cropped_lr": ("acquisition", "1 if the FOV touches both left and right edges"),
    # colour / illumination inside FOV
    "mean_r": ("colour", "Mean red intensity inside FOV (0-255)"),
    "mean_g": ("colour", "Mean green intensity inside FOV"),
    "mean_b": ("colour", "Mean blue intensity inside FOV"),
    "std_r": ("colour", "SD of red inside FOV"),
    "std_g": ("colour", "SD of green inside FOV"),
    "std_b": ("colour", "SD of blue inside FOV"),
    "rg_ratio": ("colour", "mean_r / mean_g (pigmentation / camera white balance)"),
    "hue_mean": ("colour", "Mean HSV hue inside FOV (OpenCV 0-179)"),
    "sat_mean": ("colour", "Mean HSV saturation inside FOV"),
    "val_mean": ("colour", "Mean HSV value (brightness) inside FOV"),
    "illum_unevenness": ("colour", "SD of a heavily blurred green channel inside FOV / its mean (vignetting, uneven illumination)"),
    # quality
    "sharpness_lapvar": ("quality", "Variance of the Laplacian of the green channel inside FOV (focus/blur)"),
    "entropy_gray": ("quality", "Shannon entropy of the grey-level histogram inside FOV (bits)"),
    "contrast_rms_g": ("quality", "RMS contrast of the green channel inside FOV (std/mean)"),
    "overexp_frac": ("quality", "Fraction of FOV pixels with grey >= 240"),
    "underexp_frac": ("quality", "Fraction of FOV pixels with grey <= 20"),
    # anatomy
    "od_x": ("anatomy", "Optic-disc x position (brightest smoothed blob), normalised to FOV bbox [0,1]"),
    "od_y": ("anatomy", "Optic-disc y position, normalised to FOV bbox [0,1]"),
    "od_right": ("anatomy", "1 if the optic disc is in the right half of the FOV (eye laterality / flip proxy)"),
    "vessel_density": ("anatomy", "Fraction of FOV flagged as vessel (green-channel CLAHE black-hat, Otsu)"),
    # lesion proxies
    "bright_lesion_frac": ("lesion_proxy", "Fraction of FOV (outside optic disc) with strong top-hat response: exudate / drusen proxy"),
    "bright_lesion_blobs": ("lesion_proxy", "Number of connected bright top-hat blobs (3-200 px) outside the optic disc"),
    "dark_lesion_blobs": ("lesion_proxy", "Number of small round dark blobs (black-hat, 3-80 px, compact): microaneurysm / haemorrhage proxy"),
    "dark_lesion_frac": ("lesion_proxy", "Area fraction of those dark compact blobs"),
    "green_p99_minus_p50": ("lesion_proxy", "99th minus 50th percentile of green inside FOV, excluding the optic disc (bright-spot strength)"),
}

ACQ_FEATURES = [k for k, v in FEATURE_DICT.items() if v[0] in ("acquisition", "colour", "quality")]
PATH_FEATURES = [k for k, v in FEATURE_DICT.items() if v[0] in ("anatomy", "lesion_proxy")]


def fov_mask(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    m = (img_bgr.max(axis=2) > 15).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        m = (lab == big).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    # erode slightly so the rim does not dominate texture statistics
    m_in = cv2.erode(m, np.ones((5, 5), np.uint8))
    return m.astype(bool), m_in.astype(bool), gray


def extract(path, split, label_name):
    rec = {"split": split, "label": CLASSES[label_name], "label_name": label_name,
           "file": os.path.basename(path), "image_id": os.path.basename(path).split("_png")[0]}
    pil = Image.open(path).convert("RGB")
    rec["width"], rec["height"] = pil.size
    rec["phash"] = str(imagehash.phash(pil, hash_size=8))
    rec["dhash"] = str(imagehash.dhash(pil, hash_size=8))
    rec["file_kb"] = os.path.getsize(path) / 1024.0
    img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    m, mi, gray = fov_mask(img)
    if mi.sum() < 500:  # degenerate
        mi = m if m.sum() >= 500 else np.ones_like(m)
    ys, xs = np.where(m)
    rec["fov_area_frac"] = m.mean()
    rec["fov_w"] = xs.max() - xs.min() + 1
    rec["fov_h"] = ys.max() - ys.min() + 1
    rec["fov_aspect"] = rec["fov_w"] / rec["fov_h"]
    rec["fov_cx"], rec["fov_cy"] = xs.mean(), ys.mean()
    rec["fov_cropped_tb"] = int(m[0, :].any() and m[-1, :].any())
    rec["fov_cropped_lr"] = int(m[:, 0].any() and m[:, -1].any())

    b, g, r = [img[..., i].astype(np.float32) for i in range(3)]
    for nm, ch in (("r", r), ("g", g), ("b", b)):
        rec[f"mean_{nm}"] = ch[mi].mean()
        rec[f"std_{nm}"] = ch[mi].std()
    rec["rg_ratio"] = rec["mean_r"] / max(rec["mean_g"], 1e-3)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    rec["hue_mean"] = hsv[..., 0][mi].mean()
    rec["sat_mean"] = hsv[..., 1][mi].mean()
    rec["val_mean"] = hsv[..., 2][mi].mean()
    gblur = cv2.GaussianBlur(g, (0, 0), 20)
    rec["illum_unevenness"] = gblur[mi].std() / max(gblur[mi].mean(), 1e-3)

    lap = cv2.Laplacian(img[..., 1], cv2.CV_64F)
    rec["sharpness_lapvar"] = lap[mi].var()
    hist = np.bincount(gray[mi].ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    p = p[p > 0]
    rec["entropy_gray"] = float(-(p * np.log2(p)).sum())
    rec["contrast_rms_g"] = g[mi].std() / max(g[mi].mean(), 1e-3)
    rec["overexp_frac"] = (gray[mi] >= 240).mean()
    rec["underexp_frac"] = (gray[mi] <= 20).mean()

    # optic disc: brightest blob of a smoothed green+red image inside FOV
    lum = cv2.GaussianBlur(0.5 * g + 0.5 * r, (0, 0), 7)
    lum[~mi] = 0
    oy, ox = np.unravel_index(np.argmax(lum), lum.shape)
    x0, y0 = xs.min(), ys.min()
    rec["od_x"] = (ox - x0) / rec["fov_w"]
    rec["od_y"] = (oy - y0) / rec["fov_h"]
    rec["od_right"] = int(rec["od_x"] > 0.5)
    od_mask = np.zeros_like(mi)
    cv2.circle(od_mask.view(np.uint8), (int(ox), int(oy)), int(0.12 * rec["fov_w"]), 1, -1)
    od_mask = od_mask.astype(bool)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g8 = clahe.apply(img[..., 1])
    k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(g8, cv2.MORPH_BLACKHAT, k_big)
    bh_in = blackhat.copy()
    bh_in[~mi] = 0
    thr, _ = cv2.threshold(bh_in[mi].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    vessels = (blackhat > thr) & mi
    rec["vessel_density"] = vessels.sum() / mi.sum()

    # bright lesions: top-hat outside optic disc, robust threshold
    tophat = cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, k_big).astype(np.float32)
    region = mi & ~od_mask
    th_vals = tophat[region]
    t_bright = max(th_vals.mean() + 4 * th_vals.std(), 25)
    bright = ((tophat > t_bright) & region).astype(np.uint8)
    rec["bright_lesion_frac"] = bright.sum() / max(region.sum(), 1)
    n, _, st, _ = cv2.connectedComponentsWithStats(bright, 8)
    areas = st[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([])
    rec["bright_lesion_blobs"] = int(((areas >= 3) & (areas <= 200)).sum())

    # dark compact blobs: black-hat with small kernel minus elongated vessels
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bh_small = cv2.morphologyEx(g8, cv2.MORPH_BLACKHAT, k_small).astype(np.float32)
    vals = bh_small[region]
    t_dark = max(vals.mean() + 4 * vals.std(), 20)
    dark = ((bh_small > t_dark) & region).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    cnt, area = 0, 0
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if 3 <= a <= 80 and max(w, h) / max(min(w, h), 1) <= 2.0 and a / (w * h) >= 0.4:
            cnt += 1
            area += a
    rec["dark_lesion_blobs"] = cnt
    rec["dark_lesion_frac"] = area / max(region.sum(), 1)
    gv = g[region]
    rec["green_p99_minus_p50"] = np.percentile(gv, 99) - np.percentile(gv, 50)
    return rec


def list_images(root):
    items = []
    for s in SPLITS:
        for c in CLASSES:
            d = os.path.join(root, s, c)
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    items.append((os.path.join(d, f), s, c))
    return items


def bh(pvals):
    return multipletests(pvals, method="fdr_bh")[1]


def auc_from_u(x1, x0):
    u = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    return u.statistic / (len(x1) * len(x0)), u.pvalue


def hamming(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def save_fig(fig, out_fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_fig, f"{name}.{ext}"), dpi=600, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_jobs", type=int, default=16)
    ap.add_argument("--dup_thr", type=int, default=6)
    a = ap.parse_args()
    out_res = os.path.join(a.out, "results", "eda")
    out_fig = os.path.join(a.out, "figures")
    os.makedirs(out_res, exist_ok=True)
    os.makedirs(out_fig, exist_ok=True)

    items = list_images(a.data)
    print(f"{len(items)} images", flush=True)
    recs = Parallel(n_jobs=a.n_jobs, verbose=0)(delayed(extract)(*it) for it in items)
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(out_res, "features_all.csv"), index=False)
    pd.DataFrame([(k, v[0], v[1]) for k, v in FEATURE_DICT.items()],
                 columns=["feature", "group", "description"]).to_csv(
        os.path.join(out_res, "feature_dictionary.tsv"), sep="\t", index=False)

    feats = list(FEATURE_DICT)
    # ---- split / class summary
    summ = df.groupby(["split", "label_name"]).size().unstack(fill_value=0)
    summ["total"] = summ.sum(1)
    summ["pct_DR"] = 100 * summ["DR"] / summ["total"]
    summ.to_csv(os.path.join(out_res, "split_class_counts.tsv"), sep="\t")
    print(summ, flush=True)
    print("image sizes:", df.groupby(["width", "height"]).size().to_dict(), flush=True)

    # ---- DR vs No_DR on train
    tr = df[df.split == "train"]
    rows = []
    for f in feats:
        x1 = tr.loc[tr.label == 1, f].astype(float).values
        x0 = tr.loc[tr.label == 0, f].astype(float).values
        auc, p = auc_from_u(x1, x0)
        rows.append({"feature": f, "group": FEATURE_DICT[f][0],
                     "median_DR": np.median(x1), "IQR_DR": f"{np.percentile(x1,25):.4g}-{np.percentile(x1,75):.4g}",
                     "median_NoDR": np.median(x0), "IQR_NoDR": f"{np.percentile(x0,25):.4g}-{np.percentile(x0,75):.4g}",
                     "AUC_DR_vs_NoDR": auc, "cliffs_delta": 2 * auc - 1, "MWU_p": p})
    tests = pd.DataFrame(rows)
    tests["FDR_q"] = bh(tests.MWU_p.values)
    tests["abs_delta"] = tests.cliffs_delta.abs()
    tests = tests.sort_values("abs_delta", ascending=False).drop(columns="abs_delta")
    tests.to_csv(os.path.join(out_res, "train_feature_tests.tsv"), sep="\t", index=False)
    print(tests[["feature", "group", "AUC_DR_vs_NoDR", "FDR_q"]].to_string(index=False), flush=True)

    # ---- split shift
    rows = []
    for f in feats:
        for s in ("valid", "test"):
            ks = stats.ks_2samp(tr[f].astype(float), df.loc[df.split == s, f].astype(float))
            rows.append({"feature": f, "compare": f"train_vs_{s}", "KS_D": ks.statistic, "KS_p": ks.pvalue})
    sh = pd.DataFrame(rows)
    sh["FDR_q"] = bh(sh.KS_p.values)
    sh.sort_values("KS_D", ascending=False).to_csv(os.path.join(out_res, "split_shift_ks.tsv"), sep="\t", index=False)

    # ---- near duplicates (pHash and dHash both within threshold)
    def bits(hs):
        return np.unpackbits(np.array([int(h, 16) for h in hs], dtype=np.uint64).view(np.uint8).reshape(-1, 8), axis=1)
    pb, db = bits(df.phash.values), bits(df.dhash.values)
    dp = (pb[:, None, :] != pb[None, :, :]).sum(-1)
    dd = (db[:, None, :] != db[None, :, :]).sum(-1)
    ii, jj = np.where(np.triu((dp <= a.dup_thr) & (dd <= a.dup_thr + 4), k=1))
    pairs = [{"file_a": df.file.iat[i], "split_a": df.split.iat[i], "label_a": df.label_name.iat[i],
              "file_b": df.file.iat[j], "split_b": df.split.iat[j], "label_b": df.label_name.iat[j],
              "phash_dist": int(dp[i, j]), "dhash_dist": int(dd[i, j])} for i, j in zip(ii, jj)]
    dup = pd.DataFrame(pairs, columns=["file_a", "split_a", "label_a", "file_b", "split_b", "label_b", "phash_dist", "dhash_dist"])
    dup["cross_split"] = dup.split_a != dup.split_b
    dup["label_conflict"] = dup.label_a != dup.label_b
    dup.to_csv(os.path.join(out_res, "duplicates.tsv"), sep="\t", index=False)
    print(f"near-duplicate pairs: {len(dup)}; cross-split: {int(dup.cross_split.sum())}; "
          f"label conflicts: {int(dup.label_conflict.sum())}", flush=True)
    if len(dup):
        print(dup.groupby(["split_a", "split_b", "label_conflict"]).size(), flush=True)

    # ---- handcrafted feature baselines (fit on train, evaluate valid/test)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sets = {"acquisition+colour+quality": ACQ_FEATURES, "anatomy+lesion_proxy": PATH_FEATURES, "all": feats}
    rows = []
    for nm, fs in sets.items():
        for mname, mdl in (("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))),
                           ("hgb", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0))):
            mdl.fit(tr[fs].values, tr.label.values)
            for s in ("valid", "test"):
                d = df[df.split == s]
                pr = mdl.predict_proba(d[fs].values)[:, 1]
                rows.append({"feature_set": nm, "model": mname, "split": s, "n_features": len(fs),
                             "AUC": roc_auc_score(d.label, pr), "accuracy": accuracy_score(d.label, pr >= 0.5)})
    fb = pd.DataFrame(rows)
    fb.to_csv(os.path.join(out_res, "feature_baselines.tsv"), sep="\t", index=False)
    print(fb.to_string(index=False), flush=True)

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="paper")
    pal = {"No_DR": "#4C72B0", "DR": "#C44E52"}

    fig, ax = plt.subplots(figsize=(4.5, 3))
    cnt = df.groupby(["split", "label_name"]).size().reset_index(name="n")
    cnt["split"] = pd.Categorical(cnt.split, SPLITS)
    sns.barplot(data=cnt, x="split", y="n", hue="label_name", palette=pal, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fontsize=7)
    ax.set_xlabel("")
    ax.set_ylabel("Images")
    ax.legend(title="")
    save_fig(fig, out_fig, "eda_class_balance")
    plt.close(fig)

    top = tests.head(12).feature.tolist()
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.5))
    for ax, f in zip(axes.ravel(), top):
        sns.violinplot(data=tr, x="label_name", y=f, hue="label_name", palette=pal, order=["No_DR", "DR"],
                       cut=0, inner="quartile", ax=ax, legend=False)
        r = tests.set_index("feature").loc[f]
        ax.set_title(f"{f}\nAUC={r.AUC_DR_vs_NoDR:.2f}, q={r.FDR_q:.1e}", fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.tight_layout()
    save_fig(fig, out_fig, "eda_top_features_train")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 6.5))
    t2 = tests.sort_values("cliffs_delta")
    colors = [{"acquisition": "#8172B3", "colour": "#DD8452", "quality": "#937860",
               "anatomy": "#55A868", "lesion_proxy": "#C44E52"}[g] for g in t2.group]
    ax.barh(t2.feature, t2.cliffs_delta, color=colors)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Cliff's delta (DR vs No_DR, train)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for l, c in
                       [("acquisition", "#8172B3"), ("colour", "#DD8452"), ("quality", "#937860"),
                        ("anatomy", "#55A868"), ("lesion proxy", "#C44E52")]], fontsize=7, loc="lower right")
    ax.tick_params(axis="y", labelsize=7)
    save_fig(fig, out_fig, "eda_effect_sizes_train")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    sns.histplot(data=tr, x="fov_aspect", hue="label_name", palette=pal, bins=40, element="step", stat="density",
                 common_norm=False, ax=ax)
    ax.set_xlabel("FOV width / height (train)")
    save_fig(fig, out_fig, "eda_fov_aspect_train")
    plt.close(fig)

    # sample grid
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.3))
    for r_i, c in enumerate(["No_DR", "DR"]):
        fs = tr[tr.label_name == c].file.values
        for k, f in enumerate(rng.choice(fs, 6, replace=False)):
            axes[r_i, k].imshow(Image.open(os.path.join(a.data, "train", c, f)))
            axes[r_i, k].axis("off")
        axes[r_i, 0].set_title(c, loc="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, out_fig, "eda_sample_grid_train")
    plt.close(fig)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
