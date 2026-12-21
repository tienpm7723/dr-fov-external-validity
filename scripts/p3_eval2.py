#!/usr/bin/env python
"""Run-level confirmation analysis (adopted after the independent review of Stage 2; fixed before Round 2 was scored).

Unit of inference = one trained run (backbone x seed). For each trial and endpoint: the paired difference from the
baseline run with the same backbone and seed, a two-sided paired t-test over runs and a t 95% CI.
Ensemble trial "E": for each backbone, baseline seeds are grouped in fives in seed order; the ensemble score is the mean
of the members' scores; its paired difference is ensemble metric - mean metric of its five members (unit = one ensemble).
Holm correction over (trials x 2 primary endpoints) of the given registries together (cumulative family).
Usage: p3_eval2.py <out_name> <registry> [<registry> ...]
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
import p3_lib as L

out, names = sys.argv[1], sys.argv[2:]
KEEP = {st: (L.load_table(st).split == "test").values for st in ("idrid", "messidor2")}


def load(run, tta, st):
    p = np.load(f"{L.P3}/runs/{run}/pred_{st}.npz")
    p = {k: p[k] for k in p.files}
    if st in KEEP:
        p = {k: v[KEEP[st]] for k, v in p.items()}
    return p["score_tta" if tta else "score"].astype(np.float64), p


def endpoints(sc):
    """sc: dict set -> (score, pred dict)"""
    s, p = sc["test"]
    o = dict(wc_auc=L.within_camera_auc(p["y"], s, p["cam"])[0], auc=L.safe_auc(p["y"], s))
    for st in ("messidor2", "idrid"):
        s, p = sc[st]
        o[st + "_auc"] = L.safe_auc(p["y"], s)
        m = np.isin(p["grade"], [0, 2])
        o[st + "_g0v2_auc"] = L.safe_auc((p["grade"][m] == 2).astype(int), s[m])
    s, p = sc["valid"] if "valid" in sc else (None, None)
    return o


EP = ["wc_auc", "messidor2_auc", "auc", "idrid_auc", "messidor2_g0v2_auc", "idrid_g0v2_auc"]
rows, runrows = [], []
for name in names:
    reg = pd.read_csv(f"{L.P3}/registry/{name}.tsv", sep="\t")
    if "use_tta" not in reg:
        reg["use_tta"] = 0
    sc = {i: {st: load(r.run, r.use_tta, st) for st in ("test", "messidor2", "idrid")} for i, r in reg.iterrows()}
    m = pd.DataFrame([endpoints(sc[i]) for i in reg.index], index=reg.index)
    reg = pd.concat([reg, m], axis=1)
    runrows.append(reg.assign(registry=name))
    base = reg[reg.trial == "T0"].set_index(["backbone", "seed"])
    diffs = {}  # (trial, label) -> DataFrame of paired run-level differences (+ backbone)
    for (trial, label), g in reg[reg.trial != "T0"].groupby(["trial", "label"]):
        g = g[[(b, s) in base.index for b, s in zip(g.backbone, g.seed)]]
        b = base.loc[list(zip(g.backbone, g.seed)), EP].values
        d = pd.DataFrame(g[EP].values - b, columns=EP); d["backbone"] = g.backbone.values
        diffs[(trial, label)] = (d, g[EP].mean(), len(g))
    if name != "stage2":  # 5-seed ensembles of the baseline (fresh seeds only)
        ens = []
        for bb, g in reg[reg.trial == "T0"].sort_values("seed").groupby("backbone"):
            ix = list(g.index)
            for k in range(0, len(ix) - 4, 5):
                mem = ix[k:k + 5]
                e = {st: (np.mean([sc[i][st][0] for i in mem], axis=0), sc[mem[0]][st][1]) for st in ("test", "messidor2", "idrid")}
                ee = endpoints(e)
                ens.append({**{x: ee[x] - reg.loc[mem, x].mean() for x in EP}, "backbone": bb, **{"abs_" + x: ee[x] for x in EP}})
        if ens:
            d = pd.DataFrame(ens)
            diffs[("E", "5-seed ensemble of the baseline (vs mean of its members)")] = (d[EP + ["backbone"]], d[["abs_" + x for x in EP]].mean().rename(lambda x: x[4:]), len(d))
    rows.append(dict(registry=name, trial="T0", label="baseline", n=len(base), **{e: base[e].mean() for e in EP},
                     **{"sd_" + e: base[e].std() for e in ("wc_auc", "messidor2_auc")}))
    for (trial, label), (d, mean, n) in diffs.items():
        row = dict(registry=name, trial=trial, label=label, n=n, **{e: mean[e] for e in EP})
        for e in EP:
            x = d[e].values
            se = x.std(ddof=1) / np.sqrt(len(x))
            row["d_" + e] = x.mean()
            row["d_" + e + "_lo"], row["d_" + e + "_hi"] = x.mean() + np.array([-1, 1]) * stats.t.ppf(0.975, len(x) - 1) * se
            row["p_" + e] = stats.ttest_1samp(x, 0).pvalue
            row["up_" + e] = f"{(x > 0).sum()}/{len(x)}"
        for bb, gb in d.groupby("backbone"):
            for e in ("wc_auc", "messidor2_auc"):
                row[f"d_{e}_{bb}"] = gb[e].mean()
        rows.append(row)
res = pd.DataFrame(rows)
m = res[res.trial != "T0"]
ps = sorted([(i, e, m.loc[i, "p_" + e]) for i in m.index for e in ("wc_auc", "messidor2_auc")], key=lambda x: x[2])
run_max = 0.0
for k, (i, e, p) in enumerate(ps):
    run_max = max(run_max, min(1.0, (len(ps) - k) * p))
    res.loc[i, "holm_" + e] = run_max
res["n_tests_in_family"] = len(ps)
for e, o in (("wc_auc", "messidor2_auc"), ("messidor2_auc", "wc_auc")):
    res["pass_" + e] = (res["holm_" + e] < 0.05) & (res["d_" + e] > 0) & (res["d_" + o] >= -0.01)
res.to_csv(f"{L.P3}/results/{out}_trials.tsv", sep="\t", index=False)
pd.concat(runrows).to_csv(f"{L.P3}/results/{out}_runs.tsv", sep="\t", index=False)
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 34)
show = ["registry", "trial", "label", "n", "wc_auc", "d_wc_auc", "d_wc_auc_lo", "d_wc_auc_hi", "p_wc_auc", "holm_wc_auc", "up_wc_auc",
        "messidor2_auc", "d_messidor2_auc", "d_messidor2_auc_lo", "d_messidor2_auc_hi", "p_messidor2_auc", "holm_messidor2_auc",
        "up_messidor2_auc", "pass_wc_auc", "pass_messidor2_auc"]
print(res[show].round(4).to_string(index=False))
print(res[["registry", "trial", "auc", "d_auc", "idrid_auc", "d_idrid_auc", "p_idrid_auc", "messidor2_g0v2_auc", "d_messidor2_g0v2_auc"]
          + [c for c in res if c.startswith("d_wc_auc_") and c[9:] not in ("lo", "hi") or c.startswith("d_messidor2_auc_") and c[16:] not in ("lo", "hi")]].round(4).to_string(index=False))
