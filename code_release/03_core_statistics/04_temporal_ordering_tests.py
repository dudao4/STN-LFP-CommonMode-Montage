# -*- coding: utf-8 -*-
"""Formal tests for the six temporal-ordering metrics: M1 vs M4 (difference,
Wilcoxon + BH-FDR) and M3 vs M4 (equivalence, exact paired t-TOST with |d| < 0.5)."""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from lfp_analysis.statistics import wilcox_pair, fdr_bh

ROOT = Path(r"./project_root")
df = pd.read_csv(ROOT / "_audit" / "time_metrics.csv")
METRICS = ["hjorth_mobility", "hjorth_complexity", "crest", "acf_time", "zc_iv_cv", "perm_entropy"]
MARGIN = 0.5
patients = sorted(df.patient.unique())
pv = df.pivot_table(index=["patient", "state", "channel"], columns="method", values=METRICS)


def vec(method, metric, state):
    out = []
    for p in patients:
        vals = []
        for c in range(8):
            try:
                vals.append(pv.loc[(p, state, c), (metric, method)])
            except KeyError:
                vals.append(np.nan)
        out.append(np.nanmean(vals))
    return np.array(out, dtype=float)


rows = []
for metric in METRICS:
    for state in ["off", "on"]:
        for a_name, b_name in [("M1", "M4"), ("M3", "M4")]:
            a = vec(a_name, metric, state)
            b = vec(b_name, metric, state)
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            if len(a) < 8:
                continue
            dd = a - b
            mean_d = float(dd.mean())
            sd_d = float(dd.std(ddof=1))
            if sd_d == 0:
                continue
            n_obs = len(dd)
            dfree = n_obs - 1
            se_d = sd_d / np.sqrt(n_obs)
            t_crit = float(student_t.ppf(0.95, dfree))
            ci90_lo = mean_d - t_crit * se_d
            ci90_hi = mean_d + t_crit * se_d
            d_std = mean_d / sd_d
            d_ci_lo = ci90_lo / sd_d
            d_ci_hi = ci90_hi / sd_d
            t_lo = (mean_d - (-MARGIN * sd_d)) / se_d
            t_hi = (mean_d - (MARGIN * sd_d)) / se_d
            p_tost = float(max(1.0 - student_t.cdf(t_lo, dfree), student_t.cdf(t_hi, dfree)))
            equivalent = bool(p_tost < 0.05)

            p_wilcoxon, es, direction = wilcox_pair(a, b, a_name, b_name)
            rows.append(dict(metric=metric, state=state, contrast=f"{a_name}_vs_{b_name}",
                             n=n_obs, mean_diff=mean_d, cohens_d=d_std,
                             d_ci_lo=d_ci_lo, d_ci_hi=d_ci_hi, p_tost=p_tost,
                             p_wilcoxon=p_wilcoxon, p_fdr=np.nan, es=es,
                             equivalent=equivalent))

r = pd.DataFrame(rows)
for (contrast, state), idx in r.groupby(["contrast", "state"]).groups.items():
    _, _, adj = fdr_bh(r.loc[idx, "p_wilcoxon"].to_numpy(dtype=float))
    r.loc[idx, "p_fdr"] = adj

cols = ["metric", "state", "contrast", "n", "mean_diff", "cohens_d",
        "d_ci_lo", "d_ci_hi", "p_tost", "p_wilcoxon", "p_fdr", "es", "equivalent"]
r = r[cols]
r.to_csv(ROOT / "_audit" / "time_tests.csv", index=False)

print("=== M1 vs M4 (does the montage differ?) ===")
m1 = r[r.contrast == "M1_vs_M4"].pivot(
    index="metric", columns="state",
    values=["cohens_d", "es", "p_wilcoxon", "p_fdr"]
)
print(m1.round(6).to_string())
print()
print("=== M3 vs M4 (are they equivalent, |d| < 0.5?) ===")
m3 = r[r.contrast == "M3_vs_M4"].pivot(
    index="metric", columns="state",
    values=["cohens_d", "d_ci_lo", "d_ci_hi", "p_tost", "p_wilcoxon", "p_fdr", "equivalent"]
)
print(m3.round(6).to_string())
print()
print("=== summary ===")
for state in ["off", "on"]:
    s1 = r[(r.contrast == "M1_vs_M4") & (r.state == state)]
    s3 = r[(r.contrast == "M3_vs_M4") & (r.state == state)]
    sig1_raw = int((s1.p_wilcoxon < 0.05).sum())
    sig1_fdr = int((s1.p_fdr < 0.05).sum())
    eq3 = int(s3.equivalent.sum())
    print(f"[{state}] M1 differs from M4 in {sig1_raw}/{len(s1)} raw ({sig1_fdr}/{len(s1)} FDR) metrics; "
          f"M3 equivalent to M4 in {eq3}/{len(s3)}")
