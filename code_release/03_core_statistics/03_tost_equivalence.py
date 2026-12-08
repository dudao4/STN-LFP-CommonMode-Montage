# -*- coding: utf-8 -*-
"""Formal equivalence testing (paired t-TOST) for pseudo-bipolar vs hardware bipolar.

"0/264 tests significant" says only that a difference was not detected. Here we
test the opposite hypothesis: that the difference lies within a pre-specified
equivalence margin. Margin is expressed on the standardised scale (Cohen's d)
so that heterogeneous features share one criterion: |d| < 0.5 is taken as
equivalent. Exact 90% paired-t CIs and paired t-TOST p-values are reported on
both the standardised and the original scale.
"""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(r"./project_root")
df = pd.read_csv(ROOT / "_audit" / "features_long.csv")
MARGIN = 0.5

# patient x channel x state -> value
piv = df.pivot_table(index=["patient", "state", "channel"],
                     columns=["method", "feature"], values="value")
patients = sorted(df.patient.unique())
feats = sorted(df.feature.unique())


def series(method, feat, state, chan_mean=True):
    out = []
    for p in patients:
        vals = []
        for c in range(8):
            try:
                vals.append(piv.loc[(p, state, c), (method, feat)])
            except KeyError:
                vals.append(np.nan)
        v = np.nanmean(vals) if chan_mean else np.nan
        out.append(v)
    return np.array(out, dtype=float)


rows = []
for state in ["off", "on", "delta"]:
    for feat in feats:
        if state == "delta":
            a = series("M3", feat, "off") - series("M3", feat, "on")
            b = series("M4", feat, "off") - series("M4", feat, "on")
        else:
            a = series("M3", feat, state)
            b = series("M4", feat, state)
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
        rows.append(dict(state=state, feature=feat, n=n_obs,
                         mean_diff=mean_d, ci90_lo=ci90_lo, ci90_hi=ci90_hi,
                         cohens_d=d_std, d_ci_lo=d_ci_lo, d_ci_hi=d_ci_hi,
                         p_tost=p_tost, equivalent=equivalent))

cols = ["state", "feature", "n", "mean_diff", "ci90_lo", "ci90_hi",
        "cohens_d", "d_ci_lo", "d_ci_hi", "p_tost", "equivalent"]
res = pd.DataFrame(rows)[cols]
res.to_csv(ROOT / "_audit" / "tost_results.csv", index=False)
print(f"=== Paired t-TOST, M3 vs M4, equivalence margin |d| < {MARGIN} ===")
print(res[["state", "feature", "n", "mean_diff", "ci90_lo", "ci90_hi",
           "cohens_d", "d_ci_lo", "d_ci_hi", "p_tost", "equivalent"]]
      .round(4).to_string(index=False))
print()
print("=== summary ===")
for state in ["off", "on", "delta"]:
    s = res[res.state == state]
    print(f"[{state}] equivalent in {int(s.equivalent.sum())}/{len(s)} features; "
          f"median |d| = {s.cohens_d.abs().median():.3f}; "
          f"max |d| = {s.cohens_d.abs().max():.3f} ({s.loc[s.cohens_d.abs().idxmax(),'feature']}); "
          f"max p_tost (equiv) = {s[s.equivalent].p_tost.max():.4e}")
print()
print("=== features that FAIL equivalence ===")
bad = res[~res.equivalent]
print(bad[["state", "feature", "cohens_d", "d_ci_lo", "d_ci_hi", "p_tost"]].round(4).to_string(index=False)
      if len(bad) else "none")
