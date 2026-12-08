# -*- coding: utf-8 -*-
"""Forest plot: clinical rho with shared-index B=5000 bootstrap CIs for all twelve algorithms + M4."""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr

ROOT = Path(r"./project_root")
df = pd.read_csv(ROOT / "_audit" / "algo_matrix.csv")
clin = pd.read_csv(ROOT / "_bradykinesia_clinical_data.csv")
CLIN = {r.pinyin: (r.L_brady_improve_rate, r.R_brady_improve_rate)
        for r in clin.itertuples(index=False)}

B = 5000
RNG = np.random.default_rng(20261201)

lut = {(r.patient, r.state, r.method, int(r.channel)): r.rel_beta
       for r in df.itertuples(index=False)}
patients = [p for p in sorted(df.patient.unique()) if p in CLIN]
methods = sorted(df.method.unique())
n = len(patients)

# Single shared (B, n) patient-index matrix BEFORE looping over methods
IDX = RNG.integers(0, n, size=(B, n))

Y_hemi = np.array([[CLIN[p][0], CLIN[p][1]] for p in patients], dtype=float)  # (n, 2)


def _hemi_arrays(method):
    # Note: CAR paired subtraction (X_a - mean) - (X_b - mean) is algebraically X_a - X_b;
    # round delta_rel_beta to 12 decimals so 1-ULP float drift never alters tie ranks.
    x = np.full((n, 2), np.nan, dtype=float)
    for i, pid in enumerate(patients):
        for h, chs in enumerate([range(4), range(4, 8)]):
            off = np.nanmean([lut.get((pid, "off", method, c), np.nan) for c in chs])
            on = np.nanmean([lut.get((pid, "on", method, c), np.nan) for c in chs])
            if np.isfinite(off) and np.isfinite(on):
                x[i, h] = np.round(off - on, 12)
    return x


def _fast_spearman_batch(xb, yb):
    rx = rankdata(xb, axis=1)
    ry = rankdata(yb, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    num = np.sum(rx * ry, axis=1)
    den = np.sqrt(np.sum(rx ** 2, axis=1) * np.sum(ry ** 2, axis=1))
    out = np.full(xb.shape[0], np.nan, dtype=float)
    valid = den > 0
    out[valid] = num[valid] / den[valid]
    return out


def rho_point_and_boot(method):
    x = _hemi_arrays(method)
    pt_rhos = []
    boot_rhos = []
    for h in (0, 1):
        xh = x[:, h]
        yh = Y_hemi[:, h]
        ok = np.isfinite(xh) & np.isfinite(yh)
        if np.sum(ok) > 5:
            pt_rhos.append(float(spearmanr(xh[ok], yh[ok])[0]))
        if np.all(ok):
            boot_rhos.append(_fast_spearman_batch(xh[IDX], yh[IDX]))
        else:
            r_b = np.full(B, np.nan)
            for b_i in range(B):
                idx = IDX[b_i]
                xb, yb = xh[idx], yh[idx]
                m_ok = np.isfinite(xb) & np.isfinite(yb)
                if np.sum(m_ok) > 5:
                    r_b[b_i] = spearmanr(xb[m_ok], yb[m_ok])[0]
            boot_rhos.append(r_b)
    pt = float(np.mean(pt_rhos)) if pt_rhos else np.nan
    bs = np.nanmean(np.vstack(boot_rhos), axis=0)
    bs_valid = bs[np.isfinite(bs)]
    lo, hi = np.percentile(bs_valid, [2.5, 97.5])
    return pt, float(lo), float(hi)


recs = []
for m in methods:
    pt, lo, hi = rho_point_and_boot(m)
    recs.append(dict(method=m, rho=pt, lo=lo, hi=hi))

s = pd.DataFrame(recs).sort_values("rho")
s.to_csv(ROOT / "_audit" / "forest_clinical.csv", index=False)
print(s.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.4, 5.0))
ypos = np.arange(len(s))
colors = ["#0570b0" if m == "M4" else ("#d95f02" if m == "M3" else "#7f7f7f")
          for m in s.method]
ax.hlines(ypos, s.lo, s.hi, color=colors, lw=1.6, alpha=0.85)
ax.scatter(s.rho, ypos, color=colors, s=55, zorder=3, edgecolor="k", lw=0.4)
m4 = float(s[s.method == "M4"].rho.iloc[0])
m3 = float(s[s.method == "M3"].rho.iloc[0])
ax.axvline(0, color="k", lw=0.8, ls="--")
ax.axvline(m4, color="#0570b0", lw=0.8, ls=":", alpha=0.7)
ax.axvline(m3, color="#d95f02", lw=0.8, ls=":", alpha=0.7)
ax.set_yticks(ypos)
ax.set_yticklabels(s.method)
ax.set_xlabel("Clinical rho (mean of both hemispheres), bootstrap 95% CI")
ax.set_title("All twelve algorithms overlap: the ceiling cannot be distinguished at n = 19")
ax.grid(alpha=0.22, axis="x", lw=0.4)
fig.tight_layout()
fig.savefig(ROOT / "_audit" / "figs" / "fig_algo_forest.png", dpi=300)
print("figure written")
