# -*- coding: utf-8 -*-
"""Proper pairwise comparison: bootstrap the DIFFERENCE in clinical rho using a single
shared B=5000 patient-index matrix across all methods."""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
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

Y_hemi = np.array([[CLIN[p][0], CLIN[p][1]] for p in patients], dtype=float)


def _hemi_arrays(method):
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


boot = {}
for m in methods:
    x = _hemi_arrays(m)
    boot_rhos = []
    for h in (0, 1):
        xh = x[:, h]
        yh = Y_hemi[:, h]
        ok = np.isfinite(xh) & np.isfinite(yh)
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
    boot[m] = np.nanmean(np.vstack(boot_rhos), axis=0)

print("=== every method vs M3: paired bootstrap of the difference (B=5000) ===")
base = boot["M3"]
rows = []
for m in methods:
    if m == "M3":
        continue
    d = boot[m] - base
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p_better = float(np.mean(d < 0))
    rows.append(dict(vs_M3=m, mean_diff=float(np.mean(d)), lo=float(lo), hi=float(hi),
                     P_better=p_better, resolvable=bool(lo > 0 or hi < 0)))
r = pd.DataFrame(rows).sort_values("mean_diff")
print(r.round(4).to_string(index=False))

print()
print(f"=== how many pairs of all {len(methods)} methods are resolvable? ===")
tot = 0
res = 0
detail = []
for i, a in enumerate(methods):
    for b in methods[i + 1:]:
        d = boot[a] - boot[b]
        d = d[np.isfinite(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        tot += 1
        sig = (lo > 0) or (hi < 0)
        res += int(sig)
        if sig:
            detail.append((a, b, float(np.mean(d)), lo, hi))
print(f"resolvable: {res} of {tot} pairs")
for a, b, m_, lo, hi in detail:
    print(f"  {a} vs {b}: {m_:+.3f} [{lo:+.3f}, {hi:+.3f}]")

r.to_csv(ROOT / "_audit" / "paired_vs_m3.csv", index=False)
