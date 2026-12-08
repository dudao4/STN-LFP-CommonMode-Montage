# -*- coding: utf-8 -*-
"""Exhaustive paired-test matrix over the cached feature table.

Comparisons (all paired across 19 patients):
  M1 vs M4 (centre-matched, 4 pairs)      -- monopolar vs hardware bipolar
  M2 vs M4 (centre-matched, 4 pairs)      -- +ECG vs hardware bipolar
  M3 vs M4 (all 8 pairs, same geometry)   -- pseudo vs hardware bipolar (D4 core)
  M1 vs M3 (centre-matched, 4 pairs)      -- what subtraction changes
  M2 vs M3 (centre-matched, 4 pairs)
  M1 vs M2 (all 8 channels)               -- what ECG removal changes
States: OFF, ON, d = OFF - ON (per patient).
FDR-BH applied within each (comparison x state) family.
"""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
from lfp_analysis.statistics import wilcox_pair, fdr_bh

CSV = Path(r"./project_root\_audit\features_long.csv")
df = pd.read_csv(CSV)
feats = sorted(df["feature"].unique())
patients = sorted(df["patient"].unique())

# value lookup
val = {}
for r in df.itertuples(index=False):
    val[(r.patient, r.state, r.method, r.channel, r.feature)] = r.value


def vec(method, state, chans, feat):
    """Mean over chans, per patient, in patient order."""
    out = np.full(len(patients), np.nan)
    for i, p in enumerate(patients):
        vs = [val.get((p, state, method, c, feat), np.nan) for c in chans]
        vs = [v for v in vs if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if vs:
            out[i] = float(np.mean(vs))
    return out


CENTER = [("1+3-", [0], [1]), ("2+4-", [1], [2]),
          ("5+7-", [4], [5]), ("6+8-", [5], [6])]
ALL8 = [(lab, [i], [i]) for i, lab in enumerate(
    ["1+3-", "2+4-", "3+2-", "4+1-", "5+7-", "6+8-", "7+6-", "8+5-"])]
CH8 = [(f"C{i+1}", [i], [i]) for i in range(8)]

COMPARISONS = [
    ("M1_vs_M4", "M1", "M4", CENTER),
    ("M2_vs_M4", "M2", "M4", CENTER),
    ("M3_vs_M4", "M3", "M4", ALL8),
    ("M1_vs_M3", "M1", "M3", CENTER),
    ("M2_vs_M3", "M2", "M3", CENTER),
    ("M1_vs_M2", "M1", "M2", CH8),
]

rows = []
for cname, mA, mB, pairs in COMPARISONS:
    for state in ["off", "on", "delta"]:
        fam = []
        for lab, chA, chB in pairs:
            for feat in feats:
                if state == "delta":
                    x = vec(mA, "off", chA, feat) - vec(mA, "on", chA, feat)
                    y = vec(mB, "off", chB, feat) - vec(mB, "on", chB, feat)
                else:
                    x = vec(mA, state, chA, feat)
                    y = vec(mB, state, chB, feat)
                p, es, direction = wilcox_pair(x, y, mA, mB)
                rec = dict(comparison=cname, pair=lab, feature=feat, state=state,
                           n=int(np.sum(~np.isnan(x) & ~np.isnan(y))),
                           mean_a=float(np.nanmean(x)), mean_b=float(np.nanmean(y)),
                           p_raw=p, es=es, direction=direction)
                fam.append(rec)
        ps = np.array([r["p_raw"] for r in fam], dtype=float)
        _, _, adj = fdr_bh(ps)
        for r, a in zip(fam, adj):
            r["p_fdr"] = float(a) if not np.isnan(a) else np.nan
            r["sig_raw"] = int(r["p_raw"] < 0.05) if not np.isnan(r["p_raw"]) else 0
            r["sig_fdr"] = int(r["p_fdr"] < 0.05) if not np.isnan(r["p_fdr"]) else 0
        rows.extend(fam)

out = pd.DataFrame(rows)
outp = Path(r"./project_root\_audit\tests_all.csv")
out.to_csv(outp, index=False)

print(f"wrote {outp} rows={len(out)}")
print()
print("=== positive counts (raw / FDR) by comparison x state ===")
g = out.groupby(["comparison", "state"]).agg(
    n_tests=("p_raw", "size"),
    raw=("sig_raw", "sum"),
    fdr=("sig_fdr", "sum"))
print(g.to_string())
print()
print("=== biggest effects, FDR-significant only ===")
sig = out[out.sig_fdr == 1].copy()
sig["abs_es"] = sig["es"].abs()
print(sig.sort_values("abs_es", ascending=False).head(25)[
    ["comparison", "pair", "feature", "state", "p_raw", "p_fdr", "es", "direction", "sig_fdr"]
].to_string(index=False))
print()
print("total FDR-sig:", int(out.sig_fdr.sum()), "of", len(out))
