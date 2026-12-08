# -*- coding: utf-8 -*-
"""Assemble deduplicated N=19 mechanism test family (50 unique tests) with BH-FDR:
  - 32 CMRR tests vs 0 dB (2 states x 4 centre-matched pairs x 4 bands)
  -  2 Beta coherence overall M1 vs M4 tests (2 states, BH-FDR across states)
  - 16 Beta-burst & 1/f fit R2 tests (12 burst + 4 R2, zero duplicate slope tests)
"""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
from lfp_analysis.statistics import fdr_bh, wilcox_pair

AUDIT = Path(r"./project_root\_audit")

cmrr_tests = pd.read_csv(AUDIT / "cmrr_tests.csv")
cmrr_band = pd.read_csv(AUDIT / "cmrr_band.csv")
coh_tests = pd.read_csv(AUDIT / "coherence_tests.csv")
burst_r2 = pd.read_csv(AUDIT / "burst_r2_tests.csv")
tests_all = pd.read_csv(AUDIT / "tests_all.csv")

mech_rows = []

# 1. CMRR vs 0 dB (32 tests)
for r in cmrr_tests.itertuples(index=False):
    sub = cmrr_band[
        (cmrr_band.state == r.state)
        & (cmrr_band.pair == r.pair)
        & (cmrr_band.band == r.band)
    ]["cmrr_db"].dropna().to_numpy(dtype=float)
    _, es, _ = wilcox_pair(sub, np.zeros_like(sub), "M1", "M4")
    mech_rows.append(dict(
        family="cmrr",
        test_id=f"cmrr_{r.pair}_{r.band}",
        state=r.state,
        contrast="M1_vs_M4",
        n=int(r.n),
        stat_a=float(r.median_cmrr_db),
        stat_b=0.0,
        es=float(es),
        p_raw=float(r.p_raw),
        p_fdr=float(r.p_fdr),
        sig_fdr=int(r.sig_fdr),
    ))

# 2. Beta coherence overall M1 vs M4 (2 tests, BH-FDR across the 2 states)
coh_primary = coh_tests[coh_tests.contrast == "M1_vs_M4"].copy()
_, _, coh_adj = fdr_bh(coh_primary["p_raw"].to_numpy(dtype=float))
for r, adj_p in zip(coh_primary.itertuples(index=False), coh_adj):
    mech_rows.append(dict(
        family="coherence",
        test_id="beta_coherence",
        state=r.state,
        contrast=r.contrast,
        n=int(r.n),
        stat_a=float(r.med_a),
        stat_b=float(r.med_b),
        es=float(r.es),
        p_raw=float(r.p_raw),
        p_fdr=float(adj_p),
        sig_fdr=int(adj_p < 0.05),
    ))

# 3. 1/f fit R2 (4 tests) + Beta bursts (12 tests) = 16 tests
for r in burst_r2.itertuples(index=False):
    mech_rows.append(dict(
        family=r.family,
        test_id=r.metric,
        state=r.state,
        contrast=r.contrast,
        n=int(r.n),
        stat_a=float(r.med_a),
        stat_b=float(r.med_b),
        es=float(r.es),
        p_raw=float(r.p_raw),
        p_fdr=float(r.p_fdr),
        sig_fdr=int(r.sig_fdr),
    ))

cols = ["family", "test_id", "state", "contrast", "n",
        "stat_a", "stat_b", "es", "p_raw", "p_fdr", "sig_fdr"]
mf = pd.DataFrame(mech_rows)[cols]
out_path = AUDIT / "mechanism_tests_fdr.csv"
mf.to_csv(out_path, index=False)

n_mech = len(mf)
n_mech_sig = int(mf.sig_fdr.sum())
n_primary = len(tests_all)
n_primary_sig = int(tests_all.sig_fdr.sum())
grand_total = n_primary + n_mech
grand_sig = n_primary_sig + n_mech_sig

print(f"wrote {out_path} rows={n_mech}")
print()
print("=== Mechanism tests by family x contrast ===")
print(mf.groupby(["family", "contrast"]).agg(
    n_tests=("p_raw", "size"),
    n_sig_fdr=("sig_fdr", "sum"),
).to_string())
print()
print(f"Total mechanism tests: {n_mech} (all n=19: {bool((mf.n == 19).all())}), FDR-significant: {n_mech_sig}/{n_mech}")
print(f"Primary matrix tests (tests_all.csv): {n_primary}, FDR-significant: {n_primary_sig}/{n_primary}")
print(f"Combined grand total unique tests: {n_primary} + {n_mech} = {grand_total}, combined FDR-significant: {grand_sig}/{grand_total}")
