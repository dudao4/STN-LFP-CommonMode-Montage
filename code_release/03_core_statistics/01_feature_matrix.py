# -*- coding: utf-8 -*-
"""Build a long-format feature table for M1/M2/M3/M4 x OFF/ON x 19 patients x 8 channels.

One PSD per channel, all spectral features derived from it. Cached to
_audit/features_long.csv so later test scripts never reload .mat again.
"""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
from lfp_analysis import config
from lfp_analysis.io_utils import _load_signal, get_patient_id
from lfp_analysis.spectral import _compute_psd
from lfp_analysis.temporal import extract_time_features

ROOT = config.PROJECT_ROOT
DIRS = {
    ("M1", "off"): config.DIR_MONO_OFF,
    ("M1", "on"):  config.DIR_MONO_ON,
    ("M2", "off"): ROOT / "单极分析213" / "off" / "Processed_Step1_AutoCleaned",
    ("M2", "on"):  ROOT / "单极分析213" / "on"  / "Processed_Step1_AutoCleaned",
    ("M4", "off"): config.DIR_BIP_OFF,
    ("M4", "on"):  config.DIR_BIP_ON,
}
# M3 pseudo-bipolar: (positive, negative) 0-based monopolar channels
PSEUDO = [(2, 0), (3, 1), (1, 2), (0, 3), (6, 4), (7, 5), (5, 6), (4, 7)]
PSEUDO_LABEL = ["1+3-", "2+4-", "3+2-", "4+1-", "5+7-", "6+8-", "7+6-", "8+5-"]


def spectral_feats(sig: np.ndarray) -> dict:
    out = {}
    f, psd = _compute_psd(sig)
    if f is None:
        return {k: np.nan for k in
                ["log_theta", "log_alpha", "log_beta", "log_gamma", "slope_1f",
                 "rel_beta", "total_power"]}
    df = f[1] - f[0]
    for name in config.BAND_NAMES:
        lo, hi = config.BANDS[name]
        p = np.sum(psd[(f >= lo) & (f <= hi)]) * df
        out["log_" + name.lower()] = np.log10(p) if p > 0 else np.nan
    lo, hi = config.FIT_RANGE
    m = (f >= lo) & (f <= hi)
    lf, lp = np.log10(f[m]), np.log10(psd[m])
    ok = np.isfinite(lp)
    out["slope_1f"] = np.polyfit(lf[ok], lp[ok], 1)[0] if ok.sum() >= 2 else np.nan
    beta_p = np.sum(psd[(f >= 13) & (f <= 30)]) * df
    tot_p = np.sum(psd[(f >= 2) & (f <= 100)]) * df
    out["total_power"] = np.log10(tot_p) if tot_p > 0 else np.nan
    out["rel_beta"] = beta_p / tot_p if tot_p > 0 else np.nan
    return out


rows = []
for (method, state), d in DIRS.items():
    files = sorted(Path(d).glob("*.mat"))
    print(f"[{method}/{state}] {len(files)} files", flush=True)
    for fp in files:
        pid = get_patient_id(fp.name)
        sig = _load_signal(fp)
        for ch in range(sig.shape[0]):
            s = sig[ch, :]
            feats = spectral_feats(s)
            feats.update(extract_time_features(s))
            for k, v in feats.items():
                rows.append((pid, state, method, ch, k, v))
        if method == "M1":
            for pi, (a, b) in enumerate(PSEUDO):
                s = sig[a, :] - sig[b, :]
                feats = spectral_feats(s)
                feats.update(extract_time_features(s))
                for k, v in feats.items():
                    rows.append((pid, state, "M3", pi, k, v))

df = pd.DataFrame(rows, columns=["patient", "state", "method", "channel", "feature", "value"])
out = Path(r"./project_root\_audit\features_long.csv")
df.to_csv(out, index=False)
print(f"wrote {out}  rows={len(df)}")
print(df.groupby(["method", "state"]).size())
