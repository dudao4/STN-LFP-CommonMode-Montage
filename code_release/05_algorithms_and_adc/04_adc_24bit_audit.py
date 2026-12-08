# -*- coding: utf-8 -*-
"""Raw pre-filter 24-bit DATA_ori hardware quantisation & rail audit + preprocessed beta LSB spread.

Evaluates two physical mechanisms across M1 (monopolar) and M4 (hardware bipolar)
for all 19 common patients x 8 channels in DBS OFF and DBS ON states:
  (a) amplifier rail/winsorising threshold exceedance (|DATA_ori| >= 5000 uV) on raw pre-filter signals;
  (b) ADC resolution (LSB step size from raw pre-filter DATA_ori) and neural beta amplitude in LSBs.
"""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt

from lfp_analysis.io_utils import _load_signal, get_patient_id

ROOT = Path(r"./project_root")
_b, _a = butter(4, [13 / 125, 30 / 125], btype="band")


def _extract_raw_data_and_srate(raw_path: Path):
    mat = sio.loadmat(str(raw_path))
    cell = mat["data"]
    raw_sig = np.asarray(cell[0, 0], dtype=np.float64)
    # In raw .mat files, cell[0, 2] stores numeric sampling rate (220-520 Hz);
    # fallback to scanning numeric scalar cells if layout varies.
    raw_srate = np.nan
    for idx in (2, 4):
        if idx < cell.shape[1]:
            try:
                val = float(np.squeeze(cell[0, idx]))
                if np.isfinite(val) and 50.0 <= val <= 5000.0:
                    raw_srate = val
                    break
            except (TypeError, ValueError):
                continue
    return raw_sig, raw_srate


rows = []
for state in ["off", "on"]:
    raw_mono_dir = ROOT / "单极分析" / state
    raw_bip_dir = ROOT / "双极分析" / state
    clean_mono_dir = raw_mono_dir / "Processed_Step1_AutoCleaned"
    clean_bip_dir = raw_bip_dir / "Processed_Step1_AutoCleaned"

    raw_mono = {get_patient_id(p.name): p for p in raw_mono_dir.glob("*.mat")}
    raw_bip = {get_patient_id(p.name): p for p in raw_bip_dir.glob("*.mat")}
    clean_mono = {get_patient_id(p.name): p for p in clean_mono_dir.glob("*.mat")}
    clean_bip = {get_patient_id(p.name): p for p in clean_bip_dir.glob("*.mat")}

    common = sorted(set(raw_mono) & set(raw_bip) & set(clean_mono) & set(clean_bip))
    print(f"[{state}] common patients n={len(common)}", flush=True)

    for pid in common:
        for kind, r_path, c_path in [
            ("M1", raw_mono[pid], clean_mono[pid]),
            ("M4", raw_bip[pid], clean_bip[pid]),
        ]:
            raw_sig, raw_srate = _extract_raw_data_and_srate(r_path)
            clean_sig = np.asarray(_load_signal(c_path), dtype=np.float64)
            for ch in range(8):
                v = raw_sig[ch][np.isfinite(raw_sig[ch])].astype(np.float64, copy=False)
                uniq = np.unique(v)
                steps = np.diff(uniq)
                pos_steps = steps[steps > 1e-4]
                lsb_uv = float(np.percentile(pos_steps, 5)) if len(pos_steps) else np.nan
                p99_uv = float(np.percentile(np.abs(v), 99))
                max_abs_uv = float(np.max(np.abs(v)))
                frac_over_5000uv = float(np.mean(np.abs(v) >= 5000.0))

                cx = clean_sig[ch]
                if np.any(~np.isfinite(cx)):
                    idx_f = np.isfinite(cx)
                    cx = np.interp(np.arange(len(cx)), np.flatnonzero(idx_f), cx[idx_f])
                beta_amp_uv = float(np.median(np.abs(filtfilt(_b, _a, cx))))
                beta_amp_in_lsb = float(beta_amp_uv / lsb_uv) if (lsb_uv and np.isfinite(lsb_uv)) else np.nan

                rows.append(dict(
                    patient=pid,
                    state=state,
                    kind=kind,
                    ch=ch,
                    raw_srate=raw_srate,
                    n_samples=int(len(v)),
                    n_unique=int(len(uniq)),
                    lsb_uv=lsb_uv,
                    p99_uv=p99_uv,
                    max_abs_uv=max_abs_uv,
                    frac_over_5000uv=frac_over_5000uv,
                    beta_amp_uv=beta_amp_uv,
                    beta_amp_in_lsb=beta_amp_in_lsb,
                ))

df = pd.DataFrame(rows)
df.to_csv(ROOT / "_audit" / "quantisation.csv", index=False)

pat_med = df.groupby(["patient", "state", "kind"]).median(numeric_only=True)
grp_med = pat_med.groupby(["state", "kind"]).median(numeric_only=True)
pat_mean_frac = df.groupby(["patient", "state", "kind"])["frac_over_5000uv"].mean()

summary_rows = []
for state in ["off", "on"]:
    for kind in ["M1", "M4"]:
        sub_df = df[(df.state == state) & (df.kind == kind)]
        sub_pm = pat_med.loc[(slice(None), state, kind), :]
        summary_rows.append(dict(
            state=state,
            kind=kind,
            lsb_nv_med=float(sub_pm["lsb_uv"].median() * 1000.0),
            p99_uv_med=float(sub_pm["p99_uv"].median()),
            max_abs_uv_med=float(sub_pm["max_abs_uv"].median()),
            frac_over_5000uv_mean=float(pat_mean_frac.loc[(slice(None), state, kind)].mean()),
            frac_over_5000uv_max=float(sub_df["frac_over_5000uv"].max()),
            beta_amp_uv_med=float(sub_pm["beta_amp_uv"].median()),
            beta_amp_in_lsb_med=float(sub_pm["beta_amp_in_lsb"].median()),
        ))

sum_df = pd.DataFrame(summary_rows)
sum_df.to_csv(ROOT / "_audit" / "quantisation_summary.csv", index=False)

print("=== Patient-first aggregated medians (n=19 patients per cell) ===")
print(grp_med[["raw_srate", "n_samples", "n_unique", "lsb_uv", "p99_uv",
               "max_abs_uv", "frac_over_5000uv", "beta_amp_uv", "beta_amp_in_lsb"]]
      .round(6).to_string())
print()
print("=== quantisation_summary.csv ===")
print(sum_df.round(6).to_string(index=False))
