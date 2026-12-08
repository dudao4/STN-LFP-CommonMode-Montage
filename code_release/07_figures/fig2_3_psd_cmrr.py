# -*- coding: utf-8 -*-
"""Cache PSD curves (channel-level and patient-level median/IQR) and repeated-measures M3-vs-M4 Bland-Altman."""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
from scipy.signal import welch, filtfilt

from lfp_analysis import config
from lfp_analysis.io_utils import _load_signal, get_patient_id

ROOT = Path(r"./project_root")
DIRS = {
    ("M1", "off"): config.DIR_MONO_OFF, ("M1", "on"): config.DIR_MONO_ON,
    ("M2", "off"): ROOT / "单极分析213" / "off" / "Processed_Step1_AutoCleaned",
    ("M2", "on"): ROOT / "单极分析213" / "on" / "Processed_Step1_AutoCleaned",
    ("M4", "off"): config.DIR_BIP_OFF, ("M4", "on"): config.DIR_BIP_ON,
}
PSEUDO = [(2, 0), (3, 1), (1, 2), (0, 3), (6, 4), (7, 5), (5, 6), (4, 7)]
_b, _a = config.design_hp_filter()
NFFT = 2 ** int(np.ceil(np.log2(config.WIN_LEN)))


def mean_psd(sig):
    valid = ~np.isnan(sig)
    dm = np.diff(np.concatenate([[0], valid.astype(int), [0]]))
    st, en = np.where(dm == 1)[0], np.where(dm == -1)[0] - 1
    segs = []
    for s, e in zip(st, en):
        seg = sig[s:e + 1]
        if len(seg) >= config.WIN_LEN:
            segf = filtfilt(_b, _a, seg)
            _, p = welch(segf, fs=config.SRATE, nperseg=config.WIN_LEN,
                         noverlap=config.OVERLAP, nfft=NFFT)
            segs.append(p)
    if not segs:
        return None, None
    f = np.fft.rfftfreq(NFFT, 1.0 / config.SRATE)
    return f, np.mean(segs, axis=0)


store = {}   # (method, state, patient, channel) -> psd array on common f
for (method, state), d in DIRS.items():
    files = sorted(Path(d).glob("*.mat"))
    print(f"[{method}/{state}] {len(files)}", flush=True)
    for fp in files:
        pid = get_patient_id(fp.name)
        sig = _load_signal(fp)
        for ch in range(min(8, sig.shape[0])):
            f, p = mean_psd(sig[ch, :])
            if p is not None:
                store[(method, state, pid, ch)] = p
        if method == "M1":
            for pi, (a, b) in enumerate(PSEUDO):
                f, p = mean_psd(sig[a, :] - sig[b, :])
                if p is not None:
                    store[("M3", state, pid, pi)] = p

freq = np.fft.rfftfreq(NFFT, 1.0 / config.SRATE)
band = (freq >= 1) & (freq <= 45)
patients = sorted({k[2] for k in store})

# ---- 1a. Backward-compatible channel-level psd_curves.csv ----
rows = []
for method in ["M1", "M2", "M3", "M4"]:
    for state in ["off", "on"]:
        for ch in range(8):
            arr = [store[(method, state, p, ch)][band]
                   for p in patients if (method, state, p, ch) in store]
            if not arr:
                continue
            A = np.vstack(arr)
            mu, sem = A.mean(0), A.std(0, ddof=1) / np.sqrt(A.shape[0])
            for fv, m_, s_ in zip(freq[band], mu, sem):
                rows.append(dict(method=method, state=state, channel=ch,
                                 freq=float(fv), mean_psd=float(m_), sem_psd=float(s_),
                                 n=A.shape[0]))
pd.DataFrame(rows).to_csv(ROOT / "_audit" / "psd_curves.csv", index=False)
print("psd_curves rows:", len(rows))

# ---- 1b. Patient-level median & IQR psd_patient_curves.csv (N=19) ----
pat_rows = []
for method in ["M1", "M2", "M3", "M4"]:
    for state in ["off", "on"]:
        pat_psds = []
        for pid in patients:
            ch_list = [store[(method, state, pid, ch)][band]
                       for ch in range(8) if (method, state, pid, ch) in store]
            if len(ch_list) == 8:
                pat_psds.append(np.median(ch_list, axis=0))
        if not pat_psds:
            continue
        P = np.vstack(pat_psds)
        med_psd = np.median(P, axis=0)
        q25_psd = np.percentile(P, 25, axis=0)
        q75_psd = np.percentile(P, 75, axis=0)
        n_pat = P.shape[0]
        for fv, med_, q25_, q75_ in zip(freq[band], med_psd, q25_psd, q75_psd):
            pat_rows.append(dict(
                method=method,
                state=state,
                freq=float(fv),
                med_psd=float(med_),
                q25_psd=float(q25_),
                q75_psd=float(q75_),
                n_patients=int(n_pat),
            ))
pd.DataFrame(pat_rows).to_csv(ROOT / "_audit" / "psd_patient_curves.csv", index=False)
print("psd_patient_curves rows:", len(pat_rows))

# ---- 2. Bland-Altman: M3 vs M4 log beta power + repeated-measures variance components ----
bm = (freq >= 13) & (freq <= 30)
df_ = float(freq[1] - freq[0])
ba = []
for state in ["off", "on"]:
    for pid in patients:
        for ch in range(8):
            k3, k4 = ("M3", state, pid, ch), ("M4", state, pid, ch)
            if k3 in store and k4 in store:
                p3 = np.sum(store[k3][bm]) * df_
                p4 = np.sum(store[k4][bm]) * df_
                if p3 > 0 and p4 > 0:
                    l3, l4 = np.log10(p3), np.log10(p4)
                    ba.append(dict(patient=pid, state=state, pair=ch,
                                   mean=(l3 + l4) / 2, diff=l3 - l4))
badf = pd.DataFrame(ba)
badf.to_csv(ROOT / "_audit" / "bland_altman.csv", index=False)

ba_sum_rows = []
for state in ["off", "on"]:
    sub = badf[badf.state == state].copy()
    n_obs = int(len(sub))
    pat_means = sub.groupby("patient")["diff"].mean()
    n_pat = int(len(pat_means))
    k = 8
    mean_bias = float(sub["diff"].mean())
    sd_naive = float(sub["diff"].std(ddof=1))
    ms_b = float((k / (n_pat - 1)) * np.sum((pat_means.values - mean_bias) ** 2))
    resid = sub["diff"] - sub["patient"].map(pat_means)
    ms_w = float(np.sum(resid.values ** 2) / (n_pat * (k - 1)))
    sigma_w2 = ms_w
    sigma_b2 = max(0.0, (ms_b - ms_w) / float(k))
    sd_rm = float(np.sqrt(sigma_b2 + sigma_w2))
    loa_rm_lo = float(mean_bias - 1.96 * sd_rm)
    loa_rm_hi = float(mean_bias + 1.96 * sd_rm)
    ba_sum_rows.append(dict(
        state=state,
        n_obs=n_obs,
        n_patients=n_pat,
        mean_bias=mean_bias,
        sd_naive=sd_naive,
        sd_rm=sd_rm,
        loa_rm_lo=loa_rm_lo,
        loa_rm_hi=loa_rm_hi,
    ))
    print(f"[BA {state}] n_obs={n_obs} n_pat={n_pat} mean_bias={mean_bias:+.4f} "
          f"sd_naive={sd_naive:.4f} sd_rm={sd_rm:.4f} "
          f"LoA_rm=({loa_rm_lo:+.3f},{loa_rm_hi:+.3f})")

pd.DataFrame(ba_sum_rows).to_csv(ROOT / "_audit" / "bland_altman_summary.csv", index=False)
