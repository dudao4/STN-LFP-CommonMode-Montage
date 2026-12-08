# -*- coding: utf-8 -*-
"""Unified scoring of twelve monopolar-to-bipolar algorithms on one grid.

Returns, for every method: spectral agreement with M4 (homogeneous log10 band
powers and channel-wise z-scored 6-feature vector) and clinical rho.
Produces the comparison figure at 300 dpi.
"""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.signal import stft, istft, welch, filtfilt

from lfp_analysis import config
from lfp_analysis.io_utils import _load_signal, get_patient_id

ROOT = Path(r"./project_root")
PAIRS = [(2, 0), (3, 1), (1, 2), (0, 3), (6, 4), (7, 5), (5, 6), (4, 7)]
FS = config.SRATE
NFFT = 512
QS = np.linspace(0.001, 0.999, 400)
_b_hp, _a_hp = config.design_hp_filter()

clin = pd.read_csv(ROOT / "_bradykinesia_clinical_data.csv")
CLIN = {r.pinyin: (r.L_brady_improve_rate, r.R_brady_improve_rate)
        for r in clin.itertuples(index=False)}


def feats_psd(f, p):
    d = f[1] - f[0]
    out = {n: float(np.log10(max(np.sum(p[(f >= lo) & (f <= hi)]) * d, 1e-30)))
           for n, (lo, hi) in config.BANDS.items()}
    m = (f >= 2) & (f <= 45) & (p > 0)
    out["slope"] = float(np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0]) if m.sum() > 3 else np.nan
    b = np.sum(p[(f >= 13) & (f <= 30)]) * d
    t = np.sum(p[(f >= 2) & (f <= 100)]) * d
    out["rel_beta"] = b / t if t > 0 else np.nan
    out["_beta_psd"] = float(b)
    return out


def feats(sig):
    sig_f = filtfilt(_b_hp, _a_hp, sig)
    f, p = welch(sig_f, fs=FS, nperseg=config.WIN_LEN, noverlap=config.OVERLAP, nfft=NFFT)
    return feats_psd(f, p)


def qmap_fast(y, ref):
    return np.interp(y, np.percentile(y, QS * 100), np.percentile(ref, QS * 100))


def fcal_sig(a, b, nperseg=None, noverlap=None):
    if nperseg is None:
        nperseg = config.WIN_LEN
    if noverlap is None:
        noverlap = int(nperseg * 0.5)
    f, t, A = stft(a, fs=FS, nperseg=nperseg, noverlap=noverlap)
    _, _, B = stft(b, fs=FS, nperseg=nperseg, noverlap=noverlap)
    num = np.sum(A * np.conj(B), axis=1, keepdims=True)
    den = np.sum(np.abs(B) ** 2, axis=1, keepdims=True)
    H = num / np.maximum(den, 1e-30)
    Y = A - H * B
    _, y = istft(Y, fs=FS, nperseg=nperseg, noverlap=noverlap)
    return y[:len(a)]


def stfth_sig(a, b):
    """Time-varying short-time transfer-function adaptive canceller over 50%-overlapping 10 s blocks."""
    L = len(a)
    block = int(10 * FS)  # 2500 samples (10 s at 250 Hz)
    hop = block // 2      # 1250 samples (50% overlap)
    if L <= block:
        return fcal_sig(a, b, nperseg=256, noverlap=128)
    win = np.hanning(block)
    acc = np.zeros(L, dtype=float)
    w_sum = np.zeros(L, dtype=float)
    starts = list(range(0, L - block + 1, hop))
    if starts[-1] + block < L:
        starts.append(L - block)
    first_y, last_y = None, None
    for idx_s, s in enumerate(starts):
        seg_y = fcal_sig(a[s:s + block], b[s:s + block], nperseg=256, noverlap=128)
        if idx_s == 0:
            first_y = seg_y
        last_y = seg_y
        acc[s:s + block] += win * seg_y
        w_sum[s:s + block] += win
    out = a - b
    if first_y is not None:
        out[0] = first_y[0]
    if last_y is not None:
        out[-1] = last_y[-1]
    mask = w_sum > 1e-12
    out[mask] = acc[mask] / w_sum[mask]
    return out


def opt_hemi_signals(X):
    """Anatomically aligned LCMV zero-sum spatial filters (norm sqrt(2)) per pair."""
    out = np.zeros((8, X.shape[1]), dtype=float)
    P0 = np.eye(4) - np.ones((4, 4)) / 4.0
    for pi, (a, b) in enumerate(PAIRS):
        base = 0 if a < 4 else 4
        Xh = X[base:base + 4]
        Xc = Xh - Xh.mean(axis=1, keepdims=True)
        C = np.cov(Xc)
        reg = 1e-3 * (np.trace(C) / 4.0 + 1e-12)
        C_inv = np.linalg.inv(P0 @ C @ P0 + reg * np.eye(4))
        d = np.zeros(4)
        d[a - base] = 1.0
        d[b - base] = -1.0
        w = P0 @ C_inv @ d
        # Scale to Euclidean norm sqrt(2) matching bipolar subtraction (1, -1)
        wnorm = np.linalg.norm(w)
        if wnorm > 1e-12:
            w = w * (np.sqrt(2.0) / wnorm)
        else:
            w = d
        if np.dot(w, d) < 0:
            w = -w
        out[pi] = w @ Xh
    return out


rows = []
for state, dm, d2, db in [
        ("off", config.DIR_MONO_OFF, ROOT / "单极分析213/off/Processed_Step1_AutoCleaned", config.DIR_BIP_OFF),
        ("on",  config.DIR_MONO_ON,  ROOT / "单极分析213/on/Processed_Step1_AutoCleaned",  config.DIR_BIP_ON)]:
    mono = {get_patient_id(p.name): p for p in Path(dm).glob("*.mat")}
    m2 = {get_patient_id(p.name): p for p in Path(d2).glob("*.mat")}
    bip = {get_patient_id(p.name): p for p in Path(db).glob("*.mat")}
    common = sorted(set(mono) & set(m2) & set(bip))
    print(f"[{state}] n={len(common)}", flush=True)
    for pid in common:
        X = _load_signal(mono[pid])[:8, :]
        X2 = _load_signal(m2[pid])[:8, :]
        B = _load_signal(bip[pid])[:8, :]
        n = min(X.shape[1], X2.shape[1], B.shape[1])
        X, X2, B = X[:, :n], X2[:, :n], B[:, :n]
        g = np.std(X, axis=1); g = g / np.median(g)
        Xc = X - X.mean(axis=1, keepdims=True)
        W = np.linalg.eigh(np.cov(Xc))[1][:, ::-1]
        cm = W[:, 0] @ Xc
        w = 1.0 / (1.0 + np.exp(-(np.abs(cm) - 2 * np.std(cm)) / (0.5 * np.std(cm) + 1e-12)))
        gg = w * cm - (w * cm).mean()
        # multi-reference
        Xr = np.empty_like(X)
        for i in range(8):
            idx = [j for j in range(8) if j != i]
            A_ = X[idx].T
            coef, *_ = np.linalg.lstsq(A_, X[i], rcond=None)
            Xr[i] = X[i] - A_ @ coef

        # Within-hemisphere 1D Laplacian (no cross-hemisphere leakage between ch 3 and ch 4)
        lap = np.empty_like(X)
        for base in (0, 4):
            lap[base + 0] = X[base + 0] - X[base + 1]
            lap[base + 1] = X[base + 1] - 0.5 * (X[base + 0] + X[base + 2])
            lap[base + 2] = X[base + 2] - 0.5 * (X[base + 1] + X[base + 3])
            lap[base + 3] = X[base + 3] - X[base + 2]

        pca = (np.eye(8) - np.outer(W[:, 0], W[:, 0])) @ Xc
        X_opt = opt_hemi_signals(X)
        X_car = X - X.mean(axis=0, keepdims=True)

        for pi, (a, b) in enumerate(PAIRS):
            m3 = X[a] - X[b]
            res = m3 - m3.mean()
            cand = {
                "M3": m3,
                "CAL": X[a] / g[a] - X[b] / g[b],
                "CAR": X_car[a] - X_car[b],
                "LAP": lap[a] - lap[b],
                "OPT": X_opt[pi],
                "M2sub": X2[a] - X2[b],
                "MREF": Xr[a] - Xr[b],
                "QMAP": qmap_fast(m3, B[pi]),
                "PCA1": pca[a] - pca[b],
                "AGATE": res - (np.dot(res, gg) / max(np.dot(gg, gg), 1e-30)) * gg,
                "FCAL": fcal_sig(X[a], X[b], nperseg=config.WIN_LEN, noverlap=int(config.WIN_LEN * 0.5)),
                "STFTH": stfth_sig(X[a], X[b]),
            }

            for name, val in cand.items():
                ft = feats(val)
                ft.update(dict(patient=pid, state=state, method=name, channel=pi))
                rows.append(ft)
            ft = feats(B[pi]); ft.update(dict(patient=pid, state=state, method="M4", channel=pi))
            rows.append(ft)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "_audit" / "algo_matrix.csv", index=False)
cols_band = list(config.BANDS)  # ["Theta", "Alpha", "Beta", "Gamma"] (32 homogeneous log10 uV^2 values)
cols_all6 = list(config.BANDS) + ["slope", "rel_beta"]

methods = sorted(df.method.unique())
patients = sorted(df.patient.unique())
summary = []
for name in methods:
    agree_all, agree_off, agree_on, agree_z = [], [], [], []
    for state, bucket in [("off", agree_off), ("on", agree_on)]:
        for pid in patients:
            sub4 = df[(df.state == state) & (df.patient == pid) & (df.method == "M4")].sort_values("channel")
            subc = df[(df.state == state) & (df.patient == pid) & (df.method == name)].sort_values("channel")
            if len(sub4) != 8 or len(subc) != 8:
                continue
            b4 = sub4[cols_band].values.ravel()
            c = subc[cols_band].values.ravel()
            if np.std(b4) > 0 and np.std(c) > 0:
                r_val = float(np.corrcoef(b4, c)[0, 1])
                agree_all.append(r_val)
                bucket.append(r_val)

            m4_6 = sub4[cols_all6].values
            mc_6 = subc[cols_all6].values
            sd4 = m4_6.std(axis=0)
            sdc = mc_6.std(axis=0)
            valid = (sd4 > 1e-12) & (sdc > 1e-12) & np.all(np.isfinite(m4_6), axis=0) & np.all(np.isfinite(mc_6), axis=0)
            if np.sum(valid) >= 2:
                z4 = ((m4_6[:, valid] - m4_6[:, valid].mean(axis=0)) / sd4[valid]).ravel()
                zc = ((mc_6[:, valid] - mc_6[:, valid].mean(axis=0)) / sdc[valid]).ravel()
                if np.std(z4) > 0 and np.std(zc) > 0:
                    agree_z.append(float(np.corrcoef(z4, zc)[0, 1]))

    lut = {(r.patient, r.state, r.channel): r.rel_beta
           for r in df[df.method == name].itertuples(index=False)}
    rhos = []
    for chs, key in [(range(4), 0), (range(4, 8), 1)]:
        xs, ys = [], []
        for pid in patients:
            off = np.nanmean([lut.get((pid, "off", c), np.nan) for c in chs])
            on = np.nanmean([lut.get((pid, "on", c), np.nan) for c in chs])
            if not np.isfinite(off) or not np.isfinite(on) or pid not in CLIN:
                continue
            xs.append(off - on); ys.append(CLIN[pid][key])
        if len(xs) > 5:
            rhos.append(spearmanr(xs, ys)[0])
    summary.append(dict(
        method=name,
        spectral_r=float(np.median(agree_all)) if agree_all else np.nan,
        spectral_r_off=float(np.median(agree_off)) if agree_off else np.nan,
        spectral_r_on=float(np.median(agree_on)) if agree_on else np.nan,
        spectral_r_z=float(np.median(agree_z)) if agree_z else np.nan,
        clinical_rho=float(np.mean(rhos)) if rhos else np.nan,
    ))

s = pd.DataFrame(summary).sort_values("clinical_rho")
s.to_csv(ROOT / "_audit" / "algo_matrix_summary.csv", index=False)
print()
print(s.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.2, 5.2))
base = s[s.method == "M4"].iloc[0]
ax.axhline(base.clinical_rho, color="#0570b0", ls="--", lw=1, label="M4 hardware")
ax.axvline(base.spectral_r, color="#0570b0", ls=":", lw=0.8)
for _, r in s.iterrows():
    if r.method == "CAR":
        continue  # algebraically identical to M3 under paired subtraction; annotated jointly as M3 / CAR
    c = "#d95f02" if r.method == "M3" else ("#0570b0" if r.method == "M4" else "#666")
    ms = 90 if r.method in ("M3", "M4") else 40
    ax.scatter(r.spectral_r, r.clinical_rho, s=ms, color=c, zorder=3, edgecolor="k", lw=0.4)
    lab = "M3 / CAR" if r.method == "M3" else r.method
    xy_off = (-38, -11) if r.method == "QMAP" else ((4, 5) if r.method == "M3" else (4, 3))
    ax.annotate(lab, (r.spectral_r, r.clinical_rho), fontsize=7.5,
                xytext=xy_off, textcoords="offset points")
ax.set_xlabel("Spectral agreement with M4 (Pearson r of log10 band powers)")
ax.set_ylabel("Clinical rho (mean of both hemispheres)")
ax.set_title("Twelve conversion algorithms: none reaches the hardware ceiling")
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout()
fig.savefig(ROOT / "_audit" / "figs" / "fig_algo_matrix.png", dpi=300)
print("figure written")
