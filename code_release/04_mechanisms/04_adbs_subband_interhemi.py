# -*- coding: utf-8 -*-
"""Production extension script for five mechanism and translational dimensions:
  A) PC1-based right-hemisphere bad-contact screening (contact_screening.csv)
  B) Low-Beta (13-20 Hz) vs High-Beta (20-30 Hz) dissociation (beta_subbands.csv)
  C) Real-time 200-ms envelope aDBS threshold controller simulation (adbs_simulation.csv)
  D) Inter-hemispheric (Left STN vs Right STN) coherence across bands (interhemispheric_coherence.csv)
  E) Beta normalization & periodic beta robustness across 4 definitions (beta_norm_robustness.csv)
"""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert, welch, coherence
from scipy.stats import spearmanr

from lfp_analysis import config
from lfp_analysis.io_utils import _load_signal, get_patient_id
from lfp_analysis.spectral import _compute_psd

ROOT = Path(r"./project_root")
A = ROOT / "_audit"
PAIRS = [(2, 0), (3, 1), (1, 2), (0, 3), (6, 4), (7, 5), (5, 6), (4, 7)]
PAIR_CONTACTS = [(0, 2), (1, 3), (1, 2), (0, 3), (4, 6), (5, 7), (5, 6), (4, 7)]
FS = config.SRATE
NFFT = 512
_b_hp, _a_hp = config.design_hp_filter()
_b_beta, _a_beta = butter(4, [13 / 125.0, 30 / 125.0], btype="band")

clin = pd.read_csv(ROOT / "_bradykinesia_clinical_data.csv")
CLIN = {r.pinyin: (r.L_brady_improve_rate, r.R_brady_improve_rate)
        for r in clin.itertuples(index=False)}

data = {"off": {}, "on": {}}
for state, dm, d2, db in [
    ("off", config.DIR_MONO_OFF, ROOT / "单极分析213/off/Processed_Step1_AutoCleaned", config.DIR_BIP_OFF),
    ("on",  config.DIR_MONO_ON,  ROOT / "单极分析213/on/Processed_Step1_AutoCleaned",  config.DIR_BIP_ON),
]:
    mono = {get_patient_id(p.name): p for p in Path(dm).glob("*.mat")}
    m2 = {get_patient_id(p.name): p for p in Path(d2).glob("*.mat")}
    bip = {get_patient_id(p.name): p for p in Path(db).glob("*.mat")}
    for pid in sorted(set(mono) & set(m2) & set(bip)):
        X1_full = _load_signal(mono[pid])[:8, :]
        X2_full = _load_signal(m2[pid])[:8, :]
        B4_full = _load_signal(bip[pid])[:8, :]
        M3_full = np.array([X1_full[a] - X1_full[b] for a, b in PAIRS])
        n = min(X1_full.shape[1], X2_full.shape[1], B4_full.shape[1])
        X1, X2, B4 = X1_full[:, :n], X2_full[:, :n], B4_full[:, :n]
        M3 = np.array([X1[a] - X1[b] for a, b in PAIRS])
        X1f = np.array([filtfilt(_b_hp, _a_hp, c) for c in X1])
        X2f = np.array([filtfilt(_b_hp, _a_hp, c) for c in X2])
        M3f = np.array([filtfilt(_b_hp, _a_hp, c) for c in M3])
        B4f = np.array([filtfilt(_b_hp, _a_hp, c) for c in B4])
        data[state][pid] = {"M1": X1f, "M2": X2f, "M3": M3f, "M4": B4f,
                            "M1_raw": X1, "M2_raw": X2, "M3_raw": M3, "M4_raw": B4,
                            "M1_full": X1_full, "M2_full": X2_full, "M3_full": M3_full, "M4_full": B4_full}

patients = sorted(data["off"].keys())


def get_rel_power(sig, lo=13, hi=30):
    f, p = _compute_psd(sig)
    if f is None:
        return np.nan
    d = f[1] - f[0]
    return float(np.sum(p[(f >= lo) & (f <= hi)]) * d / max(np.sum(p[(f >= 2) & (f <= 100)]) * d, 1e-30))


# ---------------- A. Contact Screening ----------------
anom_contact = {}
for pid in patients:
    X = data["off"][pid]["M1_raw"]
    Xc = X - X.mean(axis=1, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    load = np.abs(U[:, 0]) * S[0]
    load = load / load.sum()
    anom_contact[pid] = int(np.argmin(load[:4]))

scr_rows = []
for pid in patients:
    ac = anom_contact[pid]
    for bip_ch, mono_ch, involved in [(0, 1, (0, 2)), (1, 2, (1, 3)), (4, 5, (4, 6)), (5, 6, (5, 7))]:
        fm, pm = welch(data["off"][pid]["M1"][mono_ch], fs=FS, nperseg=config.WIN_LEN, noverlap=config.OVERLAP, nfft=NFFT)
        fb, pb = welch(data["off"][pid]["M4"][bip_ch], fs=FS, nperseg=config.WIN_LEN, noverlap=config.OVERLAP, nfft=NFFT)
        tag = "L_hemi" if bip_ch >= 4 else ("R_affected" if ac in involved else "R_clean")
        for bname, (lo, hi) in [("Alpha", (8, 12)), ("Beta", (13, 30)), ("Broad_2_45", (2, 45))]:
            m = (fm >= lo) & (fm <= hi)
            c_db = 10 * np.log10(np.sum(pm[m]) / np.sum(pb[m]))
            scr_rows.append(dict(patient=pid, metric="cmrr_db", band=bname, category=tag,
                                 method="M1_vs_M4", value=float(c_db)))

    for meth in ["M3", "M4"]:
        for mode, chs in [
            ("All_4_R_pairs", [0, 1, 2, 3]),
            ("Clean_R_pairs_only", [c for c in range(4) if ac not in PAIR_CONTACTS[c]]),
            ("Affected_R_pairs_only", [c for c in range(4) if ac in PAIR_CONTACTS[c]]),
        ]:
            off_v = np.mean([get_rel_power(data["off"][pid][meth + "_full"][c], 13, 30) for c in chs])
            on_v = np.mean([get_rel_power(data["on"][pid][meth + "_full"][c], 13, 30) for c in chs])
            scr_rows.append(dict(patient=pid, metric="delta_rel_beta", band="Beta",
                                 category=mode, method=meth, value=float(off_v - on_v)))

scr_df = pd.DataFrame(scr_rows)
scr_df.to_csv(A / "contact_screening.csv", index=False)

# ---------------- B. Beta Sub-bands (Low-Beta 13-20 vs High-Beta 20-30) ----------------
sub_rows = []
for state in ["off", "on"]:
    for pid in patients:
        for bip_ch, mono_ch in [(0, 1), (1, 2), (4, 5), (5, 6)]:
            fm, pm = welch(data[state][pid]["M1"][mono_ch], fs=FS, nperseg=config.WIN_LEN, noverlap=config.OVERLAP, nfft=NFFT)
            fb, pb = welch(data[state][pid]["M4"][bip_ch], fs=FS, nperseg=config.WIN_LEN, noverlap=config.OVERLAP, nfft=NFFT)
            for bname, (lo, hi) in [("Low_Beta_13_20", (13, 20)), ("High_Beta_20_30", (20, 30)), ("Total_Beta_13_30", (13, 30))]:
                m = (fm >= lo) & (fm <= hi)
                c_db = 10 * np.log10(np.sum(pm[m]) / np.sum(pb[m]))
                sub_rows.append(dict(patient=pid, state=state, method="M1_vs_M4", channel=bip_ch,
                                     hemi="R" if bip_ch < 4 else "L", subband=bname,
                                     metric="cmrr_db", value=float(c_db)))
        for meth in ["M1", "M2", "M3", "M4"]:
            for ch in range(8):
                for bname, (lo, hi) in [("Low_Beta_13_20", (13, 20)), ("High_Beta_20_30", (20, 30)), ("Total_Beta_13_30", (13, 30))]:
                    v = get_rel_power(data[state][pid][meth + "_full"][ch], lo, hi)
                    sub_rows.append(dict(patient=pid, state=state, method=meth, channel=ch,
                                         hemi="R" if ch < 4 else "L", subband=bname,
                                         metric="rel_power", value=float(v)))

sub_df = pd.DataFrame(sub_rows)
sub_df.to_csv(A / "beta_subbands.csv", index=False)

# ---------------- C. Real-Time aDBS Controller Simulation ----------------
trig_rows = []
win_sm = int(0.2 * FS)
kernel = np.ones(win_sm) / win_sm
for state in ["off", "on"]:
    for pid in patients:
        for bip_ch, mono_ch in [(0, 1), (1, 2), (4, 5), (5, 6)]:
            s1 = data[state][pid]["M1"][mono_ch]
            s2 = data[state][pid]["M2"][mono_ch]
            s3 = data[state][pid]["M3"][bip_ch]
            e1 = np.convolve(np.abs(hilbert(filtfilt(_b_beta, _a_beta, s1))), kernel, mode="same")
            e2 = np.convolve(np.abs(hilbert(filtfilt(_b_beta, _a_beta, s2))), kernel, mode="same")
            e3 = np.convolve(np.abs(hilbert(filtfilt(_b_beta, _a_beta, s3))), kernel, mode="same")
            t1 = e1 > np.percentile(e1, 75)
            t2 = e2 > np.percentile(e2, 75)
            t3 = e3 > np.percentile(e3, 75)
            trig_rows.append(dict(
                patient=pid, state=state, pair_ch=bip_ch, mono_ch=mono_ch,
                false_trig_m1=float(np.mean(~t3[t1])),
                false_trig_m2=float(np.mean(~t3[t2])),
                env_corr_m1=float(np.corrcoef(e1, e3)[0, 1]),
                env_corr_m2=float(np.corrcoef(e2, e3)[0, 1]),
            ))

tdf = pd.DataFrame(trig_rows)
tdf.to_csv(A / "adbs_simulation.csv", index=False)

# ---------------- D. Inter-Hemispheric Coherence ----------------
ih_rows = []
for state in ["off", "on"]:
    for pid in patients:
        for meth in ["M1", "M2", "M3", "M4"]:
            M = data[state][pid][meth]
            for c_r, c_l in [(0, 4), (1, 5), (2, 6), (3, 7)]:
                f, cxy = coherence(M[c_r], M[c_l], fs=FS, nperseg=config.WIN_LEN, noverlap=config.OVERLAP)
                for bname, (lo, hi) in [("Theta", (4, 8)), ("Alpha", (8, 12)), ("Beta", (13, 30)), ("Gamma", (50, 90))]:
                    m = (f >= lo) & (f <= hi)
                    ih_rows.append(dict(patient=pid, state=state, method=meth,
                                        link=f"c{c_r+1}-c{c_l+1}", band=bname,
                                        coh=float(np.mean(cxy[m]))))

ih_df = pd.DataFrame(ih_rows)
ih_df.to_csv(A / "interhemispheric_coherence.csv", index=False)

# ---------------- E. Beta Normalization & Periodic Beta Robustness ----------------
rob_rows = []
for state in ["off", "on"]:
    for pid in patients:
        for meth in ["M1", "M2", "M3", "M4"]:
            M_full = data[state][pid][meth + "_full"]
            for ch in range(8):
                f, p = _compute_psd(M_full[ch])
                df_hz = f[1] - f[0]
                b13_30 = float(np.sum(p[(f >= 13) & (f <= 30)]) * df_hz)
                tot_2_100 = float(np.sum(p[(f >= 2) & (f <= 100)]) * df_hz)
                tot_4_45 = float(np.sum(p[(f >= 4) & (f <= 45)]) * df_hz)
                tot_5_35 = float(np.sum(p[(f >= 5) & (f <= 35)]) * df_hz)
                m_ap = ((f >= 3) & (f <= 8)) | ((f >= 33) & (f <= 45))
                coef = np.polyfit(np.log10(f[m_ap]), np.log10(np.maximum(p[m_ap], 1e-30)), 1)
                ap_beta = 10 ** np.polyval(coef, np.log10(f[(f >= 13) & (f <= 30)]))
                per_db = float(10 * np.log10(np.mean(p[(f >= 13) & (f <= 30)] / ap_beta)))
                hemi = "R" if ch < 4 else "L"
                rob_rows.append(dict(patient=pid, state=state, method=meth, hemi=hemi, ch=ch,
                                     rel_2_100=b13_30 / tot_2_100,
                                     rel_4_45=b13_30 / tot_4_45,
                                     rel_5_35=b13_30 / tot_5_35,
                                     periodic_beta_db=per_db))
rob_raw = pd.DataFrame(rob_rows)
rob_sum = []
for mkey in ["rel_2_100", "rel_4_45", "rel_5_35", "periodic_beta_db"]:
    for meth in ["M1", "M2", "M3", "M4"]:
        piv = rob_raw[rob_raw.method == meth].groupby(["patient", "state", "hemi"])[mkey].mean().unstack(["state", "hemi"])
        dR = piv[("off", "R")] - piv[("on", "R")]
        dL = piv[("off", "L")] - piv[("on", "L")]
        rR = float(spearmanr(dR.values, [CLIN[p][0] for p in piv.index])[0])
        rL = float(spearmanr(dL.values, [CLIN[p][1] for p in piv.index])[0])
        rob_sum.append(dict(
            metric_name=mkey, method=meth,
            med_off=float(piv.xs("off", axis=1).median().mean()),
            med_on=float(piv.xs("on", axis=1).median().mean()),
            med_off_minus_on=float((dR.median() + dL.median()) / 2.0),
            rho_R_to_L=rR, rho_L_to_R=rL, mean_rho=(rR + rL) / 2.0,
        ))
pd.DataFrame(rob_sum).to_csv(A / "beta_norm_robustness.csv", index=False)
print("Wrote contact_screening.csv, beta_subbands.csv, adbs_simulation.csv, interhemispheric_coherence.csv, beta_norm_robustness.csv")
