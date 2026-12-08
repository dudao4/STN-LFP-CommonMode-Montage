# -*- coding: utf-8 -*-
"""New dimensions: common-mode rejection ratio (band + spectrum) and
inter-contact coherence, monopolar vs hardware bipolar.

CMRR_band  = 10*log10(P_mono / P_bip) per band, tested vs 0 (one-sample Wilcoxon)
CMRR_spec  = per-frequency median log ratio across patients
Coherence  = magnitude-squared coherence between neighbouring contacts,
             monopolar (M1) vs hardware bipolar (M4), beta band mean
"""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from scipy.signal import coherence, welch, filtfilt

from lfp_analysis import config
from lfp_analysis.io_utils import _load_signal, get_patient_id
from lfp_analysis.statistics import fdr_bh

ROOT = config.PROJECT_ROOT
PAIRS = [("1+3-", 0, 1), ("2+4-", 1, 2), ("5+7-", 4, 5), ("6+8-", 5, 6)]
BANDS = {"Theta": (4, 8), "Alpha": (8, 12), "Beta": (13, 30), "Gamma": (50, 100)}
_b, _a = config.design_hp_filter()


def band_power_curve(sig):
    """Return (f, psd) for one channel."""
    valid = ~np.isnan(sig)
    dm = np.diff(np.concatenate([[0], valid.astype(int), [0]]))
    st, en = np.where(dm == 1)[0], np.where(dm == -1)[0] - 1
    segs = []
    nfft = 2 ** int(np.ceil(np.log2(config.WIN_LEN)))
    for s, e in zip(st, en):
        seg = sig[s:e + 1]
        if len(seg) >= config.WIN_LEN:
            segf = filtfilt(_b, _a, seg)
            _, p = welch(segf, fs=config.SRATE, nperseg=config.WIN_LEN,
                         noverlap=config.OVERLAP, nfft=nfft)
            segs.append(p)
    if not segs:
        return None, None
    return np.fft.rfftfreq(nfft, 1.0 / config.SRATE), np.mean(segs, axis=0)


rows, spec_rows, coh_rows = [], [], []

for state, dm_path, db_path in [
        ("off", config.DIR_MONO_OFF, config.DIR_BIP_OFF),
        ("on", config.DIR_MONO_ON, config.DIR_BIP_ON)]:
    mono_files = {get_patient_id(p.name): p for p in Path(dm_path).glob("*.mat")}
    bip_files = {get_patient_id(p.name): p for p in Path(db_path).glob("*.mat")}
    common = sorted(set(mono_files) & set(bip_files))
    print(f"[{state}] {len(common)} patients", flush=True)

    for pid in common:
        sm = _load_signal(mono_files[pid])
        sb = _load_signal(bip_files[pid])

        # ---- CMRR per band + spectrum ----
        for lab, bip_ch, mono_ch in PAIRS:
            fm, pm = band_power_curve(sm[mono_ch, :])
            fb, pb = band_power_curve(sb[bip_ch, :])
            if fm is None or fb is None:
                continue
            df_ = fm[1] - fm[0]
            for bname, (lo, hi) in BANDS.items():
                mm = (fm >= lo) & (fm <= hi)
                pm_b = np.sum(pm[mm]) * df_
                pb_b = np.sum(pb[mm]) * df_
                if pm_b > 0 and pb_b > 0:
                    rows.append(dict(patient=pid, state=state, pair=lab, band=bname,
                                     cmrr_db=10 * np.log10(pm_b / pb_b)))
            m2_45 = (fm >= 2) & (fm <= 45)
            for fi, fv in zip(np.where(m2_45)[0], fm[m2_45]):
                if pm[fi] > 0 and pb[fi] > 0:
                    spec_rows.append(dict(patient=pid, state=state, pair=lab,
                                          freq=float(fv),
                                          cmrr_db=10 * np.log10(pm[fi] / pb[fi])))

        # ---- neighbouring-contact coherence ----
        BIP_CONTACTS = [(0, 2), (1, 3), (2, 1), (3, 0), (4, 6), (5, 7), (6, 5), (7, 4)]
        NEI_M = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
        NEI_B = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
        for i, (a_, b_) in enumerate(NEI_M):
            f, cxy = coherence(sm[a_, :], sm[b_, :], fs=config.SRATE,
                               nperseg=config.WIN_LEN, noverlap=config.OVERLAP)
            bm = (f >= 13) & (f <= 30)
            coh_rows.append(dict(patient=pid, state=state, method="M1",
                                 link=f"c{i+1}-c{i+2}", shared_contact=0,
                                 beta_coh=float(np.mean(cxy[bm]))))
        for i, (a_, b_) in enumerate(NEI_B):
            f, cxy = coherence(sb[a_, :], sb[b_, :], fs=config.SRATE,
                               nperseg=config.WIN_LEN, noverlap=config.OVERLAP)
            bm = (f >= 13) & (f <= 30)
            sh = int(bool(set(BIP_CONTACTS[a_]) & set(BIP_CONTACTS[b_])))
            coh_rows.append(dict(patient=pid, state=state, method="M4",
                                 link=f"b{i+1}-b{i+2}", shared_contact=sh,
                                 beta_coh=float(np.mean(cxy[bm]))))

cm = pd.DataFrame(rows)
sp = pd.DataFrame(spec_rows)
co = pd.DataFrame(coh_rows)
cm.to_csv(ROOT / "_audit" / "cmrr_band.csv", index=False)
sp.to_csv(ROOT / "_audit" / "cmrr_spectrum.csv", index=False)
co.to_csv(ROOT / "_audit" / "coherence_band.csv", index=False)
print(f"cmrr_band rows={len(cm)} spectrum rows={len(sp)} coherence rows={len(co)}")

# ---- tests: CMRR vs 0 ----
print()
print("=== CMRR (dB, mono/bip) vs 0, one-sample Wilcoxon, FDR within state ===")
res = []
for state in ["off", "on"]:
    fam_p, fam_meta = [], []
    for pair in cm["pair"].unique():
        for band in BANDS:
            x = cm[(cm.state == state) & (cm.pair == pair) & (cm.band == band)]["cmrr_db"].values
            x = x[~np.isnan(x)]
            if len(x) < 5:
                continue
            p = wilcoxon(x, alternative="two-sided").pvalue
            med = float(np.median(x))
            fam_p.append(p)
            fam_meta.append((state, pair, band, len(x), med, p))
    _, _, adj = fdr_bh(np.array(fam_p))
    for (state, pair, band, n, med, p), a in zip(fam_meta, adj):
        res.append(dict(state=state, pair=pair, band=band, n=n, median_cmrr_db=med,
                        p_raw=p, p_fdr=float(a), sig_fdr=int(a < 0.05)))
resdf = pd.DataFrame(res)
resdf.to_csv(ROOT / "_audit" / "cmrr_tests.csv", index=False)
print(resdf.sort_values(["state", "p_raw"]).to_string(index=False))

# ---- tests: coherence M1 vs M4 ----
print()
print("=== Beta-band coherence: M1 vs M4 (paired across patients) ===")
wid_all = co.pivot_table(
    index=["patient", "state"], columns="method", values="beta_coh", aggfunc="median"
)
wid_disj = co[(co.method == "M1") | ((co.method == "M4") & (co.shared_contact == 0))].pivot_table(
    index=["patient", "state"], columns="method", values="beta_coh", aggfunc="median"
)
wid_m4_sh = co[co.method == "M4"].pivot_table(
    index=["patient", "state"], columns="shared_contact", values="beta_coh", aggfunc="median"
)

coh_test_rows = []


def _record_coh_test(state_val, contrast_name, x_arr, y_arr, x_lab, y_lab):
    ok = np.isfinite(x_arr) & np.isfinite(y_arr)
    xa, ya = x_arr[ok], y_arr[ok]
    p_raw, es, _ = wilcox_pair(xa, ya, x_lab, y_lab)
    q25_a, q75_a = np.percentile(xa, [25, 75])
    q25_b, q75_b = np.percentile(ya, [25, 75])
    rec = dict(
        state=state_val,
        contrast=contrast_name,
        n=int(len(xa)),
        med_a=float(np.median(xa)),
        iqr_a_lo=float(q25_a),
        iqr_a_hi=float(q75_a),
        med_b=float(np.median(ya)),
        iqr_b_lo=float(q25_b),
        iqr_b_hi=float(q75_b),
        es=float(es),
        p_raw=float(p_raw),
    )
    coh_test_rows.append(rec)
    print(
        f"[{state_val}] {contrast_name:<22} n={rec['n']} "
        f"A={rec['med_a']:.4f} (IQR {rec['iqr_a_lo']:.4f}-{rec['iqr_a_hi']:.4f}) vs "
        f"B={rec['med_b']:.4f} (IQR {rec['iqr_b_lo']:.4f}-{rec['iqr_b_hi']:.4f}) | "
        f"es={rec['es']:+.4f} p={rec['p_raw']:.3e}"
    )


for state in ["off", "on"]:
    d_all = wid_all.xs(state, level="state").dropna()
    _record_coh_test(state, "M1_vs_M4", d_all["M1"].to_numpy(), d_all["M4"].to_numpy(), "M1", "M4")

    d_disj = wid_disj.xs(state, level="state").dropna()
    _record_coh_test(state, "M1_vs_M4_disjoint", d_disj["M1"].to_numpy(), d_disj["M4"].to_numpy(), "M1", "M4_disj")

    d_m4 = wid_m4_sh.xs(state, level="state").dropna()
    _record_coh_test(state, "M4_disjoint_vs_shared", d_m4[0].to_numpy(), d_m4[1].to_numpy(), "M4_disj", "M4_shared")

coh_tests_df = pd.DataFrame(coh_test_rows)[
    ["state", "contrast", "n", "med_a", "iqr_a_lo", "iqr_a_hi",
     "med_b", "iqr_b_lo", "iqr_b_hi", "es", "p_raw"]
]
coh_tests_df.to_csv(ROOT / "_audit" / "coherence_tests.csv", index=False)
