# -*- coding: utf-8 -*-
"""Round-2 peer-review decisive physics controls, sensitivity analyses, and reconciliation audit.

Covers:
  1. Raw-domain M3 control (DATA_ori_a - DATA_ori_b BEFORE 1Hz HP & +-5000 uV winsorising)
     vs standard-order M3 (winsorise before subtract) vs M4, plus post-1Hz-HP pre-winsorising
     exceedance fraction.
  2. Stratified sensitivity analyses:
       - sync (n=15) vs fixed 250 Hz (n=4) vs sync-excl-P12 (n=14)
       - leave-one-out excluding 302-day ON-bipolar gap outlier (N=18)
     for ON perm_entropy, ON Bland-Altman, ON bilateral coherence, and clinical rho.
  3. ON-state M4 bilateral coherence spectrum (2-45 Hz) across N=19, sync n=15, fixed n=4.
  4. Right-hemisphere PC1 attenuated contact (C2/C3) vs active stimulation contact (C+2-/C+3-)
     in documented n=9 patients, plus documented (n=9) vs NR (n=10) selection-bias test.
  5. Exact reconciliation of Fig 2 PSD, Beta-bursts (channel median vs mean), and 1/f R2/slope.
"""
import sys
from math import factorial, gcd
from pathlib import Path

sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, coherence
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

from lfp_analysis import config
from lfp_analysis.io_utils import _load_signal, get_patient_id
from lfp_analysis.statistics import wilcox_pair

ROOT = Path(r"./project_root")
AUDIT = ROOT / "_audit"
PAIRS = [(2, 0), (3, 1), (1, 2), (0, 3), (6, 4), (7, 5), (5, 6), (4, 7)]
FS_TARGET = 250
_b_hp2, _a_hp2 = config.design_hp_filter()


def perm_entropy(x, order=3):
    n = len(x) - (order - 1)
    if n < 100:
        return np.nan
    w = np.lib.stride_tricks.sliding_window_view(x, order)
    pat = np.argsort(w, axis=1, kind="stable")
    code = pat[:, 0] * 9 + pat[:, 1] * 3 + pat[:, 2]
    _, cnt = np.unique(code, return_counts=True)
    p = cnt / cnt.sum()
    return float(-np.sum(p * np.log(p)) / np.log(factorial(order)))


def load_raw(path: Path):
    mat = sio.loadmat(str(path))
    cell = mat["data"]
    sig = np.asarray(cell[0, 0], dtype=np.float64)
    fs = np.nan
    for idx in (2, 4):
        if idx < cell.shape[1]:
            try:
                v = float(np.squeeze(cell[0, idx]))
                if np.isfinite(v) and 50.0 <= v <= 5000.0:
                    fs = v
                    break
            except (TypeError, ValueError):
                continue
    return sig, int(round(fs))


def interp_nan(x):
    if np.all(np.isfinite(x)):
        return x.copy()
    idx = np.isfinite(x)
    if not np.any(idx):
        return np.zeros_like(x)
    return np.interp(np.arange(len(x)), np.flatnonzero(idx), x[idx])


def preprocess_1d(x, fs_in):
    """Python replica of MATLAB preprocessing: NaN interp -> 1Hz 4th-ord HP -> +-5000uV clip -> 95Hz 6th-ord LP -> resample 250Hz -> 50/100Hz notch -> 2Hz HP."""
    x = interp_nan(x)
    b1, a1 = butter(4, 1.0 / (fs_in / 2.0), btype="high")
    x_hp1 = filtfilt(b1, a1, x)
    frac_post_hp1 = float(np.mean(np.abs(x_hp1) >= 5000.0))
    x_clip = np.clip(x_hp1, -5000.0, 5000.0)
    lp_cut = min(95.0, 0.45 * fs_in)
    b_lp, a_lp = butter(6, lp_cut / (fs_in / 2.0), btype="low")
    x_lp = filtfilt(b_lp, a_lp, x_clip)
    if fs_in != FS_TARGET:
        g = gcd(FS_TARGET, fs_in)
        x_rs = resample_poly(x_lp, FS_TARGET // g, fs_in // g)
    else:
        x_rs = x_lp
    # Line noise notch at 50 Hz and 100 Hz (Q=35)
    for f0 in (50.0, 100.0):
        bn, an = iirnotch(f0 / (FS_TARGET / 2.0), 35.0)
        x_rs = filtfilt(bn, an, x_rs)
    x_hp2 = filtfilt(_b_hp2, _a_hp2, x_rs)
    return x_hp2, frac_post_hp1


# ==============================================================================
# PART 1: Raw-domain M3 control & post-1Hz-HP pre-winsorising audit
# ==============================================================================
print("=== PART 1: Raw-domain M3 control & post-1Hz-HP exceedance ===", flush=True)
if (AUDIT / "post_hp1_exceedance.csv").exists() and (AUDIT / "raw_domain_m3_perm_entropy.csv").exists():
    df_hp1 = pd.read_csv(AUDIT / "post_hp1_exceedance.csv")
    df_rc = pd.read_csv(AUDIT / "raw_domain_m3_perm_entropy.csv")
else:
    raw_ctrl_rows = []
    hp1_rows = []
    for state in ["off", "on"]:
        raw_mono = {get_patient_id(p.name): p for p in (ROOT / "单极分析" / state).glob("*.mat")}
        raw_bip = {get_patient_id(p.name): p for p in (ROOT / "双极分析" / state).glob("*.mat")}
        clean_mono = {get_patient_id(p.name): p for p in (ROOT / "单极分析" / state / "Processed_Step1_AutoCleaned").glob("*.mat")}
        clean_bip = {get_patient_id(p.name): p for p in (ROOT / "双极分析" / state / "Processed_Step1_AutoCleaned").glob("*.mat")}
        common = sorted(set(raw_mono) & set(raw_bip) & set(clean_mono) & set(clean_bip))
        for pid in common:
            rm, fs_m = load_raw(raw_mono[pid])
            rb, fs_b = load_raw(raw_bip[pid])
            cm = _load_signal(clean_mono[pid])
            cb = _load_signal(clean_bip[pid])
            m1_proc_py = []
            for ch in range(8):
                xm_hp2, fm_hp1 = preprocess_1d(rm[ch], fs_m)
                xb_hp2, fb_hp1 = preprocess_1d(rb[ch], fs_b)
                m1_proc_py.append(xm_hp2)
                hp1_rows.append(dict(patient=pid, state=state, ch=ch,
                                     m1_pre_hp1=float(np.mean(np.abs(interp_nan(rm[ch])) >= 5000.0)),
                                     m1_post_hp1=fm_hp1,
                                     m4_pre_hp1=float(np.mean(np.abs(interp_nan(rb[ch])) >= 5000.0)),
                                     m4_post_hp1=fb_hp1))
            pe_raw_m3, pe_std_m3_py, pe_m3_clean, pe_m4_clean, pe_m4_py = [], [], [], [], []
            for pi, (a, b) in enumerate(PAIRS):
                x_raw_diff = interp_nan(rm[a]) - interp_nan(rm[b])
                raw_m3_hp2, _ = preprocess_1d(x_raw_diff, fs_m)
                std_m3_py_hp2 = m1_proc_py[a] - m1_proc_py[b]
                m3_c = filtfilt(_b_hp2, _a_hp2, interp_nan(cm[a] - cm[b]))
                m4_c = filtfilt(_b_hp2, _a_hp2, interp_nan(cb[pi]))
                m4_p, _ = preprocess_1d(rb[pi], fs_b)
                pe_raw_m3.append(perm_entropy(raw_m3_hp2))
                pe_std_m3_py.append(perm_entropy(std_m3_py_hp2))
                pe_m3_clean.append(perm_entropy(m3_c))
                pe_m4_clean.append(perm_entropy(m4_c))
                pe_m4_py.append(perm_entropy(m4_p))
            raw_ctrl_rows.append(dict(
                patient=pid, state=state, fs_m=fs_m, fs_b=fs_b,
                pe_raw_m3=float(np.nanmedian(pe_raw_m3)),
                pe_std_m3_py=float(np.nanmedian(pe_std_m3_py)),
                pe_m3_clean=float(np.nanmedian(pe_m3_clean)),
                pe_m4_clean=float(np.nanmedian(pe_m4_clean)),
                pe_m4_py=float(np.nanmedian(pe_m4_py)),
            ))
    df_hp1 = pd.DataFrame(hp1_rows)
    df_rc = pd.DataFrame(raw_ctrl_rows)
    df_hp1.to_csv(AUDIT / "post_hp1_exceedance.csv", index=False)
    df_rc.to_csv(AUDIT / "raw_domain_m3_perm_entropy.csv", index=False)

for st in ["off", "on"]:
    sub = df_hp1[df_hp1.state == st]
    pm = sub.groupby("patient")[["m1_pre_hp1", "m1_post_hp1", "m4_pre_hp1", "m4_post_hp1"]].mean()
    print(f"  [{st.upper()}] mean frac >=5000uV: M1 pre-HP1={pm.m1_pre_hp1.mean()*100:.3f}%, post-HP1={pm.m1_post_hp1.mean()*100:.3f}% | "
          f"M4 pre-HP1={pm.m4_pre_hp1.mean()*100:.3f}%, post-HP1={pm.m4_post_hp1.mean()*100:.3f}%")
    print(f"       max ch frac post-HP1: M1={sub.m1_post_hp1.max()*100:.3f}%, M4={sub.m4_post_hp1.max()*100:.3f}%")

def paired_wilcox_rb(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = diff[diff != 0]
    if len(nz) < 3:
        return np.nan, np.nan
    stat = wilcoxon(nz)
    n = len(nz)
    # rank-biserial r = (W+ - W-) / (n*(n+1)/2)
    ranks = pd.Series(np.abs(nz)).rank().values
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    rb = (w_pos - w_neg) / (n * (n + 1) / 2.0)
    return float(stat.pvalue), float(rb)


def pair_stats(a, b, label):
    diff = a - b
    d = float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 0 else np.nan
    p, rb = paired_wilcox_rb(a, b)
    print(f"  {label}: mean_diff={np.mean(diff):+.5f}, d={d:+.3f}, r={rb:+.3f}, p={p:.6g} (n={len(a)})")
    return dict(label=label, n=len(a), mean_diff=float(np.mean(diff)), d=d, r=rb, p=p)

rc_summary = []
for st in ["off", "on"]:
    sub = df_rc[df_rc.state == st]
    print(f"  --- Perm Entropy [{st.upper()}] ---")
    rc_summary.append(pair_stats(sub.pe_raw_m3.values, sub.pe_std_m3_py.values, f"{st}: raw_M3 vs std_M3_py"))
    rc_summary.append(pair_stats(sub.pe_raw_m3.values, sub.pe_m4_py.values, f"{st}: raw_M3 vs M4_py"))
    rc_summary.append(pair_stats(sub.pe_std_m3_py.values, sub.pe_m4_py.values, f"{st}: std_M3_py vs M4_py"))
    rc_summary.append(pair_stats(sub.pe_raw_m3.values, sub.pe_m4_clean.values, f"{st}: raw_M3 vs M4_clean"))
    rc_summary.append(pair_stats(sub.pe_m3_clean.values, sub.pe_m4_clean.values, f"{st}: M3_clean vs M4_clean"))

# ==============================================================================
# PART 2: Identify 302-day outlier & Stratified Sensitivity Analyses
# ==============================================================================
print("\n=== PART 2: 302-day outlier & Stratified Sensitivity ===", flush=True)
so_df = pd.read_csv(AUDIT / "session_order.csv")
coh = pd.read_csv(AUDIT / "cohort_clinical_table_anon.csv")
dem = pd.read_csv(AUDIT / "patient_clinical_demographics.csv")
# Map patient name -> anon ID (P01..P19) in sorted patient order
pids_sorted = sorted(dem["patient"].unique())
pid_to_anon = {p: f"P{i+1:02d}" for i, p in enumerate(pids_sorted)}

outlier_row = so_df.sort_values("abs_gap", ascending=False).iloc[0]
outlier_pid = outlier_row["patient"]
print(f"  302-day outlier: {pid_to_anon[outlier_pid]}, state={outlier_row['state']}, gap_days={outlier_row['abs_gap']/1440.0:.1f}")

# Acquisition mode per patient (sync vs fixed) from cohort_clinical_table_anon
anon_to_mode = dict(zip(coh["anon_id"], coh["on_acq_mode"]))
pid_to_mode = {p: anon_to_mode[pid_to_anon[p]] for p in pids_sorted}
p12_pid = [p for p, a in pid_to_anon.items() if a == "P12"][0]
print(f"  P12 mode={pid_to_mode[p12_pid]}")

# Load time_metrics, bland_altman, interhemispheric_coherence, clinical scores
tm = pd.read_csv(AUDIT / "time_metrics.csv")
ba = pd.read_csv(AUDIT / "bland_altman.csv")
ih = pd.read_csv(AUDIT / "interhemispheric_coherence.csv")
# Compute clinical rho per patient from features_long + prog_off/prog_on
fl = pd.read_csv(AUDIT / "features_long.csv")
dem["imp_pct"] = (dem["prog_off"] - dem["prog_on"]) / dem["prog_off"] * 100.0
pid_to_imp = dict(zip(dem["patient"], dem["imp_pct"]))

subsets = {
    "All_19": pids_sorted,
    "Excl_302d_18": [p for p in pids_sorted if p != outlier_pid],
    "Sync_15": [p for p in pids_sorted if pid_to_mode[p] == "sync"],
    "Sync_excl_P12_14": [p for p in pids_sorted if pid_to_mode[p] == "sync" and p != p12_pid],
    "Fixed_250Hz_4": [p for p in pids_sorted if pid_to_mode[p] == "fixed"],
}

sens_rows = []
for sname, plist in subsets.items():
    # 1. ON perm_entropy M3 vs M4
    sub_rc = df_rc[(df_rc.state == "on") & (df_rc.patient.isin(plist))]
    diff_pe = sub_rc.pe_m3_clean.values - sub_rc.pe_m4_clean.values
    d_pe = float(np.mean(diff_pe) / np.std(diff_pe, ddof=1)) if len(diff_pe) > 1 and np.std(diff_pe, ddof=1) > 0 else np.nan
    p_pe, r_pe = paired_wilcox_rb(sub_rc.pe_m3_clean.values, sub_rc.pe_m4_clean.values) if len(diff_pe) >= 4 else (np.nan, np.nan)
    w_pe = {"p": p_pe, "es": r_pe}

    # 2. ON Bland-Altman repeated-measures SD
    sub_ba = ba[(ba.state == "on") & (ba.patient.isin(plist))]
    ba_bias = float(sub_ba["diff"].mean())
    grp_means = sub_ba.groupby("patient")["diff"].mean()
    k = 8
    n_p = len(grp_means)
    ss_w = float(((sub_ba["diff"] - sub_ba.groupby("patient")["diff"].transform("mean")) ** 2).sum())
    ss_b = float((k * ((grp_means - ba_bias) ** 2)).sum())
    ms_w = ss_w / (n_p * (k - 1)) if n_p > 0 else np.nan
    ms_b = ss_b / (n_p - 1) if n_p > 1 else np.nan
    var_rm = ms_w + max(0.0, (ms_b - ms_w) / k) if np.isfinite(ms_b) else ms_w
    sd_rm = float(np.sqrt(var_rm))

    # 3. ON bilateral M4 coherence (median across patients)
    sub_ih = ih[(ih.state == "on") & (ih.method == "M4") & (ih.band == "beta") & (ih.patient.isin(plist))]
    ih_med = float(sub_ih.groupby("patient")["coh"].median().median()) if len(sub_ih) else np.nan

    # 4. Clinical delta rel_beta vs imp_pct (M1, M3, M4)
    rhos = {}
    for m in ["M1", "M3", "M4"]:
        sub_fl = fl[(fl.method == m) & (fl.state == "delta") & (fl.feature == "rel_beta") & (fl.patient.isin(plist))]
        pat_val = sub_fl.groupby("patient")["value"].mean()
        xs = [pat_val[p] for p in plist if p in pat_val.index]
        ys = [pid_to_imp[p] for p in plist if p in pat_val.index]
        rhos[m] = float(spearmanr(xs, ys).statistic) if len(xs) >= 4 else np.nan

    row = dict(
        subset=sname, n=len(plist),
        pe_on_diff=float(np.mean(diff_pe)), pe_on_d=d_pe, pe_on_r=float(w_pe["es"]), pe_on_p=float(w_pe["p"]),
        ba_on_bias=ba_bias, ba_on_sd_rm=sd_rm,
        ih_m4_on_med=ih_med,
        clin_rho_M1=rhos["M1"], clin_rho_M3=rhos["M3"], clin_rho_M4=rhos["M4"],
    )
    sens_rows.append(row)
    print(f"  [{sname:16s}] n={len(plist):2d} | ON PE diff={row['pe_on_diff']:+.5f} d={d_pe:+.3f} p={row['pe_on_p']:.5f} | "
          f"BA_ON bias={ba_bias:+.4f} sd_rm={sd_rm:.3f} | IH_M4_ON={ih_med:.3f} | "
          f"rho M1={rhos['M1']:+.3f} M3={rhos['M3']:+.3f} M4={rhos['M4']:+.3f}")

pd.DataFrame(sens_rows).to_csv(AUDIT / "round2_sensitivity.csv", index=False)

# Also check figS2 outlier (Hjorth mobility & ZC IV CV in ON M1/M3)
tm_on = tm[(tm.state == "on") & (tm.method.isin(["M1", "M3", "M4"]))].groupby(["patient", "method"])[["hjorth_mobility", "zc_iv_cv", "perm_entropy"]].median().reset_index()
print("  Top Hjorth mobility ON (M1):")
top_hm = tm_on[tm_on.method == "M1"].sort_values("hjorth_mobility", ascending=False).head(4)
for _, r in top_hm.iterrows():
    print(f"    {pid_to_anon[r.patient]} ({r.patient}, {pid_to_mode[r.patient]}): hjorth_mob={r.hjorth_mobility:.4f}, zc_iv_cv={r.zc_iv_cv:.4f}, pe={r.perm_entropy:.4f}")

# ==============================================================================
# PART 3: ON-state M4 bilateral coherence spectrum (2-45 Hz)
# ==============================================================================
print("\n=== PART 3: ON-state M4 bilateral coherence spectrum (2-45 Hz) ===", flush=True)
NFFT = 512
coh_spec_rows = []
for state in ["off", "on"]:
    clean_bip = {get_patient_id(p.name): p for p in (ROOT / "双极分析" / state / "Processed_Step1_AutoCleaned").glob("*.mat")}
    pat_specs = {p: [] for p in pids_sorted}
    freqs_ref = None
    for pid in pids_sorted:
        sig = _load_signal(clean_bip[pid])
        pair_cs = []
        for rch in range(4):
            xr = filtfilt(_b_hp2, _a_hp2, interp_nan(sig[rch]))
            for lch in range(4, 8):
                xl = filtfilt(_b_hp2, _a_hp2, interp_nan(sig[lch]))
                f, cxy = coherence(xr, xl, fs=FS_TARGET, nperseg=500, noverlap=250, nfft=NFFT)
                freqs_ref = f
                pair_cs.append(cxy)
        pat_specs[pid] = np.median(pair_cs, axis=0)

    mask = (freqs_ref >= 2) & (freqs_ref <= 45)
    for grp_name, plist in [("All_19", pids_sorted), ("Sync_15", subsets["Sync_15"]), ("Fixed_4", subsets["Fixed_250Hz_4"])]:
        M = np.vstack([pat_specs[p][mask] for p in plist])
        med = np.median(M, axis=0)
        q25 = np.percentile(M, 25, axis=0)
        q75 = np.percentile(M, 75, axis=0)
        for fv, m_, ql, qh in zip(freqs_ref[mask], med, q25, q75):
            coh_spec_rows.append(dict(state=state, group=grp_name, freq=float(fv), med=float(m_), q25=float(ql), q75=float(qh)))
        # Summarize by band
        fsub = freqs_ref[mask]
        b_th = float(np.median(med[(fsub >= 4) & (fsub <= 8)]))
        b_al = float(np.median(med[(fsub >= 8) & (fsub <= 12)]))
        b_lb = float(np.median(med[(fsub >= 13) & (fsub <= 20)]))
        b_hb = float(np.median(med[(fsub >= 20) & (fsub <= 30)]))
        b_ga = float(np.median(med[(fsub >= 30) & (fsub <= 45)]))
        pk_idx = int(np.argmax(med))
        print(f"  [{state.upper()} {grp_name:7s}] theta={b_th:.3f}, alpha={b_al:.3f}, lowB={b_lb:.3f}, highB={b_hb:.3f}, 30-45={b_ga:.3f} | peak={med[pk_idx]:.3f} @ {fsub[pk_idx]:.1f} Hz")

pd.DataFrame(coh_spec_rows).to_csv(AUDIT / "bilateral_coh_spectrum.csv", index=False)

# ==============================================================================
# PART 4: Right-hemisphere PC1 attenuated contact vs active stimulation contact
#         + Documented (n=9) vs NR (n=10) selection-bias check
# ==============================================================================
print("\n=== PART 4: Right PC1 attenuated contact vs Active stim contact & Selection bias ===", flush=True)
cms = pd.read_csv(AUDIT / "cm_spatial.csv")
cms_r_off = cms[(cms.state == "off") & (cms.hemi == "R")]
min_r_contact = cms_r_off.loc[cms_r_off.groupby("patient")["load"].idxmin()][["patient", "contact", "load"]].set_index("patient")

doc_patients = dem[dem["r_contact"].notna() & (dem["r_contact"].astype(str).str.strip() != "")]["patient"].tolist()
nr_patients = [p for p in pids_sorted if p not in doc_patients]

matches = 0
for p in doc_patients:
    rc_str = str(dem.loc[dem.patient == p, "r_contact"].values[0])
    # Extract contact digit e.g. 'C+2-' -> 2
    stim_c = int("".join(ch for ch in rc_str if ch.isdigit()))
    att_c = int(min_r_contact.loc[p, "contact"])
    att_load = float(min_r_contact.loc[p, "load"])
    hit = (stim_c == att_c)
    matches += int(hit)
    print(f"  {pid_to_anon[p]} ({p}): stim_R={rc_str} (C{stim_c}) vs OFF_PC1_min=C{att_c} (load={att_load:.4f}) -> match={hit}")
print(f"  Exact R-contact match: {matches}/{len(doc_patients)}")

# Selection bias: documented (n=9) vs NR (n=10) on UPDRS-III imp% and ON spacing reversal (step1 - step3)
bsd = pd.read_csv(AUDIT / "bipolar_spacing_depth.csv")
bsd_on_m4 = bsd[(bsd.state == "on") & (bsd.method == "M4")].set_index("patient")
bsd_on_m4["rev_1_minus_3"] = bsd_on_m4["step1_log_beta"] - bsd_on_m4["step3_log_beta"]

imp_doc = [pid_to_imp[p] for p in doc_patients]
imp_nr = [pid_to_imp[p] for p in nr_patients]
u_imp = mannwhitneyu(imp_doc, imp_nr, alternative="two-sided")

rev_doc = [float(bsd_on_m4.loc[p, "rev_1_minus_3"]) for p in doc_patients]
rev_nr = [float(bsd_on_m4.loc[p, "rev_1_minus_3"]) for p in nr_patients]
u_rev = mannwhitneyu(rev_doc, rev_nr, alternative="two-sided")

print(f"  Selection bias UPDRS imp%: doc(n=9) med={np.median(imp_doc):.1f}% vs NR(n=10) med={np.median(imp_nr):.1f}%, MWU p={u_imp.pvalue:.4f}")
print(f"  Selection bias ON spacing (step1-step3): doc(n=9) med={np.median(rev_doc):+.3f} vs NR(n=10) med={np.median(rev_nr):+.3f} dex, MWU p={u_rev.pvalue:.4f}")

# ==============================================================================
# PART 5: Reconciliation of Fig 2 PSD, Beta-bursts, and 1/f R2 / slope
# ==============================================================================
print("\n=== PART 5: Reconciliation of PSD, Bursts, 1/f R2 & slope ===", flush=True)
pp = pd.read_csv(AUDIT / "psd_patient_curves.csv")
pc = pd.read_csv(AUDIT / "psd_curves.csv")
for st in ["off", "on"]:
    for f0 in [10.0, 20.0]:
        sub_pp = pp[(pp.state == st) & (np.abs(pp.freq - f0) < 0.3)]
        sub_pc = pc[(pc.state == st) & (np.abs(pc.freq - f0) < 0.3)].groupby("method")["mean_psd"].mean()
        d_pp = dict(zip(sub_pp["method"], sub_pp["med_psd"]))
        print(f"  PSD {st.upper()} {f0:4.0f}Hz | pat-med(ch-med): M1={d_pp['M1']:.3f}, M3={d_pp['M3']:.3f}, M4={d_pp['M4']:.3f} (M1/M4={d_pp['M1']/d_pp['M4']:.1f}x) | "
              f"ch-mean-mean: M1={sub_pc['M1']:.2f}, M3={sub_pc['M3']:.2f}, M4={sub_pc['M4']:.2f} (M1/M4={sub_pc['M1']/sub_pc['M4']:.1f}x)")

bst = pd.read_csv(AUDIT / "bursts.csv")
print("  Beta-bursts patient-level channel-MEDIAN vs channel-MEAN:")
for st in ["off", "on"]:
    for m in ["M1", "M2", "M3", "M4"]:
        sub = bst[(bst.state == st) & (bst.method == m)]
        pm_med = sub.groupby("patient")[["burst_rate", "burst_dur_ms", "burst_peak"]].median().median()
        pm_mean = sub.groupby("patient")[["burst_rate", "burst_dur_ms", "burst_peak"]].mean().median()
        print(f"    {st.upper()} {m}: ch-MED -> rate={pm_med.burst_rate:.3f}, dur={pm_med.burst_dur_ms:.1f}, peak={pm_med.burst_peak:.2f} | "
              f"ch-MEAN -> rate={pm_mean.burst_rate:.3f}, dur={pm_mean.burst_dur_ms:.1f}, peak={pm_mean.burst_peak:.2f}")

fq = pd.read_csv(AUDIT / "fit_quality.csv")
for st in ["off", "on"]:
    for m in ["M1", "M3", "M4"]:
        sub8 = fq[(fq.state == st) & (fq.method == m)]
        sub4 = sub8[sub8.channel.isin([0, 1, 4, 5])]
        s8 = sub8.groupby("patient")[["slope", "r2"]].median().median()
        s4 = sub4.groupby("patient")[["slope", "r2"]].median().median()
        print(f"  1/f {st.upper()} {m}: all-8 slope={s8.slope:.3f} r2={s8.r2:.3f} | center-4 slope={s4.slope:.3f} r2={s4.r2:.3f}")
