"""
Cluster-Valid Mixed-Effects Model, Patient-Block Bootstrap & Exact Patient-Cluster
Permutation for M3 vs M4 Single-Channel Clinical Correlation Comparison.
==================================================================================

Compares M3 (software-subtracted pseudo-bipolar) vs M4 (hardware bipolar) on
four-contact cylindrical (ring) leads (PINS L301 + PINS G106RS) in predicting
contralateral rigidity-bradykinesia improvement rate from DBS OFF -> DBS ON
delta relative beta power (assessed in the practical medication-OFF state).

Statistical fixes for peer review:
  1. Proper random-intercept LMM:
       delta_beta_int ~ clinical * C(method) + C(channel), groups=df["patient"]
     (verifying cov_re.shape == (1, 1)), alongside OLS with patient-clustered
     Huber-White covariance across all 16 observations per patient (8 channels x 2 methods).
  2. Exact patient-cluster session permutation (2^19 = 524,288 configurations)
     and 50,000-iteration hemisphere-cluster permutation (replacing the invalid
     channel-independent 2^152 permutation), plus 10,000-iteration patient-block
     bootstrap (SEED = 9999), evaluated both for the channel-stratified mean
     Spearman Δρ across the 8 pairs (primary, avoiding cross-channel baseline
     rank mixing) and for unstratified pooled 152-observation Spearman Δρ.

Outputs:
  - ./project_root/_audit/single_channel_cluster_stats.csv
  - ./project_root/输出结果/mixed_effects_bootstrap/fig_mixed_bootstrap.png (dpi=300)
"""

import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, norm, chi2
import statsmodels.formula.api as smf
from statsmodels.formula.api import mixedlm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfp_analysis import config
from lfp_analysis.io_utils import _load_signal, get_patient_id
from lfp_analysis.spectral import rel_beta

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ===========================================================================
# 1. Constants
# ===========================================================================
PSEUDO_PAIRS = [
    (2, 0), (3, 1), (1, 2), (0, 3),   # Right STN: contacts 1-4
    (6, 4), (7, 5), (5, 6), (4, 7),   # Left  STN: contacts 5-8
]
PAIR_LABELS = [
    "1+3-", "2+4-", "3+2-", "4+1-",
    "5+7-", "6+8-", "7+6-", "8+5-",
]
N_BOOTSTRAP = 10000
N_HEMI_PERM = 50000
SEED = 9999

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = PROJECT_ROOT / "_audit"
OUT_DIR = PROJECT_ROOT / "输出结果" / "mixed_effects_bootstrap"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# 2. Clinical data
# ===========================================================================
def load_clinical() -> dict:
    """Load contralateral rigidity-bradykinesia improvement rates."""
    csv_path = config.PROJECT_ROOT / "_bradykinesia_clinical_data.csv"
    brady_df = pd.read_csv(csv_path)
    clinical = {}
    for _, row in brady_df.iterrows():
        clinical[row["pinyin"]] = {
            "L_rate": float(row["L_brady_improve_rate"]),
            "R_rate": float(row["R_brady_improve_rate"]),
        }
    return clinical


# ===========================================================================
# 3. Helpers & Data Loaders
# ===========================================================================
def rank_int(x):
    """Rank-based inverse normal transformation (Blom formula)."""
    r = x.rank() if hasattr(x, "rank") else pd.Series(x).rank()
    n_obs = len(r)
    p = (r - 0.375) / (n_obs + 0.25)
    return norm.ppf(p.clip(1e-16, 1 - 1e-16))


def pseudo_load_per_pair(directory):
    """Load monopolar .mat files, compute pseudo-bipolar rel_beta per pair."""
    result = {}
    for fpath in sorted(Path(directory).glob("*.mat")):
        pinyin = get_patient_id(fpath.name)
        try:
            sig = _load_signal(fpath)
            n_ch = min(sig.shape[0], config.N_CHANS)
            vals = np.full(8, np.nan)
            for i, (chA, chB) in enumerate(PSEUDO_PAIRS):
                if chA < n_ch and chB < n_ch:
                    vals[i] = rel_beta(sig[chA, :] - sig[chB, :])
            result[pinyin] = vals
        except (KeyError, OSError, IndexError) as exc:
            print(f"  WARNING: skipping {fpath.name} — {type(exc).__name__}: {exc}")
            continue
    return result


def hw_load_per_channel(directory):
    """Load hardware bipolar .mat files, compute rel_beta per channel."""
    result = {}
    for fpath in sorted(Path(directory).glob("*.mat")):
        pinyin = get_patient_id(fpath.name)
        try:
            sig = _load_signal(fpath)
            n_ch = min(sig.shape[0], config.N_CHANS)
            vals = np.full(8, np.nan)
            for ch in range(n_ch):
                vals[ch] = rel_beta(sig[ch, :])
            result[pinyin] = vals
        except (KeyError, OSError, IndexError) as exc:
            print(f"  WARNING: skipping {fpath.name} — {type(exc).__name__}: {exc}")
            continue
    return result


# ===========================================================================
# 4. Build DataFrame and Patient x Channel Matrices
# ===========================================================================
def build_dataframe_and_matrices(m3_off, m3_on, m4_off, m4_on, clinical, patients):
    """Build long-format DataFrame (304 rows) and (19, 8) matrices."""
    n_pt = len(patients)
    m3_mat = np.full((n_pt, 8), np.nan, dtype=np.float64)
    m4_mat = np.full((n_pt, 8), np.nan, dtype=np.float64)
    clin_mat = np.full((n_pt, 8), np.nan, dtype=np.float64)

    rows = []
    for p_idx, pinyin in enumerate(patients):
        for ch_idx in range(8):
            clinical_val = (
                clinical[pinyin]["L_rate"] if ch_idx < 4
                else clinical[pinyin]["R_rate"]
            )
            clin_mat[p_idx, ch_idx] = clinical_val

            d_m3 = m3_off[pinyin][ch_idx] - m3_on[pinyin][ch_idx]
            d_m4 = m4_off[pinyin][ch_idx] - m4_on[pinyin][ch_idx]
            m3_mat[p_idx, ch_idx] = d_m3
            m4_mat[p_idx, ch_idx] = d_m4

            rows.append({
                "patient": pinyin,
                "channel": PAIR_LABELS[ch_idx],
                "channel_idx": ch_idx,
                "method": "M3",
                "delta_beta": d_m3,
                "clinical": clinical_val,
            })
            rows.append({
                "patient": pinyin,
                "channel": PAIR_LABELS[ch_idx],
                "channel_idx": ch_idx,
                "method": "M4",
                "delta_beta": d_m4,
                "clinical": clinical_val,
            })

    df = pd.DataFrame(rows)
    assert not np.isnan(m3_mat).any(), "Unexpected NaN in m3_mat"
    assert not np.isnan(m4_mat).any(), "Unexpected NaN in m4_mat"
    assert not np.isnan(clin_mat).any(), "Unexpected NaN in clin_mat"

    df["delta_beta_int"] = rank_int(df["delta_beta"])
    df["method"] = pd.Categorical(df["method"], categories=["M3", "M4"])
    df["channel"] = pd.Categorical(df["channel"], categories=PAIR_LABELS)
    return df, m3_mat, m4_mat, clin_mat


# ===========================================================================
# 5. Proper Random-Intercept LMM & Patient-Clustered Huber-White OLS
# ===========================================================================
def fit_cluster_models(df):
    """Fit (1|patient) LMM with channel fixed effects and patient-clustered OLS."""
    formula = "delta_beta_int ~ clinical * C(method) + C(channel)"
    model = mixedlm(formula, data=df, groups=df["patient"])
    lmm_res = model.fit(reml=True, method=["lbfgs"])
    assert lmm_res.cov_re.shape == (1, 1), (
        f"Broken patient random intercept: cov_re.shape={lmm_res.cov_re.shape}"
    )

    m_simple = mixedlm(
        "delta_beta_int ~ clinical + C(method) + C(channel)",
        data=df,
        groups=df["patient"],
    ).fit(reml=False, method=["lbfgs"])
    m_full = mixedlm(
        formula,
        data=df,
        groups=df["patient"],
    ).fit(reml=False, method=["lbfgs"])
    chi_sq = max(0.0, 2.0 * (m_full.llf - m_simple.llf))
    p_lrt = float(chi2.sf(chi_sq, 1))

    ols_res = smf.ols(formula, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["patient"]},
    )

    interac_keys = [
        k for k in ols_res.params.index if "clinical" in k and "method" in k
    ]
    assert len(interac_keys) == 1, f"Unexpected interaction keys: {interac_keys}"
    ikey = interac_keys[0]

    lmm_ci = lmm_res.conf_int().loc[ikey]
    ols_ci = ols_res.conf_int().loc[ikey]

    return {
        "interaction_key": ikey,
        "lmm_beta": float(lmm_res.params[ikey]),
        "lmm_ci_lo": float(lmm_ci.iloc[0]),
        "lmm_ci_hi": float(lmm_ci.iloc[1]),
        "lmm_p_wald": float(lmm_res.pvalues[ikey]),
        "lmm_re_var": float(lmm_res.cov_re.iloc[0, 0]),
        "lrt_chi2": float(chi_sq),
        "lrt_p": p_lrt,
        "ols_beta": float(ols_res.params[ikey]),
        "ols_ci_lo": float(ols_ci.iloc[0]),
        "ols_ci_hi": float(ols_ci.iloc[1]),
        "ols_p_cluster": float(ols_res.pvalues[ikey]),
        "n_obs": int(ols_res.nobs),
        "n_clusters": int(df["patient"].nunique()),
    }


# ===========================================================================
# 6. Exact Patient-Cluster Permutation (2^19 = 524,288) & Hemisphere Permutation
# ===========================================================================
def _fast_spearman_against_fixed_y(x_2d: np.ndarray, y_centered: np.ndarray, y_norm: float) -> np.ndarray:
    """Compute exact Spearman rho for each row of x_2d (distinct continuous floats)
    against fixed pre-ranked y_centered."""
    n_cols = x_2d.shape[1]
    ranks = np.argsort(np.argsort(x_2d, axis=1), axis=1).astype(np.float64) + 1.0
    x_centered = ranks - (n_cols + 1.0) / 2.0
    x_norm = np.sqrt(n_cols * (n_cols * n_cols - 1.0) / 12.0)
    return (x_centered @ y_centered) / (x_norm * y_norm)


def run_exact_patient_permutation(m3_mat: np.ndarray, m4_mat: np.ndarray, clin_mat: np.ndarray):
    """Enumerate all 2^19 = 524,288 patient-level M3<->M4 swaps for both:
      - mean_pair_delta_rho (channel-stratified mean Spearman Δρ across 8 pairs)
      - pooled_delta_rho (unstratified 152-obs Spearman Δρ)
    """
    n_pt, n_ch = m3_mat.shape
    assert n_pt == 19 and n_ch == 8
    n_total = 1 << n_pt  # 524,288

    # Pre-rank fixed clinical vectors (pooled and per-channel)
    y_flat = clin_mat.ravel()
    y_rank_pool = rankdata(y_flat, method="average")
    y_cent_pool = y_rank_pool - np.mean(y_rank_pool)
    y_norm_pool = float(np.sqrt(np.sum(y_cent_pool ** 2)))

    y_cent_ch = []
    y_norm_ch = []
    for ch in range(n_ch):
        yr = rankdata(clin_mat[:, ch], method="average")
        yc = yr - np.mean(yr)
        y_cent_ch.append(yc)
        y_norm_ch.append(float(np.sqrt(np.sum(yc ** 2))))

    obs_rho_m3 = float(spearmanr(m3_mat.ravel(), y_flat)[0])
    obs_rho_m4 = float(spearmanr(m4_mat.ravel(), y_flat)[0])
    obs_pooled_delta = obs_rho_m4 - obs_rho_m3

    obs_pair_m3 = np.array([spearmanr(m3_mat[:, ch], clin_mat[:, ch])[0] for ch in range(n_ch)])
    obs_pair_m4 = np.array([spearmanr(m4_mat[:, ch], clin_mat[:, ch])[0] for ch in range(n_ch)])
    obs_pair_delta = float(np.mean(obs_pair_m4 - obs_pair_m3))

    perm_pair_deltas = np.zeros(n_total, dtype=np.float64)
    perm_pooled_deltas = np.empty(n_total, dtype=np.float64)
    chunk_size = 16384
    bit_shifts = np.arange(n_pt, dtype=np.uint32)

    t0 = time.perf_counter()
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        ids = np.arange(start, end, dtype=np.uint32)[:, None]
        swap = ((ids >> bit_shifts) & 1).astype(bool)  # (B, 19)
        swap_3d = swap[:, :, None]                     # (B, 19, 1)

        p_m3_3d = np.where(swap_3d, m4_mat[None, :, :], m3_mat[None, :, :])
        p_m4_3d = np.where(swap_3d, m3_mat[None, :, :], m4_mat[None, :, :])

        # Channel-stratified mean Δρ across the 8 channel pairs
        pair_sum = np.zeros(end - start, dtype=np.float64)
        for ch in range(n_ch):
            r3_c = _fast_spearman_against_fixed_y(p_m3_3d[:, :, ch], y_cent_ch[ch], y_norm_ch[ch])
            r4_c = _fast_spearman_against_fixed_y(p_m4_3d[:, :, ch], y_cent_ch[ch], y_norm_ch[ch])
            pair_sum += (r4_c - r3_c)
        perm_pair_deltas[start:end] = pair_sum / n_ch

        # Pooled 152-obs Δρ
        p_m3_flat = p_m3_3d.reshape(-1, n_pt * n_ch)
        p_m4_flat = p_m4_3d.reshape(-1, n_pt * n_ch)
        r3_p = _fast_spearman_against_fixed_y(p_m3_flat, y_cent_pool, y_norm_pool)
        r4_p = _fast_spearman_against_fixed_y(p_m4_flat, y_cent_pool, y_norm_pool)
        perm_pooled_deltas[start:end] = r4_p - r3_p

        if start == 0:
            for k in range(8):
                ref_pool = spearmanr(p_m4_flat[k], y_flat)[0] - spearmanr(p_m3_flat[k], y_flat)[0]
                ref_pair = np.mean([
                    spearmanr(p_m4_3d[k, :, c], clin_mat[:, c])[0]
                    - spearmanr(p_m3_3d[k, :, c], clin_mat[:, c])[0]
                    for c in range(n_ch)
                ])
                assert abs(perm_pooled_deltas[k] - ref_pool) < 1e-12
                assert abs(perm_pair_deltas[k] - ref_pair) < 1e-12

    elapsed = time.perf_counter() - t0
    return {
        "obs_rho_m3": obs_rho_m3,
        "obs_rho_m4": obs_rho_m4,
        "obs_pooled_delta": obs_pooled_delta,
        "obs_pair_delta": obs_pair_delta,
        "perm_pair_deltas": perm_pair_deltas,
        "perm_pooled_deltas": perm_pooled_deltas,
        "pair_p_two_sided": float(np.mean(np.abs(perm_pair_deltas) >= abs(obs_pair_delta) - 1e-15)),
        "pair_p_one_sided": float(np.mean(perm_pair_deltas <= obs_pair_delta + 1e-15)),
        "pooled_p_two_sided": float(np.mean(np.abs(perm_pooled_deltas) >= abs(obs_pooled_delta) - 1e-15)),
        "pooled_p_one_sided": float(np.mean(perm_pooled_deltas <= obs_pooled_delta + 1e-15)),
        "elapsed_sec": elapsed,
    }


def run_hemisphere_permutation(
    m3_mat: np.ndarray,
    m4_mat: np.ndarray,
    clin_mat: np.ndarray,
    obs_pair_delta: float,
    obs_pooled_delta: float,
    n_perm: int = N_HEMI_PERM,
    seed: int = SEED,
):
    """50,000-iteration hemisphere-cluster permutation ((19, 2) independent swaps)."""
    rng = np.random.default_rng(seed)
    n_pt, n_ch = m3_mat.shape

    y_flat = clin_mat.ravel()
    y_rank_pool = rankdata(y_flat, method="average")
    y_cent_pool = y_rank_pool - np.mean(y_rank_pool)
    y_norm_pool = float(np.sqrt(np.sum(y_cent_pool ** 2)))

    y_cent_ch = []
    y_norm_ch = []
    for ch in range(n_ch):
        yr = rankdata(clin_mat[:, ch], method="average")
        yc = yr - np.mean(yr)
        y_cent_ch.append(yc)
        y_norm_ch.append(float(np.sqrt(np.sum(yc ** 2))))

    hemi_pair_deltas = np.empty(n_perm, dtype=np.float64)
    hemi_pooled_deltas = np.empty(n_perm, dtype=np.float64)

    chunk_size = 10000
    for start in range(0, n_perm, chunk_size):
        end = min(start + chunk_size, n_perm)
        b = end - start
        swap_h = rng.integers(0, 2, size=(b, n_pt, 2)).astype(bool)
        swap_ch = np.repeat(swap_h, 4, axis=2)  # (B, 19, 8)

        p_m3_3d = np.where(swap_ch, m4_mat[None, :, :], m3_mat[None, :, :])
        p_m4_3d = np.where(swap_ch, m3_mat[None, :, :], m4_mat[None, :, :])

        pair_sum = np.zeros(b, dtype=np.float64)
        for ch in range(n_ch):
            r3_c = _fast_spearman_against_fixed_y(p_m3_3d[:, :, ch], y_cent_ch[ch], y_norm_ch[ch])
            r4_c = _fast_spearman_against_fixed_y(p_m4_3d[:, :, ch], y_cent_ch[ch], y_norm_ch[ch])
            pair_sum += (r4_c - r3_c)
        hemi_pair_deltas[start:end] = pair_sum / n_ch

        p_m3_flat = p_m3_3d.reshape(b, n_pt * n_ch)
        p_m4_flat = p_m4_3d.reshape(b, n_pt * n_ch)
        r3_p = _fast_spearman_against_fixed_y(p_m3_flat, y_cent_pool, y_norm_pool)
        r4_p = _fast_spearman_against_fixed_y(p_m4_flat, y_cent_pool, y_norm_pool)
        hemi_pooled_deltas[start:end] = r4_p - r3_p

    return {
        "pair_p_two_sided": float(np.mean(np.abs(hemi_pair_deltas) >= abs(obs_pair_delta) - 1e-15)),
        "pooled_p_two_sided": float(np.mean(np.abs(hemi_pooled_deltas) >= abs(obs_pooled_delta) - 1e-15)),
    }


# ===========================================================================
# 7. Patient-Block Bootstrap (N=10,000) & Per-Pair Correlations
# ===========================================================================
def run_patient_block_bootstrap(
    m3_mat: np.ndarray,
    m4_mat: np.ndarray,
    clin_mat: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
):
    """Resample whole patients (idx = rng.integers(0, 19, size=19)) and take all
    8 channels of those 19 sampled patients."""
    rng = np.random.default_rng(seed)
    n_pt, n_ch = m3_mat.shape
    boot_pair_d = np.empty(n_bootstrap, dtype=np.float64)
    boot_pooled_d = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n_pt, size=n_pt)
        m3_b = m3_mat[idx]
        m4_b = m4_mat[idx]
        cl_b = clin_mat[idx]

        # Channel-stratified mean Δρ across 8 pairs
        pair_ds = [
            spearmanr(m4_b[:, ch], cl_b[:, ch])[0] - spearmanr(m3_b[:, ch], cl_b[:, ch])[0]
            for ch in range(n_ch)
        ]
        boot_pair_d[b] = float(np.mean(pair_ds))

        # Unstratified pooled 152-obs Δρ
        boot_pooled_d[b] = float(
            spearmanr(m4_b.ravel(), cl_b.ravel())[0]
            - spearmanr(m3_b.ravel(), cl_b.ravel())[0]
        )

    def _summarize(arr):
        p_ge0 = float(np.mean(arr >= 0))
        p_le0 = float(np.mean(arr <= 0))
        return {
            "dist": arr,
            "ci_lo": float(np.percentile(arr, 2.5)),
            "ci_hi": float(np.percentile(arr, 97.5)),
            "p_two_sided": float(2.0 * min(p_ge0, p_le0)),
            "p_one_sided": p_ge0,
        }

    return {
        "pair": _summarize(boot_pair_d),
        "pooled": _summarize(boot_pooled_d),
    }


def compute_per_pair_stats(m3_mat: np.ndarray, m4_mat: np.ndarray, clin_mat: np.ndarray):
    """Compute Spearman rho per channel pair (8 pairs) for M3 and M4."""
    pair_rows = []
    for ch in range(8):
        r3, p3 = spearmanr(m3_mat[:, ch], clin_mat[:, ch])
        r4, p4 = spearmanr(m4_mat[:, ch], clin_mat[:, ch])
        pair_rows.append({
            "pair": PAIR_LABELS[ch],
            "rho_m3": float(r3),
            "p_m3": float(p3),
            "rho_m4": float(r4),
            "p_m4": float(p4),
            "delta_rho": float(r4 - r3),
        })
    return pd.DataFrame(pair_rows)


# ===========================================================================
# 8. Publication Summary Figure (dpi=300)
# ===========================================================================
def plot_summary_figure(exact_res, hemi_res, boot_res, model_res, pair_df):
    """Save 2-panel patient-clustered summary figure at dpi=300."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    perm_deltas = exact_res["perm_pair_deltas"]
    obs_delta = exact_res["obs_pair_delta"]

    # Panel A: Exact 2^19 Patient-Cluster Permutation Null (Channel-Stratified Mean Δρ)
    bins_a = np.linspace(perm_deltas.min(), perm_deltas.max(), 55)
    ax1.hist(
        perm_deltas,
        bins=bins_a,
        color="#E67E22",
        edgecolor="white",
        alpha=0.80,
        label="Exact patient-cluster H0 (2^19 = 524,288)",
    )
    ax1.axvline(
        obs_delta,
        color="#C0392B",
        linestyle="--",
        linewidth=2.2,
        label=f"Observed mean pair Δρ = {obs_delta:+.3f}",
    )
    ax1.axvline(0.0, color="#555555", linestyle="-", linewidth=1.1)

    annot_a = (
        f"Channel-stratified mean Δρ (8 pairs, 19 patients)\n"
        f"  Exact cluster perm P (2-sided) = {exact_res['pair_p_two_sided']:.4f}\n"
        f"  Exact cluster perm P (1-sided) = {exact_res['pair_p_one_sided']:.4f}\n"
        f"  Hemi-cluster perm P (2-sided)  = {hemi_res['pair_p_two_sided']:.4f}\n"
        f"LMM (1|patient) + C(channel):\n"
        f"  β_int = {model_res['lmm_beta']:+.4f}, P_Wald = {model_res['lmm_p_wald']:.4f}\n"
        f"  Cluster-robust OLS P = {model_res['ols_p_cluster']:.4f}"
    )
    ax1.text(
        0.03,
        0.97,
        annot_a,
        transform=ax1.transAxes,
        fontsize=8.0,
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFDF5", edgecolor="#999999", alpha=0.92),
    )
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.30)
    ax1.set_xlabel("Mean Spearman Δρ (M4 − M3) across 8 cylindrical-lead pairs")
    ax1.set_ylabel("Configurations")
    ax1.set_title("A. Exact Patient-Cluster Session Permutation (2^19)")
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.90)

    # Panel B: Patient-Block Bootstrap Distribution
    boot_p = boot_res["pair"]
    boot_d = boot_p["dist"]
    bins_b = np.linspace(boot_d.min(), boot_d.max(), 50)
    ax2.hist(
        boot_d,
        bins=bins_b,
        color="#2E86C1",
        edgecolor="white",
        alpha=0.80,
        label=f"Patient-block bootstrap (N = {N_BOOTSTRAP:,})",
    )
    ax2.axvline(obs_delta, color="#C0392B", linestyle="--", linewidth=2.0, label=f"Observed mean Δρ = {obs_delta:+.3f}")
    ax2.axvline(boot_p["ci_lo"], color="#1B4F72", linestyle=":", linewidth=1.7, label=f"95% CI [{boot_p['ci_lo']:+.3f}, {boot_p['ci_hi']:+.3f}]")
    ax2.axvline(boot_p["ci_hi"], color="#1B4F72", linestyle=":", linewidth=1.7)
    ax2.axvline(0.0, color="#555555", linestyle="-", linewidth=1.1)

    n_better = int((pair_df["delta_rho"] < 0).sum())
    annot_b = (
        f"Patient-block bootstrap (19 clusters)\n"
        f"  95% CI = [{boot_p['ci_lo']:+.3f}, {boot_p['ci_hi']:+.3f}]\n"
        f"  Bootstrap P (2-sided) = {boot_p['p_two_sided']:.4f}\n"
        f"Pooled 152-obs Spearman:\n"
        f"  M3 ρ = {exact_res['obs_rho_m3']:+.3f}, M4 ρ = {exact_res['obs_rho_m4']:+.3f}\n"
        f"  Pair sign consistency: {n_better}/8 pairs"
    )
    ax2.text(
        0.03,
        0.97,
        annot_b,
        transform=ax2.transAxes,
        fontsize=8.0,
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F9FD", edgecolor="#999999", alpha=0.92),
    )
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.30)
    ax2.set_xlabel("Mean Spearman Δρ (M4 − M3) across 8 cylindrical-lead pairs")
    ax2.set_ylabel("Bootstrap Replicates")
    ax2.set_title("B. Patient-Block Bootstrap (Whole-Patient Resampling)")
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.90)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig_mixed_bootstrap.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure (dpi=300): {fig_path}")
    return fig_path


# ===========================================================================
# 9. Main
# ===========================================================================
def main():
    print("=" * 74)
    print("  Cluster-Valid Single-Channel Analysis: M3 vs M4 Clinical Correlation")
    print("=" * 74)

    clinical = load_clinical()
    m3_off = pseudo_load_per_pair(config.DIR_MONO_OFF)
    m3_on = pseudo_load_per_pair(config.DIR_MONO_ON)
    m4_off = hw_load_per_channel(config.DIR_BIP_OFF)
    m4_on = hw_load_per_channel(config.DIR_BIP_ON)

    patients = sorted(
        set(m3_off) & set(m3_on) & set(m4_off) & set(m4_on) & set(clinical)
    )
    assert len(patients) == 19, f"Expected 19 matched patients, got {len(patients)}"

    df, m3_mat, m4_mat, clin_mat = build_dataframe_and_matrices(
        m3_off, m3_on, m4_off, m4_on, clinical, patients
    )

    model_res = fit_cluster_models(df)
    exact_res = run_exact_patient_permutation(m3_mat, m4_mat, clin_mat)
    hemi_res = run_hemisphere_permutation(
        m3_mat, m4_mat, clin_mat,
        exact_res["obs_pair_delta"],
        exact_res["obs_pooled_delta"],
    )
    boot_res = run_patient_block_bootstrap(m3_mat, m4_mat, clin_mat)
    pair_df = compute_per_pair_stats(m3_mat, m4_mat, clin_mat)

    n_pairs_m4_better = int((pair_df["delta_rho"] < 0).sum())

    stats_rows = [
        ("pooled_rho_m3", exact_res["obs_rho_m3"]),
        ("pooled_rho_m4", exact_res["obs_rho_m4"]),
        ("delta_rho", exact_res["obs_pooled_delta"]),
        ("mean_pair_rho_m3", float(pair_df["rho_m3"].mean())),
        ("mean_pair_rho_m4", float(pair_df["rho_m4"].mean())),
        ("mean_pair_delta_rho", exact_res["obs_pair_delta"]),
        ("boot_ci_lo", boot_res["pair"]["ci_lo"]),
        ("boot_ci_hi", boot_res["pair"]["ci_hi"]),
        ("boot_p_two_sided", boot_res["pair"]["p_two_sided"]),
        ("boot_p_one_sided", boot_res["pair"]["p_one_sided"]),
        ("exact_perm_p_two_sided", exact_res["pair_p_two_sided"]),
        ("exact_perm_p_one_sided", exact_res["pair_p_one_sided"]),
        ("hemi_perm_p_two_sided", hemi_res["pair_p_two_sided"]),
        ("pooled_boot_ci_lo", boot_res["pooled"]["ci_lo"]),
        ("pooled_boot_ci_hi", boot_res["pooled"]["ci_hi"]),
        ("pooled_boot_p_two_sided", boot_res["pooled"]["p_two_sided"]),
        ("pooled_boot_p_one_sided", boot_res["pooled"]["p_one_sided"]),
        ("pooled_exact_perm_p_two_sided", exact_res["pooled_p_two_sided"]),
        ("pooled_exact_perm_p_one_sided", exact_res["pooled_p_one_sided"]),
        ("pooled_hemi_perm_p_two_sided", hemi_res["pooled_p_two_sided"]),
        ("n_pairs_m4_better", n_pairs_m4_better),
        ("lmm_beta_interaction", model_res["lmm_beta"]),
        ("lmm_p_wald", model_res["lmm_p_wald"]),
        ("lmm_p_lrt", model_res["lrt_p"]),
        ("lmm_re_patient_var", model_res["lmm_re_var"]),
        ("lmm_p_cluster", model_res["ols_p_cluster"]),
        ("ols_ci_cluster_lo", model_res["ols_ci_lo"]),
        ("ols_ci_cluster_hi", model_res["ols_ci_hi"]),
    ]
    stats_df = pd.DataFrame(stats_rows, columns=["metric", "value"])
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    csv_out = AUDIT_DIR / "single_channel_cluster_stats.csv"
    stats_df.to_csv(csv_out, index=False)

    print("\n=== Per-Pair Spearman Correlations ===")
    print(pair_df.to_string(index=False))
    print("\n=== Single-Channel Cluster-Valid Stats ===")
    print(stats_df.to_string(index=False))
    print(f"\nExact 2^19 permutation runtime: {exact_res['elapsed_sec']:.2f} s")

    plot_summary_figure(exact_res, hemi_res, boot_res, model_res, pair_df)
    return stats_df


if __name__ == "__main__":
    main()
