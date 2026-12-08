"""
Statistical tests -- corresponds to cellPairWilcox, fdr_bh, ICC_A1,
runFriedmanBlock, and printDimReport in the MATLAB code.

Key improvements over MATLAB:
  - Effect size: matched-pairs rank-biserial correlation (standard for
    paired Wilcoxon) instead of non-standard W/(n(n+1)/2).
  - ICC_A1: identical McGraw & Wong (1996) formula, safer edge cases.
  - FDR: Benjamini-Hochberg, identical procedure.
"""

from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare, f as f_dist, rankdata


# ---------------------------------------------------------------------------
# Paired Wilcoxon signed-rank with standard effect size
# ---------------------------------------------------------------------------
def wilcox_pair(x: np.ndarray, y: np.ndarray,
                 x_name: str = "Mono", y_name: str = "Bip") -> tuple[float, float, str]:
    """
    Paired Wilcoxon signed-rank test.

    Returns (pval, effect_size, direction).
    Effect size: matched-pairs rank-biserial correlation r in [-1, +1].

    x_name, y_name: labels used to format the direction string
      (e.g. "R>L" / "L>R", "C1>C2" / "C2>C1", "Low>High" / "High>Low").
      Defaults remain "Mono"/"Bip" for backward compatibility.
    """
    v = ~np.isnan(x) & ~np.isnan(y)
    if v.sum() < 5:
        return np.nan, np.nan, ""

    diff = x[v] - y[v]
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 1.0, 0.0, "Equal"

    n = len(diff)
    try:
        pval = wilcoxon(x[v], y[v], alternative="two-sided", method="exact").pvalue
    except Exception:
        pval = wilcoxon(x[v], y[v], alternative="two-sided", method="approx").pvalue

    # Rank-biserial correlation (standard for paired Wilcoxon).
    # Use rankdata for proper tie handling (average ranks for ties).
    ranks   = rankdata(np.abs(diff))
    W_minus = np.sum(ranks[diff < 0])
    W_max   = n * (n + 1) / 2
    es = 1.0 - (2.0 * W_minus) / W_max

    direction = f"{x_name}>{y_name}" if np.mean(x[v]) > np.mean(y[v]) \
           else f"{y_name}>{x_name}"
    return pval, es, direction


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR
# ---------------------------------------------------------------------------
def fdr_bh(pvals: np.ndarray, q: float = 0.05) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Benjamini-Hochberg FDR. Returns (h, crit_p, adj_p)."""
    shape  = pvals.shape
    pvals  = np.asarray(pvals, dtype=float).ravel()
    valid  = ~np.isnan(pvals)
    p_ok   = pvals[valid]
    if len(p_ok) == 0:
        return (np.zeros(shape, dtype=int), np.full(shape, np.nan), np.full(shape, np.nan))

    m        = len(p_ok)
    sort_idx = np.argsort(p_ok)
    p_sorted = p_ok[sort_idx]
    adj_s    = np.empty(m)
    adj_s[-1] = p_sorted[-1]
    for i in range(m - 2, -1, -1):
        adj_s[i] = min(p_sorted[i] * m / (i + 1), adj_s[i + 1])

    thresholds = (np.arange(1, m + 1) / m) * q
    below = p_sorted <= thresholds
    h_sorted = np.zeros(m, dtype=bool)
    if np.any(below):
        max_idx = np.where(below)[0][-1]
        h_sorted[:max_idx + 1] = True

    unsort_idx = np.argsort(sort_idx)
    adj_p = np.full(len(pvals), np.nan)
    adj_p[valid]  = adj_s[unsort_idx]
    h = np.zeros(len(pvals), dtype=int)
    h[valid] = h_sorted[unsort_idx].astype(int)
    return h.reshape(shape), np.full(len(pvals), np.nan).reshape(shape), adj_p.reshape(shape)


# ---------------------------------------------------------------------------
# ICC(A,1) -- McGraw & Wong (1996)
# ---------------------------------------------------------------------------
def icc_a1(data: np.ndarray) -> tuple[float, float, float, float, float]:
    """
    ICC(A,1) two-way random, absolute agreement, single measurement.

    data: (nSubjects, 2) -- col0=mono, col1=bipolar.
    Returns (icc, F, p, lower_CI, upper_CI).
    """
    valid = ~np.any(np.isnan(data), axis=1)
    data  = data[valid, :]
    n, k  = data.shape
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    sm = data.mean(axis=1, keepdims=True)
    gm = data.mean()
    MS_subj = k * np.sum((sm - gm) ** 2) / (n - 1)
    resid   = data - sm
    MS_err  = np.sum(resid ** 2) / (n * (k - 1))

    icc = (MS_subj - MS_err) / (MS_subj + (k - 1) * MS_err)

    if MS_err > 0:
        F = MS_subj / MS_err
        df1, df2 = n - 1, n * (k - 1)
        p = 1.0 - f_dist.cdf(F, df1, df2)
    else:
        F = np.inf; p = 0.0

    df1, df2 = n - 1, n * (k - 1)
    if MS_err > 0 and df1 > 0 and df2 > 0:
        FL = F / f_dist.ppf(0.975, df1, df2)
        FU = F * f_dist.ppf(0.975, df2, df1)
        lb = (FL - 1) / (FL + k - 1)
        ub = (FU - 1) / (FU + k - 1)
    else:
        lb = ub = np.nan

    return (max(-1.0, min(1.0, icc)), F, p,
            max(-1.0, min(1.0, lb)), max(-1.0, min(1.0, ub)))


# ---------------------------------------------------------------------------
# Friedman test + FDR-Wilcoxon post-hoc (shared by D3, Global, SNR)
# ---------------------------------------------------------------------------
_PAIRS_6 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def friedman_posthoc(data: np.ndarray, labels_4: list[str],
                     header: str = "") -> None:
    """Friedman test on (n_patients, 4) data, then FDR-Wilcoxon post-hoc.

    Rows with any NaN are excluded.  Requires ≥3 complete rows.

    labels_4: 4 column labels used for pairwise direction strings.
    header:   printed prefix (e.g. "  [OFF] Theta          Right").
    """
    valid = ~np.any(np.isnan(data), axis=1)
    data_clean = data[valid, :]
    n = data_clean.shape[0]
    if n < 3:
        print(f"{header}: insufficient data (N={n})")
        return

    _, p_omnibus = friedmanchisquare(*[data_clean[:, j] for j in range(4)])
    star = sig_star(p_omnibus)
    print(f"{header}: Friedman p={p_omnibus:.4f} (N={n}){star}")

    if p_omnibus >= 0.05:
        return

    p_vals = []
    results = []
    for a, b in _PAIRS_6:
        pv, es, dr = wilcox_pair(data_clean[:, a], data_clean[:, b],
                                 x_name=labels_4[a], y_name=labels_4[b])
        p_vals.append(pv if not np.isnan(pv) else 1.0)
        results.append((pv, es, dr, labels_4[a], labels_4[b]))

    _, _, p_adj = fdr_bh(np.array(p_vals))
    shown = False
    for idx, (pv, es, dr, la, lb) in enumerate(results):
        pa = p_adj[idx] if not np.isnan(p_adj[idx]) else 1.0
        if pa < 0.05:
            if not shown:
                print(f"    Significant pairwise (Wilcoxon, FDR-corrected):")
                shown = True
            print(f"      {la} vs {lb}: p(adj)={pa:.4f} ES={es:+.3f} "
                  f"({dr}) {sig_star(pa)}")


# ---------------------------------------------------------------------------
# Friedman test block (D3 / Global) — iterates features × hemispheres
# ---------------------------------------------------------------------------
def run_friedman_block(bip_mat: np.ndarray, feature_labels: list[str],
                       ch_labels_r: list[str], ch_labels_l: list[str],
                       state_name: str) -> None:
    """Run Friedman test per feature across 4 bilateral bipolar pairs.

    Post-hoc: 6 pairwise Wilcoxon signed-rank tests with FDR correction,
    performed only when the omnibus Friedman test is significant (p < 0.05).
    """
    for f in range(len(feature_labels)):
        for hemi, col_start, labels in [
            ("Right", 0, ch_labels_r),
            ("Left",  4, ch_labels_l),
        ]:
            d = bip_mat[:, col_start:col_start + 4, f]
            header = f"  [{state_name}] {feature_labels[f]:<14} {hemi}"
            friedman_posthoc(d, labels, header)


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------
def sig_star(p: float) -> str:
    """Significance stars."""
    if np.isnan(p): return ""
    if p < 0.001:   return "***"
    if p < 0.01:    return "**"
    if p < 0.05:    return "*"
    return ""


def print_dim_report(dim_name: str, pair_labels: list[str],
                     feature_labels: list[str], p_raw: np.ndarray,
                     p_adj: np.ndarray, es: np.ndarray,
                     dir_cell: np.ndarray, state_name: str,
                     n_patients: int) -> None:
    """Standardised dimension report."""
    print(f"\n{'─' * 54}")
    print(f"【{dim_name} — {state_name}】(N={n_patients})")
    print(f"{'─' * 54}")
    n_pairs  = p_raw.shape[0]
    n_feat   = p_raw.shape[1]
    nsr = nsa = 0
    for i in range(n_pairs):
        print(f"  {pair_labels[i]}:")
        for f in range(n_feat):
            if np.isnan(p_raw[i, f]):
                print(f"    {feature_labels[f]:<14} | (insufficient data)")
                continue
            sr = " *" if p_raw[i, f] < 0.05 else ""
            sa = " o" if (not np.isnan(p_adj[i, f]) and p_adj[i, f] < 0.05) else ""
            print(f"    {feature_labels[f]:<14} | p={p_raw[i,f]:.4f} | "
                  f"p(FDR)={p_adj[i,f]:.4f} | ES={es[i,f]:.3f} | "
                  f"{dir_cell[i,f]}{sr}{sa}")
            nsr += int(p_raw[i, f] < 0.05)
            nsa += int(not np.isnan(p_adj[i, f]) and p_adj[i, f] < 0.05)
    print(f"  -- Summary: uncorrected {nsr}/{n_pairs*n_feat}, FDR {nsa}/{n_pairs*n_feat}")
