# -*- coding: utf-8 -*-
"""Generate Supplementary Figure S2 (6 temporal-ordering metrics across M1, M3, M4
and their Cohen's d equivalence forest) at 300 dpi and the combined TOST table."""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"./project_root")
A = ROOT / "_audit"
FIG = A / "figs"

tm = pd.read_csv(A / "time_metrics.csv")
tt = pd.read_csv(A / "time_tests.csv")
tr = pd.read_csv(A / "tost_results.csv")

# ---------------- 1. Combined TOST table (excluding duplicate log_beta_abs, including p_tost) ----------------
tr_clean = tr[tr.feature != "log_beta_abs"].copy()
tr_clean["domain"] = np.where(tr_clean.feature.isin(
    ["kurtosis", "skewness", "transient_rate", "zero_cross_rate"]),
    "Amplitude / moment", "Spectral")
tr_clean = tr_clean[["domain", "state", "feature", "n", "mean_diff",
                     "cohens_d", "d_ci_lo", "d_ci_hi", "p_tost", "equivalent"]]

tt_m3 = tt[tt.contrast == "M3_vs_M4"].copy()
tt_m3["domain"] = "Temporal ordering"
tt_m3 = tt_m3.rename(columns={"metric": "feature"})[
    ["domain", "state", "feature", "n", "mean_diff",
     "cohens_d", "d_ci_lo", "d_ci_hi", "p_tost", "equivalent"]]

tost_all = pd.concat([tr_clean, tt_m3], ignore_index=True)
tost_all.to_csv(A / "tost_combined.csv", index=False)
print("=== Combined TOST summary (M3 vs M4, |d| < 0.5) ===")
for (dom, st), g in tost_all.groupby(["domain", "state"]):
    print(f"  {dom:20s} [{st:5s}]: {int(g.equivalent.sum())}/{len(g)} equivalent")

# ---------------- 2. Supplementary Figure S2 ----------------
METRICS = [
    ("hjorth_mobility", "Hjorth mobility"),
    ("hjorth_complexity", "Hjorth complexity"),
    ("acf_time", "ACF 1/e decay time (s)"),
    ("zc_iv_cv", "ZC interval CV"),
    ("perm_entropy", "Permutation entropy"),
    ("crest", "Crest factor"),
]
COL = {"M1": "#d95f02", "M3": "#1b9e77", "M4": "#0570b0"}

fig = plt.figure(figsize=(13.2, 6.6))
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.35], wspace=0.32, hspace=0.38)
# Extra gap before column 3 for y-tick labels of the forest plot
gs_left = gs[:, :3].subgridspec(2, 3, wspace=0.28, hspace=0.38)
gs_right = gs[:, 3].subgridspec(1, 1)

pv = tm.groupby(["patient", "state", "method"])[[m[0] for m in METRICS]].mean().reset_index()

for idx, (mkey, mlabel) in enumerate(METRICS):
    ax = fig.add_subplot(gs_left[idx // 3, idx % 3])
    data, colors, ticks = [], [], []
    for st in ["off", "on"]:
        for meth in ["M1", "M3", "M4"]:
            vals = pv[(pv.state == st) & (pv.method == meth)][mkey].dropna().values
            data.append(vals)
            colors.append(COL[meth])
            ticks.append(f"{meth}\n{st.upper()}")
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for i, (vals, c) in enumerate(zip(data, colors)):
        ax.scatter(np.random.default_rng(idx * 10 + i).normal(i + 1, 0.06, len(vals)),
                   vals, s=9, color="k", alpha=0.45, zorder=3)
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels(ticks, fontsize=7)
    ax.set_title(mlabel, fontsize=9, weight="bold")
    ax.grid(alpha=0.22, axis="y", lw=0.4)

ax_f = fig.add_subplot(gs_right[0, 0])
pos = ax_f.get_position()
ax_f.set_position([pos.x0 + 0.055, pos.y0, pos.width - 0.055, pos.height])

ax_f.axvspan(-0.5, 0.5, color="#1b9e77", alpha=0.10, label="TOST zone (±0.5 d)")
ax_f.axvline(0, color="k", lw=0.8)
ax_f.axvline(-0.5, color="#1b9e77", lw=0.8, ls="--")
ax_f.axvline(0.5, color="#1b9e77", lw=0.8, ls="--")

short_map = {
    "hjorth_mobility": "Mobility",
    "hjorth_complexity": "Complexity",
    "acf_time": "ACF decay",
    "zc_iv_cv": "ZC int. CV",
    "perm_entropy": "Perm. entropy",
    "crest": "Crest factor",
}

yticks, ylabels = [], []
y_curr = 0
for mkey, mlabel in reversed(METRICS):
    for st in ["on", "off"]:
        for contrast, col, marker, off_y in [
            ("M3_vs_M4", "#1b9e77", "o", -0.14),
            ("M1_vs_M4", "#d95f02", "s", +0.14),
        ]:
            row = tt[(tt.metric == mkey) & (tt.state == st) & (tt.contrast == contrast)]
            if len(row):
                r = row.iloc[0]
                ax_f.hlines(y_curr + off_y, r.d_ci_lo, r.d_ci_hi, color=col, lw=1.4, alpha=0.85)
                ax_f.scatter(r.cohens_d, y_curr + off_y, color=col, marker=marker, s=32,
                             zorder=4, edgecolor="k", lw=0.4)
                if mkey == "perm_entropy" and st == "on" and contrast == "M3_vs_M4":
                    ax_f.text(r.d_ci_hi + 0.06, y_curr + off_y, "* p_FDR\n= 0.0039",
                              va="center", ha="left", fontsize=6.5, color="#1b9e77", weight="bold", linespacing=0.95)
        yticks.append(y_curr)
        ylabels.append(f"{short_map[mkey]} ({st.upper()})")
        y_curr += 1

ax_f.scatter([], [], color="#d95f02", marker="s", s=32, label="M1 vs M4")
ax_f.scatter([], [], color="#1b9e77", marker="o", s=32, label="M3 vs M4")
ax_f.set_yticks(yticks)
ax_f.set_yticklabels(ylabels, fontsize=7.5)
ax_f.set_xlim(ax_f.get_xlim()[0], 2.45)
ax_f.set_xlabel("Cohen's d (90% TOST CI)", fontsize=8.5)
ax_f.set_title("Paired Cohen's d (90% t-TOST CI)", fontsize=9.2, weight="bold", pad=34)
ax_f.legend(fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
ax_f.grid(alpha=0.22, axis="x", lw=0.4)

fig.suptitle("Supplementary Figure S2. Six temporal-ordering metrics across configurations and TOST equivalence intervals",
             fontsize=10.5, weight="bold", y=1.04)
fig.savefig(FIG / "figS2_time_domain.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "figS2_time_domain.pdf", bbox_inches="tight")
plt.close(fig)
print("wrote figS2_time_domain.png and tost_combined.csv")
