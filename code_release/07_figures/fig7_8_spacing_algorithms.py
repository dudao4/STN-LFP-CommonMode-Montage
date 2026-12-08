# -*- coding: utf-8 -*-
"""Figure 7 (individual beta peak frequency + inter-contact spacing) and
Figure 8 (clinical gradient + twelve-algorithm forest) at 300 dpi."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

A = Path(r"./project_root\_audit")
FIG = A / "figs"
COL = {"M1": "#d95f02", "M3": "#1b9e77", "M4": "#0570b0"}

# ---------------- Figure 7 ----------------
pk = pd.read_csv(A / "peak_strict.csv")
sp = pd.read_csv(A / "bipolar_spacing_depth.csv")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
ax = axes[0]
pv = pk[pk.state == "off"].pivot_table(index=["patient", "channel"], columns="method",
                                        values="peak_freq").dropna(subset=["M3", "M4"])
ax.scatter(pv.M4, pv.M3, s=16, alpha=0.6, color=COL["M3"], label="M3 vs M4")
lim = [10, 36]
ax.plot(lim, lim, "k--", lw=0.8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Peak frequency, M4 hardware (Hz)")
ax.set_ylabel("Peak frequency, M3 subtraction (Hz)")
md = float((pv.M3 - pv.M4).abs().median())
ax.set_title(f"A. Individual beta peak: median |M3 − M4| = {md:.2f} Hz", fontsize=9.8)
ax.grid(alpha=0.25, lw=0.4)

ax = axes[1]
steps = np.array([1, 2, 3])
offsets = {("off", "M3"): -0.055, ("off", "M4"): +0.055, ("on", "M3"): -0.055, ("on", "M4"): +0.055}
styles = {
    ("off", "M3"): (COL["M3"], "o", "-", "M3 OFF"),
    ("off", "M4"): (COL["M4"], "s", "-", "M4 OFF"),
    ("on",  "M3"): (COL["M3"], "o", "--", "M3 ON"),
    ("on",  "M4"): (COL["M4"], "s", "--", "M4 ON"),
}
for st in ["off", "on"]:
    for meth in ["M3", "M4"]:
        d = sp[(sp.state == st) & (sp.method == meth)]
        cols_s = ["step1_log_beta", "step2_log_beta", "step3_log_beta"]
        meds = [d[c].median() for c in cols_s]
        q25 = [d[c].quantile(0.25) for c in cols_s]
        q75 = [d[c].quantile(0.75) for c in cols_s]
        col, mk, ls, lab = styles[(st, meth)]
        xpos = steps + offsets[(st, meth)]
        yerr = [np.array(meds) - np.array(q25), np.array(q75) - np.array(meds)]
        ax.errorbar(xpos, meds, yerr=yerr, fmt=mk + ls, color=col, lw=1.6,
                    ms=5.5, capsize=3, alpha=0.88, label=lab)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(["1 step\n(7+6−)", "2 steps\n(5+7− / 6+8−)", "3 steps\n(8+5−)"])
ax.set_xlabel("Inter-contact spacing (clean left STN lead)")
ax.set_ylabel(r"$\log_{10}(\mathrm{beta\ power}\ [\mu\mathrm{V}^2])$")
ax.set_title("B. Bipolar spacing: OFF saturation vs ON inversion", fontsize=9.8)
ax.legend(fontsize=8, frameon=False, ncol=2, handlelength=2.8)
ax.grid(alpha=0.22, lw=0.4)
fig.tight_layout()
fig.savefig(FIG / "fig7_peak_gradient.png", dpi=300)
fig.savefig(FIG / "fig7_peak_gradient.pdf")
plt.close(fig)

# ---------------- Figure 8 ----------------
fo = pd.read_csv(A / "forest_clinical.csv")
cs = pd.read_csv(A / "clinical_appendicular_sensitivity.csv")
cs_neck = cs[cs.scale_variant == "items_3.3_3.8_with_neck"].set_index("method")
m1_rho = float(cs_neck.loc["M1", "mean_rho"])
m2_rho = float(cs_neck.loc["M2", "mean_rho"])
m3_rho = float(fo[fo.method == "M3"].rho.iloc[0])
m4_rho = float(fo[fo.method == "M4"].rho.iloc[0])
clin_vals = {"M1": m1_rho, "M2": m2_rho, "M3": m3_rho, "M4": m4_rho}

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6),
                         gridspec_kw={"width_ratios": [1, 1.55]})
ax = axes[0]
names = ["M1", "M2", "M3", "M4"]
vals = [clin_vals[n] for n in names]
cols = ["#c0392b", "#e67e22", COL["M3"], COL["M4"]]
ax.bar(names, vals, color=cols, alpha=0.85, width=0.58)
ax.axhline(0, color="k", lw=1)
ax.set_ylim(-0.50, 0.20)
ax.set_ylabel(r"Spearman $\rho$ ($\Delta\beta_{\mathrm{rel}}$ vs MDS-UPDRS-III imp.)")
ax.set_title("A. Direction reverses across montages")
for i, v in enumerate(vals):
    off = 0.015 if v > 0 else -0.015
    ax.text(i, v + off, f"{v:+.2f}", ha="center", va="bottom" if v > 0 else "top", fontsize=8.5)
ax.grid(alpha=0.22, axis="y", lw=0.4)

ax = axes[1]
s = fo.sort_values("rho").reset_index(drop=True)
y = np.arange(len(s))
colors = ["#0570b0" if m == "M4" else ("#1b9e77" if m in ("M3", "CAR") else "#888") for m in s.method]
ax.hlines(y, s.lo, s.hi, color=colors, lw=1.5, alpha=0.85)
ax.scatter(s.rho, y, color=colors, s=42, zorder=3, edgecolor="k", lw=0.4)
ax.axvline(0, color="k", lw=0.8, ls="--")
labels = ["M3 (=CAR)" if m == "M3" else ("CAR (=M3)" if m == "CAR" else m) for m in s.method]
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("Clinical rho, bootstrap 95% CI")
ax.set_title("B. Twelve algorithms: intervals overlap")
ax.grid(alpha=0.22, axis="x", lw=0.4)
fig.tight_layout()
fig.savefig(FIG / "fig8_clinical_algorithms.png", dpi=300)
fig.savefig(FIG / "fig8_clinical_algorithms.pdf")
plt.close(fig)
print("fig7, fig8 written")
