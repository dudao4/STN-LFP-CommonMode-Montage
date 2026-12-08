# -*- coding: utf-8 -*-
"""Figures for the CMRR / coherence / null-equivalence evidence chain (300 dpi)."""
import sys
from pathlib import Path
sys.path.insert(0, r"./project_root\代码")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"./project_root\_audit")
FIG = ROOT / "figs"
FIG.mkdir(exist_ok=True)

sp = pd.read_csv(ROOT / "cmrr_spectrum.csv")
co = pd.read_csv(ROOT / "coherence_band.csv")
te = pd.read_csv(ROOT / "tests_all.csv")

# ---- Fig A (Figure 3): CMRR spectrum ----
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for ax, state in zip(axes, ["off", "on"]):
    d = sp[sp.state == state]
    for pair, g in d.groupby("pair"):
        m = g.groupby("freq")["cmrr_db"].median()
        ax.plot(m.index, m.values, lw=1.5, label=pair)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlim(2, 45)
    ax.set_title(f"CMRR spectrum — {state.upper()}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("10·log10(P_mono / P_bip)  [dB]")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.22, lw=0.4)
fig.suptitle("Common-mode rejection ratio vs frequency (median across 19 patients)")
fig.tight_layout()
fig.savefig(FIG / "figA_cmrr_spectrum.png", dpi=300)
fig.savefig(FIG / "figA_cmrr_spectrum.pdf")
plt.close(fig)

# ---- Fig B (Figure 4): coherence (within-STN disjoint vs shared-contact vs inter-hemispheric R-L STN) ----
ih_path = ROOT / "interhemispheric_coherence.csv"
ih = pd.read_csv(ih_path) if ih_path.exists() else None

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharey=True)
rng_b = np.random.default_rng(42)
for ax, state in zip(axes, ["off", "on"]):
    d = co[co.state == state]
    v_m1_in = d[d.method == "M1"].groupby("patient")["beta_coh"].median().values
    v_m4_disj = d[(d.method == "M4") & (d.shared_contact == 0)].groupby("patient")["beta_coh"].median().values
    v_m4_sh = d[(d.method == "M4") & (d.shared_contact == 1)].groupby("patient")["beta_coh"].median().values
    if ih is not None:
        ih_b = ih[(ih.state == state) & (ih.band == "Beta")]
        v_m1_ih = ih_b[ih_b.method == "M1"].groupby("patient")["coh"].median().values
        v_m3_ih = ih_b[ih_b.method == "M3"].groupby("patient")["coh"].median().values
        v_m4_ih = ih_b[ih_b.method == "M4"].groupby("patient")["coh"].median().values
        vals = [v_m1_in, v_m4_disj, v_m4_sh, v_m1_ih, v_m3_ih, v_m4_ih]
        tlabels = [
            "M1 mono\n(within-STN)",
            "M4 disjoint\n(within-STN)",
            "M4 shared-C\n(within-STN)",
            "M1 mono\n(R–L STN)",
            "M3 subtract\n(R–L STN)",
            "M4 bipolar\n(R–L STN)",
        ]
        fcols = ["#d95f02", "#0570b0", "#74a9cf", "#d95f02", "#1b9e77", "#0570b0"]
    else:
        vals = [v_m1_in, v_m4_disj, v_m4_sh]
        tlabels = ["M1 mono\n(within-STN)", "M4 disjoint\n(within-STN)", "M4 shared-C\n(within-STN)"]
        fcols = ["#d95f02", "#0570b0", "#74a9cf"]

    bp = ax.boxplot(vals, tick_labels=tlabels, widths=0.52, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], fcols):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for i, v in enumerate(vals):
        ax.scatter(rng_b.normal(i + 1, 0.055, len(v)), v, s=13, color="k", alpha=0.55, zorder=3)
    ax.axvline(3.5, color="#888", lw=0.8, ls="--")
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Beta-band (13–30 Hz) magnitude-squared coherence")
    ax.set_title(f"DBS {state.upper()}: within-STN (left) vs inter-hemispheric R–L STN (right)",
                 fontsize=9.5, weight="bold")
    ax.tick_params(axis="x", labelsize=7.0)
    ax.grid(alpha=0.22, axis="y", lw=0.4)
fig.tight_layout()
fig.savefig(FIG / "figB_coherence.png", dpi=300)
fig.savefig(FIG / "figB_coherence.pdf")
plt.close(fig)

# ---- Fig C: effect-size distributions, M3vsM4 (null) vs M1vsM4 ----
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(-1, 1, 41)
for cmp_, color, lab in [("M3_vs_M4", "#1b9e77", "M3 vs M4 (pseudo vs hardware)"),
                         ("M1_vs_M4", "#d95f02", "M1 vs M4 (mono vs hardware)")]:
    es = te[te.comparison == cmp_]["es"].dropna()
    ax.hist(es, bins=bins, alpha=0.55, color=color, label=f"{lab}, n={len(es)}")
ax.axvline(0, color="k", lw=0.8, ls="--")
ax.set_xlabel("Rank-biserial effect size")
ax.set_ylabel("Count")
ax.set_title("Effect sizes: subtraction removes the montage difference entirely")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "figC_effect_sizes.png", dpi=300)
plt.close(fig)

print("figures written:", [p.name for p in sorted(FIG.glob("*.png"))])
