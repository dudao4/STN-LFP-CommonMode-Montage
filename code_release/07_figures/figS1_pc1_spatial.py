# -*- coding: utf-8 -*-
"""Supplementary Figure S1: Common-mode spatial loading across contacts and hemispheres (300 dpi)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

A = Path(r"./project_root\_audit")
df = pd.read_csv(A / "cm_spatial.csv")

rng = np.random.default_rng(42)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax = axes[0]

series_cfg = [
    ("R", "off", "#0570b0", "-", "o", -0.135, "R OFF"),
    ("R", "on",  "#0570b0", "--", "s", -0.045, "R ON"),
    ("L", "off", "#d95f02", "-", "o", +0.045, "L OFF"),
    ("L", "on",  "#d95f02", "--", "s", +0.135, "L ON"),
]
pos_vals = np.array([1, 2, 3, 4], dtype=float)

for hemi, state, col, ls, mk, xoff, lab in series_cfg:
    sub = df[(df.hemi == hemi) & (df.state == state)]
    for p in range(1, 5):
        pts = sub[sub.pos == p]["load"].dropna().values
        jitter = rng.normal(p + xoff, 0.014, len(pts))
        ax.scatter(jitter, pts, s=9, color=col, alpha=0.25, zorder=2, lw=0)
    grp = sub.groupby("pos")["load"]
    med = np.array([grp.get_group(p).median() for p in range(1, 5)])
    q25 = np.array([grp.get_group(p).quantile(0.25) for p in range(1, 5)])
    q75 = np.array([grp.get_group(p).quantile(0.75) for p in range(1, 5)])
    yerr = [med - q25, q75 - med]
    ax.errorbar(pos_vals + xoff, med, yerr=yerr, fmt=mk + ls, color=col,
                lw=1.4, ms=5.0, capsize=2.5, alpha=0.92, label=lab, zorder=4)

ax.set_xlabel("Contact position (1 = deepest / C1,C5; 4 = shallowest / C4,C8)")
ax.set_ylabel("Normalised common-mode load")
ax.set_xticks([1, 2, 3, 4])
ax.set_title("A. No monotonic gradient; R C2/C3 & L-ON C7 attenuated", fontsize=9.4, weight="bold")
ax.legend(fontsize=8, frameon=False, ncol=2, handlelength=2.8)
ax.grid(alpha=0.25, lw=0.4)

ax = axes[1]
h = df.groupby(["patient", "state", "hemi"])["load"].sum().reset_index()
data, ticks = [], []
for state in ["off", "on"]:
    for hemi in ["R", "L"]:
        data.append(h[(h.state == state) & (h.hemi == hemi)]["load"].values)
        ticks.append(f"{hemi}\n{'OFF' if state == 'off' else 'ON'}")
bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor("#0570b0" if i % 2 == 0 else "#d95f02")
    patch.set_alpha(0.45)
for i, v in enumerate(data):
    ax.scatter(rng.normal(i + 1, 0.05, len(v)), v, s=10, color="k", alpha=0.5)
ax.set_xticks(range(1, 5))
ax.set_xticklabels(ticks, fontsize=8)
ax.set_ylabel("Total common-mode load per hemisphere")
ax.set_title("B. OFF: left hemisphere carries more (p = 3.8e-6)", fontsize=9.4, weight="bold")
ax.grid(alpha=0.22, axis="y", lw=0.4)
fig.tight_layout()
fig.savefig(A / "figs" / "figS1_cm_spatial.png", dpi=300)
fig.savefig(A / "figs" / "figS1_cm_spatial.pdf")
plt.close(fig)
print("figS1 written")
