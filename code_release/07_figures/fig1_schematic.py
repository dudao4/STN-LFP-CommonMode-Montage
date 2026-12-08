# -*- coding: utf-8 -*-
"""Figure 1: four signal configurations and the common-mode pathway (parallel inputs for M3/M4)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from pathlib import Path

FIG = Path(r"./project_root\_audit\figs")
CX = "#c0392b"   # common mode colour
NE = "#2c3e50"   # neural signal colour

fig, ax = plt.subplots(figsize=(12, 6.4))
ax.set_xlim(0, 12)
ax.set_ylim(0, 6.6)
ax.axis("off")


def box(x, y, w, h, text, fc="#f4f4f4", ec="#666", fs=8.3, lw=1.0):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.11",
                       fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3)
    return b


def arrow(x1, y1, x2, y2, color=NE, lw=1.3, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, color=color, lw=lw,
                                 linestyle=ls, zorder=1,
                                 shrinkA=0, shrinkB=0))


# ---- electrode sketch (left, four-contact cylindrical ring leads PINS L301) ----
ax.text(1.35, 6.15, "Electrode and reference", ha="center", fontsize=9.5, weight="bold")
for hx, lab, clabels in [(0.75, "R", ["4", "3", "2", "1"]),
                         (1.95, "L", ["8", "7", "6", "5"])]:
    ax.add_patch(FancyBboxPatch((hx - 0.22, 2.55), 0.44, 3.0,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#dfe6e9", ec="#636e72", lw=1.0, zorder=2))
    for i, clab in enumerate(clabels):
        cy = 5.15 - i * 0.72
        ax.add_patch(Circle((hx, cy), 0.17, fc="#ffffff", ec="#2d3436", lw=1.0, zorder=3))
        ax.text(hx, cy, clab, ha="center", va="center", fontsize=7.5, zorder=4)
    ax.text(hx, 2.30, lab + " STN", ha="center", fontsize=8)

ax.text(1.35, 5.45, "dorsal", ha="center", va="center", fontsize=7.2, color="#636e72")
ax.text(1.35, 2.70, "ventral", ha="center", va="center", fontsize=7.2, color="#636e72")

ax.add_patch(FancyBboxPatch((0.15, 0.60), 2.4, 0.75,
                            boxstyle="round,pad=0.05,rounding_size=0.12",
                            fc="#fdecea", ec=CX, lw=1.2, zorder=2))
ax.text(1.35, 0.975, "implant case / reference", ha="center", fontsize=8, color=CX)
arrow(1.35, 1.38, 1.35, 2.50, color=CX, ls="--")
ax.text(1.42, 1.94, "common-mode\nsource", fontsize=7.5, color=CX, va="center")

# ---- four configurations (right) ----
X0 = 2.95

# Row 1: M1
y1 = 5.30
ax.text(X0, y1 + 0.55, "M1", ha="left", fontsize=10, weight="bold")
ax.text(X0, y1 + 0.22, "monopolar, raw", ha="left", fontsize=7.8, color="#555")
box(4.40, y1 + 0.12, 1.25, 0.55, "contact c1")
box(6.15, y1 + 0.12, 1.15, 0.55, "ref amp + ADC")
box(7.85, y1 + 0.12, 1.05, 0.55, "out")
arrow(5.65, y1 + 0.395, 6.15, y1 + 0.395)
arrow(7.30, y1 + 0.395, 7.85, y1 + 0.395)
arrow(6.72, y1 + 1.02, 6.72, y1 + 0.70, color=CX, ls=":")
ax.text(6.84, y1 + 0.95, "common mode retained", fontsize=7.2, color=CX)

# Row 2: M2
y2 = 3.85
ax.text(X0, y2 + 0.55, "M2", ha="left", fontsize=10, weight="bold")
ax.text(X0, y2 + 0.22, "monopolar + ECG", ha="left", fontsize=7.8, color="#555")
box(4.40, y2 + 0.12, 1.25, 0.55, "contact c1")
box(6.15, y2 + 0.12, 1.15, 0.55, "ref amp + ADC")
box(7.85, y2 + 0.12, 1.25, 0.55, "ECG template −")
box(9.65, y2 + 0.12, 1.05, 0.55, "out")
arrow(5.65, y2 + 0.395, 6.15, y2 + 0.395)
arrow(7.30, y2 + 0.395, 7.85, y2 + 0.395)
arrow(9.10, y2 + 0.395, 9.65, y2 + 0.395)
arrow(6.72, y2 + 1.02, 6.72, y2 + 0.70, color=CX, ls=":")
ax.text(6.84, y2 + 0.95, "common mode retained (non-ECG)", fontsize=7.2, color=CX)

# Row 3: M3 (parallel c1 (+), c3 (−) -> two mono amps -> digital subtraction software c3 − c1)
y3 = 2.30
ax.text(X0, y3 + 0.58, "M3", ha="left", fontsize=10, weight="bold")
ax.text(X0, y3 + 0.25, "arithmetic subtraction\n(offline software)", ha="left", fontsize=7.6, color="#555")
box(4.40, y3 + 0.45, 1.25, 0.36, "contact c1 (+)", fs=7.3)
box(4.40, y3 - 0.02, 1.25, 0.36, "contact c3 (−)", fs=7.3)
box(6.15, y3 + 0.45, 1.15, 0.36, "ref amp + ADC", fs=7.4)
box(6.15, y3 - 0.02, 1.15, 0.36, "ref amp + ADC", fs=7.4)
box(7.85, y3 + 0.12, 1.25, 0.55, "software c3 − c1", fs=8.0)
box(9.65, y3 + 0.12, 1.05, 0.55, "out")
arrow(5.65, y3 + 0.63, 6.15, y3 + 0.63)
arrow(5.65, y3 + 0.16, 6.15, y3 + 0.16)
arrow(7.30, y3 + 0.63, 7.85, y3 + 0.48)
arrow(7.30, y3 + 0.16, 7.85, y3 + 0.31)
arrow(9.10, y3 + 0.395, 9.65, y3 + 0.395)
arrow(8.47, y3 + 1.02, 8.47, y3 + 0.70, color=CX, ls=":")
ax.text(8.59, y3 + 0.95, "common mode cancelled post-ADC", fontsize=7.2, color=CX)

# Row 4: M4 (parallel c1 (+), c3 (−) -> hardware differential amp -> ADC -> out)
y4 = 0.78
ax.text(X0, y4 + 0.58, "M4", ha="left", fontsize=10, weight="bold")
ax.text(X0, y4 + 0.25, "hardware bipolar\n(differential amp)", ha="left", fontsize=7.6, color="#555")
box(4.40, y4 + 0.45, 1.25, 0.36, "contact c1 (+)", fs=7.3)
box(4.40, y4 - 0.02, 1.25, 0.36, "contact c3 (−)", fs=7.3)
box(6.15, y4 + 0.12, 1.30, 0.55, "diff amp + ADC")
box(8.00, y4 + 0.12, 1.05, 0.55, "out")
arrow(5.65, y4 + 0.63, 6.15, y4 + 0.48)
arrow(5.65, y4 + 0.16, 6.15, y4 + 0.31)
arrow(7.45, y4 + 0.395, 8.00, y4 + 0.395)
arrow(6.80, y4 + 1.02, 6.80, y4 + 0.70, color=CX, ls=":")
ax.text(6.92, y4 + 0.95, "common mode rejected pre-ADC", fontsize=7.2, color=CX)

ax.text(6.0, 6.46, "Four signal configurations differing only in common-mode rejection",
        ha="center", fontsize=11, weight="bold")
ax.text(2.95, 0.22, "M1 vs M4 differ in what the reference carries;  M3 vs M4 implement the same subtraction before vs after digitisation.",
        fontsize=8.3, color="#333")
fig.tight_layout()
fig.savefig(FIG / "fig1_schematic.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "fig1_schematic.pdf", bbox_inches="tight")
print("wrote fig1_schematic.png")
