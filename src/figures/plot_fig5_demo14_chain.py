# -*- coding: utf-8 -*-
"""Generate Figure 3: Cross-Codec Execution-Chain Divergence on demo_14 (FAST+ vs. BSP-RVQ).

Follows Nature/IEEE/GitHub scientific visualization best practices:
- Exact double-column physical width: 183 mm (7.20 in)
- Okabe-Ito colorblind-safe palette + dual line-style encoding (solid vs. dashed)
- TrueType embedded vector PDF (fonttype=42) + 300-DPI PNG preview
- Direct from locked actual_actions / ncon / eef / success arrays in .npz files
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

# ---------------- Nature / IEEE rcParams ----------------
MM_TO_IN = 1.0 / 25.4
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Okabe-Ito CVD-safe palette
C_FAST = "#0072B2"      # Okabe-Ito Blue (FAST+)
C_BSP = "#D55E00"       # Okabe-Ito Vermilion (BSP-RVQ)
C_GREEN = "#009E73"     # Okabe-Ito Bluish Green (shared physical milestone)
C_SLATE = "#334155"     # Neutral dark text
C_GRID = "#E2E8F0"      # Subtle grid
C_FAIL = "#E5E7EB"      # Light neutral gray for fail state

OUT_DIR = (ROOT / "runs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_demo14():
    with (ROOT / "data/edit_order/demo14_trace.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    def select(codec):
        selected = [row for row in rows if row["codec"] == codec]
        columns = {"frames": int, "cmd_l2": float, "ncon_diff": int,
                   "eef_mm": float, "s_d": int, "s_e": int}
        return {name: np.array([cast(row[name]) for row in selected])
                for name, cast in columns.items()}

    return 7, select("fast"), select("bsp")


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=C_GRID, zorder=0)


def main():
    p, fast, bsp = load_demo14()
    t = fast["frames"]  # source frames 7..232

    # Exact Nature double-column width = 183 mm (7.20 in)
    fig = plt.figure(figsize=(183 * MM_TO_IN, 118 * MM_TO_IN), dpi=300)
    gs = gridspec.GridSpec(
        4, 1,
        height_ratios=[1.25, 1.05, 1.25, 0.58],
        hspace=0.22,
    )

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax4 = fig.add_subplot(gs[3], sharex=ax1)

    # Single subtle gray vertical guide at the shared contact-divergence milestone (t = 53)
    # Drawn ONLY in (a)-(c) so it never crosses Panel (d)'s timeline text
    for ax in (ax1, ax2, ax3):
        ax.axvline(53, color="#CBD5E1", linestyle="--", linewidth=0.8, zorder=1)

    # =========================================================================
    # Panel a: 6-DoF Command L2 Difference
    # =========================================================================
    ax1.plot(t, fast["cmd_l2"], color=C_FAST, linewidth=1.2, linestyle="-", label="FAST+ (D vs. E)", zorder=3)
    ax1.plot(t, bsp["cmd_l2"], color=C_BSP, linewidth=1.15, linestyle="--", label="BSP-RVQ (D vs. E)", zorder=4)

    ax1.set_ylabel("6-DoF cmd diff\n$\\|u_D - u_E\\|_2$")
    ax1.set_ylim(0, 0.305)
    ax1.set_yticks([0.0, 0.1, 0.2])
    style_ax(ax1)
    plt.setp(ax1.get_xticklabels(), visible=False)

    # Exact first-diff data points on Panel a
    y_f7 = float(fast["cmd_l2"][0])       # source frame 7 -> idx 0
    y_b19 = float(bsp["cmd_l2"][12])      # source frame 19 -> idx 12
    ax1.scatter([7], [y_f7], color=C_FAST, edgecolors="white", linewidth=0.8, s=28, zorder=6)
    ax1.scatter([19], [y_b19], color=C_BSP, edgecolors="white", linewidth=0.8, s=28, zorder=6)

    # Direct milestone callouts staggered vertically so elbows NEVER cross text or curves
    ax1.annotate("FAST+ 1st D–E diff\nframe 7 (step 0)", xy=(7, y_f7 + 0.008), xytext=(12, 0.268),
                 fontsize=6.45, color=C_FAST, fontweight="bold", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.75, shrinkA=2, shrinkB=2,
                                 connectionstyle="angle,angleA=180,angleB=90,rad=0"))
    ax1.annotate("BSP-RVQ 1st D–E diff\nframe 19 (step 12)", xy=(19, y_b19 + 0.009), xytext=(36, 0.192),
                 fontsize=6.45, color=C_BSP, fontweight="bold", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.75, shrinkA=2, shrinkB=2,
                                 connectionstyle="angle,angleA=180,angleB=90,rad=0"))

    # Top legend (clean horizontal bar above Panel (a), NO internal figure suptitle per RAS standard)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 1.24), ncol=2, frameon=False,
               handlelength=1.8, columnspacing=1.2)
    ax1.text(-0.095, 1.06, "(a)", transform=ax1.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")

    # =========================================================================
    # Panel b: Contact-Count Difference |ncon_D - ncon_E|
    # =========================================================================
    ax2.step(t, fast["ncon_diff"], where="mid", color=C_FAST, linewidth=1.15, linestyle="-", zorder=3)
    ax2.step(t, bsp["ncon_diff"], where="mid", color=C_BSP, linewidth=1.1, linestyle="--", zorder=4)

    ax2.set_ylabel("Contact diff\n$|\\Delta n_{\\mathrm{con}}|$")
    ax2.set_ylim(-0.8, 30)
    ax2.set_yticks([0, 10, 20, 30])
    style_ax(ax2)
    plt.setp(ax2.get_xticklabels(), visible=False)

    y_ncon53 = float(max(fast["ncon_diff"][53 - p], bsp["ncon_diff"][53 - p]))
    ax2.scatter([53], [y_ncon53], color=C_SLATE, edgecolors="white", linewidth=0.8, s=26, zorder=6)
    ax2.annotate("First D–E contact-count difference\nat frame 53 for both codecs", xy=(53, y_ncon53), xytext=(63, 22.0),
                 fontsize=6.7, color=C_SLATE, fontweight="bold", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.75, shrinkA=2, shrinkB=3))
    ax2.text(-0.095, 1.04, "(b)", transform=ax2.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")

    # =========================================================================
    # Panel c: End-Effector Separation ||eef_D - eef_E|| (mm)
    # =========================================================================
    ax3.plot(t, fast["eef_mm"], color=C_FAST, linewidth=1.3, linestyle="-", zorder=3)
    ax3.plot(t, bsp["eef_mm"], color=C_BSP, linewidth=1.25, linestyle="--", zorder=4)

    ax3.set_ylabel("EEF sep.\n(mm)")
    ax3.set_ylim(-10, 405)
    ax3.set_yticks([0, 100, 200, 300])
    style_ax(ax3)
    plt.setp(ax3.get_xticklabels(), visible=False)

    # Exact peak markers + factual labels
    ax3.scatter([178], [float(fast["eef_mm"][178 - p])], color=C_FAST, edgecolors="white", linewidth=0.8, s=26, zorder=6)
    ax3.scatter([213], [float(bsp["eef_mm"][213 - p])], color=C_BSP, edgecolors="white", linewidth=0.8, s=26, zorder=6)
    ax3.annotate("FAST+ peak: 325.7 mm\n(final 205.4 mm)", xy=(180.2, float(fast["eef_mm"][178 - p]) + 3.0), xytext=(190, 352),
                 fontsize=6.6, color=C_FAST, fontweight="bold", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.75, shrinkA=2, shrinkB=2))
    ax3.annotate("BSP-RVQ peak D–E sep.: 37.5 mm\n(final 35.0 mm)", xy=(213, float(bsp["eef_mm"][213 - p])), xytext=(160, 115),
                 fontsize=6.4, color=C_BSP, fontweight="bold", ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.75, shrinkA=2, shrinkB=3))
    ax3.text(-0.095, 1.04, "(c)", transform=ax3.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")

    # =========================================================================
    # Panel d: Per-Frame Task Success Predicate & First-Success Onset
    # =========================================================================
    # Background tracks + actual per-frame success(t)=1 contiguous span + explicit onset marker
    ax4.barh(1.0, width=226, left=7, height=0.52, color=C_FAIL, edgecolor="none", zorder=2)
    ax4.barh(1.0, width=233 - 189, left=189, height=0.52, color=C_FAST, alpha=0.82, edgecolor="none", zorder=3)
    ax4.scatter([189], [1.0], color=C_FAST, edgecolors="white", linewidth=0.9, s=36, zorder=5)

    ax4.barh(0.0, width=226, left=7, height=0.52, color=C_FAIL, edgecolor="none", zorder=2)
    ax4.barh(0.0, width=233 - 208, left=208, height=0.52, color=C_BSP, alpha=0.82, edgecolor="none", zorder=3)
    ax4.scatter([208], [0.0], color=C_BSP, edgecolors="white", linewidth=0.9, s=36, zorder=5)

    # Exact, unambiguous onset + persistence text in open [58, 184] span
    ax4.text(58, 1.0, "D first succeeds at frame 189 (true through end; E fails)", va="center", ha="left",
             fontsize=6.7, color=C_FAST, fontweight="bold", zorder=4)
    ax4.text(58, 0.0, "E first succeeds at frame 208 (true through end; D fails)", va="center", ha="left",
             fontsize=6.7, color=C_BSP, fontweight="bold", zorder=4)

    ax4.set_yticks([0.0, 1.0])
    ax4.set_yticklabels(["BSP-RVQ", "FAST+"], fontsize=7.5, fontweight="bold")
    ax4.set_ylim(-0.55, 1.55)
    ax4.set_xlim(5, 235)
    ax4.set_xticks([7, 19, 53, 100, 150, 189, 208, 232])
    ax4.set_xlabel("Aligned source frame index $t$  (replay step $= t - 7$)")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.spines["left"].set_visible(False)
    ax4.tick_params(axis="y", length=0)
    ax4.text(-0.095, 1.06, "(d)", transform=ax4.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")

    # RAS standard: no internal suptitle (full title placed in LaTeX \caption{})
    for stem in ("fig3_demo14_execution_chain", "fig5_demo14_execution_chain"):
        fig.savefig(OUT_DIR / f"{stem}.pdf")
        fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print("Saved updated fig3/fig5_demo14_execution_chain (.pdf & .png)")


if __name__ == "__main__":
    main()
