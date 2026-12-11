# -*- coding: utf-8 -*-
"""Generate RAS Fig. 3: Task-Level Replay Reliability Overview across Codecs,
Matched-Amplitude Control, and Simulators.

Refined per editorial review:
- (a) Bidirectional outcome flips: flush x=0 bars (Okabe-Ito Blue/Green/Vermilion),
      borderless right-aligned "Total disagreement" column (no heavy pill boxes).
- (b) Paired differences (95% CI): unified charcoal color (reserving Blue/Green/Vermilion
      for direction in (a)), cleanly separated into "Success-rate difference (E - D)"
      and "Disagreement-rate difference" (Step 7A) via a subtle horizontal divider.
- (c) LIBERO-80 five-arm endpoints: clean paired dot plot (no truncated bars, no
      distracting A->C bracket), highlighting the core result:
      "Final step: D = E = 70/80; 10/80 disagree".
- Exact double-column RAS width: 183 mm (7.20 in); NO internal suptitle; vector PDF + 300-DPI PNG.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

MM_TO_IN = 1.0 / 25.4
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Unified Okabe-Ito CVD-safe palette
C_BLUE  = "#0072B2"     # D-only (Panel a) / Final-step highlight (Panel c)
C_VERM  = "#D55E00"     # E-only (Panel a)
C_GREEN = "#009E73"     # M-only (Panel a)
C_SLATE = "#1E293B"     # Unified dark charcoal for Panel b & primary text
C_MUTED = "#475569"
C_LIGHT = "#F5F7FA"     # Subtle alternating row / zone tint
C_GRID  = "#E2E8F0"

OUT_DIR = (ROOT / "runs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DUMP = json.loads((ROOT / "data/edit_order/aggregate_audit.json").read_text(encoding="utf-8"))


def compute_maniskill_ed_ci():
    p = (ROOT / "data/edit_order/maniskill_five_arm.csv")
    with open(p, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    d = np.array([int(r["D_success_any"]) for r in rows], dtype=float)
    e = np.array([int(r["E_success_any"]) for r in rows], dtype=float)
    rng = np.random.default_rng(20261202)
    idx = rng.integers(0, len(d), size=(10000, len(d)))
    diffs = (e[idx] - d[idx]).mean(axis=1) * 100.0
    return float((e - d).mean() * 100.0), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def style_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_zorder(10)
    ax.spines["bottom"].set_zorder(10)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.45, color=C_GRID, zorder=1)


def main():
    lm = DUMP["core"]["libero_main"]
    bsp = DUMP["core"]["bsp_rvq"]
    ms = DUMP["core"]["maniskill"]

    ms_diff, ms_lo, ms_hi = compute_maniskill_ed_ci()

    # Exact RAS double-column width: 183 mm x 78 mm
    fig = plt.figure(figsize=(183 * MM_TO_IN, 78 * MM_TO_IN), dpi=300)
    gs = gridspec.GridSpec(
        1, 3,
        width_ratios=[1.44, 1.12, 1.14],
        wspace=0.46,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # =========================================================================
    # PANEL (a): Diverging Bar of Bidirectional Disagreements
    # =========================================================================
    labels_a = [
        "LIBERO FAST+\n(n=80, 33 tasks)",
        "LIBERO BSP-RVQ\n(n=80, 33 tasks)",
        "Matched-Amp.: D vs. E\n(n=74, 32 tasks)",
        "Matched-Amp.: M vs. E\n(n=74, 32 tasks)",
        "ManiSkill FAST+\n(n=24, 4 tasks)",
    ]
    left_counts = [
        lm["de_any_four_cells"]["D_only"],     # 3
        bsp["de_any_four_cells"]["D_only"],    # 10
        3,                                     # 7A D-only
        3,                                     # 7A M-only
        ms["D_only"],                          # 3
    ]
    right_counts = [
        lm["de_any_four_cells"]["E_only"],     # 4
        bsp["de_any_four_cells"]["E_only"],    # 9
        4,                                     # 7A E-only vs D
        5,                                     # 7A E-only vs M
        ms["E_only"],                          # 3
    ]
    denoms = [80, 80, 74, 74, 24]
    left_pct = [-100.0 * c / n for c, n in zip(left_counts, denoms)]
    right_pct = [100.0 * c / n for c, n in zip(right_counts, denoms)]
    tot_counts = [l + r for l, r in zip(left_counts, right_counts)]
    tot_pct = [100.0 * t / n for t, n in zip(tot_counts, denoms)]

    y_pos = np.arange(len(labels_a))[::-1]
    bar_h = 0.54

    for idx_y in [1, 3]:
        ax_a.axhspan(idx_y - 0.48, idx_y + 0.48, color=C_LIGHT, zorder=0)

    left_colors = [C_BLUE, C_BLUE, C_BLUE, C_GREEN, C_BLUE]
    ax_a.barh(y_pos, left_pct, height=bar_h, color=left_colors, edgecolor="none", zorder=3)
    ax_a.barh(y_pos, right_pct, height=bar_h, color=C_VERM, edgecolor="none", zorder=3)
    ax_a.axvline(0, color=C_SLATE, linewidth=0.95, zorder=5)

    # Borderless right-hand summary column + clean header
    col_x = 22.8
    ax_a.text(col_x, 4.62, "Total\ndisagreement", va="bottom", ha="center",
              fontsize=6.0, fontweight="bold", color=C_MUTED, linespacing=1.08)

    for y, lp, rp, lc, rc, tc, n, tp in zip(y_pos, left_pct, right_pct, left_counts, right_counts, tot_counts, denoms, tot_pct):
        ax_a.text(lp - 0.8, y, f"{lc}", va="center", ha="right", fontsize=6.6, color=C_SLATE, fontweight="bold")
        ax_a.text(rp + 0.8, y, f"{rc}", va="center", ha="left", fontsize=6.6, color=C_SLATE, fontweight="bold")
        ax_a.text(col_x, y, f"{tc}/{n} ({tp:.1f}%)", va="center", ha="center",
                  fontsize=6.15, color=C_SLATE, fontweight="medium")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels_a, fontsize=6.5)
    ax_a.set_ylim(-0.55, 4.95)
    ax_a.set_xlim(-17.8, 29.5)
    ax_a.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax_a.set_xticklabels(["15", "10", "5", "0", "5", "10", "15"])
    ax_a.set_xlabel("Disagreement share (% of demos)")
    ax_a.set_title("(a) Bidirectional outcome flips", loc="left", pad=8)
    style_ax(ax_a, grid_axis="x")

    leg_a = [
        Patch(facecolor=C_BLUE, label="D-only"),
        Patch(facecolor=C_GREEN, label="M-only"),
        Patch(facecolor=C_VERM, label="E-only"),
    ]
    ax_a.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.42, -0.20),
                ncol=3, frameon=False, handlelength=1.0, columnspacing=0.85, handletextpad=0.35)

    # =========================================================================
    # PANEL (b): Paired Differences (95% CI) — Unified Charcoal, Two Estimands
    # =========================================================================
    # Non-uniform y-positions to create a clean visual break before Step 7A
    yb = [3.65, 2.75, 1.85, 0.45]
    labels_b = [
        "FAST+\n(E − D)",
        "BSP-RVQ\n(E − D)",
        "ManiSkill*\n(E − D)",
        "Matched-Amp.\n(D/E − M/E)",
    ]
    est_b = [
        lm["ed_risk_diff_E_minus_D_pp"],   # +1.25
        bsp["E_minus_D_pp_BSP"],           # -1.25
        ms_diff,                           # 0.00
        -1.35,                             # 7A paired diff Pr(D!=E) - Pr(M!=E)
    ]
    lo_b = [
        lm["ed_risk_diff_boot_95_pp"][0],  # -4.11
        bsp["E_minus_D_BSP_boot95_pp"][0], # -10.00
        ms_lo,                             # demo boot
        -7.50,                             # 7A 32-task cluster boot
    ]
    hi_b = [
        lm["ed_risk_diff_boot_95_pp"][1],  # +6.76
        bsp["E_minus_D_BSP_boot95_pp"][1], # +7.79
        ms_hi,                             # demo boot
        4.48,                              # 7A 32-task cluster boot
    ]

    ax_b.axvline(0, color=C_MUTED, linestyle="--", linewidth=0.85, zorder=2)

    # Section micro-headers + thin horizontal divider separating the two estimands
    ax_b.text(-24.2, 4.32, "Success-rate difference (E − D)", ha="left", va="center",
              fontsize=6.1, fontweight="bold", color=C_MUTED,
              bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.9), zorder=5)
    ax_b.axhline(1.28, color="#CBD5E1", linewidth=0.85, linestyle="-", zorder=2)
    ax_b.text(-24.2, 1.04, "Disagreement-rate difference", ha="left", va="center",
              fontsize=6.1, fontweight="bold", color=C_MUTED,
              bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.9), zorder=5)

    for y, e, lo, hi in zip(yb, est_b, lo_b, hi_b):
        ax_b.plot([lo, hi], [y, y], color=C_SLATE, linewidth=1.75, solid_capstyle="round", zorder=3)
        ax_b.scatter([e], [y], color=C_SLATE, s=30, zorder=4, edgecolors="white", linewidth=0.7)
        ax_b.text(
            e, y + 0.19, f"{e:+.2f} pp [{lo:+.1f}, {hi:+.1f}]",
            ha="center", va="bottom", fontsize=6.05, color=C_SLATE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="none", alpha=0.94),
            zorder=5,
        )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(labels_b, fontsize=6.5)
    ax_b.set_ylim(-0.15, 4.58)
    ax_b.set_xlim(-25, 25)
    ax_b.set_xticks([-20, -10, 0, 10, 20])
    ax_b.set_xlabel("Paired difference (pp)")
    ax_b.set_title("(b) Paired differences (95% CI)", loc="left", pad=8)
    style_ax(ax_b, grid_axis="x")
    ax_b.text(0.5, -0.21, "All 95% CIs include 0\n(*demo-level bootstrap for n=24)",
              transform=ax_b.transAxes, ha="center", va="top", fontsize=6.0,
              color=C_MUTED, style="italic")

    # =========================================================================
    # PANEL (c): LIBERO-80 Five-Arm Paired Dot Plot (Any-step vs Final-step)
    # =========================================================================
    arms = ["A", "B", "C", "D", "E"]
    any_pct = [100.0 * lm["arms_any"][a] / 80.0 for a in arms]
    fin_pct = [100.0 * lm["arms_final"][a] / 80.0 for a in arms]
    x_c = np.arange(len(arms))

    # Subtle background zone separating Uncoded vs FAST+ Coded
    ax_c.axvspan(-0.52, 1.50, color=C_LIGHT, zorder=0)
    ax_c.text(0.5, 101.2, "Uncoded", ha="center", va="bottom", fontsize=6.4, color=C_MUTED, fontweight="bold")
    ax_c.text(3.0, 101.2, "FAST+ coded", ha="center", va="bottom", fontsize=6.4, color=C_SLATE, fontweight="bold")

    # Paired dot-and-connector plot (no truncated bars!)
    for xi, ap, fp in zip(x_c, any_pct, fin_pct):
        ax_c.plot([xi, xi], [fp, ap], color="#94A3B8", linewidth=1.25, zorder=3)
        ax_c.scatter([xi], [ap], marker="o", s=34, facecolor=C_SLATE, edgecolor="white",
                     linewidth=0.7, zorder=4)
        ax_c.scatter([xi], [fp], marker="D", s=30, facecolor="#FFFFFF", edgecolor=C_BLUE,
                     linewidth=1.35, zorder=5)
        ax_c.text(xi, ap + 0.95, f"{ap:.1f}", ha="center", va="bottom", fontsize=6.1,
                  color=C_SLATE, fontweight="bold")
        ax_c.text(xi, fp - 1.15, f"{fp:.1f}", ha="center", va="top", fontsize=6.0,
                  color=C_BLUE, fontweight="bold")

    # Clean, airy annotation directly beneath D & E final-step markers — simple thin black bracket
    ax_c.plot([3, 4], [87.5, 87.5], color=C_SLATE, lw=0.8, ls=":", zorder=3)
    y_brk = 84.3
    ax_c.plot([2.95, 2.95, 4.05, 4.05], [84.9, y_brk, y_brk, 84.9],
              color=C_SLATE, lw=0.8, zorder=5)
    ax_c.plot([3.50, 3.50], [y_brk, 82.4], color=C_SLATE, lw=0.8, zorder=5)
    ax_c.text(
        3.50, 82.0,
        "D = E = 70/80\n(10/80 disagree)",
        ha="center", va="top",
        fontsize=6.05, fontweight="bold", color=C_SLATE, linespacing=1.22,
        zorder=6,
    )

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(arms, fontweight="bold")
    ax_c.set_xlim(-0.55, 4.75)
    ax_c.set_ylim(77.8, 103.5)
    ax_c.set_yticks([80, 85, 90, 95, 100])
    ax_c.set_ylabel("Success rate (%)")
    ax_c.set_xlabel("LIBERO-80 arm")
    ax_c.set_title("(c) Five-arm endpoints", loc="left", pad=8)
    style_ax(ax_c, grid_axis="y")

    leg_c = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_SLATE,
               markeredgecolor="white", markeredgewidth=0.7, markersize=5.2, label="Any-step success"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#FFFFFF",
               markeredgecolor=C_BLUE, markeredgewidth=1.3, markersize=4.8, label="Final-step success"),
    ]
    ax_c.legend(handles=leg_c, loc="upper center", bbox_to_anchor=(0.48, -0.20),
                ncol=1, frameon=False, handlelength=1.0, handletextpad=0.35, labelspacing=0.35)

    pdf_path = OUT_DIR / "fig3_reliability_overview.pdf"
    png_path = OUT_DIR / "fig3_reliability_overview.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved RAS Fig. 3: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
