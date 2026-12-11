# -*- coding: utf-8 -*-
"""Generate RAS Fig. 1: Blind Reuse of Prior Replay Results vs. ATA
Execution-Contract Gated Version Acceptance (Top-Conference / RAS Clarity Version).

Follows Elsevier RAS visual standards:
- Exact double-column width: 183 mm (7.20 in); NO internal suptitle (caption in LaTeX)
- Unified (a), (b) panel headers + Okabe-Ito colorblind-safe palette
- Explicit three-way decision conditions labeled directly on the branches
- Concise concept phrases inside boxes; implementation details & denominators in caption
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

MM_TO_IN = 1.0 / 25.4
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Okabe-Ito CVD-safe palette + clean architectural neutrals
C_BLUE = "#0072B2"
C_BLUE_BG = "#EBF4FA"
C_VERM = "#D55E00"
C_VERM_BG = "#FDF0E8"
C_GREEN = "#009E73"
C_GREEN_BG = "#E8F7F1"
C_AMBER = "#C97A00"
C_AMBER_BG = "#FEF6E4"
C_SLATE = "#1E293B"
C_MUTED = "#475569"
C_BORDER = "#CBD5E1"
C_HOLD = "#64748B"
C_HOLD_BG = "#F1F5F9"

OUT_DIR = (ROOT / "runs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", fc="white", ec=C_BORDER, lw=0.95,
             title_color=C_SLATE, sub_color=C_MUTED, title_size=7.0, sub_size=5.9,
             radius=0.14, title_y=0.66, sub_y=0.30, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(cx, y + h * title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, linespacing=1.15, zorder=zorder + 1)
        ax.text(cx, y + h * sub_y, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, linespacing=1.18, zorder=zorder + 1)
    else:
        ax.text(cx, y + h * 0.50, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, linespacing=1.18, zorder=zorder + 1)


def draw_arrow(ax, x1, y1, x2, y2, color=C_MUTED, lw=1.05, style="-|>", rad=0.0, zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=9.5,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=1.5, shrinkB=1.5,
        zorder=zorder,
    )
    ax.add_patch(arr)


def main():
    # Sleek, airy white-background RAS double-column layout: 183 mm x 98 mm
    fig, ax = plt.subplots(figsize=(183 * MM_TO_IN, 98 * MM_TO_IN), dpi=300)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Running Two-Step Maintenance Example on One Demonstration
    # =========================================================================
    ax.text(0.12, 5.26, "(a) Contrasting two maintenance edits applied to the 12 base MuJoCo demonstrations",
            ha="left", va="center", fontsize=8.1, fontweight="bold", color=C_SLATE, zorder=2)

    # Row 1: Late action edit -> prefix valid -> Plan 3 Certified Resume
    y1, hr = 4.44, 0.56
    draw_box(ax, 0.14, y1, 2.02, hr, "Op. A: Late action edit", "Modifies suffix frames only",
             fc="white", ec=C_BORDER, lw=0.85, title_size=6.35, sub_size=5.4, title_y=0.68, sub_y=0.26, radius=0.08)
    draw_box(ax, 2.44, y1, 2.26, hr, "Prefix [0, k) still valid", "Context & early actions match",
             fc=C_GREEN_BG, ec=C_GREEN, lw=0.9, title_color=C_GREEN, sub_color=C_SLATE,
             title_size=6.35, sub_size=5.4, title_y=0.68, sub_y=0.26, radius=0.08)
    draw_box(ax, 4.98, y1, 2.22, hr, "Plan 3: Certified resume", "Replay suffix from ckpt k",
             fc=C_BLUE_BG, ec=C_BLUE, lw=0.95, title_color=C_BLUE, sub_color=C_SLATE,
             title_size=6.35, sub_size=5.4, title_y=0.68, sub_y=0.26, radius=0.08)
    draw_box(ax, 7.48, y1, 2.38, hr, "Matches full replay", "12/12 verdicts; 54% fewer steps",
             fc="white", ec=C_BLUE, lw=0.9, title_color=C_BLUE, sub_color=C_SLATE,
             title_size=6.35, sub_size=5.4, title_y=0.68, sub_y=0.26, radius=0.08)

    # Row 2: Physics timestep change -> prefix invalid -> Plan 4 Full Replay
    y2 = 3.74
    draw_box(ax, 0.14, y2, 2.02, hr, "Op. B: Timestep upgrade", "dt: 0.002 s -> 0.005 s (same U)",
             fc="white", ec=C_BORDER, lw=0.85, title_size=6.35, sub_size=5.4, title_y=0.68, sub_y=0.26, radius=0.08)
    draw_box(ax, 2.44, y2, 2.26, hr, "Entire prefix invalidated", "Physics contract field changed",
             fc=C_VERM_BG, ec=C_VERM, lw=0.9, title_color=C_VERM, sub_color=C_SLATE,
             title_size=6.35, sub_size=5.4, title_y=0.68, sub_y=0.26, radius=0.08)
    draw_box(ax, 4.98, y2, 2.22, hr, "Plan 4: Full replay", "Fail-closed from step 0",
             fc="#FFFBF2", ec=C_AMBER, lw=0.95, title_color=C_AMBER, sub_color=C_SLATE,
             title_size=6.35, sub_size=5.4, title_y=0.68, sub_y=0.26, radius=0.08)
    draw_box(ax, 7.48, y2, 2.38, hr, "Catches expired passes", "Blocks all 10/10 expired passes",
             fc=C_VERM_BG, ec=C_VERM, lw=0.9, title_color=C_VERM, sub_color=C_SLATE,
             title_size=6.35, sub_size=5.4, title_y=0.68, sub_y=0.26, radius=0.08)

    for ym in (y1 + hr / 2.0, y2 + hr / 2.0):
        draw_arrow(ax, 2.18, ym, 2.42, ym, color=C_SLATE, lw=0.85)
        draw_arrow(ax, 4.72, ym, 4.96, ym, color=C_SLATE, lw=0.85)
        draw_arrow(ax, 7.22, ym, 7.46, ym, color=C_SLATE, lw=0.85)

    # Clean single horizontal divider between (a) and (b)
    ax.plot([0.12, 9.88], [3.56, 3.56], color="#E2E8F0", lw=0.9, zorder=1)

    # =========================================================================
    # PANEL (b): ATA Execution Contract + TSMV Fail-Closed Planner + Backend Cert.
    # =========================================================================
    ax.text(0.12, 3.32, "(b) Execution contract, TSMV fail-closed planner, and backend certification",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=C_SLATE, zorder=2)

    # 1) Input Version Pair
    draw_box(ax, 0.14, 1.08, 1.24, 1.32, "Version Pair\n(v, v')",
             "Prior trace + PASS\nCandidate v'",
             fc="white", ec=C_BORDER, lw=0.85, title_size=6.8, sub_size=5.65,
             title_y=0.70, sub_y=0.26, radius=0.10)

    # 2) Build Execution Contracts C_v and C_{v'}
    c_x, c_y, c_w, c_h = 1.60, 0.28, 2.22, 2.74
    contract_box = FancyBboxPatch(
        (c_x, c_y), c_w, c_h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="white", edgecolor=C_BLUE, linewidth=1.05, zorder=2
    )
    ax.add_patch(contract_box)
    ax.text(c_x + c_w / 2.0, c_y + c_h - 0.22, "Execution Contracts $\\mathcal{C}_v$ & $\\mathcal{C}_{v'}$",
            ha="center", va="center", fontsize=6.15, fontweight="bold", color=C_BLUE, zorder=3)
    ax.text(c_x + c_w / 2.0, c_y + c_h - 0.45, "(decodes effective actions $U_{v'}$)",
            ha="center", va="center", fontsize=5.4, color=C_MUTED, style="italic", zorder=3)
    ax.plot([c_x + 0.14, c_x + c_w - 0.14], [c_y + c_h - 0.62, c_y + c_h - 0.62],
            color="#E2E8F0", lw=0.7, zorder=3)

    chips = [
        ("U", "Effective actions"),
        ("X", "Initial state"),
        ("W", "Env., solver & task"),
        (r"$\Theta$", "Controller & codec"),
        ("P", "Predicate & limit"),
    ]
    top_chip_y = c_y + c_h - 0.88
    step_y = 0.40
    for idx, (sym, desc) in enumerate(chips):
        cy = top_chip_y - idx * step_y
        ax.text(c_x + 0.34, cy, sym, ha="center", va="center",
                fontsize=6.8, fontweight="bold", color=C_BLUE, zorder=4)
        ax.text(c_x + 0.58, cy, desc, ha="left", va="center",
                fontsize=5.9, color=C_SLATE, zorder=4)

    # 3) TSMV Fail-Closed Planner + Backend Continuation Certificate
    g_x, g_y, g_w, g_h = 4.06, 1.24, 1.56, 1.18
    draw_box(ax, g_x, g_y, g_w, g_h, "TSMV Planner\n(Fail-Closed Gate)",
             "Routes to Plans 1\u20134", fc=C_BLUE_BG, ec=C_BLUE, lw=1.05,
             title_color=C_BLUE, sub_color=C_SLATE, title_size=6.7, sub_size=5.6,
             title_y=0.68, sub_y=0.25, radius=0.10)

    # Backend Certification sub-box feeding into TSMV
    draw_box(ax, 4.06, 0.28, 1.56, 0.72, "Backend Cert. ($E_c$)",
             "Offline 0-ULP audit", fc=C_GREEN_BG, ec=C_GREEN, lw=0.95,
             title_color=C_GREEN, sub_color=C_SLATE, title_size=6.3, sub_size=5.3,
             title_y=0.68, sub_y=0.26, radius=0.10)
    draw_arrow(ax, 4.84, 1.02, 4.84, 1.22, color=C_GREEN, lw=0.9)

    # 4) Right: Four distinct outcomes separating Plan 1, Plan 2, Plan 3/4, and HOLD
    o_x, o_w, o_h = 7.06, 2.80, 0.58
    draw_box(ax, o_x, 2.48, o_w, o_h, "Plan 1: Direct Reuse (0 steps)",
             "Contract equal or inactive field",
             fc=C_BLUE_BG, ec=C_BLUE, lw=0.95, title_color=C_BLUE, sub_color=C_SLATE,
             title_size=6.2, sub_size=5.3, radius=0.09)
    draw_box(ax, o_x, 1.76, o_w, o_h, "Plan 2: Offline Re-eval (0 steps)",
             "Exact prefix or derivable predicate",
             fc="#F0F9FF", ec=C_BLUE, lw=0.9, title_color=C_BLUE, sub_color=C_SLATE,
             title_size=6.2, sub_size=5.3, radius=0.09)
    draw_box(ax, o_x, 1.04, o_w, o_h, "Plan 3 / 4: Replay (Revalidate)",
             "Certified resume (if $E_c$ valid) or full replay",
             fc="#FFFBF2", ec=C_AMBER, lw=0.95, title_color=C_AMBER, sub_color=C_SLATE,
             title_size=6.2, sub_size=5.3, radius=0.09)
    draw_box(ax, o_x, 0.32, o_w, o_h, "HOLD (Insufficient Evidence)",
             "Missing or corrupted candidate input",
             fc="#F8FAFC", ec=C_HOLD, lw=0.9, title_color=C_HOLD, sub_color=C_SLATE,
             title_size=6.2, sub_size=5.3, radius=0.09)

    # Arrows in Panel (b)
    ym_b = 1.83
    draw_arrow(ax, 1.40, ym_b, 1.58, ym_b, color=C_SLATE, lw=0.85)
    draw_arrow(ax, 3.84, ym_b, 4.04, ym_b, color=C_SLATE, lw=0.85)

    gx_r = g_x + g_w + 0.02
    bus_x = gx_r + 0.14
    ax.plot([gx_r, bus_x], [ym_b, ym_b], color=C_SLATE, lw=0.85, zorder=4)
    ax.plot([bus_x, bus_x], [0.61, 2.77], color=C_SLATE, lw=0.85, zorder=4)

    branch_specs = [
        (2.77, C_BLUE,  "Contract equal"),
        (2.05, C_BLUE,  "Exact prefix"),
        (1.33, C_AMBER, "Active change"),
        (0.61, C_HOLD,  "Missing input"),
    ]
    mid_lbl_x = (bus_x + o_x) / 2.0 - 0.02
    for by, col, cond in branch_specs:
        draw_arrow(ax, bus_x, by, o_x - 0.02, by, color=C_SLATE, lw=0.85)
        ax.text(mid_lbl_x, by + 0.10, cond, ha="center", va="bottom",
                fontsize=5.5, fontweight="bold", color=C_SLATE, zorder=5)

    pdf_path = OUT_DIR / "fig1_ata_workflow.pdf"
    png_path = OUT_DIR / "fig1_ata_workflow.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
