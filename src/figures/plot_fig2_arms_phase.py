# -*- coding: utf-8 -*-
"""Generate RAS Fig. 2: Three-Row Co-Axial Chunk-Boundary Misalignment Schematic.

Balanced "thin gray input bar + two colored chunk rows" layout (no internal suptitle):
- Top thin gray row: Raw demonstration [0, 70) with subtle distinction between [0, 7)
  and [7, 70), carrying "Same retained frames [7, 70)" inside the bar + short tag
  "Block size W = 20" at top right.
- Thin dark-gray dashed trim line at p = 7 with "Trim at p = 7" centered above it,
  keeping the bold first blue chunk [7, 27) and bold continuous first orange chunk
  [0, 20) as the primary visual focal point.
- Uniform clean gutter between left row labels and t = 0; tightened right tail labels
  "3 raw frames" and "10 raw frames" tucked close to their dashed tails.
- Exact double-column RAS width: 183 mm (7.20 in); vector PDF (fonttype 42) + 300-DPI PNG.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

MM_TO_IN = 1.0 / 25.4
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Okabe-Ito CVD-safe palette with clear primary vs. secondary hierarchy
C_BLUE = "#0072B2"          # Arm D primary (first chunk)
C_BLUE_FILL = "#D6EAF8"     # First blue chunk fill
C_BLUE_SEC_BG = "#F1F8FD"   # Subsequent blue chunks (lighter fill)
C_BLUE_SEC_EC = "#6BAED6"   # Subsequent blue chunks (thinner stroke)

C_VERM = "#D55E00"          # Arm E primary (first chunk)
C_VERM_FILL = "#FDE5D6"     # First orange chunk fill
C_VERM_DROP = "#FCD5BC"     # Hatched [0, 7) discarded-after-decoding tint
C_VERM_SEC_BG = "#FFF6F0"   # Subsequent orange chunks (lighter fill)
C_VERM_SEC_EC = "#E89966"   # Subsequent orange chunks (thinner stroke)

C_SLATE = "#1E293B"
C_MUTED = "#475569"
C_LIGHT = "#64748B"

OUT_DIR = (ROOT / "runs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # Compact three-row RAS double-column schematic: 183 mm x 54 mm
    fig, ax = plt.subplots(figsize=(183 * MM_TO_IN, 54 * MM_TO_IN), dpi=300)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 2.95)
    ax.axis("off")

    # Balanced horizontal layout:
    # Left row labels: [0.06, 2.38], clean uniform gutter: [2.38, 2.66]
    # Timeline t in [0, 70]: [2.66, 8.76]
    # Tight right tail labels: [8.86, 9.94]
    x0, x1 = 2.66, 8.76
    N_TOT = 70.0
    def fx(t):
        return x0 + (t / N_TOT) * (x1 - x0)

    # Vertical positions
    y_raw  = 2.38
    h_raw  = 0.24
    y_d    = 1.72
    y_e    = 0.78
    bar_h  = 0.42
    y_axis = 0.36

    # =========================================================================
    # Vertical guide lines: thin dark-gray dashed trim line + subtle offset guides
    # =========================================================================
    ax.plot([fx(20), fx(20)], [y_axis, y_d - bar_h / 2],
            color=C_VERM, lw=0.85, ls=":", alpha=0.85, zorder=2)
    ax.plot([fx(27), fx(27)], [y_axis, y_d - bar_h / 2],
            color=C_BLUE, lw=0.85, ls="--", alpha=0.85, zorder=2)
    for tb in [40, 60]:
        ax.plot([fx(tb), fx(tb)], [y_axis, y_e - bar_h / 2],
                color=C_VERM_SEC_EC, lw=0.65, ls=":", alpha=0.75, zorder=2)
    for tb in [47, 67]:
        ax.plot([fx(tb), fx(tb)], [y_axis, y_d - bar_h / 2],
                color=C_BLUE_SEC_EC, lw=0.65, ls="--", alpha=0.55, zorder=2)

    # Thin dark-gray dashed trim line at p = 7 (does NOT overpower the bold first chunks)
    ax.plot([fx(7), fx(7)], [y_axis, y_raw + h_raw / 2 + 0.14],
            color=C_MUTED, lw=1.0, ls="--", zorder=7)
    ax.text(fx(7), y_raw + h_raw / 2 + 0.17, "Trim at p = 7",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_SLATE, zorder=8)

    # Short parameter tag at upper right
    ax.text(fx(70), y_raw + h_raw / 2 + 0.17, "Block size W = 20",
            ha="right", va="bottom", fontsize=6.3, fontweight="bold", color=C_MUTED, zorder=8)

    # =========================================================================
    # Row 1 (Top): Thin gray Raw demonstration [0, 70)
    # =========================================================================
    ax.text(0.08, y_raw, "Raw demonstration", ha="left", va="center",
            fontsize=6.9, fontweight="bold", color=C_MUTED)

    # Subtle [0, 7) prefix segment (light cool gray + subtle hatch)
    ax.add_patch(Rectangle((fx(0), y_raw - h_raw / 2), fx(7) - fx(0), h_raw,
                           facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.75, hatch="///", zorder=3))
    # Subtle [7, 70) retained segment
    ax.add_patch(Rectangle((fx(7), y_raw - h_raw / 2), fx(70) - fx(7), h_raw,
                           facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.75, zorder=3))
    ax.text(fx(38.5), y_raw, "Same retained frames [7, 70)", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=C_SLATE, zorder=4)

    # =========================================================================
    # Row 2 (Middle, Blue): D  Trim -> Encode-decode
    # =========================================================================
    ax.text(0.08, y_d, "D", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax.text(0.32, y_d, "Trim → Encode–decode", ha="left", va="center",
            fontsize=6.9, fontweight="bold", color=C_SLATE)

    # [0, 7) intentionally left BLANK (deleted before coding)

    # Subsequent full chunks (lighter fill, thinner stroke)
    for a, b in [(27, 47), (47, 67)]:
        ax.add_patch(Rectangle((fx(a), y_d - bar_h / 2), fx(b) - fx(a), bar_h,
                               facecolor=C_BLUE_SEC_BG, edgecolor=C_BLUE_SEC_EC, lw=0.85, zorder=3))
    # First blue chunk [7, 27) — primary visual focus starting on dashed line p = 7
    ax.add_patch(Rectangle((fx(7), y_d - bar_h / 2), fx(27) - fx(7), bar_h,
                           facecolor=C_BLUE_FILL, edgecolor=C_BLUE, lw=1.50, zorder=5))

    # D dashed uncoded tail [67, 70) + tight outside label
    ax.add_patch(Rectangle((fx(67), y_d - bar_h / 2), fx(70) - fx(67), bar_h,
                           facecolor="#F8FBFE", edgecolor=C_BLUE, lw=0.95, ls="--", zorder=4))
    ax.text(fx(70) + 0.10, y_d, "3 raw frames", ha="left", va="center",
            fontsize=6.3, fontweight="bold", color=C_BLUE, zorder=5)

    # =========================================================================
    # Row 3 (Bottom, Orange/Vermilion): E  Encode-decode -> Trim
    # =========================================================================
    ax.text(0.08, y_e, "E", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=C_VERM)
    ax.text(0.32, y_e, "Encode–decode → Trim", ha="left", va="center",
            fontsize=6.9, fontweight="bold", color=C_SLATE)

    # Subsequent full chunks (lighter fill, thinner stroke)
    for a, b in [(20, 40), (40, 60)]:
        ax.add_patch(Rectangle((fx(a), y_e - bar_h / 2), fx(b) - fx(a), bar_h,
                               facecolor=C_VERM_SEC_BG, edgecolor=C_VERM_SEC_EC, lw=0.85, zorder=3))

    # First orange chunk [0, 20) — primary visual focus spanning continuously across p = 7
    ax.add_patch(Rectangle((fx(0), y_e - bar_h / 2), fx(7) - fx(0), bar_h,
                           facecolor=C_VERM_DROP, edgecolor="#E59866", lw=0.0, hatch="///", zorder=4))
    ax.add_patch(Rectangle((fx(7), y_e - bar_h / 2), fx(20) - fx(7), bar_h,
                           facecolor=C_VERM_FILL, edgecolor="none", lw=0.0, zorder=4))
    ax.add_patch(Rectangle((fx(0), y_e - bar_h / 2), fx(20) - fx(0), bar_h,
                           facecolor="none", edgecolor=C_VERM, lw=1.50, zorder=6))

    # Outside leader annotation for the hatched [0, 7) segment — simple straight thin black line
    ax.annotate(
        "Discarded after\ndecoding",
        xy=(fx(3.5), y_e + bar_h / 2 + 0.015),
        xytext=(fx(3.5) - 0.24, y_e + bar_h / 2 + 0.27),
        ha="right", va="center",
        fontsize=5.8, fontweight="bold", color=C_SLATE, linespacing=1.12,
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.8, shrinkA=1.0, shrinkB=1.5),
        zorder=7,
    )

    # E dashed uncoded tail [60, 70) + tight outside label (aligned with D)
    ax.add_patch(Rectangle((fx(60), y_e - bar_h / 2), fx(70) - fx(60), bar_h,
                           facecolor="#FFFBF8", edgecolor=C_VERM, lw=0.95, ls="--", zorder=4))
    ax.text(fx(70) + 0.10, y_e, "10 raw frames", ha="left", va="center",
            fontsize=6.3, fontweight="bold", color=C_VERM, zorder=5)

    # =========================================================================
    # Single "7-frame offset" marker cleanly between boundaries 20 and 27
    # =========================================================================
    y_shift = (y_d - bar_h / 2 + y_e + bar_h / 2) / 2.0 - 0.04
    arr_shift = FancyArrowPatch(
        (fx(20), y_shift), (fx(27), y_shift),
        arrowstyle="<->", mutation_scale=7.5, lw=1.1, color=C_SLATE,
        shrinkA=0.8, shrinkB=0.8, zorder=6
    )
    ax.add_patch(arr_shift)
    ax.text(fx(23.5), y_shift + 0.06, "7-frame offset",
            ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.95), zorder=7)

    # =========================================================================
    # Shared source-frame axis along bottom
    # =========================================================================
    ax.plot([fx(0), fx(70)], [y_axis, y_axis], color=C_LIGHT, lw=0.9, zorder=4)
    tick_specs = [
        (0, "0", C_MUTED),
        (7, "7", C_SLATE),
        (20, "20", C_VERM),
        (27, "27", C_BLUE),
        (40, "40", C_VERM_SEC_EC),
        (47, "47", C_BLUE_SEC_EC),
        (60, "60", C_VERM_SEC_EC),
        (67, "67", C_BLUE_SEC_EC),
        (70, "70", C_MUTED),
    ]
    for t_val, lbl, col in tick_specs:
        tx = fx(t_val)
        is_key = t_val in (7, 20, 27)
        ax.plot([tx, tx], [y_axis - 0.045, y_axis + 0.045], color=col, lw=1.05 if is_key else 0.85, zorder=5)
        ax.text(tx, y_axis - 0.08, lbl, ha="center", va="top",
                fontsize=6.3 if is_key else 6.0,
                fontweight="bold" if is_key else "normal",
                color=C_VERM if t_val in (20, 40, 60) else (C_BLUE if t_val in (27, 47, 67) else col),
                zorder=5)
    ax.text(fx(0) - 0.16, y_axis - 0.01, "Source frame t", ha="right", va="center",
            fontsize=6.3, fontweight="bold", color=C_MUTED)

    out_png = OUT_DIR / "fig2_arms_phase.png"
    out_pdf = OUT_DIR / "fig2_arms_phase.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
