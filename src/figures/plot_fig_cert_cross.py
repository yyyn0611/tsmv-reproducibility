#!/usr/bin/env python3
"""Plot the holdout 3D translation/orientation drift and the backend audit."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DRAFT = ROOT / "runs/figures"
DRAFT.mkdir(parents=True, exist_ok=True)
POS_ROT_SOURCE = ROOT / "data/mujoco/holdout_3d_pos_rot.csv"
AUDIT_SOURCE = ROOT / "data/mujoco/holdout_full_episode_audit.csv"
LEVELS = (
    "L1_naive_qpos_qvel",
    "L3_full_physics_plus_ctrl",
    "L4_integration_plus_ctrl",
)

INK = "#24282B"
GRAY = "#5E6B74"
TEAL = "#176B70"
RULE = "#DCE2E4"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4,
    "mathtext.default": "regular",
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def agreement(rows, field):
    return sum(int(row[field]) for row in rows)


def draw_metric(ax, groups, field, xlabel, xlim, xticks, show_ylabels, l3_note):
    ax.set(xlim=xlim, ylim=(-0.48, 2.50), xlabel=xlabel)
    ax.set_xticks(xticks)
    if show_ylabels:
        ax.set_yticks([2, 1, 0], [
            "L1  Coordinates",
            "L3  + Controller",
            "L4  Integration + ctrl",
        ])
    else:
        ax.set_yticks([2, 1, 0], ["", "", ""])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=3, width=0.6, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, linewidth=0.5)
    ax.spines["bottom"].set_color(GRAY)

    span = xlim[1] - xlim[0]
    for index, (level, y) in enumerate(zip(LEVELS, [2, 1, 0])):
        rows = sorted(groups[level], key=lambda row: float(row[field]))
        vals = [float(row[field]) for row in rows]
        matched = sum(int(row["verdict_match"]) for row in rows)

        if max(vals) == 0.0:
            ax.scatter(0.0, y, s=20, color=TEAL, zorder=3)
            ax.text(0.05 * span, y, "0 (24/24 exact)",
                    color=TEAL, va="center", fontsize=6.9)
            continue

        lanes = (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5)
        y_points = [y + 0.048 * lanes[i % len(lanes)] for i in range(len(rows))]
        color = GRAY if index == 0 else TEAL
        ax.scatter(vals, y_points, s=11, color=color, alpha=0.58,
                   linewidths=0, zorder=3)
        if index == 1:
            ax.annotate(
                l3_note.format(matched=matched, total=len(rows), peak=max(vals)),
                (vals[-1], y_points[-1]),
                xytext=(vals[-1] + 0.16 * span, y),
                ha="left", va="center", color=TEAL, fontsize=6.8,
                arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.65,
                            "shrinkA": 3, "shrinkB": 3},
            )


def draw_checks(ax, l4_rows):
    ax.set(xlim=(-0.11, 1.38), ylim=(-0.48, 2.50), xlabel="Checks matched")
    ax.set_xticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_yticks([2, 1, 0], ["Exposed state", "Continuation", "Task verdict"])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=3, width=0.6, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, linewidth=0.5)
    ax.spines["bottom"].set_color(GRAY)

    l4_checks = [agreement(l4_rows, field) for field in (
        "L1_state_eq_pass", "L2_cont_eq_pass", "L3_outcome_eq_pass"
    )]
    for name, counts, total, offset, marker, color in [
        ("PhysX CPU", [59, 0, 57], 59, 0.14, "D", GRAY),
        ("MuJoCo L4", l4_checks, len(l4_rows), -0.14, "o", TEAL),
    ]:
        rates = [count / total for count in counts]
        positions = [y + offset for y in (2, 1, 0)]
        ax.scatter(rates, positions, s=15, marker=marker, linewidths=0,
                   zorder=3, color=color, label=name)
        for rate, y, count in zip(rates, positions, counts):
            ax.annotate(f"{count}/{total}", (rate, y), xytext=(4, 0),
                        textcoords="offset points", va="center", color=color,
                        fontsize=6.8)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.10, 1.02), ncol=2,
              frameon=False, fontsize=6.7, handletextpad=0.2, columnspacing=0.65,
              borderaxespad=0, borderpad=0)


def main():
    pos_rot_groups = {level: [] for level in LEVELS}
    with POS_ROT_SOURCE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["level"] in pos_rot_groups:
                pos_rot_groups[row["level"]].append(row)
    if any(len(rows) != 24 for rows in pos_rot_groups.values()):
        raise ValueError("Expected 24 holdout checkpoints per level in holdout_3d_pos_rot.csv.")

    l4_audit = []
    with AUDIT_SOURCE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["level"] == LEVELS[-1]:
                l4_audit.append(row)
    if len(l4_audit) != 24:
        raise ValueError("Expected 24 L4 rows in holdout_full_episode_audit.csv.")

    fig, (ax_pos, ax_rot, ax_chk) = plt.subplots(
        1, 3, figsize=(7.15, 2.22), gridspec_kw={"width_ratios": [1.18, 1.18, 1.0]},
    )
    fig.subplots_adjust(left=0.145, right=0.980, bottom=0.21, top=0.77, wspace=0.22)
    # Give extra horizontal separation before panel (c) so its y-tick labels never touch panel (b)
    pos_a = ax_pos.get_position()
    pos_b = ax_rot.get_position()
    pos_c = ax_chk.get_position()
    ax_pos.set_position([pos_a.x0, pos_a.y0, pos_a.width * 0.94, pos_a.height])
    ax_rot.set_position([pos_a.x0 + pos_a.width * 0.94 + 0.030, pos_b.y0, pos_b.width * 0.94, pos_b.height])
    ax_chk.set_position([pos_c.x0 + 0.026, pos_c.y0, pos_c.width * 0.90, pos_c.height])

    draw_metric(
        ax_pos, pos_rot_groups, "max_pos_cm",
        xlabel="Max 3D position drift (cm)",
        xlim=(-2.2, 47.0), xticks=[0, 10, 20, 30, 40],
        show_ylabels=True,
        l3_note="{matched}/{total} verdicts\npeak {peak:.2f} cm",
    )
    draw_metric(
        ax_rot, pos_rot_groups, "max_rot_deg",
        xlabel="Max orientation drift (deg)",
        xlim=(-7.5, 165.0), xticks=[0, 45, 90, 135],
        show_ylabels=False,
        l3_note="{matched}/{total} verdicts\npeak {peak:.1f}°",
    )
    draw_checks(ax_chk, l4_audit)

    fig.text(0.015, 0.91, "(a)  3D position drift (MuJoCo)", fontsize=8.1, fontweight="bold")
    fig.text(0.390, 0.91, "(b)  Orientation drift (MuJoCo)", fontsize=8.1, fontweight="bold")
    fig.text(0.692, 0.91, "(c)  Backend audit", fontsize=8.1, fontweight="bold")

    stem = DRAFT / "fig_cert_cross"
    for extension in ("svg", "png", "pdf"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
