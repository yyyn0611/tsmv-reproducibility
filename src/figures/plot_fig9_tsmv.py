#!/usr/bin/env python3
"""Top-venue (FAST Fig. 6 style) cross-backend TSMV evaluation figure.
Unified naming: TSMV (0 WIR) vs. TSMV w/o Cert. (WIR > 0), with 4 matching panels
on both sides (no redundant candidate/strict duplicate rows).
All numbers verified from Appendix Table tab:tsmv_full.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUT_DRAFT = (ROOT / "runs/figures")

def records(relative):
    with (ROOT / "data" / relative).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))



p1 = records("maniskill/tsmv_p1_240_comparison.csv")
ctx = records("maniskill/tsmv_context24_comparison.csv")
mujoco = records("mujoco/mujoco_tsmv_bench.csv")
workflow = records("mujoco/workflow_5stage_results.csv")


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_SKY  = "#6BAED6"
C_AMBER = "#E6A832"
C_VERM = "#C2410C"
C_VERM_BG = "#FFEDD5"
C_DARK = "#1E293B"
C_SLATE = "#475569"
C_GRAY_LIGHT = "#E9EEF5"
C_RULE = "#CBD5E1"

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.20, 2.82),
    gridspec_kw={"width_ratios": [1.18, 1.12], "wspace": 0.40}
)
fig.patch.set_facecolor("white")

# =====================================================================
# Panel (a): Vertical Bars — Replay Steps Saved vs. ICH (FAST style)
# =====================================================================
for yg in [20, 40, 60]:
    ax1.axhline(yg, color="#F1F5F9", lw=0.65, zorder=0)

p1_strict = next(r for r in p1 if r["op_type"] == "ALL" and r["policy"] == "strict")
p1_forced = next(r for r in p1 if r["op_type"] == "ALL" and r["policy"] == "nominal")
ctx_strict = next(r for r in ctx if r["policy"] == "strict")


def savings(base, used):
    return 100 * (base - used) / base


mani = json.loads((ROOT / "data/maniskill/_audit_rows.json").read_text(encoding="utf-8"))
p1_s = savings(int(p1_strict["ICH_steps"]), int(p1_strict["TSMV_steps"]))
p1_a = savings(int(p1_forced["ICH_steps"]), int(p1_forced["TSMV_steps"]))
p1_fa = sum(r["plan"] == "C" and r["cone_outcome"] == 1 and r["truth"] == 0
            for r in mani if r["panel"] == "P1")
ctx_s = savings(int(ctx_strict["ICH_steps"]), int(ctx_strict["TSMV_steps"]))
muj_s = savings(sum(int(r["ich_steps"]) for r in mujoco), sum(int(r["tsmv_cert_steps"]) for r in mujoco))
muj_fr = sum(r["l1_ablation_out"] == "0" and r["gt_outcome"] == "1" for r in mujoco)
work_s = savings(sum(int(r["ich_steps"]) for r in workflow), sum(int(r["tsmv_cert_steps"]) for r in workflow))

x_centers = np.array([0.0, 1.05, 2.35, 3.40])
x_labels = ["ManiSkill\n(n=240)", "Context\n(n=24)", "MuJoCo\n(n=72)", "Workflow\n(n=60)"]

ax1.plot([1.70, 1.70], [0, 74], color=C_RULE, ls="--", lw=0.8, zorder=1)
ax1.text(0.52, 77.5, "PhysX (Plan 3 blocked)", ha="center", va="bottom",
         fontsize=6.6, fontweight="bold", color=C_SLATE)
ax1.text(2.88, 77.5, "MuJoCo (L4 certified)", ha="center", va="bottom",
         fontsize=6.6, fontweight="bold", color=C_BLUE)

w_pair = 0.32
w_single = 0.38
gap = 0.04

# 1. ManiSkill-240
x0_l = x_centers[0] - w_pair / 2 - gap
x0_r = x_centers[0] + w_pair / 2 + gap
ax1.bar(x0_l, p1_s, width=w_pair, color=C_BLUE,
        edgecolor=C_DARK, lw=0.75, label="TSMV (0 errors)", zorder=3)
ax1.text(x0_l, p1_s + 1.8, f"{p1_s:.1f}%", ha="center", va="bottom",
         fontsize=6.4, fontweight="bold", color=C_BLUE)

ax1.bar(x0_r, p1_a, width=w_pair, facecolor=C_VERM_BG,
        edgecolor=C_VERM, lw=0.8, hatch="////", label="TSMV w/o Cert. (verdict errors)", zorder=3)
ax1.text(x0_r + 0.02, p1_a + 1.8, f"{p1_a:.1f}%\n{p1_fa} FA", ha="center", va="bottom",
         fontsize=6.1, fontweight="bold", color=C_VERM, linespacing=1.08)

# 2. Context-24
ax1.bar(x_centers[1], ctx_s, width=w_single, color=C_BLUE,
        edgecolor=C_DARK, lw=0.75, zorder=3)
ax1.text(x_centers[1], ctx_s + 1.8, f"{ctx_s:.1f}%", ha="center", va="bottom",
         fontsize=6.4, fontweight="bold", color=C_BLUE)

# 3. MuJoCo-72
x2_l = x_centers[2] - w_pair / 2 - gap
x2_r = x_centers[2] + w_pair / 2 + gap
ax1.bar(x2_l, muj_s, width=w_pair, color=C_BLUE,
        edgecolor=C_DARK, lw=0.75, zorder=3)
ax1.text(x2_l - 0.04, muj_s + 1.8, f"{muj_s:.1f}%", ha="center", va="bottom",
         fontsize=6.4, fontweight="bold", color=C_BLUE)

ax1.bar(x2_r, muj_s, width=w_pair, facecolor=C_VERM_BG,
        edgecolor=C_VERM, lw=0.8, hatch="////", zorder=3)
ax1.text(x2_r + 0.05, muj_s + 1.8, f"{muj_s:.1f}%\n{muj_fr} FR", ha="center", va="bottom",
         fontsize=6.1, fontweight="bold", color=C_VERM, linespacing=1.08)

# 4. Workflow-60
ax1.bar(x_centers[3], work_s, width=w_single, color=C_BLUE,
        edgecolor=C_DARK, lw=0.75, zorder=3)
ax1.text(x_centers[3], work_s + 1.8, f"{work_s:.1f}%", ha="center", va="bottom",
         fontsize=6.8, fontweight="bold", color=C_BLUE)

ax1.set_xticks(x_centers)
ax1.set_xticklabels(x_labels, color=C_DARK)
ax1.set_xlim(-0.58, 3.95)
ax1.set_ylim(0, 84)
ax1.set_yticks([0, 20, 40, 60])
ax1.set_yticklabels(["0%", "20%", "40%", "60%"])
ax1.set_ylabel("Replay steps saved vs. ICH")
ax1.set_title("(a) Replay-step savings & safety", loc="left", pad=8, color=C_DARK)
ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1,
           frameon=False, handlelength=1.4, handletextpad=0.45)

# =====================================================================
# Panel (b): Executed Plan Breakdown — 4 Matching Panels (1-to-1)
# =====================================================================
row_labels = [
    "ManiSkill-240",
    "Context-24",
    "MuJoCo-72",
    "Workflow-60",
]
p1_plans = Counter("D" if r["plan"] == "C" else r["plan"] for r in mani if r["panel"] == "P1")
ctx_plans = Counter(r["plan"] for r in mani if r["panel"] == "CTX")
muj_plans = Counter(r["plan"].split()[-1] for r in mujoco)
work_plans = Counter(r["tsmv_plan"].split()[-1] for r in workflow)
counts = np.array([[group[p] for p in "ABCD"] for group in
                   (p1_plans, ctx_plans, muj_plans, work_plans)], dtype=float)
pcts = counts / counts.sum(axis=1, keepdims=True) * 100.0

y_b = np.arange(len(row_labels))
h_b = 0.50
plan_cols = [C_BLUE, C_SKY, C_AMBER, C_GRAY_LIGHT]
plan_txt  = ["white", C_DARK, C_DARK, C_SLATE]
plan_names = ["Plan 1 (Reuse)", "Plan 2 (Offline)", "Plan 3 (Resume)", "Plan 4 (Full)"]

left = np.zeros(len(row_labels))
for p_idx in range(4):
    vals = pcts[:, p_idx]
    ax2.barh(y_b, vals, left=left, height=h_b, color=plan_cols[p_idx],
             edgecolor=C_DARK, lw=0.65, label=plan_names[p_idx], zorder=3)
    for r_i, (v_pct, v_cnt) in enumerate(zip(vals, counts[:, p_idx])):
        if v_pct >= 8.5:
            ax2.text(left[r_i] + v_pct / 2, y_b[r_i], f"{int(v_cnt)}",
                     ha="center", va="center", fontsize=6.9, fontweight="bold",
                     color=plan_txt[p_idx], zorder=4)
    left += vals

ax2.axhline(1.5, color=C_RULE, ls="--", lw=0.8, zorder=2)

ax2.set_yticks(y_b)
ax2.set_yticklabels(row_labels, fontsize=6.8, color=C_DARK)
ax2.invert_yaxis()
ax2.set_xlim(0, 100)
ax2.set_xticks([0, 25, 50, 75, 100])
ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax2.set_xlabel("Share of updates (counts inside)")
ax2.set_title("(b) Executed TSMV plans (Plans 1–4)", loc="left", pad=8, color=C_DARK)
ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2,
           frameon=False, handlelength=1.1, handletextpad=0.35, columnspacing=0.9)

plt.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.28)
OUT_DRAFT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_DRAFT / "fig9_tsmv_verification.pdf", bbox_inches="tight")
fig.savefig(OUT_DRAFT / "fig9_tsmv_verification.png", dpi=300, bbox_inches="tight")
print("SAVED clean 4-panel aligned fig9_tsmv_verification.pdf/.png successfully.")
