"""Evaluate five maintenance operations independently on each base LIBERO demonstration.

The historical Workflow-60 panel uses 12 demonstrations from six tasks.
The previous operation is not carried forward to the next operation.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import pathlib

from replay_paths import RUN_DIR
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py


import numpy as np
from run_mujoco_tsmv import (
    K_STRIDE,
    RAW_DIR,
    TASKS,
    capture_l4,
    find_bddl,
    get_mj,
    make_env,
    restore_l4,
)

OUT_DIR = RUN_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_workflow_task(task_file: str) -> list[dict]:
    h5_path = RAW_DIR / task_file
    task_stem = h5_path.stem.replace("_demo", "")
    bddl = find_bddl(task_stem)

    with h5py.File(h5_path, "r") as f:
        demo_keys = sorted(
            f["data"].keys(),
            key=lambda s: int(s.split("_")[1]) if "_" in s else 0,
        )[:2]
        demos = [
            (dk, f[f"data/{dk}/states"][:].copy(), f[f"data/{dk}/actions"][:].copy())
            for dk in demo_keys
        ]

    rows = []
    for dk, states, actions in demos:
        T = len(actions)
        # Base archived version v0
        env0 = make_env(bddl, seed=0)
        env0.reset()
        env0.set_init_state(states[0])
        ckpts_l4 = {}
        bits_v0 = []
        for t in range(T):
            if t > 0 and (t % K_STRIDE == 0):
                ckpts_l4[t] = capture_l4(env0)
            env0.step(actions[t].tolist())
            bits_v0.append(bool(env0.env._check_success()))
        env0.close()
        out_v0 = int(any(bits_v0))

        # --- Stage 1: metadata_schema_migration (identical actions & physics) ---
        gt_s1 = out_v0
        rows.append(
            {
                "task": task_stem,
                "demo": dk,
                "stage": "S1_metadata_schema_migration",
                "tsmv_plan": "Plan A",
                "T_new": T,
                "gt_outcome": gt_s1,
                "full_hash_steps": T,
                "full_hash_wir": 0,
                "action_only_steps": 0,
                "action_only_wir": int(out_v0 != gt_s1),
                "ich_steps": 0,
                "ich_wir": 0,
                "tsmv_cert_steps": 0,
                "tsmv_cert_wir": 0,
            }
        )

        # --- Stage 2: idle_tail_trim (exact prefix 75% T) ---
        T_s2 = max(20, int(0.75 * T))
        act_s2 = actions[:T_s2].copy()
        env_gt2 = make_env(bddl, seed=0)
        env_gt2.reset()
        env_gt2.set_init_state(states[0])
        bits_gt2 = []
        for t in range(T_s2):
            env_gt2.step(act_s2[t].tolist())
            bits_gt2.append(bool(env_gt2.env._check_success()))
        env_gt2.close()
        gt_s2 = int(any(bits_gt2))
        pred_b_s2 = int(any(bits_v0[:T_s2]))
        rows.append(
            {
                "task": task_stem,
                "demo": dk,
                "stage": "S2_idle_tail_trim",
                "tsmv_plan": "Plan B",
                "T_new": T_s2,
                "gt_outcome": gt_s2,
                "full_hash_steps": T_s2,
                "full_hash_wir": 0,
                "action_only_steps": T_s2,  # action bytes changed -> replays
                "action_only_wir": 0,
                "ich_steps": T_s2,
                "ich_wir": 0,
                "tsmv_cert_steps": 0,
                "tsmv_cert_wir": int(pred_b_s2 != gt_s2),
            }
        )

        # --- Stage 3: predicate_update (any-step -> final-step on v0) ---
        gt_s3 = int(bits_v0[-1])
        pred_b_s3 = int(bits_v0[-1])
        rows.append(
            {
                "task": task_stem,
                "demo": dk,
                "stage": "S3_predicate_update",
                "tsmv_plan": "Plan B",
                "T_new": T,
                "gt_outcome": gt_s3,
                "full_hash_steps": T,
                "full_hash_wir": 0,
                "action_only_steps": 0,  # action bytes unchanged -> wrongly inherits out_v0!
                "action_only_wir": int(out_v0 != gt_s3),
                "ich_steps": T,
                "ich_wir": 0,
                "tsmv_cert_steps": 0,
                "tsmv_cert_wir": int(pred_b_s3 != gt_s3),
            }
        )

        # --- Stage 4: localized_window_reencode (late edit at t* >= 40) ---
        t_star = max(K_STRIDE, (int(0.60 * T) // K_STRIDE) * K_STRIDE)
        if t_star >= T - 10:
            t_star = max(K_STRIDE, ((T - 15) // K_STRIDE) * K_STRIDE)
        act_s4 = actions.copy()
        win_end = min(t_star + 20, T)
        seg = act_s4[t_star:win_end].copy()
        seg[:, :6] = np.round(seg[:, :6] * 4.0) / 4.0
        if np.array_equal(seg[0], actions[t_star]):
            seg[0, 0] += 0.125
        act_s4[t_star:win_end] = seg

        env_gt4 = make_env(bddl, seed=0)
        env_gt4.reset()
        env_gt4.set_init_state(states[0])
        bits_gt4 = []
        for t in range(T):
            env_gt4.step(act_s4[t].tolist())
            bits_gt4.append(bool(env_gt4.env._check_success()))
        env_gt4.close()
        gt_s4 = int(any(bits_gt4))

        env_c4 = make_env(bddl, seed=0)
        env_c4.reset()
        env_c4.set_init_state(states[0])
        restore_l4(env_c4, ckpts_l4[t_star])
        bits_c4 = list(bits_v0[:t_star])
        for t in range(t_star, T):
            env_c4.step(act_s4[t].tolist())
            bits_c4.append(bool(env_c4.env._check_success()))
        env_c4.close()
        pred_c4 = int(any(bits_c4))

        rows.append(
            {
                "task": task_stem,
                "demo": dk,
                "stage": "S4_localized_window_reencode",
                "tsmv_plan": "Plan C",
                "T_new": T,
                "gt_outcome": gt_s4,
                "full_hash_steps": T,
                "full_hash_wir": 0,
                "action_only_steps": T,
                "action_only_wir": 0,
                "ich_steps": T,
                "ich_wir": 0,
                "tsmv_cert_steps": T - t_star,
                "tsmv_cert_wir": int(pred_c4 != gt_s4),
            }
        )

        # --- Stage 5: sim_timestep_upgrade (action bytes identical, MuJoCo timestep changed 0.002 -> 0.005) ---
        env_gt5 = make_env(bddl, seed=0)
        env_gt5.reset()
        env_gt5.set_init_state(states[0])
        m5, _ = get_mj(env_gt5)
        m5.opt.timestep = 0.005  # simulator config / substep change with byte-identical actions
        bits_gt5 = []
        for t in range(T):
            env_gt5.step(actions[t].tolist())
            bits_gt5.append(bool(env_gt5.env._check_success()))
        env_gt5.close()
        gt_s5 = int(any(bits_gt5))

        rows.append(
            {
                "task": task_stem,
                "demo": dk,
                "stage": "S5_sim_timestep_upgrade",
                "tsmv_plan": "Plan D",
                "T_new": T,
                "gt_outcome": gt_s5,
                "full_hash_steps": T,
                "full_hash_wir": 0,
                "action_only_steps": 0,  # action bytes identical -> blind inherit!
                "action_only_wir": int(out_v0 != gt_s5),
                "ich_steps": T,
                "ich_wir": 0,
                "tsmv_cert_steps": T,
                "tsmv_cert_wir": 0,
            }
        )

    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    all_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for part in ex.map(run_workflow_task, TASKS):
            all_rows.extend(part)
    elapsed = time.perf_counter() - t0

    with open(OUT_DIR / "workflow_5stage_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    stages = [
        "S1_metadata_schema_migration",
        "S2_idle_tail_trim",
        "S3_predicate_update",
        "S4_localized_window_reencode",
        "S5_sim_timestep_upgrade",
    ]
    by_stage = {}
    for st in stages:
        sub = [r for r in all_rows if r["stage"] == st]
        by_stage[st] = {
            "n": len(sub),
            "plan": sub[0]["tsmv_plan"],
            "full_hash_steps": sum(r["full_hash_steps"] for r in sub),
            "action_only_steps": sum(r["action_only_steps"] for r in sub),
            "action_only_wir": sum(r["action_only_wir"] for r in sub),
            "ich_steps": sum(r["ich_steps"] for r in sub),
            "tsmv_cert_steps": sum(r["tsmv_cert_steps"] for r in sub),
            "tsmv_cert_wir": sum(r["tsmv_cert_wir"] for r in sub),
        }

    tot_full = sum(r["full_hash_steps"] for r in all_rows)
    tot_act = sum(r["action_only_steps"] for r in all_rows)
    tot_act_wir = sum(r["action_only_wir"] for r in all_rows)
    tot_ich = sum(r["ich_steps"] for r in all_rows)
    tot_tsmv = sum(r["tsmv_cert_steps"] for r in all_rows)
    tot_tsmv_wir = sum(r["tsmv_cert_wir"] for r in all_rows)

    summary = {
        "elapsed_s": round(elapsed, 2),
        "n_demos": 12,
        "n_stage_updates": len(all_rows),
        "by_stage": by_stage,
        "totals": {
            "full_hash_steps": tot_full,
            "action_only_steps": tot_act,
            "action_only_wir": tot_act_wir,
            "ich_steps": tot_ich,
            "tsmv_cert_steps": tot_tsmv,
            "tsmv_cert_wir": tot_tsmv_wir,
            "tsmv_saved_vs_full_pct": round(100.0 * (tot_full - tot_tsmv) / tot_full, 2),
            "tsmv_saved_vs_ich_pct": round(100.0 * (tot_ich - tot_tsmv) / tot_ich, 2),
        },
    }
    (OUT_DIR / "workflow_5stage_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
