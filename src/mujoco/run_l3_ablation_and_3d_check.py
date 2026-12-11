"""Run two verification checks for RAS revision:
1) L3 (mjSTATE_FULLPHYSICS + OSC controller memory, without ctrl/qacc_warmstart)
   forced-resume ablation across all 24 localized late_window_edit updates of MuJoCo-72.
2) Decompose L3 holdout obj_qpos drift (24 full-episode checkpoints) into pure 3D
   translation (meters), quaternion components (dimensionless), and other non-robot DOFs.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import pathlib

from replay_paths import HOLDOUT_ROOT, RUN_DIR, DATA_DIR
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py


import mujoco
import numpy as np
from run_mujoco_tsmv import (
    RAW_DIR,
    TASKS,
    K_STRIDE,
    DEMOS_PER_TASK,
    find_bddl,
    make_env,
    get_mj,
    capture_ctrl_state,
    restore_ctrl_state,
)

OUT_DIR = RUN_DIR
HOLDOUT_CSV = DATA_DIR / "holdout_full_episode_audit.csv"


def capture_l3(env) -> dict:
    m, d = get_mj(env)
    sz = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    buf = np.empty(sz, dtype=np.float64)
    mujoco.mj_getState(m, d, buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return {"mj_full": buf, "ctrl_state": capture_ctrl_state(env)}


def restore_l3(env, snap: dict):
    m, d = get_mj(env)
    mujoco.mj_setState(m, d, snap["mj_full"], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    mujoco.mj_forward(m, d)
    restore_ctrl_state(env, snap["ctrl_state"])


def partition_obj_qpos_indices(env):
    """Split non-robot qpos indices into free-joint xyz, free-joint quat, and other DOFs."""
    m, _ = get_mj(env)
    robot_prefix = "robot0_"
    xyz_groups = []
    xyz_idx = []
    quat_idx = []
    other_idx = []
    for j in range(m.njnt):
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if jname.startswith(robot_prefix) or jname.startswith("gripper0_"):
            continue
        qadr = int(m.jnt_qposadr[j])
        jtype = int(m.jnt_type[j])
        if jtype == mujoco.mjtJoint.mjJNT_FREE:
            xyz_groups.append((jname, [qadr, qadr + 1, qadr + 2]))
            xyz_idx.extend([qadr, qadr + 1, qadr + 2])
            quat_idx.extend([qadr + 3, qadr + 4, qadr + 5, qadr + 6])
        elif jtype == mujoco.mjtJoint.mjJNT_BALL:
            quat_idx.extend([qadr, qadr + 1, qadr + 2, qadr + 3])
        else:
            other_idx.append(qadr)
    return xyz_groups, xyz_idx, quat_idx, other_idx


def run_l3_ablation_for_task(task_file: str) -> list[dict]:
    h5_path = RAW_DIR / task_file
    task_stem = task_file.replace("_demo.hdf5", "")
    bddl = find_bddl(task_stem)

    demos = []
    with h5py.File(h5_path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))
        for dk in keys[:DEMOS_PER_TASK]:
            demos.append((dk, f[f"data/{dk}/states"][:], f[f"data/{dk}/actions"][:]))

    rows = []
    for dk, states, actions in demos:
        T = len(actions)
        env_arc = make_env(bddl, seed=0)
        env_arc.reset()
        env_arc.set_init_state(states[0])
        ckpts_l3 = {}
        bits_old = []
        for t in range(T):
            if t > 0 and (t % K_STRIDE == 0):
                ckpts_l3[t] = capture_l3(env_arc)
            env_arc.step(actions[t].tolist())
            bits_old.append(bool(env_arc.env._check_success()))
        env_arc.close()

        t_star = max(K_STRIDE, (int(0.55 * T) // K_STRIDE) * K_STRIDE)
        if t_star >= T - 10:
            t_star = max(K_STRIDE, ((T - 15) // K_STRIDE) * K_STRIDE)
        act_late = actions.copy()
        win_end = min(t_star + 20, T)
        seg = act_late[t_star:win_end].copy()
        seg[:, :6] = np.round(seg[:, :6] * 4.0) / 4.0
        if np.array_equal(seg[0], actions[t_star]):
            seg[0, 0] += 0.125
        act_late[t_star:win_end] = seg

        # Independent FULL reference
        env_gt = make_env(bddl, seed=0)
        env_gt.reset()
        env_gt.set_init_state(states[0])
        _, d_gt = get_mj(env_gt)
        xyz_groups, xyz_idx, quat_idx, other_idx = partition_obj_qpos_indices(env_gt)
        ref_qpos = []
        bits_gt = []
        for t in range(T):
            env_gt.step(act_late[t].tolist())
            bits_gt.append(bool(env_gt.env._check_success()))
            if t >= t_star:
                ref_qpos.append(d_gt.qpos.copy())
        env_gt.close()
        gt_outcome = int(any(bits_gt))

        # L3 forced resume
        env_l3 = make_env(bddl, seed=0)
        env_l3.reset()
        env_l3.set_init_state(states[0])
        _, d_l3 = get_mj(env_l3)
        restore_l3(env_l3, ckpts_l3[t_star])
        bits_l3 = list(bits_old[:t_star])
        max_xyz = 0.0
        max_euclid = 0.0
        max_quat = 0.0
        max_all = 0.0
        for idx, t in enumerate(range(t_star, T)):
            env_l3.step(act_late[t].tolist())
            bits_l3.append(bool(env_l3.env._check_success()))
            diff = np.abs(d_l3.qpos - ref_qpos[idx])
            max_all = max(max_all, float(np.max(diff)))
            if xyz_idx:
                max_xyz = max(max_xyz, float(np.max(diff[xyz_idx])))
            for _, g in xyz_groups:
                euc = float(np.linalg.norm(d_l3.qpos[g] - ref_qpos[idx][g]))
                if euc > max_euclid:
                    max_euclid = euc
            if quat_idx:
                max_quat = max(max_quat, float(np.max(diff[quat_idx])))
        env_l3.close()

        l3_outcome = int(any(bits_l3))
        rows.append({
            "task": task_stem,
            "demo": dk,
            "T": T,
            "t_star": t_star,
            "gt_outcome": gt_outcome,
            "l3_outcome": l3_outcome,
            "l3_flip": int(l3_outcome != gt_outcome),
            "l3_fa": int(l3_outcome == 1 and gt_outcome == 0),
            "l3_fr": int(l3_outcome == 0 and gt_outcome == 1),
            "bits_match": int(bits_l3 == bits_gt),
            "max_all_qpos": max_all,
            "max_obj_xyz_m": max_xyz,
            "max_obj_euclid_m": max_euclid,
            "max_obj_quat": max_quat,
        })
    return rows


def run_holdout_3d_for_task(task_and_rows: tuple[str, list[dict]]) -> list[dict]:
    task_stem, items = task_and_rows
    h5_path = HOLDOUT_ROOT / f"{task_stem}_demo.hdf5"
    bddl = find_bddl(task_stem)
    out = []
    with h5py.File(h5_path, "r") as f:
        cache_demos = {}
        for r in items:
            dk = r["demo"]
            if dk not in cache_demos:
                cache_demos[dk] = (f[f"data/{dk}/states"][:], f[f"data/{dk}/actions"][:])

    for r in items:
        dk = r["demo"]
        k = int(r["k"])
        states, actions = cache_demos[dk]
        T = len(actions)

        env_ref = make_env(bddl, seed=0)
        env_ref.reset()
        env_ref.set_init_state(states[0])
        _, d_ref = get_mj(env_ref)
        xyz_groups, xyz_idx, quat_idx, other_idx = partition_obj_qpos_indices(env_ref)
        all_obj_idx = sorted(xyz_idx + quat_idx + other_idx)
        snap_l3 = None
        ref_qpos = []
        for t in range(T):
            if t == k:
                snap_l3 = capture_l3(env_ref)
            env_ref.step(actions[t].tolist())
            if t >= k:
                ref_qpos.append(d_ref.qpos.copy())
        env_ref.close()

        env_c = make_env(bddl, seed=0)
        env_c.reset()
        env_c.set_init_state(states[0])
        _, d_c = get_mj(env_c)
        restore_l3(env_c, snap_l3)
        max_obj_all = 0.0
        max_xyz = 0.0
        max_euclid = 0.0
        max_quat = 0.0
        max_other = 0.0
        for idx, t in enumerate(range(k, T)):
            env_c.step(actions[t].tolist())
            diff = np.abs(d_c.qpos - ref_qpos[idx])
            if all_obj_idx:
                max_obj_all = max(max_obj_all, float(np.max(diff[all_obj_idx])))
            if xyz_idx:
                max_xyz = max(max_xyz, float(np.max(diff[xyz_idx])))
            for _, g in xyz_groups:
                euc = float(np.linalg.norm(d_c.qpos[g] - ref_qpos[idx][g]))
                if euc > max_euclid:
                    max_euclid = euc
            if quat_idx:
                max_quat = max(max_quat, float(np.max(diff[quat_idx])))
            if other_idx:
                max_other = max(max_other, float(np.max(diff[other_idx])))
        env_c.close()

        out.append({
            "task": task_stem,
            "demo": dk,
            "k": k,
            "csv_obj_qpos": float(r["L2_obj_qpos"]),
            "repro_obj_all": max_obj_all,
            "max_obj_xyz_m": max_xyz,
            "max_obj_euclid_m": max_euclid,
            "max_obj_quat": max_quat,
            "max_obj_other": max_other,
        })
    return out


def main():
    t0 = time.time()
    print("=== Part 1: L3 Forced-Resume Ablation on 24 MuJoCo-72 Localized Edits ===")
    l3_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_l3_ablation_for_task, TASKS):
            l3_rows.extend(res)

    flips = sum(r["l3_flip"] for r in l3_rows)
    fa = sum(r["l3_fa"] for r in l3_rows)
    fr = sum(r["l3_fr"] for r in l3_rows)
    bits_ok = sum(r["bits_match"] for r in l3_rows)
    max_xyz_ab = max(r["max_obj_xyz_m"] for r in l3_rows)
    max_euc_ab = max(r["max_obj_euclid_m"] for r in l3_rows)
    max_quat_ab = max(r["max_obj_quat"] for r in l3_rows)
    print(f"L3 24-edit ablation: flips={flips}/24 (FA={fa}, FR={fr}), bits_match={bits_ok}/24, "
          f"max_xyz={max_xyz_ab:.4f}m, max_euclid={max_euc_ab:.4f}m, max_quat={max_quat_ab:.4f}")

    print("\n=== Part 2: Holdout L3 24-Checkpoint 3D Translation vs Quaternion Decomposition ===")
    h_rows = [r for r in csv.DictReader(HOLDOUT_CSV.open()) if r["level"] == "L3_full_physics_plus_ctrl"]
    by_task = {}
    for r in h_rows:
        by_task.setdefault(r["task"], []).append(r)

    decomp_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_holdout_3d_for_task, list(by_task.items())):
            decomp_rows.extend(res)

    max_h_all = max(r["repro_obj_all"] for r in decomp_rows)
    max_h_xyz = max(r["max_obj_xyz_m"] for r in decomp_rows)
    max_h_euc = max(r["max_obj_euclid_m"] for r in decomp_rows)
    max_h_quat = max(r["max_obj_quat"] for r in decomp_rows)
    max_h_other = max(r["max_obj_other"] for r in decomp_rows)
    print(f"Holdout L3 (n={len(decomp_rows)}): max_obj_all={max_h_all:.4f}, "
          f"max_xyz={max_h_xyz:.4f}m ({max_h_xyz*100:.2f}cm), "
          f"max_euclid={max_h_euc:.4f}m ({max_h_euc*100:.2f}cm), "
          f"max_quat={max_h_quat:.4f}, max_other={max_h_other:.4f}")

    decomp_rows.sort(key=lambda x: x["repro_obj_all"], reverse=True)
    for r in decomp_rows[:5]:
        print("  TOP:", r)

    summary = {
        "l3_24edit_ablation": {
            "n": len(l3_rows),
            "flips": flips,
            "fa": fa,
            "fr": fr,
            "bits_match": bits_ok,
            "max_obj_xyz_m": max_xyz_ab,
            "max_obj_euclid_m": max_euc_ab,
            "max_obj_quat": max_quat_ab,
            "rows": l3_rows,
        },
        "holdout_l3_3d_decomp": {
            "n": len(decomp_rows),
            "max_obj_all": max_h_all,
            "max_obj_xyz_m": max_h_xyz,
            "max_obj_euclid_m": max_h_euc,
            "max_obj_quat": max_h_quat,
            "max_obj_other": max_h_other,
            "rows": decomp_rows,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = OUT_DIR / "l3_ablation_and_3d_check.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_json} in {summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
