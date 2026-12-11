"""Compute exact per-checkpoint 3D Euclidean translation drift (cm) and geodesic
orientation drift (deg) across all 24 MuJoCo holdout checkpoints for L1, L3, L4.
"""
from __future__ import annotations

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
    find_bddl,
    make_env,
    get_mj,
    capture_ctrl_state,
    restore_ctrl_state,
    capture_l4,
    restore_l4,
)

HOLDOUT_RAW_DIR = HOLDOUT_ROOT
HOLDOUT_CSV = DATA_DIR / "holdout_full_episode_audit.csv"
OUT_CSV = RUN_DIR / "holdout_3d_pos_rot.csv"


def get_free_joint_groups(env):
    """Return list of (jname, [x,y,z], [qw,qx,qy,qz]) for all non-robot free joints."""
    m, _ = get_mj(env)
    groups = []
    for j in range(m.njnt):
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if jname.startswith("robot0_") or jname.startswith("gripper0_"):
            continue
        if int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_FREE:
            qadr = int(m.jnt_qposadr[j])
            groups.append((jname, [qadr, qadr + 1, qadr + 2], [qadr + 3, qadr + 4, qadr + 5, qadr + 6]))
    return groups


def capture_l3(env):
    m, d = get_mj(env)
    sz = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    buf = np.empty(sz, dtype=np.float64)
    mujoco.mj_getState(m, d, buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return {"mj_full": buf, "ctrl_state": capture_ctrl_state(env)}


def restore_l3(env, snap):
    m, d = get_mj(env)
    mujoco.mj_setState(m, d, snap["mj_full"], mujoco.mjtState.mjSTATE_FULLPHYSICS)
    mujoco.mj_forward(m, d)
    restore_ctrl_state(env, snap["ctrl_state"])


def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(q1))
    n2 = float(np.linalg.norm(q2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    dot = abs(float(np.dot(q1, q2)) / (n1 * n2))
    dot = min(1.0, max(0.0, dot))
    return float(np.degrees(2.0 * np.arccos(dot)))


def run_task(task_and_items: tuple[str, list[dict]]) -> list[dict]:
    task_stem, items = task_and_items
    h5_path = HOLDOUT_RAW_DIR / f"{task_stem}_demo.hdf5"
    bddl = find_bddl(task_stem)
    cache = {}
    with h5py.File(h5_path, "r") as f:
        for r in items:
            dk = r["demo"]
            if dk not in cache:
                cache[dk] = (f[f"data/{dk}/states"][:], f[f"data/{dk}/actions"][:])

    out_rows = []
    # Deduplicate (demo, k)
    pairs = sorted({(r["demo"], int(r["k"])) for r in items})
    for dk, k in pairs:
        states, actions = cache[dk]
        T = len(actions)

        # Reference rollout
        env_ref = make_env(bddl, seed=0)
        env_ref.reset()
        env_ref.set_init_state(states[0])
        _, d_ref = get_mj(env_ref)
        groups = get_free_joint_groups(env_ref)
        snap_l1 = snap_l3 = snap_l4 = None
        ref_qpos = []
        ref_bits = []
        for t in range(T):
            if t == k:
                snap_l1 = env_ref.get_sim_state().copy()
                snap_l3 = capture_l3(env_ref)
                snap_l4 = capture_l4(env_ref)
            env_ref.step(actions[t].tolist())
            ref_bits.append(bool(env_ref.env._check_success()))
            if t >= k:
                ref_qpos.append(d_ref.qpos.copy())
        env_ref.close()
        ref_out = int(any(ref_bits))

        for level_name, snap in [
            ("L1_naive_qpos_qvel", snap_l1),
            ("L3_full_physics_plus_ctrl", snap_l3),
            ("L4_integration_plus_ctrl", snap_l4),
        ]:
            env_c = make_env(bddl, seed=0)
            env_c.reset()
            env_c.set_init_state(states[0])
            _, d_c = get_mj(env_c)
            if level_name == "L1_naive_qpos_qvel":
                env_c.env.sim.set_state_from_flattened(snap)
                env_c.env.sim.forward()
            elif level_name == "L3_full_physics_plus_ctrl":
                restore_l3(env_c, snap)
            else:
                restore_l4(env_c, snap)

            cand_bits = list(ref_bits[:k])
            max_pos_cm = 0.0
            max_rot_deg = 0.0
            for idx, t in enumerate(range(k, T)):
                env_c.step(actions[t].tolist())
                cand_bits.append(bool(env_c.env._check_success()))
                rq = ref_qpos[idx]
                cq = d_c.qpos
                for _, p_idx, q_idx in groups:
                    pos_cm = float(np.linalg.norm(cq[p_idx] - rq[p_idx])) * 100.0
                    if pos_cm > max_pos_cm:
                        max_pos_cm = pos_cm
                    rot_deg = quat_angle_deg(cq[q_idx], rq[q_idx])
                    if rot_deg > max_rot_deg:
                        max_rot_deg = rot_deg
            env_c.close()
            cand_out = int(any(cand_bits))
            out_rows.append({
                "task": task_stem,
                "demo": dk,
                "k": k,
                "level": level_name,
                "verdict_match": int(cand_out == ref_out),
                "max_pos_cm": max_pos_cm,
                "max_rot_deg": max_rot_deg,
            })
    return out_rows


def main():
    t0 = time.time()
    all_csv = list(csv.DictReader(HOLDOUT_CSV.open()))
    by_task = {}
    for r in all_csv:
        by_task.setdefault(r["task"], []).append(r)

    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_task, list(by_task.items())):
            rows.extend(res)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "demo", "k", "level", "verdict_match", "max_pos_cm", "max_rot_deg"])
        w.writeheader()
        w.writerows(rows)

    for lv in ["L1_naive_qpos_qvel", "L3_full_physics_plus_ctrl", "L4_integration_plus_ctrl"]:
        sub = [r for r in rows if r["level"] == lv]
        vm = sum(r["verdict_match"] for r in sub)
        mp = max(r["max_pos_cm"] for r in sub)
        mr = max(r["max_rot_deg"] for r in sub)
        print(f"{lv}: n={len(sub)}, verdict_match={vm}/{len(sub)}, max_pos_cm={mp:.4f} cm, max_rot_deg={mr:.4f} deg")
    print(f"Saved {OUT_CSV} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
