"""TSMV Cross-Engine Verification on MuJoCo 3.2.3 + LIBERO (robosuite 1.4.0).

Stage 1: Prior Continuation-Equivalence Probe across 6 LIBERO tasks and 4 snapshot
         levels (L1 naive qpos/qvel, L2 mjSTATE_FULLPHYSICS,
         L3 mjSTATE_FULLPHYSICS + OSC controller, L4 mjSTATE_INTEGRATION + warmstart + ctrl).
Stage 2: 72-update TSMV benchmark (6 tasks x 4 demos x 3 ops: tail_trim [Plan B],
         late_window_edit [Plan C], prefix_trim [Plan D]), comparing FULL, ICH,
         TSMV-Strict (Uncertified), TSMV-Strict (L4 Certified), and naive L1 Plan C ablation,
         all audited against independent fresh-env FULL replay.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import pathlib

from replay_paths import DEV_ROOT, RUN_DIR
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py


import mujoco
import numpy as np

RAW_DIR = DEV_ROOT
OUT_DIR = RUN_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASKS = [
    "put_the_cream_cheese_in_the_bowl_demo.hdf5",
    "pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate_demo.hdf5",
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5",
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo.hdf5",
    "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket_demo.hdf5",
]

K_STRIDE = 20
DEMOS_PER_TASK = 4
PROBE_K = 40
PROBE_SUFFIX = 40


def find_bddl(task_stem: str) -> pathlib.Path:
    from libero.libero import get_libero_path
    bddl_root = pathlib.Path(get_libero_path("bddl_files"))
    matches = list(bddl_root.rglob(f"{task_stem}.bddl"))
    if not matches:
        raise FileNotFoundError(f"BDDL not found for {task_stem}")
    return matches[0]


def make_env(bddl_file: pathlib.Path, seed: int = 0):
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_heights=64,
        camera_widths=64,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.seed(seed)
    return env


def get_mj(env):
    sim = env.env.sim
    return sim.model._model, sim.data._data


def capture_ctrl_state(env) -> dict:
    robot = env.env.robots[0]
    ctrl = robot.controller
    ctrl_dict = {}
    for k, v in ctrl.__dict__.items():
        if k in ("sim", "model", "data"):
            continue
        if isinstance(v, (np.ndarray, list, dict, float, int, bool, str, type(None), tuple)):
            ctrl_dict[k] = copy.deepcopy(v)
    gripper = getattr(robot, "gripper", None)
    grip_dict = {}
    if gripper is not None:
        for k in ("current_action",):
            if hasattr(gripper, k):
                grip_dict[k] = copy.deepcopy(getattr(gripper, k))
    return {
        "ctrl": ctrl_dict,
        "gripper": grip_dict,
        "recent_actions": copy.deepcopy(getattr(robot, "recent_actions", None)),
        "recent_qpos": copy.deepcopy(getattr(robot, "recent_qpos", None)),
        "timestep": int(env.env.timestep),
        "cur_time": float(env.env.cur_time),
        "done": bool(env.env.done),
    }


def restore_ctrl_state(env, st: dict):
    robot = env.env.robots[0]
    ctrl = robot.controller
    for k, v in st["ctrl"].items():
        setattr(ctrl, k, copy.deepcopy(v))
    gripper = getattr(robot, "gripper", None)
    if gripper is not None:
        for k, v in st["gripper"].items():
            setattr(gripper, k, copy.deepcopy(v))
    if st["recent_actions"] is not None:
        robot.recent_actions = copy.deepcopy(st["recent_actions"])
    if st["recent_qpos"] is not None:
        robot.recent_qpos = copy.deepcopy(st["recent_qpos"])
    env.env.timestep = st["timestep"]
    env.env.cur_time = st["cur_time"]
    env.env.done = st["done"]


def capture_l4(env) -> dict:
    m, d = get_mj(env)
    spec_int = mujoco.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mujoco.mj_stateSize(m, spec_int), dtype=np.float64)
    mujoco.mj_getState(m, d, buf, spec_int)
    return {
        "mj_int": buf,
        "qacc_warmstart": d.qacc_warmstart.copy(),
        "ctrl_state": capture_ctrl_state(env),
    }


def restore_l4(env, snap: dict):
    m, d = get_mj(env)
    spec_int = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(m, d, snap["mj_int"], spec_int)
    mujoco.mj_forward(m, d)
    d.qacc_warmstart[:] = snap["qacc_warmstart"]
    restore_ctrl_state(env, snap["ctrl_state"])


def run_task_worker(task_file: str) -> dict:
    h5_path = RAW_DIR / task_file
    task_stem = h5_path.stem.replace("_demo", "")
    bddl = find_bddl(task_stem)

    with h5py.File(h5_path, "r") as f:
        demo_keys = sorted(
            f["data"].keys(),
            key=lambda s: int(s.split("_")[1]) if "_" in s else 0,
        )
        # Use demo_keys[DEMOS_PER_TASK] for independent Stage-1 probe,
        # and demo_keys[:DEMOS_PER_TASK] for Stage-2 benchmark.
        probe_key = demo_keys[DEMOS_PER_TASK]
        probe_states = f[f"data/{probe_key}/states"][:]
        probe_actions = f[f"data/{probe_key}/actions"][:]

        bench_demos = []
        for dk in demo_keys[:DEMOS_PER_TASK]:
            bench_demos.append(
                (
                    dk,
                    f[f"data/{dk}/states"][:].copy(),
                    f[f"data/{dk}/actions"][:].copy(),
                )
            )

    # ---------------- Stage 1: Prior Continuation-Equivalence Probe ----------------
    k_p = min(PROBE_K, len(probe_actions) // 2)
    hor_p = min(len(probe_actions), k_p + PROBE_SUFFIX)
    spec_full = mujoco.mjtState.mjSTATE_FULLPHYSICS
    spec_int = mujoco.mjtState.mjSTATE_INTEGRATION

    env_ref = make_env(bddl, seed=0)
    env_ref.reset()
    env_ref.set_init_state(probe_states[0])
    m_r, d_r = get_mj(env_ref)

    snap_l1 = snap_l2 = snap_l3 = snap_l4 = None
    ref_qpos, ref_qvel, ref_succ = [], [], []
    save_ms_l4 = 0.0
    size_bytes_l4 = 0

    for t in range(hor_p):
        if t == k_p:
            snap_l1 = env_ref.get_sim_state().copy()
            buf_f = np.empty(mujoco.mj_stateSize(m_r, spec_full), dtype=np.float64)
            mujoco.mj_getState(m_r, d_r, buf_f, spec_full)
            snap_l2 = buf_f.copy()
            cst = capture_ctrl_state(env_ref)
            snap_l3 = (buf_f.copy(), copy.deepcopy(cst))
            t_s = time.perf_counter()
            snap_l4 = capture_l4(env_ref)
            save_ms_l4 = (time.perf_counter() - t_s) * 1000.0
            size_bytes_l4 = len(pickle.dumps(snap_l4, protocol=pickle.HIGHEST_PROTOCOL))
        env_ref.step(probe_actions[t].tolist())
        if t >= k_p:
            ref_qpos.append(d_r.qpos.copy())
            ref_qvel.append(d_r.qvel.copy())
            ref_succ.append(bool(env_ref.env._check_success()))
    env_ref.close()

    probe_rows = []
    for level in (
        "L1_naive_qpos_qvel",
        "L2_full_physics",
        "L3_full_physics_plus_ctrl",
        "L4_integration_plus_ctrl",
    ):
        env_c = make_env(bddl, seed=0)
        env_c.reset()
        env_c.set_init_state(probe_states[0])
        m_c, d_c = get_mj(env_c)

        t_r = time.perf_counter()
        if level == "L1_naive_qpos_qvel":
            env_c.env.sim.set_state_from_flattened(snap_l1)
            env_c.env.sim.forward()
        elif level == "L2_full_physics":
            mujoco.mj_setState(m_c, d_c, snap_l2, spec_full)
            mujoco.mj_forward(m_c, d_c)
        elif level == "L3_full_physics_plus_ctrl":
            buf_f, cst = snap_l3
            mujoco.mj_setState(m_c, d_c, buf_f, spec_full)
            mujoco.mj_forward(m_c, d_c)
            restore_ctrl_state(env_c, cst)
        elif level == "L4_integration_plus_ctrl":
            restore_l4(env_c, snap_l4)
        restore_ms = (time.perf_counter() - t_r) * 1000.0

        dq1 = 0.0
        dq_max = 0.0
        dv_max = 0.0
        succ_match = True
        for idx, t in enumerate(range(k_p, hor_p)):
            env_c.step(probe_actions[t].tolist())
            dq = float(np.max(np.abs(d_c.qpos - ref_qpos[idx])))
            dv = float(np.max(np.abs(d_c.qvel - ref_qvel[idx])))
            if idx == 0:
                dq1 = dq
            dq_max = max(dq_max, dq)
            dv_max = max(dv_max, dv)
            if bool(env_c.env._check_success()) != ref_succ[idx]:
                succ_match = False
        env_c.close()

        certified = (dq1 == 0.0 and dq_max == 0.0 and dv_max == 0.0 and succ_match)
        probe_rows.append(
            {
                "task": task_stem,
                "probe_demo": probe_key,
                "k": k_p,
                "suffix_steps": hor_p - k_p,
                "level": level,
                "step1_dq": dq1,
                "all_dq": dq_max,
                "all_dv": dv_max,
                "succ_match": succ_match,
                "certified_bitwise": certified,
                "save_ms": save_ms_l4 if level == "L4_integration_plus_ctrl" else None,
                "restore_ms": restore_ms,
                "ckpt_bytes": size_bytes_l4 if level == "L4_integration_plus_ctrl" else None,
            }
        )

    # ---------------- Stage 2: 72-Update TSMV Benchmark ----------------
    bench_rows = []
    for dk, states, actions in bench_demos:
        T = len(actions)
        # Archive run (v): collect per-step success bits & checkpoints every K_STRIDE
        env_arc = make_env(bddl, seed=0)
        env_arc.reset()
        env_arc.set_init_state(states[0])
        ckpts_l4 = {}
        ckpts_l1 = {}
        bits_old = []
        for t in range(T):
            if t > 0 and (t % K_STRIDE == 0):
                ckpts_l4[t] = capture_l4(env_arc)
                ckpts_l1[t] = env_arc.get_sim_state().copy()
            env_arc.step(actions[t].tolist())
            bits_old.append(bool(env_arc.env._check_success()))
        env_arc.close()
        old_outcome = int(any(bits_old))

        # Construct 3 maintenance updates for this demo:
        # 1) tail_trim (Plan B): exact prefix of length ~70% T
        T_tail = max(20, int(0.70 * T))
        act_tail = actions[:T_tail].copy()

        # 2) late_window_edit (Plan C): exact prefix up to t_star (>= 40, ~55% T),
        #    followed by localized window quantization/re-encoding edit
        t_star = max(K_STRIDE, (int(0.55 * T) // K_STRIDE) * K_STRIDE)
        if t_star >= T - 10:
            t_star = max(K_STRIDE, ((T - 15) // K_STRIDE) * K_STRIDE)
        act_late = actions.copy()
        # Simulate coarse lossy re-encoding / localized edit on [t_star, min(t_star+20, T))
        win_end = min(t_star + 20, T)
        seg = act_late[t_star:win_end].copy()
        # Quantize 6-DoF continuous actions to 3-bit grid (noticeable perturbation)
        seg[:, :6] = np.round(seg[:, :6] * 4.0) / 4.0
        # Ensure at least one element differs at t_star
        if np.array_equal(seg[0], actions[t_star]):
            seg[0, 0] += 0.125
        act_late[t_star:win_end] = seg

        # 3) prefix_trim (Plan D): drop first 5 frames, start from states[5]
        p_drop = 5
        act_pref = actions[p_drop:].copy()
        init_pref = states[p_drop]

        updates = [
            ("tail_trim", "Plan B", states[0], act_tail, T_tail, None),
            ("late_window_edit", "Plan C", states[0], act_late, t_star, t_star),
            ("prefix_trim", "Plan D", init_pref, act_pref, 0, None),
        ]

        for op, plan, init_st, act_new, lcp_len, ckpt_k in updates:
            T_new = len(act_new)
            # Independent FULL ground-truth replay in a fresh env
            env_gt = make_env(bddl, seed=0)
            env_gt.reset()
            env_gt.set_init_state(init_st)
            _, d_gt = get_mj(env_gt)
            bits_gt = []
            qpos_gt_end = None
            for t in range(T_new):
                env_gt.step(act_new[t].tolist())
                bits_gt.append(bool(env_gt.env._check_success()))
            qpos_gt_end = d_gt.qpos.copy()
            env_gt.close()
            gt_outcome = int(any(bits_gt))

            # Evaluate TSMV-Strict (L4 Certified) & L1 Naive ablation
            if plan == "Plan B":
                # Offline exact-prefix evaluation: 0 physical steps
                tsmv_cert_steps = 0
                tsmv_uncert_steps = 0
                tsmv_cert_out = int(any(bits_old[:T_new]))
                tsmv_uncert_out = tsmv_cert_out
                bits_match_l4 = (bits_old[:T_new] == bits_gt)
                dq_end_l4 = 0.0
                l1_ablation_out = None
                l1_ablation_flip = None
            elif plan == "Plan C":
                k_use = ckpt_k
                # L4 Certified Plan C execution in fresh env
                env_l4 = make_env(bddl, seed=0)
                env_l4.reset()
                env_l4.set_init_state(init_st)
                _, d_l4 = get_mj(env_l4)
                restore_l4(env_l4, ckpts_l4[k_use])
                bits_l4 = list(bits_old[:k_use])
                for t in range(k_use, T_new):
                    env_l4.step(act_new[t].tolist())
                    bits_l4.append(bool(env_l4.env._check_success()))
                dq_end_l4 = float(np.max(np.abs(d_l4.qpos - qpos_gt_end)))
                env_l4.close()

                tsmv_cert_steps = T_new - k_use
                tsmv_cert_out = int(any(bits_l4))
                bits_match_l4 = (bits_l4 == bits_gt)

                # Uncertified Strict falls back to Plan D (full replay)
                tsmv_uncert_steps = T_new
                tsmv_uncert_out = gt_outcome

                # Ablation: what if naive L1 checkpoint is used without certification?
                env_l1 = make_env(bddl, seed=0)
                env_l1.reset()
                env_l1.set_init_state(init_st)
                env_l1.env.sim.set_state_from_flattened(ckpts_l1[k_use])
                env_l1.env.sim.forward()
                bits_l1 = list(bits_old[:k_use])
                for t in range(k_use, T_new):
                    env_l1.step(act_new[t].tolist())
                    bits_l1.append(bool(env_l1.env._check_success()))
                env_l1.close()
                l1_ablation_out = int(any(bits_l1))
                l1_ablation_flip = int(l1_ablation_out != gt_outcome)
            else:
                # Plan D
                tsmv_cert_steps = T_new
                tsmv_uncert_steps = T_new
                tsmv_cert_out = gt_outcome
                tsmv_uncert_out = gt_outcome
                bits_match_l4 = True
                dq_end_l4 = 0.0
                l1_ablation_out = None
                l1_ablation_flip = None

            bench_rows.append(
                {
                    "task": task_stem,
                    "demo": dk,
                    "op": op,
                    "plan": plan,
                    "T_old": T,
                    "T_new": T_new,
                    "lcp_len": lcp_len,
                    "ckpt_k": ckpt_k if ckpt_k is not None else -1,
                    "old_outcome": old_outcome,
                    "gt_outcome": gt_outcome,
                    "full_steps": T_new,
                    "ich_steps": T_new,  # all 3 ops mutate effective_actions -> ICH replays all
                    "tsmv_uncert_steps": tsmv_uncert_steps,
                    "tsmv_cert_steps": tsmv_cert_steps,
                    "tsmv_cert_out": tsmv_cert_out,
                    "tsmv_cert_wir": int(tsmv_cert_out != gt_outcome),
                    "bits_match_l4": int(bits_match_l4),
                    "dq_end_l4": dq_end_l4,
                    "l1_ablation_out": l1_ablation_out if l1_ablation_out is not None else -1,
                    "l1_ablation_flip": l1_ablation_flip if l1_ablation_flip is not None else -1,
                }
            )

    return {"probe": probe_rows, "bench": bench_rows}


def main():
    t0 = time.perf_counter()
    all_probe = []
    all_bench = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_task_worker, TASKS):
            all_probe.extend(res["probe"])
            all_bench.extend(res["bench"])
    elapsed = time.perf_counter() - t0

    # Save CSVs
    with open(OUT_DIR / "mujoco_probe_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_probe[0].keys()))
        w.writeheader()
        w.writerows(all_probe)

    with open(OUT_DIR / "mujoco_tsmv_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_bench[0].keys()))
        w.writeheader()
        w.writerows(all_bench)

    # Aggregate summary
    probe_summary = {}
    for lvl in (
        "L1_naive_qpos_qvel",
        "L2_full_physics",
        "L3_full_physics_plus_ctrl",
        "L4_integration_plus_ctrl",
    ):
        rows = [r for r in all_probe if r["level"] == lvl]
        probe_summary[lvl] = {
            "n_tasks": len(rows),
            "max_step1_dq": max(r["step1_dq"] for r in rows),
            "max_all_dq": max(r["all_dq"] for r in rows),
            "max_all_dv": max(r["all_dv"] for r in rows),
            "succ_match_count": sum(int(r["succ_match"]) for r in rows),
            "certified_count": sum(int(r["certified_bitwise"]) for r in rows),
            "mean_restore_ms": float(np.mean([r["restore_ms"] for r in rows])),
            "mean_save_ms": float(np.mean([r["save_ms"] for r in rows if r["save_ms"] is not None]))
            if any(r["save_ms"] is not None for r in rows)
            else None,
            "mean_ckpt_kib": float(np.mean([r["ckpt_bytes"] / 1024.0 for r in rows if r["ckpt_bytes"] is not None]))
            if any(r["ckpt_bytes"] is not None for r in rows)
            else None,
        }

    full_steps = sum(r["full_steps"] for r in all_bench)
    ich_steps = sum(r["ich_steps"] for r in all_bench)
    uncert_steps = sum(r["tsmv_uncert_steps"] for r in all_bench)
    cert_steps = sum(r["tsmv_cert_steps"] for r in all_bench)
    cert_wir = sum(r["tsmv_cert_wir"] for r in all_bench)
    bits_exact = sum(r["bits_match_l4"] for r in all_bench)
    plan_c_rows = [r for r in all_bench if r["plan"] == "Plan C"]
    plan_c_max_dq = max(r["dq_end_l4"] for r in plan_c_rows)
    plan_c_saved_vs_uncert = sum(r["tsmv_uncert_steps"] - r["tsmv_cert_steps"] for r in plan_c_rows)
    l1_flips = sum(r["l1_ablation_flip"] for r in plan_c_rows)
    # Count how many late_window_edit actually changed outcome vs old_outcome
    late_true_flips = sum(int(r["gt_outcome"] != r["old_outcome"]) for r in plan_c_rows)

    summary = {
        "elapsed_s": round(elapsed, 2),
        "n_tasks": len(TASKS),
        "n_demos": len(TASKS) * DEMOS_PER_TASK,
        "n_updates": len(all_bench),
        "probe_summary": probe_summary,
        "bench_summary": {
            "full_steps": full_steps,
            "ich_steps": ich_steps,
            "tsmv_uncert_steps": uncert_steps,
            "tsmv_cert_steps": cert_steps,
            "saved_uncert_vs_ich": ich_steps - uncert_steps,
            "saved_uncert_vs_ich_pct": round(100.0 * (ich_steps - uncert_steps) / ich_steps, 2),
            "saved_cert_vs_ich": ich_steps - cert_steps,
            "saved_cert_vs_ich_pct": round(100.0 * (ich_steps - cert_steps) / ich_steps, 2),
            "saved_cert_vs_uncert": uncert_steps - cert_steps,
            "saved_cert_vs_uncert_pct": round(100.0 * (uncert_steps - cert_steps) / uncert_steps, 2),
            "plan_c_count": len(plan_c_rows),
            "plan_c_saved_steps": plan_c_saved_vs_uncert,
            "plan_c_max_end_dq": plan_c_max_dq,
            "tsmv_cert_wir": cert_wir,
            "tsmv_cert_bits_exact": f"{bits_exact}/{len(all_bench)}",
            "plan_c_late_true_flips_vs_old": late_true_flips,
            "plan_c_l1_naive_ablation_flips": l1_flips,
        },
    }

    (OUT_DIR / "mujoco_tsmv_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
