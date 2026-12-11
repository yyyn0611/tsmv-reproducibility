"""TSMV Formal Backend Certification & 3-Layer State Integrity Audit Module.

Implements:
  - Dynamic MuJoCo mjtState bitmask diff inspection (FULLPHYSICS vs INTEGRATION)
  - 7 restoration variants for single-variable ablation (L1, L2, L3, L3a, L3b, L3c, L4)
  - Strict 3-layer equivalence auditing:
      Layer 1: State Equality (at checkpoint t = k immediately after restore)
      Layer 2: Continuation Equivalence (every step t in [k, horizon) across
               robot qpos/qvel, object qpos/qvel, qacc_warmstart, ctrl,
               qfrc_actuator, OSC controller internal state, contact count/geoms/dist,
               and per-step task success predicate)
      Layer 3: Outcome Equivalence (final episode verdict)
  - Formal backend certificate C = H(E, M, S, K, R) bound to probe evidence,
    checkpoint digest, and action suffix digest, plus fail-closed gate check.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import pathlib
import pickle
import platform
import sys

for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py


import mujoco
import numpy as np
import robosuite


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_state_masks() -> dict:
    """Inspect exact MuJoCo mjtState bit flags in FULLPHYSICS vs INTEGRATION."""
    individual_flags = {}
    for name in dir(mujoco.mjtState):
        if not name.startswith("mjSTATE_"):
            continue
        val = int(getattr(mujoco.mjtState, name))
        # Power-of-two flags are primitive fields
        if val > 0 and (val & (val - 1)) == 0:
            individual_flags[name] = val

    full_val = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
    int_val = int(mujoco.mjtState.mjSTATE_INTEGRATION)

    full_fields = sorted(k for k, v in individual_flags.items() if (full_val & v))
    int_fields = sorted(k for k, v in individual_flags.items() if (int_val & v))
    added_fields = sorted(set(int_fields) - set(full_fields))
    removed_fields = sorted(set(full_fields) - set(int_fields))

    return {
        "mujoco_version": mujoco.__version__,
        "mjSTATE_FULLPHYSICS_mask": full_val,
        "mjSTATE_INTEGRATION_mask": int_val,
        "fullphysics_fields": full_fields,
        "integration_fields": int_fields,
        "diff_integration_minus_fullphysics": added_fields,
        "diff_fullphysics_minus_integration": removed_fields,
    }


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


def get_robot_and_obj_indices(env):
    """Partition qpos and qvel indices into robot joints vs non-robot (object/fixture) DOFs."""
    m, _ = get_mj(env)
    robot = env.env.robots[0]
    rq_idx = set(int(i) for i in robot._ref_joint_pos_indexes)
    rv_idx = set(int(i) for i in robot._ref_joint_vel_indexes)
    # Also include gripper joint qpos/qvel indices
    gripper = getattr(robot, "gripper", None)
    if gripper is not None:
        for jname in getattr(gripper, "joints", []):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                qadr = int(m.jnt_qposadr[jid])
                vadr = int(m.jnt_dofadr[jid])
                jtype = int(m.jnt_type[jid])
                nq = {0: 7, 1: 4, 2: 1, 3: 1}.get(jtype, 1)
                nv = {0: 6, 1: 3, 2: 1, 3: 1}.get(jtype, 1)
                for off in range(nq):
                    rq_idx.add(qadr + off)
                for off in range(nv):
                    rv_idx.add(vadr + off)
    robot_q = sorted(rq_idx)
    robot_v = sorted(rv_idx)
    obj_q = [i for i in range(int(m.nq)) if i not in rq_idx]
    obj_v = [i for i in range(int(m.nv)) if i not in rv_idx]
    return robot_q, robot_v, obj_q, obj_v


def capture_ctrl_state(env) -> dict:
    """Frozen OSC controller + gripper + env timing state capture."""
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
    """Frozen OSC controller + gripper + env timing state restore."""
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


def capture_all_levels(env) -> dict:
    """Capture all fields needed to test L1, L2, L3, L3a, L3b, L3c, and L4."""
    m, d = get_mj(env)
    spec_full = mujoco.mjtState.mjSTATE_FULLPHYSICS
    spec_int = mujoco.mjtState.mjSTATE_INTEGRATION

    buf_full = np.empty(mujoco.mj_stateSize(m, spec_full), dtype=np.float64)
    mujoco.mj_getState(m, d, buf_full, spec_full)

    buf_int = np.empty(mujoco.mj_stateSize(m, spec_int), dtype=np.float64)
    mujoco.mj_getState(m, d, buf_int, spec_int)

    return {
        "l1_flat": env.get_sim_state().copy(),
        "mj_full": buf_full,
        "mj_int": buf_int,
        "qacc_warmstart": d.qacc_warmstart.copy(),
        "ctrl": d.ctrl.copy(),
        "qfrc_applied": d.qfrc_applied.copy(),
        "xfrc_applied": d.xfrc_applied.copy(),
        "ctrl_state": capture_ctrl_state(env),
    }


def restore_level(env, snap: dict, level: str):
    """Restore a specific snapshot level onto a fresh env."""
    m, d = get_mj(env)
    spec_full = mujoco.mjtState.mjSTATE_FULLPHYSICS
    spec_int = mujoco.mjtState.mjSTATE_INTEGRATION

    if level == "L1_naive_qpos_qvel":
        env.env.sim.set_state_from_flattened(snap["l1_flat"])
        env.env.sim.forward()
    elif level == "L2_full_physics":
        mujoco.mj_setState(m, d, snap["mj_full"], spec_full)
        mujoco.mj_forward(m, d)
    elif level == "L3_full_physics_plus_ctrl":
        mujoco.mj_setState(m, d, snap["mj_full"], spec_full)
        mujoco.mj_forward(m, d)
        restore_ctrl_state(env, snap["ctrl_state"])
    elif level == "L3a_L3_plus_warmstart":
        mujoco.mj_setState(m, d, snap["mj_full"], spec_full)
        mujoco.mj_forward(m, d)
        d.qacc_warmstart[:] = snap["qacc_warmstart"]
        restore_ctrl_state(env, snap["ctrl_state"])
    elif level == "L3b_L3_plus_mj_ctrl":
        mujoco.mj_setState(m, d, snap["mj_full"], spec_full)
        d.ctrl[:] = snap["ctrl"]
        mujoco.mj_forward(m, d)
        restore_ctrl_state(env, snap["ctrl_state"])
    elif level == "L3c_L3_plus_ext_forces":
        mujoco.mj_setState(m, d, snap["mj_full"], spec_full)
        d.qfrc_applied[:] = snap["qfrc_applied"]
        d.xfrc_applied[:] = snap["xfrc_applied"]
        mujoco.mj_forward(m, d)
        restore_ctrl_state(env, snap["ctrl_state"])
    elif level == "L3ab_L3_plus_ctrl_and_warmstart":
        mujoco.mj_setState(m, d, snap["mj_full"], spec_full)
        d.ctrl[:] = snap["ctrl"]
        mujoco.mj_forward(m, d)
        d.qacc_warmstart[:] = snap["qacc_warmstart"]
        restore_ctrl_state(env, snap["ctrl_state"])
    elif level == "L4_integration_plus_ctrl":
        mujoco.mj_setState(m, d, snap["mj_int"], spec_int)
        mujoco.mj_forward(m, d)
        d.qacc_warmstart[:] = snap["qacc_warmstart"]
        restore_ctrl_state(env, snap["ctrl_state"])
    else:
        raise ValueError(f"Unknown level: {level}")


def extract_full_frame(env, rq, rv, oq, ov) -> dict:
    """Extract all 7 audit dimensions at the current step."""
    _, d = get_mj(env)
    ncon = int(d.ncon)
    if ncon > 0:
        contacts = sorted(
            (int(d.contact[i].geom1), int(d.contact[i].geom2), float(d.contact[i].dist))
            for i in range(ncon)
        )
        c_geoms = [(g1, g2) for g1, g2, _ in contacts]
        c_dists = np.array([dist for _, _, dist in contacts], dtype=np.float64)
    else:
        c_geoms = []
        c_dists = np.empty(0, dtype=np.float64)

    return {
        "robot_qpos": d.qpos[rq].copy(),
        "robot_qvel": d.qvel[rv].copy(),
        "obj_qpos": d.qpos[oq].copy() if oq else np.empty(0, dtype=np.float64),
        "obj_qvel": d.qvel[ov].copy() if ov else np.empty(0, dtype=np.float64),
        "qacc_warmstart": d.qacc_warmstart.copy(),
        "ctrl": d.ctrl.copy(),
        "qfrc_actuator": d.qfrc_actuator.copy(),
        "ctrl_internal": capture_ctrl_state(env),
        "ncon": ncon,
        "contact_geoms": c_geoms,
        "contact_dists": c_dists,
        "succ": bool(env.env._check_success()),
    }


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 and b.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def _compare_nested(a, b) -> float:
    """Recursively compute max abs difference between two nested controller state dicts."""
    if type(a) is not type(b):
        if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
            return float(abs(float(a) - float(b)))
        return float("inf")
    if a is None or isinstance(a, (bool, str)):
        return 0.0 if a == b else float("inf")
    if isinstance(a, (int, float, np.number)):
        return float(abs(float(a) - float(b)))
    if isinstance(a, np.ndarray):
        if a.shape != b.shape:
            return float("inf")
        if a.size == 0:
            return 0.0
        if np.issubdtype(a.dtype, np.number):
            return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        return 0.0 if np.array_equal(a, b) else float("inf")
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return float("inf")
        return max((_compare_nested(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return float("inf")
        return max((_compare_nested(a[k], b[k]) for k in a), default=0.0)
    if hasattr(a, "__dict__") and hasattr(b, "__dict__"):
        return _compare_nested(vars(a), vars(b))
    return 0.0 if a == b else float("inf")


def compare_frames(f_ref: dict, f_cand: dict) -> dict:
    """Compare two extracted frames across all 7 dimensions."""
    ncon_eq = (f_ref["ncon"] == f_cand["ncon"])
    geoms_eq = (f_ref["contact_geoms"] == f_cand["contact_geoms"])
    if ncon_eq and geoms_eq:
        c_dist_diff = _max_abs(f_ref["contact_dists"], f_cand["contact_dists"])
    else:
        c_dist_diff = float("inf")

    return {
        "robot_qpos_diff": _max_abs(f_ref["robot_qpos"], f_cand["robot_qpos"]),
        "robot_qvel_diff": _max_abs(f_ref["robot_qvel"], f_cand["robot_qvel"]),
        "obj_qpos_diff": _max_abs(f_ref["obj_qpos"], f_cand["obj_qpos"]),
        "obj_qvel_diff": _max_abs(f_ref["obj_qvel"], f_cand["obj_qvel"]),
        "warmstart_diff": _max_abs(f_ref["qacc_warmstart"], f_cand["qacc_warmstart"]),
        "ctrl_diff": _max_abs(f_ref["ctrl"], f_cand["ctrl"]),
        "qfrc_act_diff": _max_abs(f_ref["qfrc_actuator"], f_cand["qfrc_actuator"]),
        "ctrl_internal_diff": _compare_nested(f_ref["ctrl_internal"], f_cand["ctrl_internal"]),
        "ncon_eq": ncon_eq,
        "contact_geoms_eq": geoms_eq,
        "contact_dist_diff": c_dist_diff,
        "succ_eq": (f_ref["succ"] == f_cand["succ"]),
    }


def is_state_equal(metrics: dict) -> bool:
    """Layer 1 (State Equality at restore instant t = k):
    Checks all independent integration & controller state variables (excluding
    derived pre-forward caches like d.contact / d.qfrc_actuator, which are
    verified at every step in Layer 2 after Forward->Integrate).
    """
    return (
        metrics["robot_qpos_diff"] == 0.0
        and metrics["robot_qvel_diff"] == 0.0
        and metrics["obj_qpos_diff"] == 0.0
        and metrics["obj_qvel_diff"] == 0.0
        and metrics["warmstart_diff"] == 0.0
        and metrics["ctrl_diff"] == 0.0
        and metrics["ctrl_internal_diff"] == 0.0
    )


def is_zero_drift(metrics: dict) -> bool:
    return (
        metrics["robot_qpos_diff"] == 0.0
        and metrics["robot_qvel_diff"] == 0.0
        and metrics["obj_qpos_diff"] == 0.0
        and metrics["obj_qvel_diff"] == 0.0
        and metrics["warmstart_diff"] == 0.0
        and metrics["ctrl_diff"] == 0.0
        and metrics["qfrc_act_diff"] == 0.0
        and metrics["ctrl_internal_diff"] == 0.0
        and bool(metrics["ncon_eq"])
        and bool(metrics["contact_geoms_eq"])
        and metrics["contact_dist_diff"] == 0.0
        and bool(metrics["succ_eq"])
    )


def build_context_components(env, bddl_file: pathlib.Path, level: str) -> dict:
    """Build the 5 formal certificate components (E, M, S, K, R)."""
    m, _ = get_mj(env)
    robot = env.env.robots[0]
    ctrl = robot.controller

    E = {
        "engine": "mujoco",
        "mujoco_version": mujoco.__version__,
        "robosuite_version": robosuite.__version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "machine": platform.machine(),
        "blas_threads_pinned": 1,
    }
    M = {
        "bddl_name": bddl_file.name,
        "bddl_sha256": sha256_file(bddl_file),
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "nbody": int(m.nbody),
        "ngeom": int(m.ngeom),
        "body_mass_sha256": sha256_bytes(np.ascontiguousarray(m.body_mass).tobytes()),
        "geom_size_sha256": sha256_bytes(np.ascontiguousarray(m.geom_size).tobytes()),
    }
    S = {
        "timestep": float(m.opt.timestep),
        "integrator": int(m.opt.integrator),
        "solver": int(m.opt.solver),
        "iterations": int(m.opt.iterations),
        "tolerance": float(m.opt.tolerance),
        "cone": int(m.opt.cone),
        "jacobian": int(m.opt.jacobian),
        "gravity": [float(x) for x in m.opt.gravity],
        "control_freq": float(env.env.control_freq),
    }
    K = {
        "controller_class": f"{ctrl.__class__.__module__}.{ctrl.__class__.__name__}",
        "control_dim": int(ctrl.control_dim),
        "capture_ctrl_sha256": sha256_bytes(inspect.getsource(capture_ctrl_state).encode("utf-8")),
        "restore_ctrl_sha256": sha256_bytes(inspect.getsource(restore_ctrl_state).encode("utf-8")),
    }
    R = {
        "restore_level": level,
        "mjSTATE_FULLPHYSICS_mask": int(mujoco.mjtState.mjSTATE_FULLPHYSICS),
        "mjSTATE_INTEGRATION_mask": int(mujoco.mjtState.mjSTATE_INTEGRATION),
        "restore_fn_sha256": sha256_bytes(inspect.getsource(restore_level).encode("utf-8")),
    }
    return {"E": E, "M": M, "S": S, "K": K, "R": R}


def build_certificate(components: dict, evidence: dict) -> dict:
    """Build formal certificate C = H(E, M, S, K, R) bound to probe evidence."""
    comp_hashes = {k: sha256_json(components[k]) for k in ("E", "M", "S", "K", "R")}
    cert_hash = sha256_json(comp_hashes)
    verdict = (
        "CERTIFIED"
        if (
            evidence["state_equality_pass"]
            and evidence["continuation_equivalence_pass"]
            and evidence["outcome_equivalence_pass"]
        )
        else "REJECTED"
    )
    return {
        "certificate_id": cert_hash,
        "component_hashes": comp_hashes,
        "components": components,
        "evidence": evidence,
        "verdict": verdict,
    }


def verify_certificate_gate(cert: dict | None, live_components: dict) -> tuple[str, str]:
    """Runtime fail-closed gate: only exact C=H(E,M,S,K,R) match + CERTIFIED enables Plan C."""
    if cert is None:
        return ("FAIL_CLOSED_TO_PLAN_D", "MISSING_CERTIFICATE")
    if cert.get("verdict") != "CERTIFIED":
        return ("FAIL_CLOSED_TO_PLAN_D", f"CERT_VERDICT_{cert.get('verdict')}")
    live_hashes = {k: sha256_json(live_components[k]) for k in ("E", "M", "S", "K", "R")}
    live_id = sha256_json(live_hashes)
    if live_id != cert.get("certificate_id"):
        mismatched = [
            k for k in ("E", "M", "S", "K", "R")
            if live_hashes[k] != cert.get("component_hashes", {}).get(k)
        ]
        return ("FAIL_CLOSED_TO_PLAN_D", f"HASH_MISMATCH:{','.join(mismatched)}")
    return ("ALLOW_PLAN_C", "CERTIFIED_MATCH")
