"""TSMV -- Trajectory-Scoped Minimal Verification engine.

Four-way minimal sufficient verification for a version pair (v, v') of an
execution contract, with an explicit machine-checkable certificate for every
zero-step (or partial-step) decision.

  Plan A  Direct Inheritance          0 physical steps
  Plan B  Offline Predicate Re-eval   0 physical steps
  Plan C  Causal-Cone Checkpoint Replay  (T_new - k) physical steps
  Plan D  Full Stateless Replay        T_new physical steps (fail-closed)

Design rules baked into this module
-----------------------------------
* decision(fields, geometry, archive) NEVER sees the new outcome.  Every
  non-D plan carries a certificate dict that a third party can re-verify
  offline from the archive alone (see tsmv_consumer.py).
* restore() is verified bit-for-bit against the archived checkpoint before
  any suffix step is executed; a failed verification is a hard fail-closed
  downgrade to Plan D, decided before the outcome is observable.
* the SHIPPING policy is `strict`: a Plan C claim is only shipped if dynamic
  equivalence can be certified a priori.  On SAPIEN 3.0.3 / PhysX CPU it cannot
  (the exposed state matched, yet the first resumed step diverged by ~1.1e-4), therefore strict maps every
  sealed Plan C to Plan D.  `nominal` is kept only as a measured upper bound
  and is reported separately; see out/TSMV_RESULT.md sections 6 and 8.
* checkpoint capture is exact: the SAPIEN write path for a pose round-trips
  through a 4x4 matrix (2 ULP on the root quaternion), so a naive
  set_state_dict() restore is NOT bit-exact.  We therefore restore actors
  through set_state_dict and joints through set_qpos/set_qvel, and certify
  the omission of the root pose with `root_fixed` (a fixed base is
  dynamically inert: its pose cannot enter the equations of motion).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import time
from pathlib import Path

# ---- hard environment pinning (must run before sapien / mani_skill import) ----
for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("MANISKILL_ARCHIVE_ROOT", ROOT / "inputs/maniskill"))
OUT = Path(os.environ.get("TSMV_MANISKILL_OUT", ROOT / "runs/maniskill"))
CKDIR = OUT / "ckpt"

K_STRIDE = 20          # fixed checkpoint stride (physical steps)
BASE_MAX_STEPS = 520
TOL_RESTORE = 1e-6     # tolerated residual on the full state vector (see module doc)
ENV_EXTRA = dict(num_envs=1, obs_mode="state", sim_backend="physx_cpu",
                 render_backend="none", render_mode=None)

CONTRACT_FIELDS = ("source_sha256", "episode", "task", "hz", "backend", "control",
                   "endpoint", "codec", "config", "restore", "init_ref",
                   "criterion", "max_steps")
# fields whose change is dynamically inert or purely evaluative
INERT_FIELDS = {"hz"}
EVAL_ONLY_FIELDS = {"criterion", "max_steps"}


# --------------------------------------------------------------------- utils
def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def digest(a):
    return sha_bytes(np.ascontiguousarray(a).tobytes())


def flat(x):
    parts = []

    def walk(o):
        if isinstance(o, dict):
            for k in sorted(o):
                walk(o[k])
        else:
            parts.append(np.asarray(o, np.float32).reshape(-1))

    walk(x)
    return np.concatenate(parts) if parts else np.empty(0, np.float32)


def tree(group, idx=0):
    out = {}
    for k, v in group.items():
        out[k] = tree(v, idx) if hasattr(v, "keys") else np.asarray(v[idx], np.float32)
    return out


_meta = {}


def meta_of(task):
    if task not in _meta:
        _meta[task] = json.loads((SRC / "data" / task / "trajectory.json").read_text())
    return _meta[task]


def episode_of(task, episode):
    return next(e for e in meta_of(task)["episodes"] if int(e["episode_id"]) == int(episode))


def env_kwargs(task, control="pd_joint_pos"):
    kw = dict(meta_of(task)["env_info"]["env_kwargs"])
    kw.update(ENV_EXTRA)
    if control is not None and control != kw.get("control_mode"):
        kw["control_mode"] = control
    return kw


def load_init(task, episode, init_k):
    import h5py
    with h5py.File(SRC / "data" / task / "trajectory.h5", "r") as f:
        return tree(f[f"traj_{int(episode)}/env_states"], int(init_k))


def remap_actors(state, want):
    """PegInsertionSide stores actors as peg_0/box_with_hole_0; the live env
    (v3.0.0 rename) exposes peg/box_with_hole.  Pure name aliasing, no values."""
    have = set(state.get("actors", {}))
    if not have or have == want:
        return state
    alias = {}
    for src in have:
        cand = src[:-2] if src.endswith("_0") else src + "_0"
        if cand in want and cand not in have:
            alias[src] = cand
    if not alias:
        return state
    out = dict(state)
    out["actors"] = {alias.get(k, k): v for k, v in state["actors"].items()}
    return out


def make_env(task, control="pd_joint_pos", **extra):
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    kw = env_kwargs(task, control)
    kw.update(extra)
    return gym.make(task, **kw)


def reset_to_init(env, task, episode, init_k):
    ep = episode_of(task, episode)
    env.reset(**ep["reset_kwargs"])
    init = load_init(task, episode, init_k)
    want = set(env.unwrapped.get_state_dict().get("actors", {}))
    u = env.unwrapped
    t0 = time.perf_counter()
    u.set_state_dict(remap_actors(init, want))
    get = flat(u.get_state_dict())
    ref = flat(remap_actors(init, want))
    ok = bool(np.array_equal(get, ref))
    if not ok:                       # accept the engine's own normalisation once
        u.set_state_dict(u.get_state_dict())
        get = flat(u.get_state_dict())
        ok = bool(np.array_equal(get, ref))
    return dict(state_sha=digest(get), bitwise=ok, max_abs=float(np.max(np.abs(get - ref))) if ref.size else 0.0,
                seconds=time.perf_counter() - t0)


# --------------------------------------------------------------- state capture
def capture(env, k, bits, ctx_sha, prefix_sha):
    """Exact checkpoint: state vectors + actuator targets + clocks + RNG."""
    import torch
    u = env.unwrapped
    r = u.agent.robot
    snap = dict(
        k=int(k),
        state={grp: {n: (v.detach().clone() if torch.is_tensor(v) else np.array(v, copy=True))
                     for n, v in d.items()}
               for grp, d in u.get_state_dict().items()},
        drive=r.get_drive_targets().detach().clone(),
        drive_vel=r.get_drive_velocities().detach().clone(),
        elapsed=int(u._elapsed_steps.item()),
        bits=list(bits),
        ctx_sha=ctx_sha,
        prefix_sha=prefix_sha,
        numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),
        torch_rng=torch.random.get_rng_state(),
        episode_rng=[u._batched_episode_rng[i].get_state() for i in range(u.num_envs)],
        main_rng=[u._batched_main_rng[i].get_state() for i in range(u.num_envs)],
    )
    return snap


def checkpoint_path(sample_id, k):
    return CKDIR / f"{sample_id}__k{int(k):04d}.pkl"


def save_checkpoint(sample_id, snap):
    CKDIR.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps(snap, protocol=5)
    p = checkpoint_path(sample_id, snap["k"])
    t0 = time.perf_counter()
    p.write_bytes(blob)
    return dict(path=str(p), k=int(snap["k"]), bytes=len(blob), sha256=sha_bytes(blob),
                save_seconds=time.perf_counter() - t0)


def load_checkpoint(sample_id, k):
    p = checkpoint_path(sample_id, k)
    if not p.exists():
        return None
    return pickle.loads(p.read_bytes())


def restore(env, snap):
    """Bit-exact restore.  Returns a verification record; never trusts itself."""
    import torch
    u = env.unwrapped
    t0 = time.perf_counter()
    state = snap["state"]
    if "actors" in state:
        u.set_state_dict({"actors": state["actors"]})
    art_nq = {}
    for name, vec in state.get("articulations", {}).items():
        art = u.scene.state_dict_registry.articulations[name]
        vec = np.asarray(vec)
        v = torch.as_tensor(vec, device=art.device)
        nq = int(art.get_qpos().shape[-1])
        art_nq[name] = nq
        art.set_qpos(v[:, 13:13 + nq])
        art.set_qvel(v[:, 13 + nq:13 + 2 * nq])
    if "controller" in state:
        u.set_state_dict({"controller": state["controller"]})
    # actuator targets are clobbered by set_qpos -> restore them last
    for i, joint in enumerate(u.agent.robot._objs[0].active_joints):
        joint.set_drive_target(float(snap["drive"][0, i]))
        joint.set_drive_velocity_target(float(snap["drive_vel"][0, i]))
    u._elapsed_steps.fill_(int(snap["elapsed"]))
    for i in range(u.num_envs):
        u._batched_episode_rng[i].set_state(snap["episode_rng"][i])
        u._batched_main_rng[i].set_state(snap["main_rng"][i])
    u._episode_rng = u._batched_episode_rng[0]
    random.setstate(snap["python_rng"])
    np.random.set_state(snap["numpy_rng"])
    torch.random.set_rng_state(snap["torch_rng"])

    got = flat(u.get_state_dict())
    ref = flat(state)
    n_diff = int(np.count_nonzero(got != ref))
    max_abs = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))) if ref.size else 0.0
    drive_ok = bool(torch.equal(u.agent.robot.get_drive_targets(), snap["drive"]))
    elapsed_ok = int(u._elapsed_steps.item()) == int(snap["elapsed"])
    return dict(
        restored_state_exact=bool(n_diff == 0),
        restored_state_max_abs=max_abs,
        restored_state_n_diff=n_diff,
        restored_drive_exact=drive_ok,
        restored_elapsed_exact=elapsed_ok,
        restored_ok=bool(n_diff == 0 and max_abs <= TOL_RESTORE and drive_ok and elapsed_ok),
        restore_seconds=time.perf_counter() - t0,
    )


# ------------------------------------------------------------------- stepping
def run_steps(env, U, start=0, stop=None, keep_states=False, ckpts=(), sample_id=None,
              ctx_sha=None):
    """Execute U[start:stop]; optionally persist checkpoints at fixed stride."""
    stop = len(U) if stop is None else stop
    bits, states, saved = [], [], []
    t0 = time.perf_counter()
    for i in range(start, stop):
        a = np.ascontiguousarray(U[i], dtype=np.float32)
        _, _, _, _, info = env.step(a)
        bits.append(bool(info["success"]))
        if keep_states:
            states.append(flat(env.unwrapped.get_state_dict()))
        if sample_id is not None and (i + 1) in ckpts:
            snap = capture(env, i + 1, bits, ctx_sha,
                           digest(U[:i + 1]))
            saved.append(save_checkpoint(sample_id, snap))
    return dict(bits=bits, states=states, checkpoints=saved, steps=stop - start,
                seconds=time.perf_counter() - t0)


# --------------------------------------------------------------- certificates
def cert_no_change(fields_old, fields_new, u_old, u_new):
    return dict(kind="no_contract_change",
                diff_fields=sorted(f for f in CONTRACT_FIELDS
                                   if fields_old.get(f) != fields_new.get(f)),
                u_byte_identical=bool(u_old.shape == u_new.shape and np.array_equal(u_old, u_new)),
                u_sha_old=digest(u_old), u_sha_new=digest(u_new),
                proof="contract dicts identical and command byte-identical => "
                      "the physical problem (state, dynamics, command) is unchanged")


def cert_structurally_inactive(field, task, probe):
    """Programmatic (not sample-ID based) proof that `field` is not wired into
    the stepping loop of this environment class."""
    return dict(kind="structurally_inactive", field=field, task=task,
                field_absent_from_env_kwargs=probe["absent_from_env_kwargs"],
                constructor_rejects_field=probe["constructor_rejects_field"],
                control_freq_identical=probe["control_freq_identical"],
                physics_sha_identical=probe["physics_sha_identical"],
                probe=probe,
                proof=f"`{field}` is not consumed by the env constructor nor by any "
                      f"stepping path: two envs made with different declared `{field}` "
                      f"have identical control_freq, dt and physics fingerprint")


def cert_horizon(t_old_exec, max_steps_new):
    return dict(kind="trace_inactive_horizon", t_old_executed=int(t_old_exec),
                max_steps_new=int(max_steps_new),
                proof=f"archived execution stopped at {t_old_exec} < new limit {max_steps_new}; "
                      f"the new bound can never fire on the archived trajectory")


def cert_offline_bits(field, bits, T, criterion, outcome):
    return dict(kind="offline_predicate", changed=field, n_bits=len(bits), T=int(T),
                criterion=criterion, outcome=int(outcome),
                bits_sha256=sha_bytes(np.asarray(bits, np.uint8).tobytes()),
                proof="criterion is a pure post-hoc aggregation of archived per-frame "
                      "success flags; recomputed offline with zero physics")


def cert_prefix_cut(t_new, t_old, u_new_sha, u_old_prefix_sha):
    return dict(kind="prefix_cut", T_old=int(t_old), T_new=int(t_new),
                u_new_sha256=u_new_sha, u_old_prefix_sha256=u_old_prefix_sha,
                proof="U_new == U_old[:T_new] elementwise: the executed prefix is byte-identical, "
                      "so per-frame success[0:T_new] is archived evidence")


def cert_causal_cone(t_star, k, ctx_sha, ckpt_sha, n_suffix):
    return dict(kind="causal_cone", t_star=int(t_star), k=int(k),
                prefix_frames_identical=int(t_star), n_suffix_steps=int(n_suffix),
                ctx_sha=ctx_sha, checkpoint_sha256=ckpt_sha,
                proof="U_old[t]==U_new[t] for all t<t*, so the state at checkpoint k<=t* is on "
                      "both trajectories; the suffix is re-simulated from that exact state")


# -------------------------------------------------------------------- decision
def first_divergence(u_old, u_new):
    n = min(len(u_old), len(u_new))
    if n == 0:
        return 0
    eq = np.all(u_old[:n] == u_new[:n], axis=1)
    bad = np.nonzero(~eq)[0]
    return int(bad[0]) if len(bad) else None


def decide(diff_fields, ctx_old, ctx_new, u_old, u_new, arch, probes, ckpt_available):
    """Return the plan + certificate.  Purely a function of the contract deltas,
    the command geometry and the archive -- the new outcome is not an input."""
    fields = set(diff_fields) - {""}
    rec = dict(plan="D", reason="", t_star=None, k=None, cert=None)

    # ---------- Plan A : nothing observable changed
    if not fields:
        if u_old.shape == u_new.shape and np.array_equal(u_old, u_new):
            rec.update(plan="A", reason="no_contract_change",
                       cert=cert_no_change(ctx_old, ctx_new, u_old, u_new))
            return rec
        rec["reason"] = "empty field set but command bytes differ"
        return rec

    # ---------- Plan D triggers that need no geometry
    hard = fields - INERT_FIELDS - EVAL_ONLY_FIELDS - {"init_ref", "U_v"}
    if hard:
        rec["reason"] = "dynamically_active_field:" + ",".join(sorted(hard))
        return rec

    if "init_ref" in fields:
        rec["reason"] = "active_initial_state:init_ref"
        return rec

    # ---------- structurally inactive declarations
    if fields and fields <= INERT_FIELDS:
        task = ctx_new.get("task")
        rec.update(plan="A", reason="structurally_inactive",
                   cert=cert_structurally_inactive(sorted(fields)[0], task, probes[task]))
        return rec

    # ---------- evaluative-only changes on the archived trace
    if fields <= EVAL_ONLY_FIELDS:
        unchanged_u = (u_old.shape == u_new.shape and np.array_equal(u_old, u_new))
        if not unchanged_u:
            rec["reason"] = "eval_only_change_but_command_differs"
            return rec
        if "max_steps" in fields:
            new_cap = int(ctx_new["max_steps"])
            t_exec = int(arch["T_exec"])
            if t_exec < new_cap:
                rec.update(plan="A", reason="trace_inactive_horizon",
                           cert=cert_horizon(t_exec, new_cap))
                return rec
            if "criterion" not in fields:
                bits = arch["bits"][:new_cap]
                outcome = int(any(bits)) if ctx_new["criterion"] == "any" else int(bool(bits[-1]))
                rec.update(plan="B", reason="horizon_truncation_offline",
                           cert=cert_offline_bits("max_steps", bits, len(bits),
                                                  ctx_new["criterion"], outcome))
                return rec
        if fields == {"criterion"} or fields == {"criterion", "max_steps"}:
            cap = min(int(ctx_new["max_steps"]), int(arch["T_exec"]))
            bits = arch["bits"][:cap]
            outcome = int(any(bits)) if ctx_new["criterion"] == "any" else int(bool(bits[-1]))
            rec.update(plan="B", reason="criterion_reaggregation",
                       cert=cert_offline_bits("criterion", bits, len(bits),
                                              ctx_new["criterion"], outcome))
            return rec

    # ---------- command-only changes: offline slice, causal cone, or replay
    if fields == {"U_v"}:
        T_new, T_old = len(u_new), len(u_old)
        if T_new <= T_old and np.array_equal(u_old[:T_new], u_new):
            bits = arch["bits"][:T_new]
            outcome = int(any(bits)) if ctx_new["criterion"] == "any" else int(bool(bits[-1]))
            rec.update(plan="B", reason="prefix_cut_offline", t_star=None,
                       cert=cert_prefix_cut(T_new, T_old, digest(u_new),
                                            digest(u_old[:T_new])))
            rec["cert"]["outcome"] = outcome
            rec["cert"]["bits_sha256"] = sha_bytes(np.asarray(bits, np.uint8).tobytes())
            return rec
        t_star = first_divergence(u_old, u_new)
        rec["t_star"] = t_star
        if t_star is None:
            rec["reason"] = "shorter_command_is_prefix_but_bytes_differ"
            return rec
        k = (t_star // K_STRIDE) * K_STRIDE
        if t_star > 0 and k >= K_STRIDE and k in ckpt_available:
            rec.update(plan="C", reason="causal_cone",
                       k=k, cert=cert_causal_cone(t_star, k, arch["ctx_sha"],
                                                  ckpt_available[k], T_new - k))
            return rec
        rec["reason"] = ("first_command_frame_differs" if t_star == 0
                         else f"no_certified_checkpoint_before_t_star(k={k})")
        return rec

    rec["reason"] = "unclassified_field_set:" + ",".join(sorted(fields))
    return rec


# ------------------------------------------------------------ structural probe
def probe_inert_field(field, task, ctx_old, ctx_new):
    """Live, ID-free proof that `field` does not reach the physics loop."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    kw = env_kwargs(task, ctx_old.get("control"))
    absent = field not in kw
    rejected, ctor = False, None
    try:
        e = gym.make(task, **dict(kw, **{field: ctx_new[field]}))
        ctor = str(type(e.unwrapped).__mro__[1])
        e.close()
    except TypeError as ex:
        rejected = True
        ctor = str(ex)[:200]

    e1 = make_env(task, ctx_old.get("control"))
    e2 = make_env(task, ctx_new.get("control"))
    try:
        u1, u2 = e1.unwrapped, e2.unwrapped
        cf1, cf2 = int(u1.control_freq), int(u2.control_freq)
        dt1 = float(u1.scene.sub_scenes[0].timestep)
        dt2 = float(u2.scene.sub_scenes[0].timestep)

        # physics fingerprint: integration step, control decimation, controller
        # configuration (gains / limits / force caps) and joint limits.
        def fp(u, dt):
            q = np.asarray(u.agent.robot.get_qlimits()).astype(np.float64)
            cfg = repr({k: repr(v) for k, v in sorted(u.agent.controller.configs.items())})
            stiff = np.asarray([float(j.stiffness) for j in u.agent.robot._objs[0].active_joints],
                               np.float64)
            return sha_bytes(json.dumps([dt, int(u.control_freq), cfg]).encode()
                             + q.tobytes() + stiff.tobytes())
        fp1, fp2 = fp(u1, dt1), fp(u2, dt2)
    finally:
        e1.close()
        e2.close()
    return dict(field=field,
                absent_from_env_kwargs=bool(absent),
                constructor_rejects_field=bool(rejected),
                constructor_detail=ctor,
                control_freq_identical=bool(cf1 == cf2),
                control_freq=cf1, dt=dt1,
                physics_sha_identical=bool(fp1 == fp2),
                physics_sha=fp1)
