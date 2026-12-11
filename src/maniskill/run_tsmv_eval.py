#!/usr/bin/env python
"""TSMV evaluation driver.

Sub-commands
------------
  manifest   build the 240-cell P1 matrix + 24-pair Context-Only panel
  archive    replay the OLD version once per sample (bits + checkpoints)
  seal       decide every plan from deltas + geometry + archive, then hash-seal
  execute    independent full replay (ground truth) + Plan C cone replays
  audit      gates, CSVs, independent consumer, report

Every phase writes an artefact that the next phase only reads, so the decision
phase is provably blind to the new outcome (G1).
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

import tsmv_engine as E

OUT = E.OUT

K = E.K_STRIDE
CODEBOOK = ("metadata_only", "order_permutation", "subset_slice", "tail_trim",
            "prefix_trim", "index_reorder", "codec_upgrade")


def sha_json(o):
    return E.sha_bytes(json.dumps(o, sort_keys=True, ensure_ascii=False).encode())


def write_json(path, o):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------- manifest
def base_ctx(task, episode):
    hashes = read_json(E.ROOT / "data/maniskill/source_hashes.json")
    return {
        "source_sha256": hashes[task],
        "episode": int(episode), "task": task, "hz": 20,
        "backend": "physx_cpu", "control": "pd_joint_pos", "endpoint": "any",
        "codec": "fastplus-dct|window=20|offset=0|scale=10|vocab=2048",
        "config": "ef35c3e5f4ac7fbc0b477be5f4ccbd38bd6135698a8454b098f4eeb3d9617733",
        "restore": "native_init_0_tol_1e-6",
        "init_ref": f"traj_{int(episode)}/env_states[0]",
        "criterion": "any", "max_steps": 520,
    }


def build_manifest():
    """Materialize the frozen decoded commands after verifying input hashes."""
    data = E.ROOT / "data/maniskill"
    records = read_json(data / "cases.json")
    for task, expected in read_json(data / "source_hashes.json").items():
        source = E.SRC / "data" / task / "trajectory.h5"
        metadata = source.with_suffix(".json")
        if not source.is_file() or not metadata.is_file():
            raise FileNotFoundError(f"Missing replay source or metadata for {task}: {source}")
        import hashlib
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Dataset SHA-256 differs from the frozen archive for {task}")

    input_dir = OUT / "actions"
    input_dir.mkdir(parents=True, exist_ok=True)
    with np.load(data / "actions.npz", allow_pickle=False) as vectors:
        for digest in vectors.files:
            commands = vectors[digest]
            if E.sha_bytes(commands.tobytes()) != digest:
                raise ValueError(f"Decoded command hash mismatch: {digest}")
            np.save(input_dir / (digest + ".npy"), commands, allow_pickle=False)
    for record in records:
        for field in ("u_old", "u_new"):
            record[field] = str((input_dir / (record[field] + ".npy")).resolve())
    write_json(OUT / "_manifest.json", records)
    print(f"[manifest] {len(records)} frozen update cases")
    return records


# ---------------------------------------------------------------------- workers
def _pin():
    for k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
        os.environ[k + "_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("MUJOCO_GL", "egl")


def job_archive(rec):
    """Old version, replayed once: per-frame success + exact checkpoints."""
    _pin()
    U = np.load(rec["u_old"])
    cap = min(int(rec["max_steps_old"]), len(U))
    ck = rec.get("ckpt_ks") or []
    env = E.make_env(rec["task"], rec["control_old"],
                     **({"sim_config": rec["sim_config_old"]} if rec.get("sim_config_old") else {}))
    try:
        init = E.reset_to_init(env, rec["task"], rec["demo"], int(rec["init_k_old"]))
        out = E.run_steps(env, U, 0, cap, sample_id=rec["sample_id"],
                          ckpts=set(ck), ctx_sha=sha_json(rec["ctx_old"]))
        last = E.flat(env.unwrapped.get_state_dict())
    finally:
        env.close()
    bits = out["bits"]
    outcome = int(any(bits)) if rec["criterion_old"] == "any" else int(bool(bits[-1]))
    return dict(sample_id=rec["sample_id"], bits=bits, T_exec=len(bits), outcome_old=outcome,
                init=init, checkpoints=out["checkpoints"], steps=out["steps"],
                seconds=out["seconds"], last_state=last.tolist(),
                bits_sha256=E.sha_bytes(np.asarray(bits, np.uint8).tobytes()))


def _mk(rec, side):
    kw = {}
    sc = rec.get("sim_config_new") if side == "new" else rec.get("sim_config_old")
    if sc:
        kw["sim_config"] = sc
    return E.make_env(rec["task"], rec["control_" + side], **kw)


def job_full(rec):
    """Independent stateless full replay of the NEW version (ground truth)."""
    _pin()
    U = np.load(rec["u_new"])
    cap = min(int(rec["max_steps_new"]), len(U))
    env = _mk(rec, "new")
    try:
        init = E.reset_to_init(env, rec["task"], rec["demo"], int(rec["init_k_new"]))
        out = E.run_steps(env, U, 0, cap)
        last = E.flat(env.unwrapped.get_state_dict())
    finally:
        env.close()
    bits = out["bits"]
    outcome = int(any(bits)) if rec["criterion_new"] == "any" else int(bool(bits[-1]))
    return dict(sample_id=rec["sample_id"], bits=bits, outcome=outcome, steps=out["steps"],
                seconds=out["seconds"], init=init, last_state=last.tolist(),
                command_sha256=E.sha_bytes(np.ascontiguousarray(U[:cap]).tobytes()))


def job_cone(rec):
    """Plan C: verify a checkpoint, then simulate only the suffix."""
    _pin()
    U = np.load(rec["u_new"])
    cap = min(int(rec["max_steps_new"]), len(U))
    k = int(rec["k"])
    snap = E.load_checkpoint(rec["sample_id"], k)
    if snap is None:
        return dict(sample_id=rec["sample_id"], ok=False, error="checkpoint_missing")
    ctx_sha = sha_json(rec["ctx_new"])
    env = _mk(rec, "new")
    try:
        # the fresh instance must first be brought to the same canonical base pose
        # the archive was captured from (fixed-base pose is otherwise normalised
        # differently on the very first write, costing 2 ULP)
        E.reset_to_init(env, rec["task"], rec["demo"], int(rec["init_k_new"]))
        vr = E.restore(env, snap)
        ctx_ok = (snap["ctx_sha"] == ctx_sha)
        prefix_sha_ok = (snap["prefix_sha"] == E.digest(U[:k]))
        if not (vr["restored_ok"] and ctx_ok and prefix_sha_ok):
            return dict(sample_id=rec["sample_id"], ok=False, verify=vr, ctx_ok=ctx_ok,
                        prefix_sha_ok=prefix_sha_ok, error="restore_verification_failed")
        out = E.run_steps(env, U, k, cap)
        last = E.flat(env.unwrapped.get_state_dict())
        elapsed_ok = int(env.unwrapped._elapsed_steps.item()) == cap
    finally:
        env.close()
    merged = list(snap["bits"][:k]) + out["bits"]
    outcome = int(any(merged)) if rec["criterion_new"] == "any" else int(bool(merged[-1]))
    return dict(sample_id=rec["sample_id"], ok=True, verify=vr, ctx_ok=ctx_ok, prefix_sha_ok=prefix_sha_ok,
                prefix_bits=snap["bits"][:k], suffix_bits=out["bits"], merged_bits=merged,
                outcome=outcome, steps=out["steps"], seconds=out["seconds"],
                last_state=last.tolist(), elapsed_ok=elapsed_ok, k=k,
                ckpt_sha=E.sha_file(E.checkpoint_path(rec["sample_id"], k)),
                ckpt_bytes=E.checkpoint_path(rec["sample_id"], k).stat().st_size,
                restore=vr)


def _pool(jobs, fn, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_pin) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


# ----------------------------------------------------------------- phases
def phase_archive(rows, workers):
    """Geometry first (offline, no physics) -> which strides must be checkpointed."""
    geo = []
    for r in rows:
        uo, un = np.load(r["u_old"]), np.load(r["u_new"])
        t_star = E.first_divergence(uo, un)
        ks = []
        if t_star and t_star > 0 and r["panel"] == "P1":
            k = (t_star // K) * K
            ks = list(range(K, k + 1, K))
        geo.append(dict(sample_id=r["sample_id"], t_star=t_star, T_old=len(uo), T_new=len(un),
                        prefix_cut=bool(len(un) <= len(uo) and np.array_equal(uo[:len(un)], un)),
                        ckpt_ks=ks))
        r["ckpt_ks"] = ks
    write_json(OUT / "_geometry.json", geo)
    res = _pool(rows, job_archive, workers)
    write_json(OUT / "_archive.json", res)
    st = sum(z["steps"] for z in res)
    print(f"[archive] replays={len(res)} steps={st} wall_sum={sum(z['seconds'] for z in res):.1f}s")
    return {z["sample_id"]: z for z in res}


def phase_seal(rows, arch):
    probes = {}
    tasks_hz = sorted({r["task"] for r in rows if "hz" in r["diff_fields"]})
    for t in tasks_hz:
        probes[t] = E.probe_inert_field("hz", t, base_ctx(t, 0), dict(base_ctx(t, 0), hz=10))
    write_json(OUT / "_probes.json", probes)

    decisions = []
    for r in rows:
        a = arch[r["sample_id"]]
        ck = {c["k"]: c["sha256"] for c in a["checkpoints"]}
        d = E.decide(r["diff_fields"], r["ctx_old"], r["ctx_new"],
                     np.load(r["u_old"]), np.load(r["u_new"]),
                     dict(bits=a["bits"], T_exec=a["T_exec"],
                          ctx_sha=sha_json(r["ctx_old"])), probes, ck)
        d.update(sample_id=r["sample_id"], panel=r["panel"], op_type=r["op_type"],
                 variant=r["variant"], task=r["task"], demo=r["demo"],
                 diff_fields=r["diff_fields"], T_old=r["T_old"], T_new=r["T_new"],
                 arch_outcome_old=a["outcome_old"], arch_ctx_sha=sha_json(r["ctx_old"]))
        if d["plan"] in ("A", "B"):
            d["tsmv_outcome"] = d["cert"].get("outcome") if d["plan"] == "B" else a["outcome_old"]
        if d["plan"] == "A" and d["cert"]["kind"] == "no_contract_change":
            d["tsmv_outcome"] = a["outcome_old"]
        decisions.append(d)
    blob = json.dumps(decisions, sort_keys=True, ensure_ascii=False).encode()
    (OUT / "_decisions_sealed.json").write_bytes(blob)
    (OUT / "_decisions_sealed.sha256").write_text(E.sha_bytes(blob) + "\n")
    from collections import Counter
    print("[seal]", Counter((d["panel"], d["plan"]) for d in decisions), E.sha_bytes(blob)[:16])
    return decisions


def phase_execute(rows, decisions, workers):
    by = {d["sample_id"]: d for d in decisions}
    full = _pool(rows, job_full, workers)
    write_json(OUT / "_full_replay.json", full)
    cone_rows = [r for r in rows if by[r["sample_id"]]["plan"] == "C"]
    for r in cone_rows:
        r["k"] = by[r["sample_id"]]["k"]
    cone = _pool(cone_rows, job_cone, workers) if cone_rows else []
    write_json(OUT / "_cone_replay.json", cone)
    st = sum(z["steps"] for z in full)
    print(f"[execute] full replays={len(full)} steps={st}; cone={len(cone)} "
          f"suffix_steps={sum(z.get('steps',0) for z in cone)}")
    return {z["sample_id"]: z for z in full}, {z["sample_id"]: z for z in cone}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["manifest", "archive", "seal", "execute", "cone", "all"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "manifest":
        build_manifest()
    elif a.cmd == "archive":
        phase_archive(read_json(OUT / "_manifest.json"), a.workers)
    elif a.cmd == "seal":
        phase_seal(read_json(OUT / "_manifest.json"), {z["sample_id"]: z for z in read_json(OUT / "_archive.json")})
    elif a.cmd == "cone":
        rows = read_json(OUT / "_manifest.json")
        dec = {d["sample_id"]: d for d in read_json(OUT / "_decisions_sealed.json")}
        cone_rows = [r for r in rows if dec[r["sample_id"]]["plan"] == "C"]
        for r in cone_rows:
            r["k"] = dec[r["sample_id"]]["k"]
        cone = _pool(cone_rows, job_cone, a.workers) if cone_rows else []
        write_json(OUT / "_cone_replay.json", cone)
        print(f"[cone] n={len(cone)} ok={sum(1 for z in cone if z.get('ok'))} "
              f"suffix_steps={sum(z.get('steps', 0) for z in cone)}")
    elif a.cmd == "execute":
        rows = read_json(OUT / "_manifest.json")
        dec = read_json(OUT / "_decisions_sealed.json")
        phase_execute(rows, dec, a.workers)
    else:
        rows = build_manifest()
        archive = phase_archive(rows, a.workers)
        decisions = phase_seal(rows, archive)
        phase_execute(rows, decisions, a.workers)
