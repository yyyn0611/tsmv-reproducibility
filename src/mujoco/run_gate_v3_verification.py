"""TSMV V3 Gate Verification: Exhaustive 552-Pair Anti-Replay, Anti-Forgery (N2),
Live-Snapshot End-to-End Test (N8), and Clean Diagnostic Verification (N10/N11).
"""
from __future__ import annotations

import copy
import json
import os
import pathlib

from replay_paths import HOLDOUT_ROOT, RUN_DIR, DATA_DIR
import pickle
import sys
import time

for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py


import numpy as np
import tsmv_cert_v3 as TC3

V2_CERTS_PATH = DATA_DIR / "certificates_v2.json"
HOLDOUT_RAW_DIR = HOLDOUT_ROOT
V3_OUT = RUN_DIR / "gate"
V3_OUT.mkdir(parents=True, exist_ok=True)

# Simulated CI / Independent Audit Authority signing identity
ISSUER_ID = "tsmv-audit-authority-v3"
ISSUER_SECRET_KEY = os.urandom(32)


def main():
    t0 = time.perf_counter()
    v2_certs = json.loads(V2_CERTS_PATH.read_text(encoding="utf-8"))

    # Re-sign all 24 Holdout L4 certificates under Issuer Authority v3
    v3_certs = [
        TC3.sign_certificate_v3(
            c["components"],
            c["evidence"],
            issuer_id=ISSUER_ID,
            issuer_secret_key=ISSUER_SECRET_KEY,
        )
        for c in v2_certs
    ]
    (V3_OUT / "certificates_v3.json").write_text(
        json.dumps(v3_certs, indent=2), encoding="utf-8"
    )

    # --- Test 1 (N8): True End-to-End Live Snapshot + Live Env Verification ---
    # Re-run KITCHEN_SCENE6 demo_0 to k=40 in a brand-new env, recompute checkpoint
    # digest and action suffix digest from live memory (NEVER read back from cert).
    target_cert = next(
        c for c in v3_certs
        if c["evidence"]["task"].startswith("KITCHEN_SCENE6")
        and c["evidence"]["demo"] == "demo_0"
        and c["evidence"]["k_tag"] == "early_k40"
    )
    task_stem = target_cert["evidence"]["task"]
    h5_path = HOLDOUT_RAW_DIR / f"{task_stem}_demo.hdf5"
    bddl = TC3.find_bddl(task_stem)
    with h5py.File(h5_path, "r") as f:
        states = f["data/demo_0/states"][:].copy()
        actions = f["data/demo_0/actions"][:].copy()
    k = 40
    T = len(actions)
    env_live = TC3.make_env(bddl, seed=0)
    env_live.reset()
    env_live.set_init_state(states[0])
    for t in range(k):
        env_live.step(actions[t].tolist())
    live_snap = TC3.capture_all_levels(env_live)
    live_l4_payload = {
        "mj_int": live_snap["mj_int"],
        "qacc_warmstart": live_snap["qacc_warmstart"],
        "ctrl_state": live_snap["ctrl_state"],
    }
    live_ckpt_sha = TC3.sha256_bytes(pickle.dumps(live_l4_payload, protocol=pickle.HIGHEST_PROTOCOL))
    live_suffix_sha = TC3.sha256_bytes(np.ascontiguousarray(actions[k:T], dtype=np.float64).tobytes())
    live_components_ok = TC3.build_context_components(env_live, bddl, "L4_integration_plus_ctrl")

    # Also build real mutated live_env (timestep changed 0.002 -> 0.005)
    m_live, _ = TC3.get_mj(env_live)
    m_live.opt.timestep = 0.005
    live_components_dt = TC3.build_context_components(env_live, bddl, "L4_integration_plus_ctrl")
    env_live.close()

    tests = []

    d1, r1 = TC3.verify_certificate_gate_v3(
        target_cert,
        live_components_ok,
        trusted_issuer_id=ISSUER_ID,
        trusted_issuer_key=ISSUER_SECRET_KEY,
        query_checkpoint_sha256=live_ckpt_sha,
        query_action_suffix_sha256=live_suffix_sha,
        query_k=k,
        query_suffix_steps=T - k,
    )
    tests.append({"test": "1_live_snapshot_and_live_env_e2e_valid", "expected": "ALLOW_PLAN_C", "actual": d1, "reason": r1})

    # --- Test 2 (N2): Self-forged certificate without issuer key ---
    forged_evidence = {
        "k": 40,
        "suffix_steps": T - 40,
        "checkpoint_sha256": TC3.sha256_bytes(b"never-probed-forged-ckpt"),
        "action_suffix_sha256": TC3.sha256_bytes(b"never-probed-forged-suffix"),
        "state_equality_pass": True,
        "continuation_equivalence_pass": True,
        "outcome_equivalence_pass": True,
    }
    forged_cert = TC3.sign_certificate_v3(
        live_components_ok,
        forged_evidence,
        issuer_id=ISSUER_ID,
        issuer_secret_key=b"attacker-unknown-wrong-key",
    )
    d2, r2 = TC3.verify_certificate_gate_v3(
        forged_cert,
        live_components_ok,
        trusted_issuer_id=ISSUER_ID,
        trusted_issuer_key=ISSUER_SECRET_KEY,
        query_checkpoint_sha256=forged_evidence["checkpoint_sha256"],
        query_action_suffix_sha256=forged_evidence["action_suffix_sha256"],
        query_k=40,
        query_suffix_steps=T - 40,
    )
    tests.append({"test": "2_self_forged_cert_attack_N2", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d2, "reason": r2})

    # --- Test 3 (N10): Verdict tampering on a signed REJECTED cert (PhysX) ---
    physx_cert = TC3.sign_certificate_v3(
        {
            "E": {"engine": "sapien_physx_cpu", "sapien_version": "3.0.1", "sim_backend": "physx_cpu"},
            "M": {"tasks": ["PickCube-v1", "PushCube-v1", "StackCube-v1"]},
            "S": {"sim_freq": 100, "solver_position_iterations": 15, "warmstart_exposed": False},
            "K": {"control_mode": "pd_joint_pos"},
            "R": {"restore_level": "sapien_get_state_dict_plus_joints", "root_fixed": True},
        },
        {
            "source": "08_TSMV frozen archive (referenced, not re-run here)",
            "k": 20,
            "suffix_steps": 60,
            "checkpoint_sha256": "physx_archive_ref",
            "action_suffix_sha256": "physx_archive_ref",
            "state_equality_pass": True,
            "continuation_equivalence_pass": False,
            "outcome_equivalence_pass": False,
        },
        issuer_id=ISSUER_ID,
        issuer_secret_key=ISSUER_SECRET_KEY,
    )
    # Tamper only top-level verdict (leaving signature + evidence_binding intact)
    tampered_v = copy.deepcopy(physx_cert)
    tampered_v["verdict"] = "CERTIFIED"
    d3, r3 = TC3.verify_certificate_gate_v3(
        tampered_v,
        physx_cert["components"],
        trusted_issuer_id=ISSUER_ID,
        trusted_issuer_key=ISSUER_SECRET_KEY,
        query_checkpoint_sha256="physx_archive_ref",
        query_action_suffix_sha256="physx_archive_ref",
        query_k=20,
        query_suffix_steps=60,
    )
    tests.append({"test": "3_verdict_tampering_N10", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d3, "reason": r3})
    assert r3 == "VERDICT_BINDING_MISMATCH", f"Expected VERDICT_BINDING_MISMATCH, got {r3}"

    # --- Test 4 (N11): Out-of-scope bound reports ONLY violated bound ---
    d4, r4 = TC3.verify_certificate_gate_v3(
        target_cert,
        live_components_ok,
        trusted_issuer_id=ISSUER_ID,
        trusted_issuer_key=ISSUER_SECRET_KEY,
        query_checkpoint_sha256=live_ckpt_sha,
        query_action_suffix_sha256=live_suffix_sha,
        query_k=k + 40,
        query_suffix_steps=T - k,
    )
    tests.append({"test": "4_out_of_scope_clean_reason_N11", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d4, "reason": r4})
    assert r4 == f"OUT_OF_CERTIFIED_SCOPE:k={k+40}>{k}", f"Unexpected reason: {r4}"

    # --- Test 5: PhysX rejected cert ---
    d5, r5 = TC3.verify_certificate_gate_v3(
        physx_cert,
        physx_cert["components"],
        trusted_issuer_id=ISSUER_ID,
        trusted_issuer_key=ISSUER_SECRET_KEY,
        query_checkpoint_sha256="physx_archive_ref",
        query_action_suffix_sha256="physx_archive_ref",
        query_k=20,
        query_suffix_steps=60,
    )
    tests.append({"test": "5_physx_rejected_cert", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d5, "reason": r5})

    # --- Test 6: Real live-env solver timestep mutation ---
    d6, r6 = TC3.verify_certificate_gate_v3(
        target_cert,
        live_components_dt,
        trusted_issuer_id=ISSUER_ID,
        trusted_issuer_key=ISSUER_SECRET_KEY,
        query_checkpoint_sha256=live_ckpt_sha,
        query_action_suffix_sha256=live_suffix_sha,
        query_k=k,
        query_suffix_steps=T - k,
    )
    tests.append({"test": "6_live_env_real_dt_mutation", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d6, "reason": r6})

    # --- Test 7 (N1): Exhaustive 24 x 23 = 552 cross-(demo, checkpoint) replay probe ---
    replay_total = 0
    replay_blocked = 0
    for i, c_cert in enumerate(v3_certs):
        for j, c_query in enumerate(v3_certs):
            if i == j:
                continue
            replay_total += 1
            dq, _ = TC3.verify_certificate_gate_v3(
                c_cert,
                c_query["components"],
                trusted_issuer_id=ISSUER_ID,
                trusted_issuer_key=ISSUER_SECRET_KEY,
                query_checkpoint_sha256=c_query["evidence_binding"]["checkpoint_sha256"],
                query_action_suffix_sha256=c_query["evidence_binding"]["action_suffix_sha256"],
                query_k=c_query["evidence_binding"]["certified_k"],
                query_suffix_steps=c_query["evidence_binding"]["certified_suffix_steps"],
            )
            if dq == "FAIL_CLOSED_TO_PLAN_D":
                replay_blocked += 1

    assert replay_blocked == replay_total == 552, f"Replay leak: {replay_blocked}/{replay_total}"
    tests.append(
        {
            "test": "7_exhaustive_552_pair_replay_probe_N1",
            "expected": "552/552 FAIL_CLOSED",
            "actual": f"{replay_blocked}/{replay_total} FAIL_CLOSED",
            "reason": "ALL_CROSS_DEMO_AND_CROSS_K_REPLAYS_BLOCKED",
        }
    )

    for t in tests[:6]:
        assert t["actual"] == t["expected"], f"V3 gate test failed: {t}"

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "issuer_id": ISSUER_ID,
        "n_signed_certs": len(v3_certs),
        "unique_cert_ids": len(set(c["certificate_id"] for c in v3_certs)),
        "exhaustive_replay_blocked": f"{replay_blocked}/{replay_total}",
        "tests": tests,
    }
    (V3_OUT / "gate_v3_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
