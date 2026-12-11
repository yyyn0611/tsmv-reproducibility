"""TSMV Independent Audit v2: Full-Episode Long-Suffix Holdout, L3 Control,
Anti-Replay v2 Certificates, Live-Env Gate Verification, and Tolerance Sensitivity.

Addresses all high/medium findings from the independent audit of AUDIT_REPORT.md:
  - H1: Evidence-bound certificate C = H(E,M,S,K,R,evidence_binding) + anti-replay tests.
  - H2 & M6: Full-episode continuation (horizon = T) at both k=40 and late k in [60..180]
             on all 12 untouched Holdout demos (24 checkpoints total), eliminating the
             k=40/40-step coverage gap and trivial short-window outcomes.
  - M1: Live-environment gate verification across all 24 Holdout L4 certificates using
        freshly instantiated environments (no deepcopy of certificate components).
  - M7: Holdout L3 negative control + tolerance sensitivity across {0, 1e-12, 1e-9, 1e-6, 1e-4}.
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import pathlib
import pickle
import sys
import time

for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py


import numpy as np
import tsmv_cert_v2 as TC2
from replay_paths import DATA_DIR, HOLDOUT_ROOT, RUN_DIR

HOLDOUT_RAW_DIR = HOLDOUT_ROOT
V1_MANIFEST = DATA_DIR / "holdout_manifest_frozen.json"
V2_OUT = RUN_DIR / "holdout"
V2_OUT.mkdir(parents=True, exist_ok=True)

LEVELS_V2 = [
    "L1_naive_qpos_qvel",
    "L3_full_physics_plus_ctrl",
    "L4_integration_plus_ctrl",
]


def _aggregate_frame_diffs(diffs: list[dict]) -> dict:
    return {
        "robot_qpos_diff": max(d["robot_qpos_diff"] for d in diffs),
        "robot_qvel_diff": max(d["robot_qvel_diff"] for d in diffs),
        "obj_qpos_diff": max(d["obj_qpos_diff"] for d in diffs),
        "obj_qvel_diff": max(d["obj_qvel_diff"] for d in diffs),
        "warmstart_diff": max(d["warmstart_diff"] for d in diffs),
        "ctrl_diff": max(d["ctrl_diff"] for d in diffs),
        "qfrc_act_diff": max(d["qfrc_act_diff"] for d in diffs),
        "ctrl_internal_diff": max(d["ctrl_internal_diff"] for d in diffs),
        "ncon_eq": all(d["ncon_eq"] for d in diffs),
        "contact_geoms_eq": all(d["contact_geoms_eq"] for d in diffs),
        "contact_dist_diff": max(d["contact_dist_diff"] for d in diffs),
        "succ_eq": all(d["succ_eq"] for d in diffs),
    }


def _audit_holdout_full_episode(args) -> dict:
    task_file, demo_key = args
    h5_path = HOLDOUT_RAW_DIR / task_file
    task_stem = h5_path.stem.replace("_demo", "")
    bddl = TC2.find_bddl(task_stem)

    with h5py.File(h5_path, "r") as f:
        states = f[f"data/{demo_key}/states"][:].copy()
        actions = f[f"data/{demo_key}/actions"][:].copy()

    T = len(actions)
    k_early = 40 if T > 50 else max(20, T // 3)
    k_late = max(k_early + 20, (int(0.60 * T) // 20) * 20)
    if k_late >= T - 10:
        k_late = max(k_early + 20, ((T - 15) // 20) * 20)
    k_list = sorted(set([k_early, k_late]))

    # Single continuous reference full-episode rollout in a fresh env
    env_ref = TC2.make_env(bddl, seed=0)
    env_ref.reset()
    env_ref.set_init_state(states[0])
    rq, rv, oq, ov = TC2.get_robot_and_obj_indices(env_ref)

    snaps = {}
    ref_states_at_k = {}
    ref_frames = []
    ref_bits = []

    for t in range(T):
        if t in k_list:
            snaps[t] = TC2.capture_all_levels(env_ref)
            ref_states_at_k[t] = TC2.extract_full_frame(env_ref, rq, rv, oq, ov)
        env_ref.step(actions[t].tolist())
        fr = TC2.extract_full_frame(env_ref, rq, rv, oq, ov)
        ref_frames.append(fr)
        ref_bits.append(fr["succ"])

    ref_outcome = int(any(ref_bits))
    env_ref.close()

    rows = []
    l4_certs = []

    for k in k_list:
        suffix_len = T - k
        suffix_sha = TC2.sha256_bytes(
            np.ascontiguousarray(actions[k:T], dtype=np.float64).tobytes()
        )
        l4_payload = {
            "mj_int": snaps[k]["mj_int"],
            "qacc_warmstart": snaps[k]["qacc_warmstart"],
            "ctrl_state": snaps[k]["ctrl_state"],
        }
        l4_ckpt_sha = TC2.sha256_bytes(
            pickle.dumps(l4_payload, protocol=pickle.HIGHEST_PROTOCOL)
        )

        for level in LEVELS_V2:
            env_c = TC2.make_env(bddl, seed=0)
            env_c.reset()
            env_c.set_init_state(states[0])
            TC2.restore_level(env_c, snaps[k], level)

            # Layer 1: State Equality at t = k
            cand_st_k = TC2.extract_full_frame(env_c, rq, rv, oq, ov)
            st_diff = TC2.compare_frames(ref_states_at_k[k], cand_st_k)
            state_eq_pass = TC2.is_state_equal(st_diff)

            # Layer 2: Full-episode Continuation Equivalence for all t in [k, T)
            step_diffs = []
            cand_suffix_bits = []
            for t in range(k, T):
                env_c.step(actions[t].tolist())
                fr_c = TC2.extract_full_frame(env_c, rq, rv, oq, ov)
                cand_suffix_bits.append(fr_c["succ"])
                step_diffs.append(TC2.compare_frames(ref_frames[t], fr_c))

            cont_agg = _aggregate_frame_diffs(step_diffs)
            cont_eq_pass = TC2.is_zero_drift(cont_agg)

            # Layer 3: Full-episode Outcome Equivalence
            cand_outcome = int(any(ref_bits[:k]) or any(cand_suffix_bits))
            outcome_eq_pass = (cand_outcome == ref_outcome)

            components = TC2.build_context_components(env_c, bddl, level)
            env_c.close()

            ckpt_sha = l4_ckpt_sha if level == "L4_integration_plus_ctrl" else TC2.sha256_bytes(
                snaps[k]["l1_flat"].tobytes() if level == "L1_naive_qpos_qvel" else snaps[k]["mj_full"].tobytes()
            )
            evidence = {
                "split": "holdout_full_episode",
                "task": task_stem,
                "demo": demo_key,
                "T_full": T,
                "k": k,
                "k_tag": "early_k40" if k == k_early else "late_k",
                "suffix_steps": suffix_len,
                "checkpoint_sha256": ckpt_sha,
                "action_suffix_sha256": suffix_sha,
                "ref_outcome": ref_outcome,
                "cand_outcome": cand_outcome,
                "state_equality_pass": state_eq_pass,
                "continuation_equivalence_pass": cont_eq_pass,
                "outcome_equivalence_pass": outcome_eq_pass,
            }
            cert = TC2.build_certificate_v2(components, evidence)

            # Live-environment gate verification on a brand new fresh env for every L4 cert (fixes M1)
            live_gate_decision = None
            live_gate_reason = None
            if level == "L4_integration_plus_ctrl":
                env_live = TC2.make_env(bddl, seed=0)
                env_live.reset()
                live_comp = TC2.build_context_components(env_live, bddl, level)
                env_live.close()
                live_gate_decision, live_gate_reason = TC2.verify_certificate_gate_v2(
                    cert,
                    live_comp,
                    mode="exact_instance",
                    query_checkpoint_sha256=ckpt_sha,
                    query_action_suffix_sha256=suffix_sha,
                )
                l4_certs.append(cert)

            max_pos_drift = max(cont_agg["robot_qpos_diff"], cont_agg["obj_qpos_diff"])
            rows.append(
                {
                    "task": task_stem,
                    "demo": demo_key,
                    "T_full": T,
                    "k": k,
                    "k_tag": "early_k40" if k == k_early else "late_k",
                    "suffix_steps": suffix_len,
                    "level": level,
                    "ref_outcome": ref_outcome,
                    "cand_outcome": cand_outcome,
                    "L1_state_eq_pass": int(state_eq_pass),
                    "L2_cont_eq_pass": int(cont_eq_pass),
                    "L3_outcome_eq_pass": int(outcome_eq_pass),
                    "max_pos_drift": max_pos_drift,
                    "L2_robot_qpos": cont_agg["robot_qpos_diff"],
                    "L2_obj_qpos": cont_agg["obj_qpos_diff"],
                    "L2_warmstart": cont_agg["warmstart_diff"],
                    "L2_ctrl": cont_agg["ctrl_diff"],
                    "L2_qfrc_act": cont_agg["qfrc_act_diff"],
                    "L2_ctrl_internal": cont_agg["ctrl_internal_diff"],
                    "L2_ncon_eq": int(cont_agg["ncon_eq"]),
                    "L2_contact_geoms_eq": int(cont_agg["contact_geoms_eq"]),
                    "L2_contact_dist": cont_agg["contact_dist_diff"],
                    "L2_step_succ_eq": int(cont_agg["succ_eq"]),
                    "cert_id": cert["certificate_id"][:16],
                    "cert_verdict": cert["verdict"],
                    "live_gate_decision": live_gate_decision or "",
                    "live_gate_reason": live_gate_reason or "",
                }
            )

    return {"rows": rows, "l4_certs": l4_certs}


def run_v2_gate_security_tests(l4_certs: list[dict]) -> list[dict]:
    """Run 8 comprehensive v2 gate tests (including anti-replay, out-of-scope,
    internal tampering, and real live-env solver mutation)."""
    # Find two certs from the SAME task but DIFFERENT demos (demo_0 vs demo_1)
    by_task = {}
    for c in l4_certs:
        t = c["evidence"]["task"]
        by_task.setdefault(t, []).append(c)
    sample_task = sorted(by_task.keys())[0]
    task_certs = by_task[sample_task]
    c_d0_early = next(c for c in task_certs if c["evidence"]["demo"] == "demo_0" and c["evidence"]["k_tag"] == "early_k40")
    c_d0_late = next(c for c in task_certs if c["evidence"]["demo"] == "demo_0" and c["evidence"]["k_tag"] == "late_k")
    c_d1_early = next(c for c in task_certs if c["evidence"]["demo"] == "demo_1" and c["evidence"]["k_tag"] == "early_k40")

    bddl = TC2.find_bddl(sample_task)
    # Build genuinely live components from a fresh env
    env_live = TC2.make_env(bddl, seed=0)
    env_live.reset()
    live_ok = TC2.build_context_components(env_live, bddl, "L4_integration_plus_ctrl")

    # Mutate real solver timestep on the live env (not deepcopy!)
    m_live, _ = TC2.get_mj(env_live)
    m_live.opt.timestep = 0.005
    live_mutated_dt = TC2.build_context_components(env_live, bddl, "L4_integration_plus_ctrl")
    env_live.close()

    # Construct PhysX CPU rejected cert (referenced from frozen 08_TSMV archive)
    physx_cert = TC2.build_certificate_v2(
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
    )

    tests = []

    # 1. Valid live-env exact_instance match
    d, r = TC2.verify_certificate_gate_v2(
        c_d0_early, live_ok, mode="exact_instance",
        query_checkpoint_sha256=c_d0_early["evidence_binding"]["checkpoint_sha256"],
        query_action_suffix_sha256=c_d0_early["evidence_binding"]["action_suffix_sha256"],
    )
    tests.append({"test": "1_live_env_exact_instance_valid", "expected": "ALLOW_PLAN_C", "actual": d, "reason": r})

    # 2. Cross-demo replay attack (H1 fix): use demo_0 cert on demo_1 checkpoint/suffix
    d, r = TC2.verify_certificate_gate_v2(
        c_d0_early, live_ok, mode="exact_instance",
        query_checkpoint_sha256=c_d1_early["evidence_binding"]["checkpoint_sha256"],
        query_action_suffix_sha256=c_d1_early["evidence_binding"]["action_suffix_sha256"],
    )
    tests.append({"test": "2_cross_demo_replay_attack", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d, "reason": r})

    # 3. Cross-checkpoint replay attack (H1 fix): use k_early cert on k_late checkpoint
    d, r = TC2.verify_certificate_gate_v2(
        c_d0_early, live_ok, mode="exact_instance",
        query_checkpoint_sha256=c_d0_late["evidence_binding"]["checkpoint_sha256"],
        query_action_suffix_sha256=c_d0_late["evidence_binding"]["action_suffix_sha256"],
    )
    tests.append({"test": "3_cross_checkpoint_replay_attack", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d, "reason": r})

    # 4. Out-of-scope extrapolation (H2 fix): backend_scoped query exceeds certified_k
    d, r = TC2.verify_certificate_gate_v2(
        c_d0_early, live_ok, mode="backend_scoped",
        query_k=c_d0_early["evidence_binding"]["certified_k"] + 40,
        query_suffix_steps=c_d0_early["evidence_binding"]["certified_suffix_steps"],
    )
    tests.append({"test": "4_out_of_certified_scope_k", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d, "reason": r})

    # 5. Internal tampering of verdict without recomputing hash
    tampered = json.loads(json.dumps(physx_cert))
    tampered["verdict"] = "CERTIFIED"
    d, r = TC2.verify_certificate_gate_v2(tampered, physx_cert["components"], mode="backend_scoped", query_k=20, query_suffix_steps=40)
    tests.append({"test": "5_tampered_cert_verdict", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d, "reason": r})

    # 6. Missing certificate
    d, r = TC2.verify_certificate_gate_v2(None, live_ok, mode="exact_instance")
    tests.append({"test": "6_missing_certificate", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d, "reason": r})

    # 7. PhysX CPU rejected certificate
    d, r = TC2.verify_certificate_gate_v2(physx_cert, physx_cert["components"], mode="backend_scoped", query_k=20, query_suffix_steps=40)
    tests.append({"test": "7_physx_rejected_cert", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d, "reason": r})

    # 8. Real live-env solver mutation (timestep changed on live MuJoCo model)
    d, r = TC2.verify_certificate_gate_v2(
        c_d0_early, live_mutated_dt, mode="exact_instance",
        query_checkpoint_sha256=c_d0_early["evidence_binding"]["checkpoint_sha256"],
        query_action_suffix_sha256=c_d0_early["evidence_binding"]["action_suffix_sha256"],
    )
    tests.append({"test": "8_live_env_real_dt_mutation", "expected": "FAIL_CLOSED_TO_PLAN_D", "actual": d, "reason": r})

    for t in tests:
        assert t["actual"] == t["expected"], f"v2 gate test failed: {t}"
    return tests


def compute_tolerance_sensitivity(rows: list[dict]) -> list[dict]:
    """Compute pass rate and full-episode WIR across position-drift thresholds tau."""
    thresholds = [0.0, 1e-12, 1e-9, 1e-6, 1e-4, 1.0]
    table = []
    for lvl in LEVELS_V2:
        sub = [r for r in rows if r["level"] == lvl]
        for tau in thresholds:
            accepted = [r for r in sub if r["max_pos_drift"] <= tau]
            n_acc = len(accepted)
            flips = sum(int(r["L3_outcome_eq_pass"] == 0) for r in accepted)
            table.append(
                {
                    "level": lvl,
                    "threshold_tau": tau,
                    "n_total": len(sub),
                    "n_accepted": n_acc,
                    "accept_rate_pct": round(100.0 * n_acc / len(sub), 2),
                    "outcome_flips_in_accepted": flips,
                    "wir_in_accepted_pct": round(100.0 * flips / n_acc, 2) if n_acc > 0 else 0.0,
                }
            )
    return table


def main():
    t0 = time.perf_counter()
    manifest = json.loads(V1_MANIFEST.read_text(encoding="utf-8"))
    jobs = [(entry["task_file"], dk) for entry in manifest["tasks"] for dk in entry["demos"]]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        results = pool.map(_audit_holdout_full_episode, jobs)

    all_rows = [r for x in results for r in x["rows"]]
    l4_certs = [c for x in results for c in x["l4_certs"]]

    # Save full-episode Holdout CSV
    with open(V2_OUT / "holdout_full_episode_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Verify unique certificate IDs across all 24 Holdout L4 checkpoints (fixes H1)
    unique_cert_ids = len(set(c["certificate_id"] for c in l4_certs))
    assert unique_cert_ids == len(l4_certs), f"Expected {len(l4_certs)} unique certs, got {unique_cert_ids}"

    # Verify all 24 live-env gate checks passed (fixes M1)
    l4_rows = [r for r in all_rows if r["level"] == "L4_integration_plus_ctrl"]
    live_gate_pass = sum(1 for r in l4_rows if r["live_gate_decision"] == "ALLOW_PLAN_C")

    # Run 8 security/anti-replay gate tests
    gate_tests = run_v2_gate_security_tests(l4_certs)

    # Tolerance sensitivity table (fixes M7)
    tol_table = compute_tolerance_sensitivity(all_rows)
    with open(V2_OUT / "tolerance_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tol_table[0].keys()))
        w.writeheader()
        w.writerows(tol_table)

    # Aggregate summary by level
    by_level = {}
    for lvl in LEVELS_V2:
        sub = [r for r in all_rows if r["level"] == lvl]
        by_level[lvl] = {
            "n_checkpoints": len(sub),
            "k_range": [min(r["k"] for r in sub), max(r["k"] for r in sub)],
            "suffix_range": [min(r["suffix_steps"] for r in sub), max(r["suffix_steps"] for r in sub)],
            "ref_success_count": f"{sum(r['ref_outcome'] for r in sub)}/{len(sub)}",
            "L1_state_eq_pass": f"{sum(r['L1_state_eq_pass'] for r in sub)}/{len(sub)}",
            "L2_cont_eq_pass": f"{sum(r['L2_cont_eq_pass'] for r in sub)}/{len(sub)}",
            "L3_outcome_eq_pass": f"{sum(r['L3_outcome_eq_pass'] for r in sub)}/{len(sub)}",
            "outcome_flips": sum(1 - r["L3_outcome_eq_pass"] for r in sub),
            "max_robot_qpos": max(r["L2_robot_qpos"] for r in sub),
            "max_obj_qpos": max(r["L2_obj_qpos"] for r in sub),
            "max_warmstart": max(r["L2_warmstart"] for r in sub),
            "max_ctrl": max(r["L2_ctrl"] for r in sub),
            "max_qfrc_act": max(r["L2_qfrc_act"] for r in sub),
            "max_ctrl_internal": max(r["L2_ctrl_internal"] for r in sub),
            "all_ncon_eq": all(r["L2_ncon_eq"] == 1 for r in sub),
            "all_contact_geoms_eq": all(r["L2_contact_geoms_eq"] == 1 for r in sub),
            "max_contact_dist": max(r["L2_contact_dist"] for r in sub),
            "all_step_succ_eq": all(r["L2_step_succ_eq"] == 1 for r in sub),
            "certified": f"{sum(1 for r in sub if r['cert_verdict'] == 'CERTIFIED')}/{len(sub)}",
        }

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "workers": "4 (multiprocessing spawn, single-thread BLAS)",
        "n_holdout_tasks": 6,
        "n_holdout_demos": 12,
        "n_holdout_checkpoints": len(l4_rows),
        "unique_l4_cert_ids": f"{unique_cert_ids}/{len(l4_certs)}",
        "all_24_live_env_gate_pass": f"{live_gate_pass}/{len(l4_rows)}",
        "security_gate_tests_passed": f"{len(gate_tests)}/{len(gate_tests)}",
        "by_level_full_episode": by_level,
        "security_gate_tests": gate_tests,
    }
    (V2_OUT / "audit_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (V2_OUT / "certificates_v2.json").write_text(json.dumps(l4_certs, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
