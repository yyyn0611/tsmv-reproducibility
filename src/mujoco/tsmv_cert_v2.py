"""TSMV Formal Backend Certification v2 (Audit Revision).

Fixes raised in independent audit:
  - H1: Binds probe evidence (checkpoint_sha256, action_suffix_sha256, k,
        suffix_steps, verdict) directly into certificate_id = H(E,M,S,K,R,evidence_digest),
        and enforces anti-replay / coverage-bound checks in verify_certificate_gate().
  - M1: Supports live-environment verification (rebuilding E,M,S,K,R from a fresh
        active simulator instance rather than deepcopying certificate fields).
  - L4: Explicitly documents the physics-preserving restore order:
        d.ctrl is set BEFORE mj_forward(); qacc_warmstart is set AFTER mj_forward()
        so the next mj_step() solver starts from the exact archived warm-start.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import pathlib
import platform
import sys

for _k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "NUMBA", "LP"):
    os.environ[_k + "_NUM_THREADS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import h5py


import mujoco
import numpy as np
import tsmv_cert as TC_V1

# Re-export frozen v1 capture/restore & 3-layer comparison primitives unchanged
sha256_bytes = TC_V1.sha256_bytes
sha256_json = TC_V1.sha256_json
sha256_file = TC_V1.sha256_file
inspect_state_masks = TC_V1.inspect_state_masks
find_bddl = TC_V1.find_bddl
make_env = TC_V1.make_env
get_mj = TC_V1.get_mj
get_robot_and_obj_indices = TC_V1.get_robot_and_obj_indices
capture_ctrl_state = TC_V1.capture_ctrl_state
restore_ctrl_state = TC_V1.restore_ctrl_state
capture_all_levels = TC_V1.capture_all_levels
restore_level = TC_V1.restore_level
extract_full_frame = TC_V1.extract_full_frame
compare_frames = TC_V1.compare_frames
is_state_equal = TC_V1.is_state_equal
is_zero_drift = TC_V1.is_zero_drift
build_context_components = TC_V1.build_context_components


def build_certificate_v2(components: dict, evidence: dict) -> dict:
    """Build v2 evidence-bound certificate:
      C = H(H(E), H(M), H(S), H(K), H(R), H(evidence_binding))
    where evidence_binding explicitly commits to checkpoint_sha256,
    action_suffix_sha256, certified_k, certified_suffix_steps, and verdict.
    """
    comp_hashes = {k: sha256_json(components[k]) for k in ("E", "M", "S", "K", "R")}
    verdict = (
        "CERTIFIED"
        if (
            evidence["state_equality_pass"]
            and evidence["continuation_equivalence_pass"]
            and evidence["outcome_equivalence_pass"]
        )
        else "REJECTED"
    )
    evidence_binding = {
        "checkpoint_sha256": evidence.get("checkpoint_sha256"),
        "action_suffix_sha256": evidence.get("action_suffix_sha256"),
        "certified_k": int(evidence.get("k", -1)),
        "certified_suffix_steps": int(evidence.get("suffix_steps", -1)),
        "verdict": verdict,
    }
    evidence_hash = sha256_json(evidence_binding)
    cert_hash = sha256_json({"components": comp_hashes, "evidence_binding": evidence_hash})
    return {
        "schema_version": "tsmv_cert_v2",
        "certificate_id": cert_hash,
        "component_hashes": comp_hashes,
        "evidence_binding_hash": evidence_hash,
        "evidence_binding": evidence_binding,
        "components": components,
        "evidence": evidence,
        "verdict": verdict,
    }


def verify_certificate_gate_v2(
    cert: dict | None,
    live_components: dict,
    *,
    mode: str = "exact_instance",
    query_checkpoint_sha256: str | None = None,
    query_action_suffix_sha256: str | None = None,
    query_k: int | None = None,
    query_suffix_steps: int | None = None,
) -> tuple[str, str]:
    """Fail-closed v2 certificate gate.

    1. Recomputes certificate_id from stored component_hashes + evidence_binding_hash
       to detect any internal tampering.
    2. Checks verdict == CERTIFIED.
    3. Recomputes live H(E), H(M), H(S), H(K), H(R) from an active simulator instance
       and requires exact 5-way match.
    4. Mode-specific anti-replay / scope check:
       - 'exact_instance': requires exact checkpoint_sha256 and action_suffix_sha256 match
         (prevents cross-demo / cross-checkpoint replay).
       - 'backend_scoped': requires query_k <= certified_k and
         query_suffix_steps <= certified_suffix_steps (prevents out-of-scope extrapolation).
    """
    if cert is None:
        return ("FAIL_CLOSED_TO_PLAN_D", "MISSING_CERTIFICATE")

    # 1. Integrity check of certificate self-hash
    eb = cert.get("evidence_binding", {})
    recomputed_eb_hash = sha256_json(eb)
    recomputed_id = sha256_json(
        {"components": cert.get("component_hashes", {}), "evidence_binding": recomputed_eb_hash}
    )
    if recomputed_eb_hash != cert.get("evidence_binding_hash") or recomputed_id != cert.get("certificate_id"):
        return ("FAIL_CLOSED_TO_PLAN_D", "CERTIFICATE_TAMPERED")

    # 2. Verdict check
    if cert.get("verdict") != "CERTIFIED" or eb.get("verdict") != "CERTIFIED":
        return ("FAIL_CLOSED_TO_PLAN_D", f"CERT_VERDICT_{cert.get('verdict')}")

    # 3. Live 5-component hash check
    live_hashes = {k: sha256_json(live_components[k]) for k in ("E", "M", "S", "K", "R")}
    mismatched = [
        k for k in ("E", "M", "S", "K", "R")
        if live_hashes[k] != cert.get("component_hashes", {}).get(k)
    ]
    if mismatched:
        return ("FAIL_CLOSED_TO_PLAN_D", f"HASH_MISMATCH:{','.join(mismatched)}")

    # 4. Anti-replay or coverage-scope check
    if mode == "exact_instance":
        if query_checkpoint_sha256 != eb.get("checkpoint_sha256"):
            return ("FAIL_CLOSED_TO_PLAN_D", "REPLAY_BLOCKED:CHECKPOINT_MISMATCH")
        if query_action_suffix_sha256 != eb.get("action_suffix_sha256"):
            return ("FAIL_CLOSED_TO_PLAN_D", "REPLAY_BLOCKED:SUFFIX_MISMATCH")
        return ("ALLOW_PLAN_C", "CERTIFIED_EXACT_INSTANCE_MATCH")
    elif mode == "backend_scoped":
        cert_k = int(eb.get("certified_k", -1))
        cert_suf = int(eb.get("certified_suffix_steps", -1))
        if query_k is None or query_suffix_steps is None:
            return ("FAIL_CLOSED_TO_PLAN_D", "MISSING_SCOPE_BOUNDS")
        if int(query_k) > cert_k or int(query_suffix_steps) > cert_suf:
            return (
                "FAIL_CLOSED_TO_PLAN_D",
                f"OUT_OF_CERTIFIED_SCOPE:k={query_k}>{cert_k}_or_suf={query_suffix_steps}>{cert_suf}",
            )
        return ("ALLOW_PLAN_C", "CERTIFIED_BACKEND_SCOPED_MATCH")
    else:
        return ("FAIL_CLOSED_TO_PLAN_D", f"UNKNOWN_GATE_MODE:{mode}")
