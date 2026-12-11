"""TSMV Formal Backend Certification v3 (Final Audit Revision).

Fixes all remaining items from Round-2 independent audit:
  - N1: Eliminates cross-demo replay in all modes. Strict gate enforces BOTH
        exact (checkpoint_sha256, action_suffix_sha256) match AND scope bounds
        (query_k <= certified_k, query_suffix_steps <= certified_suffix_steps).
        Every cross-demo / cross-checkpoint replay is 100% blocked.
  - N2: Adds Issuer Authority cryptographic authentication (HMAC-SHA256 over
        certificate_id with an issuer-held key). Self-forged certificates with
        recomputed self-hashes are 100% rejected (INVALID_ISSUER_SIGNATURE).
  - N10: Fixes misleading diagnostic string on verdict tampering -> VERDICT_BINDING_MISMATCH.
  - N11: Out-of-scope diagnostic lists only the actually violated bound(s).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import pathlib
import sys

import tsmv_cert_v2 as TC2

sha256_bytes = TC2.sha256_bytes
sha256_json = TC2.sha256_json
find_bddl = TC2.find_bddl
make_env = TC2.make_env
get_mj = TC2.get_mj
capture_all_levels = TC2.capture_all_levels
build_context_components = TC2.build_context_components


def sign_certificate_v3(
    components: dict,
    evidence: dict,
    *,
    issuer_id: str,
    issuer_secret_key: bytes,
) -> dict:
    """Build and sign a v3 certificate bound to (E, M, S, K, R, evidence_binding)
    authenticated by an independent issuer authority via HMAC-SHA256.
    """
    base = TC2.build_certificate_v2(components, evidence)
    sig_payload = f"{issuer_id}:{base['certificate_id']}".encode("utf-8")
    signature = hmac.new(issuer_secret_key, sig_payload, hashlib.sha256).hexdigest()
    base["schema_version"] = "tsmv_cert_v3"
    base["issuer_id"] = issuer_id
    base["issuer_signature"] = signature
    return base


def verify_certificate_gate_v3(
    cert: dict | None,
    live_components: dict,
    *,
    trusted_issuer_id: str,
    trusted_issuer_key: bytes,
    query_checkpoint_sha256: str,
    query_action_suffix_sha256: str,
    query_k: int,
    query_suffix_steps: int,
) -> tuple[str, str]:
    """Fail-closed v3 strict certificate gate.

    Verification chain (all must pass; any failure fails closed to Plan D):
      1. Presence check.
      2. Issuer authority authenticity check (HMAC-SHA256 signature verification) -> blocks self-forged certs (N2).
      3. Self-hash integrity check over component_hashes & evidence_binding_hash.
      4. Verdict consistency & CERTIFIED check -> emits VERDICT_BINDING_MISMATCH on tampering (N10).
      5. Live 5-component (E, M, S, K, R) hash match against active simulator instance.
      6. Exact instance anti-replay check (checkpoint_sha256 & action_suffix_sha256) -> blocks all cross-demo/cross-k replay (N1).
      7. Scope-bound check (query_k <= certified_k and query_suffix_steps <= certified_suffix_steps) -> lists only violated bound (N11).
    """
    if cert is None:
        return ("FAIL_CLOSED_TO_PLAN_D", "MISSING_CERTIFICATE")

    # 1. Issuer authority check (N2)
    if cert.get("issuer_id") != trusted_issuer_id:
        return ("FAIL_CLOSED_TO_PLAN_D", "UNTRUSTED_ISSUER_ID")
    expected_sig = hmac.new(
        trusted_issuer_key,
        f"{trusted_issuer_id}:{cert.get('certificate_id', '')}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    provided_sig = str(cert.get("issuer_signature", ""))
    if not hmac.compare_digest(expected_sig, provided_sig):
        return ("FAIL_CLOSED_TO_PLAN_D", "INVALID_ISSUER_SIGNATURE")

    # 2. Self-hash integrity check
    eb = cert.get("evidence_binding", {})
    recomputed_eb_hash = sha256_json(eb)
    recomputed_id = sha256_json(
        {"components": cert.get("component_hashes", {}), "evidence_binding": recomputed_eb_hash}
    )
    if recomputed_eb_hash != cert.get("evidence_binding_hash") or recomputed_id != cert.get("certificate_id"):
        return ("FAIL_CLOSED_TO_PLAN_D", "CERTIFICATE_TAMPERED")

    # 3. Verdict consistency & CERTIFIED check (N10)
    top_v = cert.get("verdict")
    eb_v = eb.get("verdict")
    if top_v != eb_v:
        return ("FAIL_CLOSED_TO_PLAN_D", "VERDICT_BINDING_MISMATCH")
    if top_v != "CERTIFIED":
        return ("FAIL_CLOSED_TO_PLAN_D", f"CERT_VERDICT_{top_v}")

    # 4. Live 5-component check
    live_hashes = {k: sha256_json(live_components[k]) for k in ("E", "M", "S", "K", "R")}
    mismatched = [
        k for k in ("E", "M", "S", "K", "R")
        if live_hashes[k] != cert.get("component_hashes", {}).get(k)
    ]
    if mismatched:
        return ("FAIL_CLOSED_TO_PLAN_D", f"HASH_MISMATCH:{','.join(mismatched)}")

    # 5. Anti-replay exact binding check (N1)
    if query_checkpoint_sha256 != eb.get("checkpoint_sha256"):
        return ("FAIL_CLOSED_TO_PLAN_D", "REPLAY_BLOCKED:CHECKPOINT_MISMATCH")
    if query_action_suffix_sha256 != eb.get("action_suffix_sha256"):
        return ("FAIL_CLOSED_TO_PLAN_D", "REPLAY_BLOCKED:SUFFIX_MISMATCH")

    # 6. Scope-bound check (N11: report only violated bounds)
    cert_k = int(eb.get("certified_k", -1))
    cert_suf = int(eb.get("certified_suffix_steps", -1))
    violations = []
    if int(query_k) > cert_k:
        violations.append(f"k={query_k}>{cert_k}")
    if int(query_suffix_steps) > cert_suf:
        violations.append(f"suf={query_suffix_steps}>{cert_suf}")
    if violations:
        return ("FAIL_CLOSED_TO_PLAN_D", "OUT_OF_CERTIFIED_SCOPE:" + ",".join(violations))

    return ("ALLOW_PLAN_C", "CERTIFIED_AUTHENTICATED_MATCH")
