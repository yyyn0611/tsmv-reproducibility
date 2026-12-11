#!/usr/bin/env python
"""Independent TSMV claim consumer.

Reads one self-contained claim payload and re-derives the claimed outcome from
the published evidence only.  Knows nothing about tsmv_engine, the decision
process, or the archive layout: if the evidence does not reproduce the claim it
says MISMATCH.

usage:  python -P tsmv_consumer.py --dir payloads --out receipts.csv
"""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(b):
    return hashlib.sha256(b).hexdigest()


def arr(payload, key, dtype):
    raw = base64.b64decode(payload[key])
    return np.frombuffer(raw, dtype=np.dtype(dtype))


def agg(bits, criterion):
    if len(bits) == 0:
        return 0
    return int(bool(np.any(bits))) if criterion == "any" else int(bool(bits[-1]))


def check(p):
    """Return (status, detail)."""
    plan, cert, crit = p["plan"], p["cert"], p["criterion_new"]
    bits_old = arr(p, "bits_old", np.uint8)
    u_old = arr(p, "u_old", np.float32).reshape(p["u_old_shape"])
    u_new = arr(p, "u_new", np.float32).reshape(p["u_new_shape"])
    claimed = int(p["claimed_outcome"])

    if plan == "A":
        kind = cert["kind"]
        if kind == "no_contract_change":
            same_ctx = json.dumps(p["ctx_old"], sort_keys=True) == json.dumps(p["ctx_new"], sort_keys=True)
            if not same_ctx:
                return "MISMATCH", "ctx differs but plan A/no_change claimed"
            if u_old.shape != u_new.shape or not np.array_equal(u_old, u_new):
                return "MISMATCH", "command bytes differ but plan A/no_change claimed"
        elif kind == "structurally_inactive":
            need = ("field_absent_from_env_kwargs", "constructor_rejects_field",
                    "control_freq_identical", "physics_sha_identical")
            if not all(bool(cert.get(k)) for k in need):
                return "MISMATCH", "structural certificate incomplete"
            diff = [f for f in p["ctx_old"] if p["ctx_old"].get(f) != p["ctx_new"].get(f)]
            if diff != [cert["field"]]:
                return "MISMATCH", f"certificate field {cert['field']} != actual delta {diff}"
        elif kind == "trace_inactive_horizon":
            if not (int(cert["t_old_executed"]) < int(cert["max_steps_new"])):
                return "MISMATCH", "horizon certificate violated"
            if len(bits_old) < int(cert["t_old_executed"]):
                return "MISMATCH", "archive shorter than certified execution"
        else:
            return "MISMATCH", f"unknown plan-A certificate {kind}"
        got = agg(bits_old[: int(cert.get("t_old_executed", len(bits_old)))], crit)
        return ("PASS", "recomputed from archive") if got == claimed else ("MISMATCH", f"{got}!={claimed}")

    if plan == "B":
        cap = int(p["max_steps_new"])
        t_exec = int(p.get("T_exec") or len(bits_old))
        # the new version executes at most T_new frames of the archived prefix
        n = min(cap, t_exec, len(bits_old), int(u_new.shape[0]))
        if cert["kind"] == "prefix_cut":
            if u_new.shape[0] > u_old.shape[0] or not np.array_equal(u_old[: u_new.shape[0]], u_new):
                return "MISMATCH", "prefix-cut certificate is false"
        got = agg(bits_old[:n], crit)
        if got != claimed:
            return "MISMATCH", f"offline recompute {got} != claim {claimed}"
        if cert.get("bits_sha256") and sha(np.asarray(bits_old[:n], np.uint8).tobytes()) != cert["bits_sha256"]:
            return "MISMATCH", "bits hash mismatch"
        return "PASS", f"offline predicate over {n} archived frames"

    if plan == "C":
        k = int(p["k"])
        if not np.array_equal(u_old[:k], u_new[:k]):
            return "MISMATCH", "prefix is not byte-identical up to k"
        t_star = int(cert["t_star"])
        if not (k <= t_star):
            return "MISMATCH", "checkpoint is after the first divergence"
        ck = Path(p["ckpt_file"])
        if not ck.exists() or sha(ck.read_bytes()) != p["ckpt_sha256"]:
            return "MISMATCH", "checkpoint file missing or tampered"
        if not p.get("restored_state_exact"):
            return "MISMATCH", "restore was not bit-exact"
        prefix = arr(p, "prefix_bits", np.uint8)
        suffix = arr(p, "suffix_bits", np.uint8)
        if len(prefix) != k:
            return "MISMATCH", "prefix evidence length != k"
        if not np.array_equal(prefix, bits_old[:k]):
            return "MISMATCH", "prefix evidence differs from archive"
        merged = np.concatenate([prefix, suffix])
        if int(p["steps"]) != len(suffix):
            return "MISMATCH", "suffix step count mismatch"
        got = agg(merged, crit)
        return ("PASS", f"cone replay: {len(suffix)} suffix steps") if got == claimed else ("MISMATCH", f"{got}!={claimed}")

    if plan == "D":
        fb = arr(p, "full_replay_bits", np.uint8)
        if sha(np.ascontiguousarray(u_new[: int(p["max_steps_new"])]).tobytes()) != p["full_command_sha256"]:
            return "MISMATCH", "full replay command hash mismatch"
        got = agg(fb, crit)
        return ("PASS", "stateless replay bits") if got == claimed else ("MISMATCH", f"{got}!={claimed}")

    return "MISMATCH", f"unknown plan {plan}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.dir)
    rows = []
    for f in sorted(root.glob("*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        try:
            status, detail = check(p)
        except Exception as ex:                             # noqa: BLE001
            status, detail = "ERROR", f"{type(ex).__name__}: {ex}"
        audit_note = ""
        if "audit_truth" in p:
            audit_note = "truth_agrees" if int(p["audit_truth"]) == int(p["claimed_outcome"]) else "TRUTH_DISAGREES"
        rows.append(dict(sample_id=p["sample_id"], panel=p["panel"], plan=p["plan"],
                         cert=(p.get("cert") or {}).get("kind", ""), claimed=p["claimed_outcome"],
                         status=status, detail=detail, vs_full_replay=audit_note))
    with open(a.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["status"] != "PASS"]
    truth = [r for r in rows if r["vs_full_replay"] == "TRUTH_DISAGREES"]
    print(json.dumps(dict(total=len(rows), passed=len(rows) - len(bad), mismatch=len(bad),
                          truth_disagreements=len(truth)), ensure_ascii=False))
    for r in bad[:5]:
        print("  MISMATCH", r["sample_id"], r["detail"])


if __name__ == "__main__":
    main()
