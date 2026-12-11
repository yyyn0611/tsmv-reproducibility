#!/usr/bin/env python
"""Audit TSMV against independent full replay; emit the four deliverable CSVs.

Nothing here executes physics -- it only compares archived/replay records, so
the gate arithmetic is reproducible from out/*.json alone.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


import numpy as np
import tsmv_engine as E

OUT = E.OUT


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha_json(o):
    return E.sha_bytes(json.dumps(o, sort_keys=True, ensure_ascii=False).encode())


def wcsv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


man = load("_manifest.json")
arch = {z["sample_id"]: z for z in load("_archive.json")}
dec = {d["sample_id"]: d for d in load("_decisions_sealed.json")}
full = {z["sample_id"]: z for z in load("_full_replay.json")}
cone = {z["sample_id"]: z for z in load("_cone_replay.json")}
probes = load("_probes.json")

rows = []
for r in man:
    sid = r["sample_id"]
    d, a, f = dec[sid], arch[sid], full[sid]
    uo, un = np.load(r["u_old"]), np.load(r["u_new"])
    # the execution context a cache key must cover: the 13 contract fields PLUS the
    # runtime solver configuration (sim_freq / solver_position_iterations are not
    # contract fields but they do change the physics, so both baselines must hash them)
    ec_old = dict(r["ctx_old"], sim_config=r.get("sim_config_old") or {})
    ec_new = dict(r["ctx_new"], sim_config=r.get("sim_config_new") or {})
    ich_inherit = (sha_json(ec_old) + E.digest(uo)) == (sha_json(ec_new) + E.digest(un))
    ata_inherit = (sha_json(ec_old) == sha_json(ec_new)) and uo.shape == un.shape and np.array_equal(uo, un)
    c = cone.get(sid)
    if d["plan"] == "C" and c and c.get("ok"):
        tsmv_out, tsmv_steps = c["outcome"], c["steps"]
    elif d["plan"] in ("A", "B"):
        tsmv_out, tsmv_steps = d["tsmv_outcome"], 0
    else:
        tsmv_out, tsmv_steps = f["outcome"], f["steps"]

    rows.append(dict(
        panel=r["panel"], sample_id=sid, task=r["task"], demo=r["demo"],
        op_type=r["op_type"], variant=r["variant"], diff=";".join(r["diff_fields"]),
        T_old=r["T_old"], T_new=r["T_new"], max_steps_new=r["max_steps_new"],
        truth=f["outcome"], truth_steps=f["steps"],
        arch_outcome=a["outcome_old"],
        full_inherit=0, full_steps=f["steps"], full_out=f["outcome"],
        ich_inherit=int(ich_inherit), ich_steps=0 if ich_inherit else f["steps"],
        ich_out=a["outcome_old"] if ich_inherit else f["outcome"],
        ata_inherit=int(ata_inherit), ata_steps=0 if ata_inherit else f["steps"],
        ata_out=a["outcome_old"] if ata_inherit else f["outcome"],
        plan=d["plan"], reason=d["reason"], t_star=d.get("t_star"), k=d.get("k"),
        tsmv_out=tsmv_out, tsmv_steps=tsmv_steps,
        cert_kind=(d.get("cert") or {}).get("kind"),
        cone_outcome=(c or {}).get("outcome"),
        cone_steps=(c or {}).get("steps"),
        restore_exact=(c or {}).get("verify", {}).get("restored_state_exact"),
        restore_maxabs=(c or {}).get("verify", {}).get("restored_state_max_abs"),
        restore_s=(c or {}).get("restore", {}).get("restore_seconds"),
        ckpt_sha=(c or {}).get("ckpt_sha"),
        last_state_dev=(float(np.max(np.abs(np.array(c["last_state"]) - np.array(f["last_state"]))))
                        if c and c.get("ok") else None),
    ))


def policy_steps(row, policy):
    """strict refuses Plan C; nominal executes it as sealed."""
    if row["plan"] == "C":
        return row["tsmv_steps"] if policy == "nominal" else row["truth_steps"]
    if row["plan"] == "D":
        return row["truth_steps"]
    return 0


def policy_out(row, policy):
    if row["plan"] == "C" and policy == "strict":
        return row["truth"]
    return row["tsmv_out"]


def method_stats(sel, policy="strict"):
    n = len(sel)
    tot_full = sum(r["full_steps"] for r in sel)
    tot_ich = sum(r["ich_steps"] for r in sel)
    tot_ata = sum(r["ata_steps"] for r in sel)
    for m in ("full", "ich", "ata"):
        sel_bad = [r for r in sel if (r[m + "_out"] != r["truth"])]
    # WIR: an inheritance (non-D) whose claimed outcome differs from truth
    wir_ich = sum(1 for r in sel if r["ich_inherit"] and r["ich_out"] != r["truth"])
    wir_ata = sum(1 for r in sel if r["ata_inherit"] and r["ata_out"] != r["truth"])
    inherited_tsmv = [r for r in sel if r["plan"] in ("A", "B") or (r["plan"] == "C" and policy == "nominal")]
    wir_tsmv = sum(1 for r in inherited_tsmv if policy_out(r, policy) != r["truth"])
    agree_tsmv = sum(1 for r in sel if policy_out(r, policy) == r["truth"])
    return dict(
        n=n, full_replays=n, full_steps=tot_full,
        ich_replays=sum(1 for r in sel if not r["ich_inherit"]), ich_steps=tot_ich, ich_wir=wir_ich,
        ata_replays=sum(1 for r in sel if not r["ata_inherit"]), ata_steps=tot_ata, ata_wir=wir_ata,
        tsmv_replays=sum(1 for r in sel if policy_steps(r, policy) > 0),
        tsmv_steps=sum(policy_steps(r, policy) for r in sel),
        tsmv_wir=wir_tsmv, tsmv_agree=f"{agree_tsmv}/{n}",
        tsmv_agree_rate=round(agree_tsmv / n, 4),
        plans=dict(Counter(r["plan"] for r in sel)),
        ich_eq_ata=int(all(r["ich_inherit"] == r["ata_inherit"] for r in sel)),
    )


# ------------------------------------------------------------------- CSV 1/2
ctx = [r for r in rows if r["panel"] == "CTX"]
p1 = [r for r in rows if r["panel"] == "P1"]

ctx_rows = []
for policy in ("strict", "nominal"):
    s = method_stats(ctx, policy)
    ctx_rows.append(dict(
        policy=policy, n_pairs=s["n"],
        FULL_replays=s["full_replays"], FULL_steps=s["full_steps"],
        ICH_replays=s["ich_replays"], ICH_steps=s["ich_steps"], ICH_WIR_abs=s["ich_wir"],
        ATAproj_replays=s["ata_replays"], ATAproj_steps=s["ata_steps"], ATAproj_WIR_abs=s["ata_wir"],
        TSMV_replays=s["tsmv_replays"], TSMV_steps=s["tsmv_steps"], TSMV_WIR_abs=s["tsmv_wir"],
        PlanA=s["plans"].get("A", 0), PlanB=s["plans"].get("B", 0),
        PlanC=s["plans"].get("C", 0), PlanD=s["plans"].get("D", 0),
        TSMV_agree_with_full=s["tsmv_agree"], TSMV_agree_rate=s["tsmv_agree_rate"],
        steps_saved_vs_ICH=s["ich_steps"] - s["tsmv_steps"],
        steps_saved_vs_ICH_pct=round(100 * (s["ich_steps"] - s["tsmv_steps"]) / s["ich_steps"], 2),
        steps_saved_vs_FULL_pct=round(100 * (s["full_steps"] - s["tsmv_steps"]) / s["full_steps"], 2),
        ICH_equals_ATAproj=s["ich_eq_ata"],
    ))
wcsv(OUT / "tsmv_context24_comparison.csv", ctx_rows)

p1_rows = []
for op in ("metadata_only", "order_permutation", "subset_slice", "tail_trim",
           "prefix_trim", "index_reorder", "codec_upgrade", "ALL"):
    sel = p1 if op == "ALL" else [r for r in p1 if r["op_type"] == op]
    for policy in ("strict", "nominal"):
        s = method_stats(sel, policy)
        p1_rows.append(dict(
            op_type=op, policy=policy, n=s["n"],
            FULL_steps=s["full_steps"], ICH_replays=s["ich_replays"], ICH_steps=s["ich_steps"],
            ICH_WIR_abs=s["ich_wir"],
            ATAproj_replays=s["ata_replays"], ATAproj_steps=s["ata_steps"],
            TSMV_replays=s["tsmv_replays"], TSMV_steps=s["tsmv_steps"], TSMV_WIR_abs=s["tsmv_wir"],
            PlanA=s["plans"].get("A", 0), PlanB=s["plans"].get("B", 0),
            PlanC=s["plans"].get("C", 0), PlanD=s["plans"].get("D", 0),
            TSMV_agree_with_full=s["tsmv_agree"], TSMV_agree_rate=s["tsmv_agree_rate"],
            steps_saved_vs_ICH=s["ich_steps"] - s["tsmv_steps"],
            steps_saved_vs_ICH_pct=(round(100 * (s["ich_steps"] - s["tsmv_steps"]) / s["ich_steps"], 2)
                                    if s["ich_steps"] else 0.0),
            steps_saved_vs_FULL_pct=round(100 * (s["full_steps"] - s["tsmv_steps"]) / s["full_steps"], 2),
            ICH_equals_ATAproj=s["ich_eq_ata"],
        ))
wcsv(OUT / "tsmv_p1_240_comparison.csv", p1_rows)

# ------------------------------------------------------------------- CSV 3
ck_rows = []
for sid, a in arch.items():
    for c in a.get("checkpoints", []):
        cone_rec = cone.get(sid)
        ck_rows.append(dict(
            sample_id=sid, k=c["k"], bytes=c["bytes"], save_seconds=round(c["save_seconds"], 6),
            sha256=c["sha256"], file=c["path"],
            restore_seconds=(round(cone_rec["restore"]["restore_seconds"], 6)
                             if cone_rec and cone_rec.get("k") == c["k"] else ""),
            restored_state_exact=(cone_rec["verify"]["restored_state_exact"]
                                  if cone_rec and cone_rec.get("k") == c["k"] else ""),
            restored_state_max_abs=(cone_rec["verify"]["restored_state_max_abs"]
                                    if cone_rec and cone_rec.get("k") == c["k"] else ""),
            restored_drive_exact=(cone_rec["verify"]["restored_drive_exact"]
                                  if cone_rec and cone_rec.get("k") == c["k"] else ""),
            suffix_steps=(cone_rec["steps"] if cone_rec and cone_rec.get("k") == c["k"] else ""),
            terminal_state_max_dev_vs_full=(round(float(np.max(np.abs(np.array(cone_rec["last_state"]) - np.array(full[sid]["last_state"])))), 6)
                                            if cone_rec and cone_rec.get("k") == c["k"] else ""),
            suffix_outcome_equals_full=(int(cone_rec["outcome"] == full[sid]["outcome"])
                                        if cone_rec and cone_rec.get("k") == c["k"] else ""),
        ))
wcsv(OUT / "tsmv_checkpoint_overhead.csv", ck_rows)

json.dump(rows, open(OUT / "_audit_rows.json", "w", encoding="utf-8"), indent=1)
print("rows", len(rows), "ctx", len(ctx), "p1", len(p1))
print("plans", Counter(r["plan"] for r in rows))
print("A/B agreement", sum(1 for r in rows if r["plan"] in ("A", "B") and r["tsmv_out"] != r["truth"]))
print("C agreement", sum(1 for r in rows if r["plan"] == "C" and r["tsmv_out"] != r["truth"]))
print("confusion A/B/D truth vs tsmv", Counter(
    (r["plan"], r["tsmv_out"], r["truth"]) for r in rows if r["plan"] in ("A", "B")))
