
"""Recompute paper-facing metrics and optionally compare fresh simulator outputs."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def json_rows(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def demo(row):
    return row["task"], str(row["demo"])


def summed(rows, field):
    return sum(int(r[field]) for r in rows)


def percent(steps, used):
    return round(100 * (steps - used) / steps, 4)


def paired_counts(rows, left, right):
    return {
        "count": len(rows),
        "left_pass": sum(int(pair[left]) for pair in rows),
        "right_pass": sum(int(pair[right]) for pair in rows),
        "disagree": sum(pair[left] != pair[right] for pair in rows),
    }


def arm_rows(path, field):
    pairs = defaultdict(dict)
    for r in csv_rows(path):
        pairs[r["cell"]][r["arm"]] = int(r[field])
    return pairs


def audit_edit_order():
    data = DATA / "edit_order"
    results = {}
    for codec, expected in (("fastplus", (7, 10)), ("bsp", (19, 19))):
        path = data / f"{codec}_replay_verdicts.csv"
        any_pairs = arm_rows(path, "success_any")
        final_pairs = arm_rows(path, "success_final")
        check(set(any_pairs), set(final_pairs), f"{codec} paired episode IDs")
        any_counts = paired_counts(list(any_pairs.values()), "D", "E")
        final_counts = paired_counts(list(final_pairs.values()), "D", "E")
        check((len(any_pairs), any_counts["disagree"], final_counts["disagree"]),
              (80, *expected), codec)
        results[codec] = {"any": any_counts, "final": final_counts}
    check((results["fastplus"]["final"]["left_pass"], results["fastplus"]["final"]["right_pass"]),
          (70, 70), "FAST+ final pass counts")
    paired = csv_rows(data / "matched_amplitude_verdicts.csv")
    matched = {}
    for criterion in ("any", "final"):
        matched[criterion] = [paired_counts(paired, f"{arm}_{criterion}", f"E_{criterion}")
                              for arm in "DM"]
    check([x["disagree"] for x in matched["any"] + matched["final"]],
          [7, 8, 10, 10], "amplitude-matched control")
    results["amplitude_matched"] = matched
    mani = csv_rows(data / "maniskill_five_arm.csv")
    results["maniskill"] = {criterion: paired_counts(mani, f"D_success_{criterion}", f"E_success_{criterion}")
                            for criterion in ("any", "final")}
    check([v["disagree"] for v in results["maniskill"].values()], [6, 6], "ManiSkill trimming")
    feature_auc = [float(r["within_auc"]) for r in csv_rows(data / "within_demo_auc.csv")]
    model_auc = next(float(r["within_auc"]) for r in csv_rows(data / "phase_level_auc.csv")
                     if r["score"] == "pooled_logreg")
    phases = json_rows(data / "screen19_summary.json")
    check((len(feature_auc), round(min(feature_auc), 2), round(max(feature_auc), 2),
           round(model_auc, 2), phases["n_pos"], phases["n_demos"]),
          (18, 0.42, 0.61, 0.34, 17, 53), "offline diagnostic scope")
    results["offline_diagnostic"] = {
        "n_individual_features": len(feature_auc),
        "individual_feature_auc_range": [min(feature_auc), max(feature_auc)],
        "pooled_logistic_regression_auc": model_auc,
        "nondefault_phase_sensitive": phases["n_pos"],
        "nondefault_phase_total": phases["n_demos"],
    }
    return results


def audit_commands():
    cases = json_rows(DATA / "maniskill/cases.json")
    keys = {c[f"u_{phase}"] for c in cases for phase in ("old", "new")}
    with np.load(DATA / "maniskill/actions.npz", allow_pickle=False) as arrays:
        check(set(arrays.files), keys, "command archive membership")
        for digest in arrays.files:
            check(hashlib.sha256(arrays[digest].tobytes()).hexdigest(), digest, "command digest")
        for case in cases:
            for phase in ("old", "new"):
                digest = case[f"u_{phase}"]
                check(digest, case[f"u_{phase}_sha"], "manifest command digest")
                check(len(arrays[digest]), case[f"T_{phase}"], "command length")
            if case["panel"] == "CTX":
                check(case["u_old"], case["u_new"], "context-only action identity")
    return {"cases": len(cases), "unique_decoded_arrays": len(keys)}


def strict_verdict(row):
    return row["tsmv_out"] if row["plan"] in "AB" else row["truth"]


def audit_maniskill():
    data = DATA / "maniskill"
    rows = json_rows(data / "_audit_rows.json")
    reference = {r["sample_id"]: r for r in json_rows(data / "_full_replay.json")}
    for row in rows:
        f = reference[row["sample_id"]]
        check((row["truth"], row["truth_steps"]), (f["outcome"], f["steps"]), "FULL trace record")
    records = {}
    for panel, literature_count, expected_steps in (
        ("P1", 240, (14111, 11582)),
        ("CTX", 24, (2030, 1271)),
    ):
        block = [r for r in rows if r["panel"] == panel]
        n = len(block)
        check(n, literature_count, panel)
        ich = summed(block, "ich_steps")
        strict = sum(r["tsmv_steps"] if r["plan"] in "AB" else r["truth_steps"] for r in block)
        check((ich, strict), expected_steps, f"{panel} online steps")
        errors = sum(strict_verdict(r) != r["truth"] for r in block)
        check(errors, 0, f"{panel} strict verdict errors")
        records[panel] = {
            "updates": n,
            "demos": len({demo(r) for r in block}),
            "ich_steps": ich,
            "tsmv_steps": strict,
            "savings_pct": percent(ich, strict),
            "verdict_errors": errors,
            "archived_failures": sum(r["arch_outcome"] == 0 for r in block),
        }
    p1 = {demo(r) for r in rows if r["panel"] == "P1"}
    ctx = {demo(r) for r in rows if r["panel"] == "CTX"}
    reused = [r for r in rows if r["plan"] in "AB"]
    forced = [r for r in rows if r["plan"] == "C"]
    check((len(p1), len(ctx), len(p1 & ctx)), (81, 24, 21), "distinct demonstrations")
    check((len(reused), len({demo(r) for r in reused})), (109, 50), "zero-step dependency")
    check((len(forced), sum(r["cone_outcome"] != r["truth"] for r in forced)), (59, 2), "forced resume")
    receipts = csv_rows(data / "tsmv_consumer_receipts.csv")
    check(len(receipts), 264, "consumer receipt count")
    context = [r for r in rows if r["panel"] == "CTX"]
    flips = sum(r["arch_outcome"] == 1 and r["truth"] == 0 for r in context)
    check(flips, 6, "context changes that invalidate archived passes")
    records["CTX"]["expired_archived_passes"] = flips
    records["overlap"] = len(p1 & ctx)
    records["zero_step"] = {"updates": len(reused), "demos": len({demo(r) for r in reused})}
    records["forced_physx"] = {"updates": len(forced), "verdict_errors": 2,
                               "resumes_with_exact_exposed_state": summed(forced, "restore_exact")}
    records["receipts"] = len(receipts)
    return records


def paired_savings_interval(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[demo(row)].append(row)
    vals = np.array([percent(summed(group, "ich_steps"), summed(group, "tsmv_cert_steps"))
                     for _, group in sorted(groups.items())])
    rng = np.random.default_rng(20261210)
    samples = vals[rng.integers(0, len(vals), size=(10000, len(vals)))].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(float(x), 1) for x in (vals.mean(), lo, hi)]


def audit_mujoco():
    data = DATA / "mujoco"
    maint = csv_rows(data / "mujoco_tsmv_bench.csv")
    edits = [r for r in maint if r["op"] == "late_window_edit"]
    ich, used = summed(maint, "ich_steps"), summed(maint, "tsmv_cert_steps")
    check((len(maint), len(edits), ich, used), (72, 24, 12090, 6692), "MuJoCo maintenance")
    check(summed(maint, "tsmv_cert_wir"), 0, "MuJoCo maintenance verdict errors")
    check(sum(r["l1_ablation_out"] == "0" and r["gt_outcome"] == "1" for r in edits),
          13, "L1 forced resume false rejects")
    check(max(abs(float(r["dq_end_l4"])) for r in edits), 0, "24 suffix comparisons of final qpos")
    workflow = csv_rows(data / "workflow_5stage_results.csv")
    s1 = [r for r in workflow if r["stage"].startswith("S1_")]
    s4 = [r for r in workflow if r["stage"].startswith("S4_")]
    s5 = [r for r in workflow if r["stage"].startswith("S5_")]
    step_ich, step_workflow = summed(workflow, "ich_steps"), summed(workflow, "tsmv_cert_steps")
    check((len(workflow), len({demo(r) for r in workflow}), step_ich, step_workflow),
          (60, 12, 8554, 3324), "five edits per base demonstration")
    check((summed(s1, "gt_outcome"), summed(s5, "gt_outcome"), summed(s5, "action_only_wir")),
          (10, 0, 10), "timestep change archived passes")
    check(summed(workflow, "tsmv_cert_wir"), 0, "workflow verdict errors")
    s1_cached_failures = [r for r in s1 if r["gt_outcome"] == "0" and r["tsmv_plan"] == "Plan A"]
    check(len(s1_cached_failures), 2, "S1 cached failures under Plan 1")
    plan3_maint = summed(edits, "tsmv_uncert_steps") - summed(edits, "tsmv_cert_steps")
    plan3_workflow = summed(s4, "ich_steps") - summed(s4, "tsmv_cert_steps")
    check((plan3_maint, plan3_workflow), (2240, 1240), "Plan 3 savings")

    drifts = csv_rows(data / "holdout_3d_pos_rot.csv")
    diagnostics = csv_rows(data / "holdout_full_episode_audit.csv")
    holdout = {}
    for key in sorted({r["level"] for r in drifts}):
        group = [r for r in drifts if r["level"] == key]
        comparison = [r for r in diagnostics if r["level"] == key]
        check({(demo(r), r["k"]) for r in group}, {(demo(r), r["k"]) for r in comparison},
              f"{key} holdout checkpoint IDs")
        check(len(group), 24, "holdout points per restoration level")
        holdout[key] = {
            "matched_verdicts": summed(group, "verdict_match"),
            "matched_continuation": summed(comparison, "L2_cont_eq_pass"),
            "max_position_cm": max(float(r["max_pos_cm"]) for r in group),
            "max_orientation_deg": max(float(r["max_rot_deg"]) for r in group),
        }
    l4_rows = [r for r in diagnostics if r["level"] == "L4_integration_plus_ctrl"]
    audit_ref_steps = sum({demo(r): int(r["T_full"]) for r in l4_rows}.values())
    audit_resume_steps = summed(l4_rows, "suffix_steps")
    check((audit_ref_steps, audit_resume_steps), (2675, 3330), "certification audit step cost")
    l3 = holdout["L3_full_physics_plus_ctrl"]
    l4 = holdout["L4_integration_plus_ctrl"]
    check((l3["matched_verdicts"], round(l3["max_position_cm"], 2),
           round(l3["max_orientation_deg"], 1), l4["matched_continuation"]),
          (24, 2.65, 29.2, 24), "L3/L4 holdout")
    maint_ci, work_ci = paired_savings_interval(maint), paired_savings_interval(workflow)
    check(maint_ci, [44.3, 43.5, 45.0], "MuJoCo-72 paired bootstrap")
    check(work_ci, [60.8, 59.9, 61.6], "Workflow-60 paired bootstrap")
    return {
        "maintenance": {"ich_steps": ich, "tsmv_steps": used, "savings_pct": percent(ich, used),
                        "plan3_steps_saved": plan3_maint, "paired_mean_and_ci_pct": maint_ci},
        "workflow": {"ich_steps": step_ich, "tsmv_steps": step_workflow,
                     "savings_pct": percent(step_ich, step_workflow), "paired_mean_and_ci_pct": work_ci,
                     "plan3_steps_saved": plan3_workflow, "s5_expired_passes": 10,
                     "s1_reused_archived_failures": [
                         {"task": r["task"], "demo": r["demo"], "steps": int(r["T_new"])}
                         for r in s1_cached_failures
                     ]},
        "audit_cost": {"reference_steps": audit_ref_steps, "resumed_steps": audit_resume_steps,
                       "total_steps": audit_ref_steps + audit_resume_steps,
                       "plan3_saved_steps_across_panels": plan3_maint + plan3_workflow},
        "holdout": holdout,
    }


def compare_json(left, right, fields, key="sample_id"):
    def index(path):
        return {r[key]: tuple(r[f] for f in fields) for r in json_rows(path)}
    expected = index(left)
    check(index(right), expected, right.name)
    return len(expected)


def compare_csv(left, right, keys, fields):
    def index(path):
        rows = csv_rows(path)
        index_rows = {tuple(r[k] for k in keys): r for r in rows}
        check(len(index_rows), len(rows), f"{path.name} unique keys")
        return index_rows

    expected, fresh = index(left), index(right)
    check(set(expected), set(fresh), f"{right.name} row keys")
    for k, row in expected.items():
        for field in fields:
            a, b = row[field], fresh[k][field]
            if a != b:
                try:
                    same = np.isclose(float(a), float(b), rtol=1e-9, atol=1e-10)
                except ValueError:
                    same = False
                if not same:
                    raise ValueError(f"{right.name} {k} {field}: {a} != {b}")
    return len(expected)


def audit_fresh(runs):
    mani, mujoco = runs / "maniskill", runs / "mujoco"
    mdata, udata = DATA / "maniskill", DATA / "mujoco"
    reports = {}
    if mani.exists():
        reports["maniskill_full"] = compare_json(
            mdata / "_full_replay.json", mani / "_full_replay.json",
            ("bits", "outcome", "steps", "command_sha256"))
        reports["maniskill_plans"] = compare_json(
            mdata / "_audit_rows.json", mani / "_audit_rows.json",
            ("plan", "truth", "tsmv_out", "tsmv_steps", "ich_steps", "cone_outcome"))
        old = csv_rows(mdata / "tsmv_consumer_receipts.csv")
        selector = tuple(k for k in old[0] if k not in ("restore_s", "error", "details"))
        reports["maniskill_consumer"] = compare_csv(
            mdata / "tsmv_consumer_receipts.csv", mani / "tsmv_consumer_receipts.csv",
            ("sample_id",), selector)
    specs = {
        "mujoco_tsmv_bench.csv": (("task", "demo", "op"),
            ("plan", "T_new", "ckpt_k", "gt_outcome", "ich_steps", "tsmv_cert_steps",
             "tsmv_cert_out", "bits_match_l4", "dq_end_l4", "l1_ablation_out", "l1_ablation_flip")),
        "workflow_5stage_results.csv": (("task", "demo", "stage"),
            ("tsmv_plan", "T_new", "gt_outcome", "action_only_wir", "ich_steps",
             "tsmv_cert_steps", "tsmv_cert_wir")),
        "holdout_3d_pos_rot.csv": (("task", "demo", "k", "level"),
            ("verdict_match", "max_pos_cm", "max_rot_deg")),
        "holdout/holdout_full_episode_audit.csv": (("task", "demo", "k", "level"),
            ("suffix_steps", "ref_outcome", "cand_outcome", "L1_state_eq_pass",
             "L2_cont_eq_pass", "L3_outcome_eq_pass", "L2_obj_qpos")),
    }
    for name, (keys, fields) in specs.items():
        if (mujoco / name).exists():
            reports[Path(name).stem] = compare_csv(udata / Path(name).name, mujoco / name, keys, fields)
    filename = "l3_ablation_and_3d_check.json"
    if (mujoco / filename).exists():
        old, new = (json_rows(p)["l3_24edit_ablation"] for p in (udata / filename, mujoco / filename))
        for field in ("n", "flips", "fa", "fr", "bits_match"):
            check(new[field], old[field], f"L3 ablation {field}")
        check(round(100 * new["max_obj_euclid_m"], 2), 1.34, "L3 ablation maximum drift")
        reports["l3_ablation_edits"] = new["n"]
    gate = mujoco / "gate/gate_v3_verification.json"
    if gate.exists():
        old, new = (json_rows(path) for path in (udata / gate.name, gate))
        for field in ("n_signed_certs", "unique_cert_ids", "exhaustive_replay_blocked", "tests"):
            check(new[field], old[field], f"V3 gate {field}")
        reports["gate_prototype"] = len(new["tests"])
    if not reports:
        raise ValueError(f"No completed replay outputs in {runs}")
    return reports


def audit_file_hashes():
    index = (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    for line in index:
        digest, relative = line.split("  ", 1)
        check(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest, relative)
    return len(index)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, help="Compare completed outputs in this directory.")
    args = cli.parse_args()
    out = {"packaged_data_files_checked": audit_file_hashes(), "edit_order": audit_edit_order(), "decoded_inputs": audit_commands(),
           "maniskill": audit_maniskill(), "mujoco": audit_mujoco()}
    if args.runs:
        out["fresh_outputs_checked"] = audit_fresh(args.runs)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

