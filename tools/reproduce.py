
"""Generate the paper figures or replay a panel with the requested Python environment."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = (
    "plot_fig1_workflow.py",
    "plot_fig2_arms_phase.py",
    "plot_fig3_overview.py",
    "plot_fig_cert_cross.py",
    "plot_fig9_tsmv.py",
    "plot_fig5_demo14_chain.py",
)


def run(path, *args):
    subprocess.run([sys.executable, str(ROOT / path), *args], cwd=ROOT, check=True)


def check_libero(variable, default, rows):
    folder = Path(os.environ.get(variable, ROOT / default))
    for row in rows:
        path = folder / row["task_file"]
        if not path.is_file():
            raise FileNotFoundError(f"Set {variable} to the directory containing {path.name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != row["hdf5_sha256"]:
            raise ValueError(f"{path.name} differs from the tested LIBERO HDF5")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", choices=("figures", "maniskill", "mujoco"))
    cli.add_argument("--workers", default=4, type=int, help="ManiSkill process count.")
    args = cli.parse_args()
    if args.target == "figures":
        for figure in FIGURES:
            run("src/figures/" + figure)
    elif args.target == "maniskill":
        run("src/maniskill/run_tsmv_eval.py", "all", "--workers", str(args.workers))
        run("src/maniskill/run_tsmv_report.py")
        run("src/maniskill/run_tsmv_consume.py")
    else:
        data = ROOT / "data/mujoco"
        dev = json.loads((data / "development_inputs.json").read_text(encoding="utf-8"))
        holdout = json.loads((data / "holdout_manifest_frozen.json").read_text(encoding="utf-8"))
        check_libero("LIBERO_DEV_ROOT", "inputs/libero/dev", dev)
        check_libero("LIBERO_HOLDOUT_ROOT", "inputs/libero/holdout", holdout["tasks"])
        for name in ("run_mujoco_tsmv.py", "run_real_workflow_case.py", "run_audit_v2.py",
                     "compute_holdout_pos_rot.py", "run_l3_ablation_and_3d_check.py",
                     "run_gate_v3_verification.py"):
            run("src/mujoco/" + name)


if __name__ == "__main__":
    main()

