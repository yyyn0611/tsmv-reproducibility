import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEV_ROOT = Path(os.environ.get("LIBERO_DEV_ROOT", ROOT / "inputs/libero/dev"))
HOLDOUT_ROOT = Path(os.environ.get("LIBERO_HOLDOUT_ROOT", ROOT / "inputs/libero/holdout"))
RUN_DIR = Path(os.environ.get("TSMV_MUJOCO_OUT", ROOT / "runs/mujoco"))
DATA_DIR = ROOT / "data/mujoco"
