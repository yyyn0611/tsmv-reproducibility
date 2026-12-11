
"""Fetch the frozen ManiSkill motion-planning trajectories and check their hashes."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/resolve/3558f72"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(path, url, expected, verify_only):
    if path.exists():
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch in existing file: {path}")
        return
    if verify_only:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        partial = Path(folder) / path.name
        with urlopen(url, timeout=120) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256(partial) != expected:
            raise ValueError(f"Downloaded bytes do not match the frozen archive: {url}")
        partial.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "inputs/maniskill")
    cli.add_argument("--verify-only", action="store_true", help="Check local files without network access.")
    args = cli.parse_args()
    source = ROOT / "data/maniskill"
    h5 = json.loads((source / "source_hashes.json").read_text(encoding="utf-8"))
    metadata = json.loads((source / "metadata_hashes.json").read_text(encoding="utf-8"))
    for task, digest in h5.items():
        for extension, expected in (("h5", digest), ("json", metadata[task])):
            name = f"trajectory.{extension}"
            fetch(args.root / "data" / task / name,
                  f"{BASE}/demos/{task}/motionplanning/{name}", expected, args.verify_only)
        print(f"{task}: HDF5 and metadata verified")


if __name__ == "__main__":
    main()

