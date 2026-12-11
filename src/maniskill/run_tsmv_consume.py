"""Publish TSMV claims and run the independent consumer in a clean subprocess."""
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import tsmv_engine as E

OUT = E.OUT
CODE = Path(__file__).resolve().parent
PAY = OUT / "payloads"


def b64(a):
    import numpy as np
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def main():
    import numpy as np
    man = {r["sample_id"]: r for r in json.loads((OUT / "_manifest.json").read_text(encoding="utf-8"))}
    dec = {d["sample_id"]: d for d in json.loads((OUT / "_decisions_sealed.json").read_text(encoding="utf-8"))}
    arch = {z["sample_id"]: z for z in json.loads((OUT / "_archive.json").read_text(encoding="utf-8"))}
    full = {z["sample_id"]: z for z in json.loads((OUT / "_full_replay.json").read_text(encoding="utf-8"))}
    rows = json.loads((OUT / "_audit_rows.json").read_text(encoding="utf-8"))
    cone = {z["sample_id"]: z for z in json.loads((OUT / "_cone_replay.json").read_text(encoding="utf-8"))}
    PAY.mkdir(exist_ok=True)
    for f in PAY.glob("*.json"):
        f.unlink()

    for r in rows:
        sid = r["sample_id"]
        m, d, a, f, c = man[sid], dec[sid], arch[sid], full[sid], cone.get(sid)
        uo, un = np.load(m["u_old"]), np.load(m["u_new"])
        p = dict(schema="tsmv-claim/v1", sample_id=sid, panel=r["panel"], task=r["task"],
                 demo=r["demo"], op_type=r["op_type"], plan=r["plan"], reason=r["reason"],
                 cert=d.get("cert"), T_old=int(uo.shape[0]), T_new=int(un.shape[0]),
                 T_exec=int(a["T_exec"]), max_steps_new=int(m["max_steps_new"]),
                 criterion_new=m["criterion_new"], ctx_old=m["ctx_old"], ctx_new=m["ctx_new"],
                 u_old=b64(uo), u_old_shape=list(uo.shape), u_new=b64(un), u_new_shape=list(un.shape),
                 bits_old=b64(np.asarray(a["bits"], np.uint8)),
                 claimed_outcome=int(r["tsmv_out"] if r["plan"] != "C" else c["outcome"]),
                 audit_truth=int(f["outcome"]))
        if r["plan"] == "C" and c and c.get("ok"):
            p.update(k=int(c["k"]), ckpt_file=str(Path(c["ckpt_sha"]).parent / ""),
                     ckpt_sha256=c["ckpt_sha"], steps=int(c["steps"]),
                     prefix_bits=b64(np.asarray(c["prefix_bits"], np.uint8)),
                     suffix_bits=b64(np.asarray(c["suffix_bits"], np.uint8)),
                     restored_state_exact=bool(c["verify"]["restored_state_exact"]),
                     restored_state_max_abs=float(c["verify"]["restored_state_max_abs"]))
            for f_ in (OUT / "ckpt").glob(f"{sid}__k{int(c['k']):04d}.pkl"):
                p["ckpt_file"] = str(f_)
        if r["plan"] == "D":
            p.update(full_replay_bits=b64(np.asarray(f["bits"], np.uint8)),
                     full_command_sha256=f["command_sha256"], steps=int(f["steps"]))
        (PAY / f"{sid}.json").write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")

    cwd = OUT / "consumer_cwd"
    cwd.mkdir(exist_ok=True)
    for f in cwd.iterdir():
        if f.is_file():
            f.unlink()
    env = dict(os.environ)
    env["PYTHONPATH"] = ""
    env["PYTHONNOUSERSITE"] = "1"
    out_csv = OUT / "tsmv_consumer_receipts.csv"
    cp = subprocess.run([sys.executable, "-P", str(CODE / "tsmv_consumer.py"),
                         "--dir", str(PAY), "--out", str(out_csv)],
                        env=env, cwd=str(cwd), capture_output=True, text=True)
    print(cp.stdout.strip() or cp.stderr[-800:])
    (OUT / "_consumer_stdout.txt").write_text(cp.stdout + cp.stderr, encoding="utf-8")
    if cp.returncode:
        raise SystemExit(cp.returncode)


if __name__ == "__main__":
    main()
