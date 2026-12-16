"""Task-workspace base poses for the OSC suite (osc_sysid_plan.md §9.4). The arm floats (calib.StateReader)
and is moved by hand; nothing is commanded.

fit-osc-v2.x is validated near the home / fwd / side bases only (gripper ~45 cm above the table). Policies
work lower, closer to the table, with the wrist turned. A held-out suite pass at 2-3 task-like bases
checks the model there before deployment relies on it.

    python task_bases.py record --arm right --name low_center [--mirror]   # the arm floats, move it there; --mirror also
                                                                           # stores the left arm's mirror image
    python task_bases.py list
then, like the built-in bases (sim-checked, predicted, table clearance if calibrated):
    python osc_suite.py --check-only --arm right --bases low_center
    python osc_suite.py --backend real --arm right --bases low_center
    python osc_suite.py --backend real --arm right --bases low_center --families ft_taper2 \\
        --only '*_ft_taper2_f0.6_v0.5_r*' --gate dynamic
Stored in task_bases.json: {arm: {name: q}}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent / "task_bases.json"


def load() -> dict:
    return json.loads(FILE.read_text()) if FILE.exists() else {"right": {}, "left": {}}


def task_q(arm: str, name: str) -> np.ndarray | None:
    q = load().get(arm, {}).get(name)
    return None if q is None else np.asarray(q["q"], float)


def names(arm: str | None = None) -> list[str]:
    d = load()
    return sorted(set(d.get(arm, {})) if arm else set(d.get("right", {})) | set(d.get("left", {})))


def mirror(arm: str, q: np.ndarray) -> np.ndarray:
    from config import q_home
    from suite import MIRROR
    other = "left" if arm == "right" else "right"
    sign = {"right": np.ones(7), "left": MIRROR}
    return q_home(other) + sign[other] * (sign[arm] * (q - q_home(arm)))


def cmd_record(a):
    from backends import Checker
    from calib import StateReader
    from config import q_home
    from calib import floating_session
    r = StateReader(a.arm)
    try:
        floating_session(r)
        input("Move the arm to the task pose, let go (it floats in place), then press Enter ")
        T, q = r.flange()
    finally:
        r.float_stop()
    d = load()
    todo = {a.arm: q}
    if a.mirror:
        todo["left" if a.arm == "right" else "right"] = mirror(a.arm, q)
    for arm, qq in todo.items():
        chk = Checker(arm)
        ok, msg = chk.pose_ok(qq, 0.05)
        pok, pmsg = chk.path_ok(q_home(arm), qq) if ok else (False, "")
        chk.close()
        print(f"{arm} {a.name}: q {np.array2string(qq, precision=3)}  {'OK' if ok and pok else 'NOT OK'}: {msg}; path from home: {pmsg}")
        d.setdefault(arm, {})[a.name] = {"q": qq.tolist(), "source": "recorded" if arm == a.arm else f"mirror of {a.arm}",
                                         "flange_in_base": T.tolist() if arm == a.arm else None, "note": a.note}
    FILE.write_text(json.dumps(d, indent=1))
    print(f"-> {FILE}")


def cmd_list(_):
    for arm, bs in load().items():
        for n, v in bs.items():
            print(f"{arm:5s} {n:16s} {np.array2string(np.asarray(v['q']), precision=3)}  {v['source']}  {v.get('note') or ''}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--arm", choices=["right", "left"], required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--mirror", action="store_true")
    r.add_argument("--note", default="")
    sub.add_parser("list")
    a = ap.parse_args()
    {"record": cmd_record, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    main()
