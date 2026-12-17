"""Robotiq 2F-85 command latency and closing speed (gripper only; the arms are not connected or moved).

Talks Modbus to the gripper directly (no RCS reset on connect), polls its status registers as fast as the
serial link allows and times, per command: the register write, motion onset (first position-count change,
0.39 mm), and the stop (object detected or goal reached). Moves: full close, full open, and 85 -> 70 mm (the
baseball case: ~7 mm per finger), at several speeds.

    python gripper_latency.py [--arm left] [--reps 5] [--speeds 150 100] [--out file.json]

The latency printed is from the end of the command write to the first poll that shows motion; the poll period
(printed) bounds its resolution. It does not include the gripper's own position-sensing delay (a camera
check would).
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
from robotiq2f import Robotiq2F85

SERIAL = {"left": "DAA5HEDG", "right": "DAANTHLK"}
FORCE = 50.0


def read_raw(g):
    t0 = time.perf_counter()
    v = g.client.read_registers(registeraddress=2000, number_of_registers=3, functioncode=4)
    t1 = time.perf_counter()
    sta, _ = struct.unpack("BB", v[0].to_bytes(2, "big"))
    fault, _echo = struct.unpack("BB", v[1].to_bytes(2, "big"))
    pos, cur = struct.unpack("BB", v[2].to_bytes(2, "big"))
    obj = (sta >> 6) & 3  # 0 moving, 1 stopped opening on object, 2 stopped closing on object, 3 at goal
    return 0.5 * (t0 + t1), t1 - t0, pos, obj, fault, cur


def move(g, opening_mm, speed, timeout=3.0):
    _, _, pos0, _, _, _ = read_raw(g)
    t_w0 = time.perf_counter()
    g.go_to(opening=opening_mm, speed=speed, force=FORCE)
    t_w1 = time.perf_counter()
    trace, onset, stop = [], None, None
    while time.perf_counter() - t_w1 < timeout:
        t, dt, pos, obj, fault, cur = read_raw(g)
        trace.append((t - t_w1, pos))
        if onset is None and abs(pos - pos0) >= 1:
            onset = t - t_w1
        if onset is not None and obj != 0:
            stop = t - t_w1
            break
    if fault not in (0,):
        print(f"  fault register 0x{fault:02x}")
    p = np.array(trace)
    # speed over the middle of the motion (position counts -> mm)
    mm = (230 - p[:, 1]) * 0.39
    moving = p[np.abs(np.diff(mm, prepend=mm[0])) > 0]
    v = None
    if len(moving) > 3:
        mmv = (230 - moving[:, 1]) * 0.39
        v = float(abs(np.polyfit(moving[:, 0], mmv, 1)[0]))
    return {"target_mm": opening_mm, "speed_cmd": speed, "write_ms": (t_w1 - t_w0) * 1e3,
            "onset_ms": None if onset is None else onset * 1e3, "stop_ms": None if stop is None else stop * 1e3,
            "start_mm": round(g.count_to_opening(pos0), 1), "end_mm": round(float(mm[-1]), 1),
            "speed_meas_mm_s": v, "poll_ms": float(np.median(np.diff(p[:, 0]))) * 1e3 if len(p) > 2 else None,
            "obj": obj}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="left", choices=SERIAL)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--speeds", type=float, nargs="+", default=[150.0, 100.0])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    g = Robotiq2F85(SERIAL[a.arm], async_control=True)
    st = g.read_status_sync()
    print(f"{a.arm} gripper: activated {st.is_activated}, opening {st.opening:.1f} mm, object {st.obj_detected}")
    if not st.is_activated:
        print("activating (fingers move)")
        g.activate()
    reads = [read_raw(g)[1] * 1e3 for _ in range(50)]
    print(f"status read round trip: median {np.median(reads):.2f} ms, max {np.max(reads):.2f} ms")
    res = {"arm": a.arm, "read_ms_median": float(np.median(reads)), "trials": []}
    move(g, 85.0, 150.0)
    time.sleep(0.3)
    for sp in a.speeds:
        for _ in range(a.reps):
            for tgt, label in ((0.0, "close"), (85.0, "open"), (70.0, "85->70"), (85.0, "open")):
                r = move(g, tgt, sp)
                r["move"] = label
                res["trials"].append(r)
                print(f"  {label:7s} v_cmd {sp:5.0f}: write {r['write_ms']:5.1f} ms, onset {r['onset_ms'] or float('nan'):6.1f} ms, "
                      f"stop {r['stop_ms'] or float('nan'):6.1f} ms, {r['start_mm']:5.1f}->{r['end_mm']:5.1f} mm, "
                      f"v {r['speed_meas_mm_s'] or float('nan'):5.1f} mm/s, poll {r['poll_ms'] or float('nan'):.1f} ms")
                time.sleep(0.25)
    print("\nsummary (median over reps):")
    for sp in a.speeds:
        for label in ("close", "open", "85->70"):
            T = [t for t in res["trials"] if t["speed_cmd"] == sp and t["move"] == label]
            f = lambda k: float(np.median([t[k] for t in T if t[k] is not None]))  # noqa: E731
            print(f"  {label:7s} v_cmd {sp:5.0f}: write {f('write_ms'):5.1f} ms, onset {f('onset_ms'):5.1f} ms, "
                  f"stop {f('stop_ms'):6.1f} ms, speed {f('speed_meas_mm_s'):5.1f} mm/s")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
