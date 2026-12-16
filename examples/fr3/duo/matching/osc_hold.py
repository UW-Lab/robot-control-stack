"""OSC hold test on one FR3 arm (osc_sysid_plan.md §2.3), the OSC counterpart of two_sided_hold.py.

At each base pose b (the Cartesian suite's home / fwd / side):
  1. joint controller: ramp home -> q_b, settle 1 s
  2. stop it, start RCS's OSC fresh at the measured flange pose T0 (the anchor), hold 1 s
  3. for each channel (pos, rot), axis (x, y, z of the base frame) and side (+, -):
       command T0 moved by side * (1 cm | 0.05 rad), settle 1.5 s, ramp back to T0 over 1 s, hold 5 s
  4. joint controller: ramp back home
From the last 2 s of each hold, per channel and axis:
  bias  = mean of the two sides' error (target - measured), along the axis
  band  = half the difference: the Cartesian friction band (lower bound, like the joint test)
  plus the off-axis error, the deadband, tau_J_d and the joint drift (nullspace self-motion) during
  each hold and over the whole OSC phase.

Safety: base poses and paths sim-checked as in the joint suite; the whole protocol is first predicted
in sim (SimOSCRunnerBackend: RCS's OSC on the joint-fit plant) and the watchdog limits are 1.5 x the
predicted peaks (floors / caps in osc_runner.py); the predicted joint path must keep the clearance
margin. Start at home, the OTHER arm at home, controller stopped and log saved on any exit.

  python osc_hold.py --check-only [--arm right]                  # checks + sim prediction only
  python osc_hold.py --backend sim  [--arm right]                 # sim run, logged like a real one
  python osc_hold.py --backend real [--arm right] [--bases home]  # on the robot (from `sudo -iu xxl`)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from backends import Checker, save_log
from config import ARMS, FREQ, MIN_CLEARANCE_M, MIRROR, OSC_CONFIG_VERSION, START_TOL, q_home, run_metadata
from osc import OSCConfig, current_ocfg, osc_cfg
from osc_runner import (CartRunner, RealOSCBackend, SimOSCRunnerBackend, limits_from_prediction, perturb,
                        prediction_peaks, rot_err)
from suite import CART_BASES

AMP = {"pos": 0.01, "rot": 0.05}  # m, rad
JOINT_SETTLE_S = 1.0
ANCHOR_S = 1.0
SETTLE_S = 1.5
RAMP_IN_S = 1.0
HOLD_S = 5.0
STAT_LAST_S = 2.0
SIDES = (("plus", 1.0), ("minus", -1.0))


def base_poses(arm: str, names: list[str]) -> dict[str, np.ndarray]:
    sign = np.ones(7) if arm == "right" else MIRROR
    chk, out = Checker(arm), {}
    for n in names:
        if n in CART_BASES:
            q = q_home(arm) + sign * np.asarray(CART_BASES[n], dtype=float)
        else:  # a recorded task-workspace base (task_bases.py)
            from task_bases import task_q
            q = task_q(arm, n)
            if q is None:
                print(f"  SKIP {n}: no task base '{n}' for the {arm} arm (task_bases.py record)")
                continue
        ok, msg = chk.pose_ok(q, 0.05)
        if ok:
            ok, pmsg = chk.path_ok(q_home(arm), q)
            msg += f"; path from home: {pmsg}"
        print(f"  {'OK  ' if ok else 'SKIP'} {n:5s} {np.array2string(q, precision=3)}  {msg}")
        if ok:
            out[n] = q
    chk.close()
    return out


def run(r: CartRunner, bases: dict[str, np.ndarray], channels: list[str], anchors: dict):
    r.begin_at_home(START_TOL)
    home = q_home(r.arm)
    for b, qb in bases.items():
        print(f"  [{b}] transfer")
        r.ramp(r.b.read()["q"], qb, f"{b}/transfer")
        r.hold(qb, JOINT_SETTLE_S, f"{b}/joint_settle")
        T0 = r.osc_begin()
        anchors[b] = T0
        r.pose_hold(T0, ANCHOR_S, f"{b}/anchor")
        for ch in channels:
            for ax in range(3):
                for side, sg in SIDES:
                    ph = f"{b}/{ch}_{'xyz'[ax]}/{side}"
                    Tapp = perturb(T0, ch, ax, sg * AMP[ch])
                    r.pose_hold(Tapp, SETTLE_S, f"{ph}/settle")
                    r.pose_ramp(Tapp, T0, f"{ph}/ramp_in", RAMP_IN_S)
                    r.pose_hold(T0, HOLD_S, f"{ph}/hold")
            print(f"  [{b}] {ch} done")
        r.ramp(r.b.read()["q"], home, f"{b}/to_home")


def duration_s(n_bases: int, channels: list[str]) -> float:
    per_dir = SETTLE_S + RAMP_IN_S + HOLD_S
    return n_bases * (2 * 0.6 / 0.15 + JOINT_SETTLE_S + ANCHOR_S + len(channels) * 6 * per_dir)


# ---------------------------------------------------------------- analysis
def analyze(rows: list[dict], anchors: dict, qbases: dict) -> dict:
    n_last = int(STAT_LAST_S * FREQ)
    by_phase: dict[str, list[dict]] = {}
    for r in rows:
        by_phase.setdefault(r["phase"], []).append(r)
    out = {}
    for b, T0 in anchors.items():
        res = {}
        osc_rows = [r for r in rows if r["phase"].startswith(f"{b}/") and r["mode"] == "osc"]
        for ch in AMP:
            for ax in range(3):
                key = f"{ch}_{'xyz'[ax]}"
                sides = {}
                for side, _ in SIDES:
                    hold = by_phase.get(f"{b}/{key}/{side}/hold", [])
                    if not hold:
                        continue
                    last = hold[-n_last:]
                    if ch == "pos":
                        e = np.mean([T0[:3, 3] - r["O_T_TCP"][:3, 3] for r in last], axis=0)
                    else:
                        e = np.mean([rot_err(T0[:3, :3], r["O_T_TCP"][:3, :3]) for r in last], axis=0)
                    sides[side] = {"err_vec": e, "err_axis": float(e[ax]), "err_off_axis": float(np.linalg.norm(np.delete(e, ax))),
                                   "tau_J_d": np.mean([r["tau_J_d"] for r in last], axis=0),
                                   "q_drift_in_hold": hold[-1]["q"] - hold[0]["q"],
                                   "q_std": np.std([r["q"] for r in last], axis=0)}
                if len(sides) == 2:
                    res[key] = {**sides, "bias": (sides["plus"]["err_axis"] + sides["minus"]["err_axis"]) / 2,
                                "band": (sides["minus"]["err_axis"] - sides["plus"]["err_axis"]) / 2}
        if osc_rows:
            res["q_drift_osc_phase"] = osc_rows[-1]["q"] - osc_rows[0]["q"]
            res["q_offset_from_base_at_osc_start"] = osc_rows[0]["q"] - qbases[b]
        out[b] = res
    return out


def print_result(res: dict, title: str):
    print(f"\n== {title}")
    for b, r in res.items():
        print(f"[{b}]  bias / band along the axis (pos mm, rot mrad), off-axis, max joint drift per hold [mrad]")
        for key, v in r.items():
            if not key.startswith(("pos", "rot")):
                continue
            s = 1e3
            print(f"  {key}: bias {v['bias'] * s:+6.2f}  band {v['band'] * s:5.2f}  "
                  f"off-axis +{v['plus']['err_off_axis'] * s:5.2f} -{v['minus']['err_off_axis'] * s:5.2f}  "
                  f"drift {max(np.abs(v['plus']['q_drift_in_hold']).max(), np.abs(v['minus']['q_drift_in_hold']).max()) * 1e3:5.2f}")
        if "q_drift_osc_phase" in r:
            d = r["q_drift_osc_phase"]
            print(f"  joint drift over the OSC phase [mrad]: {np.array2string(d * 1e3, precision=1)} (max J{np.abs(d).argmax() + 1})")


# ---------------------------------------------------------------- prediction
def predict(arm: str, bases: dict, channels: list[str]) -> tuple[list[dict], dict, dict]:
    b = SimOSCRunnerBackend(arm, osc_cfg(arm), OSCConfig(**current_ocfg()))
    r = CartRunner(b, arm, limits={k: 1e9 for k in ("pos_err", "rot_err", "tcp_speed", "dq_ratio", "q_drift")})
    anchors: dict = {}
    run(r, bases, channels, anchors)
    b.stop()
    return r.rows, anchors, b.cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--arm", choices=list(ARMS), default="right")
    ap.add_argument("--bases", nargs="*", default=list(CART_BASES), choices=list(CART_BASES))
    ap.add_argument("--channels", nargs="*", default=["pos", "rot"], choices=["pos", "rot"])
    ap.add_argument("--check-only", action="store_true", help="checks + sim prediction, no run")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "logs")
    args = ap.parse_args()

    print(f"[checks] {args.arm} arm, other arm assumed at home, {OSC_CONFIG_VERSION}")
    bases = base_poses(args.arm, args.bases)
    if not bases:
        sys.exit("no valid base poses")

    print("[prediction] RCS OSC on the joint-fit plant (sim)")
    t = time.time()
    p_rows, p_anchors, _ = predict(args.arm, bases, args.channels)
    peaks = prediction_peaks(p_rows)
    limits = limits_from_prediction(peaks)
    chk = Checker(args.arm)
    clear = min(chk.clearance(r["q"])[0] for r in p_rows[::4])
    lim_ok, lim_msg = chk.limits_ok(*[r["q"] for r in p_rows])
    chk.close()
    pred = analyze(p_rows, p_anchors, bases)
    print(f"  {time.time() - t:.0f} s; peaks {({k: round(v, 4) for k, v in peaks.items()})}")
    print(f"  watchdog limits {({k: round(v, 4) for k, v in limits.items()})}")
    print(f"  predicted joint path: min clearance {clear * 100:.1f} cm, limits {'ok' if lim_ok else lim_msg}")
    print_result(pred, "prediction (sim, joint-fit plant)")
    if clear < MIN_CLEARANCE_M or not lim_ok:
        sys.exit("predicted path violates the clearance / joint-limit margins: not running")
    if args.check_only:
        return

    if args.backend == "real":
        print(f"\nREAL ROBOT: {args.arm} arm, OSC hold at {list(bases)}, channels {args.channels}, "
              f"~{duration_s(len(bases), args.channels) / 60:.1f} min.")
        print("The other arm must be at home, the workspace clear, the stop button in hand.")
        if input("Type 'go' to start: ").strip() != "go":
            sys.exit("aborted")
        backend = RealOSCBackend(args.arm)
    else:
        backend = SimOSCRunnerBackend(args.arm, osc_cfg(args.arm), OSCConfig(**current_ocfg()))

    runner, err, anchors = CartRunner(backend, args.arm, limits), None, {}
    try:
        run(runner, bases, args.channels, anchors)
    except BaseException as e:  # noqa: BLE001 - always stop the controller and save the log
        err = f"{type(e).__name__}: {e}"
        print(f"\n!! stopped: {err}")
    finally:
        try:
            backend.stop()
        except Exception as e:  # noqa: BLE001
            err = f"{err}; stop: {type(e).__name__}: {e}"
            print(f"!! while stopping the controller: {e}")
    rows = runner.rows
    if err and args.backend == "real":
        print("If the robot is in a reflex/error state, clear it (Desk or automatic error recovery), then home_arm.py.")

    result = analyze(rows, anchors, bases)
    tag = f"{time.strftime('%Y%m%d-%H%M%S')}_{args.backend}_{args.arm}"
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {**run_metadata(args.arm, args.backend, controller="osc"), "backend_cfg": backend.cfg, "error": err}
    protocol = {"amp": AMP, "joint_settle_s": JOINT_SETTLE_S, "anchor_s": ANCHOR_S, "settle_s": SETTLE_S,
                "ramp_in_s": RAMP_IN_S, "hold_s": HOLD_S, "stat_last_s": STAT_LAST_S, "channels": args.channels}
    save_log(args.out / f"osc_hold_{tag}", rows, meta,
             {"protocol": protocol, "bases": bases, "anchors": anchors, "watchdog_limits": limits,
              "predicted_peaks": peaks, "predicted_min_clearance_m": clear, "result": result, "prediction": pred})
    print(f"\nlog: {args.out / f'osc_hold_{tag}'}.npz / _meta.json")
    if rows:
        tw = np.diff([r["t_wall"] for r in rows])
        sr = np.array([r["success_rate"] for r in rows])
        print(f"step period: mean {tw.mean() * 1e3:.1f} ms, std {tw.std() * 1e3:.2f} ms, max {tw.max() * 1e3:.1f} ms;"
              f" control success rate min {sr.min():.3f} mean {sr.mean():.4f}")
    print_result(result, f"{args.backend} result")


if __name__ == "__main__":
    main()
