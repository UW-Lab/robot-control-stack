"""Backend-agnostic trajectory suite (§3 of the matching plan) and its replay (§4/§5).

A trajectory is a plain file: suite/<arm>/<name>.npz with
  t         (N,)    seconds from the trajectory start, = k * DT
  q_target  (N, 7)  absolute joint targets, streamed one per 50 ms tick
  q0        (7,)    start pose (= q_target[0]); the runner ramps home -> q0 before and back after
  info      json    family, joint, parameters, split (train/test)
suite/<arm>/manifest.json lists every trajectory with its sim validation and per-trajectory watchdog
limits. Any backend replays a file with run_trajectory(runner, traj) -> rows.

Families (joint space, frozen config jsc-20hz-v1):
  step   per joint, +-0.05/0.2/0.5 rad from home, other joints held (2 s per level)
  chirp  per joint, exponential sweep 0.1 -> 3 Hz over 40 s, amplitude min(0.1 rad, 0.4 rad/s / 2 pi f)
  ramp   per joint, triangle waves at 0.02 / 0.05 / 0.1 rad/s over +-0.1 rad (friction, reversals)
  multi  smooth multi-joint: sums of sines (0.1-0.8 Hz) and min-jerk point-to-point moves
Cartesian set (cart_*.npz, flange pose targets in the base frame, for the later OSC config): per-axis
steps (+-1, 3 cm) and sines (2 cm at 0.25 / 1 Hz) at three configurations. Validated via IK for
reachability and clearance; NOT run under jsc-20hz-v1.

Split: steps at 0.2 rad and half of the multi-joint trajectories are held out (test), ~26 %.

Validation per trajectory (build): joint limits with margin and sim clearance along the whole path,
then a sim replay with the REAL Kp/Kd through run_trajectory (the sim applies each target as a step
with no 50 ms ramp, so it over-predicts speeds: conservative). From it: peak |dq|, peak tracking
error, peak PD torque vs the torque limits. Watchdog limits = 1.5 x sim peaks, floored at the global
defaults and capped at half the FR3 velocity limits.

Usage:
  python suite.py build [--arm right]                    # generate + validate, writes suite/<arm>/
  python suite.py list  [--arm right]
  python suite.py run --backend sim|real [--arm right] [--only step_j1_a0.05 ...] [--family step] [--split train]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rcs
from backends import Abort, Checker, RealBackend, Runner, SimBackend, save_log
from config import dq_limit_ratio, ARMS, DT, FREQ, HERE, MAX_DQ, MAX_TRACK_ERR, MIRROR, REAL, START_TOL, q_home, run_metadata
from sim_env import SimMatchConfig

SUITE_DIR = HERE / "suite"
SUITE_VERSION = "suite-v1.3"  # v1.3: J6 large step 0.25 rad; v1.1: wrist large steps 0.35 rad, split "extrap"; v1.2: position-dependent FR3 velocity-limit check, large steps re-centered, fitted sim for validation
FR3_VEL_LIMIT = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])  # rad/s, FR3 datasheet
PRE_S, POST_S = 1.0, 2.0  # holds at q0 before and after the content of every trajectory


# ---------------------------------------------------------------- generators (right arm offsets)
def _hold(q: np.ndarray, seconds: float) -> np.ndarray:
    return np.repeat(q[None], int(round(seconds * FREQ)), axis=0)


def _wrap(q0: np.ndarray, content: np.ndarray) -> np.ndarray:
    return np.concatenate([_hold(q0, PRE_S), content, _hold(q0, POST_S)])


def _taper(n: int, ramp_s: float = 2.0) -> np.ndarray:
    w = np.ones(n)
    k = int(ramp_s * FREQ)
    win = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
    w[:k], w[-k:] = win, win[::-1]
    return w


def gen_step(q0, j, a, lo=None, hi=None):
    """Steps of +-a about q0, or about q0 shifted along joint j when +-a would leave [lo, hi]."""
    e = np.eye(7)[j]
    c = q0.copy()
    if lo is not None:
        c[j] = np.clip(q0[j], lo[j] + a + 0.01, hi[j] - a - 0.01)
    levels = [a, 0.0, -a, 0.0]
    content = np.concatenate([_hold(c + lv * e, 2.0) for lv in levels])
    return _wrap(c, content), {"family": "step", "joint": j + 1, "amplitude_rad": a, "level_s": 2.0,
                               "center_shift_rad": float(c[j] - q0[j])}


def gen_chirp(q0, j, f0=0.1, f1=3.0, T=40.0, amax=0.1, vmax=0.4):
    t = np.arange(int(T * FREQ)) * DT
    k = f1 / f0
    f = f0 * k ** (t / T)
    phase = 2 * np.pi * f0 * T / np.log(k) * (k ** (t / T) - 1)
    amp = np.minimum(amax, vmax / (2 * np.pi * f))
    x = amp * np.sin(phase) * _taper(len(t))
    content = q0 + np.outer(x, np.eye(7)[j])
    return _wrap(q0, content), {"family": "chirp", "joint": j + 1, "f0_hz": f0, "f1_hz": f1, "duration_s": T,
                                "amp_max_rad": amax, "vel_amp_max_rad_s": vmax, "sweep": "exponential"}


def gen_ramp(q0, j, a=0.1, speeds=(0.02, 0.05, 0.1), cycles=(1, 2, 2)):
    xs = [0.0]
    for v, c in zip(speeds, cycles):
        step = v * DT
        for _ in range(c):
            for target in (a, -a, 0.0):
                n = int(round(abs(target - xs[-1]) / step))
                xs.extend(np.linspace(xs[-1], target, n + 1)[1:])
            xs.extend([0.0] * int(0.5 * FREQ))  # short rest between speeds/cycles
    x = np.array(xs)
    return _wrap(q0, q0 + np.outer(x, np.eye(7)[j])), {"family": "ramp", "joint": j + 1, "amplitude_rad": a,
                                                       "speeds_rad_s": list(speeds), "cycles": list(cycles)}


AMP_MULTI = np.array([0.25, 0.2, 0.25, 0.25, 0.3, 0.3, 0.4])


def gen_multi_sines(q0, seed, T=20.0, vmax=0.4):
    rng = np.random.default_rng(seed)
    t = np.arange(int(T * FREQ)) * DT
    x = np.zeros((len(t), 7))
    for j in range(7):
        f = rng.uniform(0.1, 0.8, 3)
        ph = rng.uniform(0, 2 * np.pi, 3)
        w = rng.uniform(0.5, 1.0, 3)
        xj = (w[:, None] * np.sin(2 * np.pi * f[:, None] * t + ph[:, None])).sum(0)
        xj -= xj[0]
        vj = np.abs(np.gradient(xj, DT)).max()
        xj *= min(AMP_MULTI[j] / np.abs(xj).max(), vmax / vj)
        x[:, j] = xj
    x *= _taper(len(t))[:, None]
    return _wrap(q0, q0 + x), {"family": "multi", "kind": "sines", "seed": seed, "duration_s": T, "vel_max_rad_s": vmax}


def _minjerk(x0, x1, n):
    s = np.linspace(0, 1, n + 1)[1:]
    return x0 + (x1 - x0) * (10 * s**3 - 15 * s**4 + 6 * s**5)[:, None]


def gen_multi_p2p(q0, seed, n_moves=6, vmax=0.4):
    rng = np.random.default_rng(seed)
    pts = [np.zeros(7)] + [rng.uniform(-1, 1, 7) * AMP_MULTI for _ in range(n_moves - 1)] + [np.zeros(7)]
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        dur = max(1.2, 1.875 * np.abs(b - a).max() / vmax)  # min-jerk peak speed = 1.875 * dx / T
        segs.append(_minjerk(a, b, int(np.ceil(dur * FREQ))))
        segs.append(np.repeat(b[None], int(rng.uniform(0.4, 1.0) * FREQ), axis=0))
    x = np.concatenate(segs)
    return _wrap(q0, q0 + x), {"family": "multi", "kind": "p2p_minjerk", "seed": seed, "n_moves": n_moves,
                               "vel_max_rad_s": vmax}


def joint_suite(arm: str, lo: np.ndarray, hi: np.ndarray) -> dict[str, tuple[np.ndarray, dict]]:
    sign = np.ones(7) if arm == "right" else MIRROR
    q0 = q_home(arm)
    out = {}

    def add(name, qt, info, split="train"):
        info.update({"split": split, "arm": arm, "q0": qt[0].tolist()})
        out[name] = (qt, info)

    for j in range(7):
        # large steps (aggressive tier) are an extrapolation check, never fitted. Wrist joints get
        # 0.35 rad: at 0.5 rad they would reach 3.7-3.9 rad/s, past their 0.8 x FR3-limit watchdog cap.
        # J6 0.25 rad (suite-v1.3): at 0.35 rad the real J6 hit the torque limit and moved ~1.5x faster than
        # the sim predicted (3.59 vs 2.43 rad/s, tripping the watchdog at 1.0 of the position-dependent limit).
        for a in (0.05, 0.2, 0.5 if j < 4 else (0.25 if j == 5 else 0.35)):
            qt, info = gen_step(q0, j, a, lo, hi)
            add(f"step_j{j + 1}_a{a}", qt, info, {0.05: "train", 0.2: "test"}.get(a, "extrap"))
    for j in range(7):
        qt, info = gen_chirp(q0, j)
        add(f"chirp_j{j + 1}", qt, info)
    for j in range(7):
        qt, info = gen_ramp(q0, j)
        add(f"ramp_j{j + 1}", qt, info)
    for i, seed in enumerate((11, 12, 13, 14)):
        qt, info = gen_multi_sines(np.zeros(7), seed)
        add(f"multi_sines_{seed}", q0 + sign * qt, info, "test" if i % 2 else "train")
    for i, seed in enumerate((21, 22, 23, 24)):
        qt, info = gen_multi_p2p(np.zeros(7), seed)
        add(f"multi_p2p_{seed}", q0 + sign * qt, info, "test" if i % 2 else "train")
    return out


# ---------------------------------------------------------------- Cartesian set (for the OSC config)
CART_BASES = {"home": [0, 0, 0, 0, 0, 0, 0], "fwd": [0, 0.25, 0, 0.3, 0, 0, 0], "side": [-0.3, 0, 0.2, 0, 0, 0, 0]}


def cartesian_suite(arm: str) -> dict[str, tuple[np.ndarray, np.ndarray, dict]]:
    """name -> (T_targets (N,4,4) flange in base, q_ik (N,7), info)."""
    sign = np.ones(7) if arm == "right" else MIRROR
    fr3 = rcs.ROBOTS[rcs.common.RobotType.FR3]
    pin = rcs.common.Pin(fr3.mjcf_model_path, fr3.attachment_site, joint_limits=fr3.joint_limits)
    out = {}
    for bname, off in CART_BASES.items():
        qb = q_home(arm) + sign * np.asarray(off, dtype=float)
        T0 = np.asarray(pin.forward(qb).pose_matrix())
        for ax, axname in enumerate("xyz"):
            e = np.eye(3)[ax]
            offs = []
            for a in (0.01, 0.03):  # steps
                offs += [np.full(int(2 * FREQ), lv) for lv in (a, 0.0, -a, 0.0)]
            steps = np.concatenate(offs)
            t = np.arange(int(10 * FREQ)) * DT
            sines = np.concatenate([0.02 * np.sin(2 * np.pi * f * t) * _taper(len(t), 1.0) for f in (0.25, 1.0)])
            for kind, x in (("steps", steps), ("sines", sines)):
                x = np.concatenate([np.zeros(int(PRE_S * FREQ)), x, np.zeros(int(POST_S * FREQ))])
                Ts = np.repeat(T0[None], len(x), axis=0)
                Ts[:, :3, 3] += x[:, None] * e
                qs, q = [], qb
                for T in Ts:
                    q = pin.inverse(rcs.common.Pose(T), q)
                    if q is None:
                        break
                    qs.append(np.asarray(q))
                info = {"family": "cartesian", "kind": kind, "axis": axname, "base": bname, "frame": "flange F in base O",
                        "requires": "OSC config (not jsc-20hz-v1)", "arm": arm, "q_base": qb.tolist(),
                        "ik_ok": len(qs) == len(Ts), "split": "train"}
                out[f"cart_{bname}_{axname}_{kind}"] = (Ts, np.array(qs), info)
    return out


# ---------------------------------------------------------------- replay
def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "info"}
    d["info"] = json.loads(str(z["info"]))
    d["name"] = path.stem
    return d


def run_trajectory(r: Runner, traj: dict):
    """Transfer home -> q0 (ramped), stream q_target at 20 Hz, transfer back home. Phases:
    '<name>/to_q0', '<name>/traj' (the data), '<name>/to_home'."""
    name, qt = traj["name"], traj["q_target"]
    r.ramp(q_home(r.arm), qt[0], f"{name}/to_q0")
    for q in qt:
        r.tick(q, f"{name}/traj")
    r.ramp(qt[-1], q_home(r.arm), f"{name}/to_home")


def validation_cfg(arm: str) -> SimMatchConfig:
    """The fitted (matched) sim when a fit exists, else the real gains only."""
    f = HERE / "reports" / f"fit_{arm}.json"
    if f.exists():
        fit = json.loads(f.read_text())
        return SimMatchConfig(**fit["fixed"], **fit["params"])
    return SimMatchConfig(kp=REAL["kp"], kv=REAL["kd"])


def sim_validate(arm: str, qt: np.ndarray, name: str) -> dict:
    backend = SimBackend(arm, validation_cfg(arm))
    r = Runner(backend, arm, max_dq=1e9, max_track_err=1e9)
    try:
        r.begin_at_home(START_TOL)
        run_trajectory(r, {"name": name, "q_target": qt})
    finally:
        backend.stop()
    q_all = np.array([x["q"] for x in r.rows])
    dq_all = np.array([x["dq"] for x in r.rows])
    rows = [x for x in r.rows if x["phase"].endswith("/traj")]
    q = np.array([x["q"] for x in rows])
    err = np.abs(q - qt)
    dq = np.abs(np.array([x["dq"] for x in rows]))
    tau = np.abs(np.array([x["tau_J_d"] for x in rows]))
    return {"sim_peak_dq": dq.max(0), "sim_peak_track_err": err.max(0), "sim_peak_pd_torque": tau.max(0),
            "sim_rmse": np.sqrt((err**2).mean(0)),
            # fraction of the position-dependent FR3 velocity limit, whole run incl. transfers
            "sim_peak_dq_limit_ratio": dq_limit_ratio(q_all, dq_all).max(0)}


AGGRESSIVE_FRACTION = 0.5  # sim peak speed above this fraction of the FR3 limit -> "aggressive"
# sim peak speed above this fraction of the position-dependent FR3 limit -> unsafe (the robot raises
# joint_velocity_violation at 1.0; the real arm ran up to ~10 % faster than the sim predicted)
DQ_LIMIT_FRACTION = 0.7


def watchdog_limits(v: dict, force_aggressive: bool = False) -> tuple[dict, bool]:
    """Per-joint limits: 1.5 x the sim peaks, floored at the global defaults. A trajectory is
    aggressive if its sim peak speed exceeds AGGRESSIVE_FRACTION of a joint's FR3 limit; its speed
    limit is then capped at 0.8 x the FR3 limit, otherwise at AGGRESSIVE_FRACTION x the limit."""
    peak = np.asarray(v["sim_peak_dq"])
    aggressive = force_aggressive or bool(np.any(peak > AGGRESSIVE_FRACTION * FR3_VEL_LIMIT))
    cap = (0.8 if aggressive else AGGRESSIVE_FRACTION) * FR3_VEL_LIMIT
    max_dq = np.minimum(np.maximum(MAX_DQ, 1.5 * peak), cap)
    max_err = np.maximum(MAX_TRACK_ERR, 1.5 * np.asarray(v["sim_peak_track_err"]))
    return {"max_dq": max_dq.round(3).tolist(), "max_track_err": max_err.round(3).tolist()}, aggressive


def vel_safe_step(arm: str, qt: np.ndarray, info: dict, chk, name: str, step: float = 0.05, max_shift: float = 0.6):
    """Shift a large step's center away from the nearer end stop until the sim-predicted speed stays
    within DQ_LIMIT_FRACTION of the position-dependent FR3 velocity limit."""
    j, a = info["joint"] - 1, info["amplitude_rad"]
    mid = 0.5 * (chk.lo[j] + chk.hi[j])
    c0 = qt[0].copy()
    direction = np.sign(mid - c0[j]) or 1.0
    for shift in np.arange(0.0, max_shift + 1e-9, step):
        q0 = c0.copy()
        q0[j] += direction * shift
        qt2, info2 = gen_step(q0, j, a, chk.lo, chk.hi)
        info2.update({k: info[k] for k in ("split", "arm")}, q0=qt2[0].tolist())
        info2["center_shift_rad"] = float(qt2[0][j] - q_home(arm)[j])
        r = sim_validate(arm, qt2, name)["sim_peak_dq_limit_ratio"][j]
        if r <= DQ_LIMIT_FRACTION:
            if shift > 0:
                print(f"       {name}: center moved {direction * shift:+.2f} rad (to {qt2[0][j]:+.3f}) for the velocity limit, ratio {r:.2f}")
            return qt2, info2
    return qt, info


def build(arm: str):
    out_dir = SUITE_DIR / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    chk = Checker(arm)
    torque_limit = np.asarray(REAL["torque_limit"])
    manifest = {"suite_version": SUITE_VERSION, "arm": arm, "dt": DT, "built": time.strftime("%Y-%m-%d %H:%M"),
                "trajectories": {}, "cartesian": {}}
    for name, (qt, info) in joint_suite(arm, chk.lo, chk.hi).items():
        if info["split"] == "extrap" and info["family"] == "step":
            qt, info = vel_safe_step(arm, qt, info, chk, name)
        ok, msg = chk.limits_ok(*qt)
        idx = np.unique(np.r_[np.arange(0, len(qt), 4), len(qt) - 1])
        path_ok, pmsg = chk.path_ok(q_home(arm), qt[0])
        clear = min(chk.clearance(qt[i])[0] for i in idx)
        v = sim_validate(arm, qt, name) if ok else {}
        flags = []
        if not ok:
            flags.append(msg)
        if not path_ok:
            flags.append(f"transfer from home: {pmsg}")
        if clear < 0.05:
            flags.append(f"clearance {clear * 100:.1f} cm")
        if v and np.any(v["sim_peak_pd_torque"] > torque_limit):
            js = (np.where(v["sim_peak_pd_torque"] > torque_limit)[0] + 1).tolist()
            flags.append(f"PD torque saturates on joints {js} (sim)")
        if v and np.any(v["sim_peak_dq_limit_ratio"] > DQ_LIMIT_FRACTION):
            js = (np.where(v["sim_peak_dq_limit_ratio"] > DQ_LIMIT_FRACTION)[0] + 1).tolist()
            flags.append(f"speed {v['sim_peak_dq_limit_ratio'].max():.2f} of the position-dependent FR3 limit on joints {js} (sim)")
        safe = ok and path_ok and clear >= 0.05 and not (v and np.any(v["sim_peak_dq_limit_ratio"] > DQ_LIMIT_FRACTION))
        wd, aggressive = watchdog_limits(v, info["split"] == "extrap") if v else (None, False)
        if aggressive:
            flags.append("aggressive (large step / sim peak speed > 50 % of the FR3 limit): needs --allow-aggressive")
        entry = {"file": f"{name}.npz", "duration_s": len(qt) * DT, "info": info, "safe": safe, "aggressive": aggressive,
                 "flags": flags, "min_clearance_m": float(clear),
                 **({**{k: val.tolist() for k, val in v.items()}, "watchdog": wd} if v else {})}
        manifest["trajectories"][name] = entry
        np.savez(out_dir / f"{name}.npz", t=np.arange(len(qt)) * DT, q_target=qt, q0=qt[0], info=json.dumps(info))
        print(f"  {'OK  ' if safe and not flags else ('FLAG' if safe else 'FAIL')} {name:18s} {len(qt) * DT:5.1f} s"
              f"  clear {clear * 100:4.1f} cm  sim peak |dq| {v['sim_peak_dq'].max() if v else float('nan'):.2f}"
              f"  err {v['sim_peak_track_err'].max() if v else float('nan'):.3f}  {'; '.join(flags)}")
    for name, (Ts, qs, info) in cartesian_suite(arm).items():
        ok = info["ik_ok"] and chk.limits_ok(*qs)[0]
        clear = min(chk.clearance(qs[i])[0] for i in range(0, len(qs), 4)) if len(qs) else 0.0
        info["safe_ik"] = bool(ok and clear >= 0.05)
        manifest["cartesian"][name] = {"file": f"{name}.npz", "duration_s": len(Ts) * DT, "info": info,
                                       "min_clearance_m": float(clear)}
        np.savez(out_dir / f"{name}.npz", t=np.arange(len(Ts)) * DT, T_target=Ts, q_ik=qs, info=json.dumps(info))
        print(f"  {'OK  ' if info['safe_ik'] else 'FAIL'} {name:22s} {len(Ts) * DT:5.1f} s  clear {clear * 100:4.1f} cm  (OSC, not run in jsc-20hz-v1)")
    chk.close()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    tr = manifest["trajectories"]
    tot = sum(e["duration_s"] for e in tr.values())
    test = sum(e["duration_s"] for e in tr.values() if e["info"]["split"] == "test")
    n_test = sum(e["info"]["split"] == "test" for e in tr.values())
    n_aggr = sum(e["aggressive"] for e in tr.values())
    agg_t = sum(e["duration_s"] for e in tr.values() if e["aggressive"])
    print(f"\n{len(tr)} joint trajectories, {tot / 60:.1f} min of content; test split {n_test}/{len(tr)} trajectories "
          f"({n_test / len(tr) * 100:.0f} %), {test / tot * 100:.0f} % of time; "
          f"{sum(not e['safe'] for e in tr.values())} unsafe, {n_aggr} aggressive ({agg_t / 60:.1f} min); "
          f"{len(manifest['cartesian'])} Cartesian trajectories")
    print(f"written to {out_dir}")


def cmd_list(arm: str):
    m = json.loads((SUITE_DIR / arm / "manifest.json").read_text())
    for name, e in m["trajectories"].items():
        print(f"{name:20s} {e['info']['split']:5s} {e['duration_s']:5.1f} s  safe={e['safe']}  aggressive={e['aggressive']}  {'; '.join(e['flags'])}")


RECOVERABLE = ("communication_constraints_violation",)  # reflexes from a late 1 kHz loop, not from the motion
MAX_RECOVERIES = 5


def completed_runs(out_dir: Path, manifest: dict) -> set[tuple[str, int]]:
    """(trajectory, rep) pairs that already have a complete log."""
    done = set()
    for f in out_dir.glob("*_meta.json"):
        d = json.loads(f.read_text())
        meta = d["meta"]
        n, rep = meta.get("trajectory"), meta.get("rep")
        if n not in manifest:
            continue
        if "complete" in meta:
            ok = meta["complete"]
        else:  # logs from before the flag existed
            z = np.load(str(f).replace("_meta.json", ".npz"))
            ok = sum(p.endswith("/traj") for p in z["phase"]) == round(manifest[n]["duration_s"] / DT)
        if ok:
            done.add((n, rep))
    return done


def recover_to_home(backend, arm: str, chk: Checker) -> None:
    """Clear a recoverable reflex, check the straight path back to home in sim, ramp home."""
    backend.recover()
    q = backend.read()["q"]
    ok, msg = chk.path_ok(q, q_home(arm))
    if not ok:
        raise Abort(f"recovery: unsafe path back to home ({msg}); bring the arm home by hand")
    r = Runner(backend, arm)
    r.begin_at_home(start_tol=np.abs(q - q_home(arm)).max() + 1e-3)


def cmd_run(args):
    m = json.loads((SUITE_DIR / args.arm / "manifest.json").read_text())
    names = [n for n, e in m["trajectories"].items()
             if (not args.only or n in args.only) and (not args.family or e["info"]["family"] in args.family)
             and (not args.split or e["info"]["split"] == args.split)]
    unsafe = [n for n in names if not m["trajectories"][n]["safe"]]
    if unsafe:
        sys.exit(f"refusing unsafe trajectories: {unsafe}")
    aggressive = [n for n in names if m["trajectories"][n]["aggressive"]]
    if aggressive and not args.allow_aggressive:
        names = [n for n in names if n not in aggressive]
        print(f"skipping aggressive trajectories (use --allow-aggressive): {aggressive}")
    out_dir = args.out / f"{args.backend}_{args.arm}"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(rep, n) for rep in range(args.reps) for n in names]
    if args.resume:
        done = completed_runs(out_dir, m["trajectories"])
        todo = [(rep, n) for rep, n in todo if (n, rep) not in done]
        print(f"resume: {len(done)} complete logs found, {len(todo)} runs left")
    if not todo:
        print("nothing to do")
        return
    total = sum(m["trajectories"][n]["duration_s"] for _, n in todo)
    print(f"{len(todo)} runs, ~{total / 60:.1f} min of content (+ transfers)")
    flagged = sorted({n for _, n in todo if m["trajectories"][n]["flags"]})
    if flagged:
        print(f"flagged (allowed, check after): {flagged}")
    if args.backend == "real":
        print("REAL ROBOT: the other arm at home, workspace clear, stop button in hand.")
        if input("Type 'go' to start: ").strip() != "go":
            sys.exit("aborted")
    backend = RealBackend(args.arm) if args.backend == "real" else SimBackend(args.arm)
    chk = Checker(args.arm) if args.backend == "real" else None
    err, recoveries = None, 0
    try:
        Runner(backend, args.arm).begin_at_home(START_TOL)
        i = 0
        retried = set()
        while i < len(todo):
            rep, n = todo[i]
            e = m["trajectories"][n]
            traj = load(SUITE_DIR / args.arm / e["file"])
            # the watchdog protects the hardware; sim runs (e.g. the stiff default sim) only log
            limits = e["watchdog"] if args.backend == "real" else {"max_dq": np.inf, "max_track_err": np.inf}
            r = Runner(backend, args.arm, **limits)
            print(f"  [{i + 1}/{len(todo)}] rep {rep}  {n}")
            t_start = time.strftime("%Y%m%d-%H%M%S") + f"{time.time() % 1:.3f}"[1:]
            run_err = None
            try:
                run_trajectory(r, traj)
            except BaseException as ex:  # noqa: BLE001
                run_err = ex
            n_traj = sum(x["phase"].endswith("/traj") for x in r.rows)
            meta = {**run_metadata(args.arm, args.backend), "backend_cfg": backend.cfg, "suite_version": m["suite_version"],
                    "trajectory": n, "rep": rep, "watchdog": limits,
                    "complete": run_err is None and n_traj == len(traj["q_target"]),
                    "error": None if run_err is None else f"{type(run_err).__name__}: {run_err}"}
            save_log(out_dir / f"{n}_{t_start}_rep{rep}", r.rows, meta, {"info": traj["info"]})
            if run_err is None:
                i += 1
                continue
            msg = str(run_err)
            recoverable = args.backend == "real" and any(k in msg for k in RECOVERABLE)
            if not recoverable or recoveries >= MAX_RECOVERIES:
                raise run_err
            recoveries += 1
            print(f"  !! {msg.splitlines()[0]}\n  -> recovery {recoveries}/{MAX_RECOVERIES}: clearing the reflex, back to home")
            recover_to_home(backend, args.arm, chk)
            if (rep, n) in retried:
                print(f"  {n} rep {rep} failed twice, skipping it")
                i += 1
            retried.add((rep, n))
    except BaseException as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"
        print(f"\n!! stopped: {err}")
    finally:
        try:
            backend.stop()
        except Exception as ex:  # noqa: BLE001
            print(f"!! while stopping the controller: {ex}")
        if chk is not None:
            chk.close()
    print(f"recoveries: {recoveries}")
    if err and args.backend == "real":
        print("If the robot is in a reflex/error state, clear it in Desk, then run home_arm.py; "
              "rerun with --resume to continue where it stopped.")
    print(f"logs in {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("build", "list", "run"):
        p = sub.add_parser(c)
        p.add_argument("--arm", choices=list(ARMS), default="right")
        if c == "run":
            p.add_argument("--backend", choices=["sim", "real"], default="sim")
            p.add_argument("--only", nargs="*")
            p.add_argument("--family", nargs="*")
            p.add_argument("--split", choices=["train", "test"])
            p.add_argument("--reps", type=int, default=1)
            p.add_argument("--allow-aggressive", action="store_true")
            p.add_argument("--resume", action="store_true", help="skip (trajectory, rep) pairs with a complete log")
            p.add_argument("--out", type=Path, default=HERE / "logs" / "suite")
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.arm)
    elif args.cmd == "list":
        cmd_list(args.arm)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
