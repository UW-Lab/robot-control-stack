"""Moving OSC suite `osc-suite-v1` on one FR3 arm (osc_sysid_plan.md §2.4): the data for the OSC
sysid (§5, FrankaTwin-style) and for scoring the MuJoCo / Isaac ports.

At each base pose (the Cartesian suite's home / fwd / side), every trajectory runs from a fresh,
repeatable start state:
    joint controller: ramp to q_base, settle 1 s  ->  RCS OSC started at the measured flange pose T0
    (the anchor), hold 1 s  ->  stream T0 (+) offset(t) at 20 Hz  ->  (next trajectory)
so nullspace drift never accumulates across trajectories, and every trajectory has a clean q_init.
Offsets are in the base frame, at the flange: dp added to the position, rotation exp(dr) applied
on the left (about base axes), as in the OSC hold.

Families (per base; trans = position, rot = orientation; axes x, y, z):
  steps_s   levels +a, 0, -a, 0, 2 s each;  a = 1 cm | 0.05 rad                     train
  steps_l   same with a = 3 cm | 0.10 rad                                            held out
  sines     2 cm | 0.05 rad at 0.25 Hz, then 1 Hz, 10 s each, tapered              train
  chirp     per channel, 3 axes at 120 deg phase, 0.1 -> 0.7 Hz exponential over 30 s,
            amplitude min(2 cm, 0.06 m/s / 2 pi f) | min(0.08 rad, 0.3 rad/s / 2 pi f)  train
  multi     6 channels at once, 3 tones each (18 distinct frequencies 0.11-1.43 Hz,
            fixed random phases), 40 s tapered, peak <= 2 cm | 0.06 rad per channel    held out
Each trajectory gets PRE_S / POST_S of hold at T0 around its content (as the joint suite).

Safety, as osc_hold.py: base poses + paths sim-checked; the whole run is first predicted in sim (each base
in its own process; the real run does the same sequence per base, from home); every trajectory gets its
own watchdog limits = 1.5 x its predicted peaks (floors / caps in osc_runner.py); the predicted joint
path must keep the clearance and limit margins, and the predicted peak TCP speed must stay <= 0.15 m/s
and joint speed <= 25 % of the FR3 limit, or the trajectory is dropped. Start at home, the other arm at
home; controller stopped and the log saved on any exit. An aborted run resumes with --from <name>.

    python osc_suite.py --list [--arm right]                       # trajectory table
    python osc_suite.py --check-only [--arm right] [--bases home]  # checks + prediction only
    python osc_suite.py --backend real --arm right [--bases ...] [--families ...] [--from NAME]
"""

from __future__ import annotations

import argparse
import fnmatch
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from backends import Abort, Checker, save_log
from config import ARMS, DT, FREQ, MIN_CLEARANCE_M, OSC_CONFIG_VERSION, START_TOL, q_home, run_metadata
from osc import OSCConfig, current_ocfg, osc_cfg, quat2mat
from osc_hold import base_poses
from osc_runner import CartRunner, RealOSCBackend, SimOSCRunnerBackend, limits_from_prediction, prediction_peaks
from suite import CART_BASES, PRE_S, POST_S, _taper

SUITE_VERSION = "osc-suite-v1"
JOINT_SETTLE_S = 1.0
ANCHOR_S = 1.0
MAX_TCP_SPEED = 0.15  # [m/s] predicted peak, else the trajectory is dropped
MAX_DQ_RATIO = 0.25  # predicted peak joint speed / FR3 limit
# Safety gates (osc_sysid_plan.md §2.8). "default" = the suite's. "dynamic" = explicit opt-in (--gate dynamic),
# only for the FrankaTwin / taper families: drop a trajectory unless its prediction stays under max_*, then
# watchdog limits = 1.5 x its predicted peaks capped at `cap`. Clearance (5 cm) and the joint-limit margins
# are the same in both. Torque: predicted |tau_J_d| <= max_tau_frac of the 87 / 12 Nm clamp.
GATES = {
    "default": {"max_tcp_speed": MAX_TCP_SPEED, "max_dq_ratio": MAX_DQ_RATIO, "max_tau_frac": 1.0, "cap": None},
    "dynamic": {"max_tcp_speed": 0.60, "max_dq_ratio": 0.60, "max_tau_frac": 0.5,
                "cap": {"pos_err": 0.15, "rot_err": 0.60, "tcp_speed": 0.90, "dq_ratio": 0.85, "q_drift": 1.0}},
}
TAU_CLAMP = np.array([87.0] * 4 + [12.0] * 3)
FAMILIES = ("steps_s", "steps_l", "sines", "chirp", "multi")  # the default run (osc-suite-v1)
FT_FAMILIES = ("ft_chirp_low", "ft_chirp_high", "ft_multiband", "ft_taper", "ft_taper2")  # FrankaTwin's profiles (ft_profiles.py), opt-in
HELD_OUT = ("steps_l", "multi", "ft_chirp_high", "ft_multiband")
MULTI_FREQS = np.array([[0.11, 0.37, 0.83], [0.13, 0.43, 0.97], [0.17, 0.47, 1.07],
                        [0.19, 0.53, 1.19], [0.23, 0.59, 1.31], [0.29, 0.67, 1.43]])  # pos x,y,z, rot x,y,z


def _pad(x: np.ndarray) -> np.ndarray:
    """(N, 6) content -> with PRE_S / POST_S of zeros."""
    z = lambda s: np.zeros((int(round(s * FREQ)), x.shape[1]))  # noqa: E731
    return np.vstack([z(PRE_S), x, z(POST_S)])


def _steps(a: float) -> np.ndarray:
    return np.concatenate([np.full(int(2 * FREQ), lv) for lv in (a, 0.0, -a, 0.0)])


def _chirp(f0=0.1, f1=0.7, T=30.0):
    t = np.arange(int(T * FREQ)) * DT
    k = np.log(f1 / f0) / T
    phase = 2 * np.pi * f0 * (np.exp(k * t) - 1) / k
    return t, phase, f0 * np.exp(k * t)


def offsets() -> dict[str, tuple[np.ndarray, dict]]:
    """name (without base) -> ((N, 6) offsets [dp m, dr rad] in the base frame, info)."""
    out = {}
    for ci, ch in enumerate(("pos", "rot")):
        sl = slice(3 * ci, 3 * ci + 3)
        for ax, an in enumerate("xyz"):
            for fam, a in (("steps_s", (0.01, 0.05)[ci]), ("steps_l", (0.03, 0.10)[ci])):
                x = np.zeros((len(_steps(a)), 6))
                x[:, 3 * ci + ax] = _steps(a)
                out[f"{ch}_{an}_{fam}"] = (x, {"family": fam, "channel": ch, "axis": an, "amp": a})
            amp = (0.02, 0.05)[ci]
            t = np.arange(int(10 * FREQ)) * DT
            s = np.concatenate([amp * np.sin(2 * np.pi * f * t) * _taper(len(t), 1.0) for f in (0.25, 1.0)])
            x = np.zeros((len(s), 6))
            x[:, 3 * ci + ax] = s
            out[f"{ch}_{an}_sines"] = (x, {"family": "sines", "channel": ch, "axis": an, "amp": amp, "freqs_hz": [0.25, 1.0]})
        t, phase, f = _chirp()
        amax, vmax = (0.02, 0.06) if ch == "pos" else (0.08, 0.3)
        a = np.minimum(amax, vmax / (2 * np.pi * f)) * _taper(len(t), 2.0)
        x = np.zeros((len(t), 6))
        x[:, sl] = np.stack([a * np.sin(phase + k * 2 * np.pi / 3) for k in range(3)], 1)
        out[f"{ch}_chirp"] = (x, {"family": "chirp", "channel": ch, "f0_hz": 0.1, "f1_hz": 0.7, "duration_s": 30.0,
                                  "amax": amax, "vmax": vmax, "axis_phase_deg": [0, 120, 240]})
    rng = np.random.default_rng(20261214)
    t = np.arange(int(40 * FREQ)) * DT
    x = np.zeros((len(t), 6))
    peak = np.array([0.02] * 3 + [0.06] * 3)
    phases = rng.uniform(0, 2 * np.pi, MULTI_FREQS.shape)
    for c in range(6):
        s = np.sum([np.sin(2 * np.pi * f * t + p) / f for f, p in zip(MULTI_FREQS[c], phases[c])], 0)  # ~equal velocity per tone
        x[:, c] = s / np.abs(s).max() * peak[c] * _taper(len(t), 3.0)
    out["multi"] = (x, {"family": "multi", "freqs_hz": MULTI_FREQS.tolist(), "phases": phases.tolist(),
                        "peak": peak.tolist(), "duration_s": 40.0})
    from ft_profiles import all_ft

    out.update(all_ft())
    for k, (x, info) in out.items():
        out[k] = (_pad(x), {**info, "split": "test" if info["family"] in HELD_OUT else "train",
                            "pre_s": PRE_S, "post_s": POST_S})
    return out


def apply(T0: np.ndarray, d: np.ndarray) -> np.ndarray:
    T = T0.copy()
    T[:3, 3] += d[:3]
    th = np.linalg.norm(d[3:])
    if th > 0:
        T[:3, :3] = quat2mat(np.r_[np.cos(th / 2), np.sin(th / 2) * d[3:] / th]) @ T0[:3, :3]
    return T


def plan(bases: list[str], families: list[str], start: str | None = None, pattern: str = "*") -> list[tuple[str, str]]:
    """Ordered (base, trajectory) list; `start` = resume from this full name."""
    offs = offsets()
    seq = [(b, n) for b in bases for n in offs if offs[n][1]["family"] in families and fnmatch.fnmatch(f"{b}_{n}", pattern)]
    if start:
        names = [f"{b}_{n}" for b, n in seq]
        if start not in names:
            sys.exit(f"--from {start}: not in this plan")
        seq = seq[names.index(start):]
    return seq


# ---------------------------------------------------------------- one run (sim or real)
def run(r: CartRunner, bases: dict, seq: list[tuple[str, str]], limits: dict | None, record: dict,
        isolate: bool = False):
    """isolate (sim predictions only): every trajectory starts from a clean sim at the base pose (so an
    unstable one cannot contaminate the next), and one that aborts is recorded as failed."""
    offs = offsets()
    r.begin_at_home(START_TOL)
    home = q_home(r.arm)
    for b in dict.fromkeys(b for b, _ in seq):
        qb = bases[b]
        print(f"  [{b}] transfer")
        r.ramp(r.b.read()["q"], qb, f"{b}/transfer")
        for bb, n in seq:
            if bb != b:
                continue
            name = f"{b}_{n}"
            if isolate:
                r.b.reset(qb)  # predictions: every trajectory from a clean state (a dropped one never runs for real)
            for attempt in (0, 1):
                try:
                    r.ramp(r.b.read()["q"], qb, f"{name}/reset", None)
                    r.hold(qb, JOINT_SETTLE_S, f"{name}/joint_settle")
                    if limits is not None:
                        r.lim = {**r.lim, **limits[name]}
                    T0 = r.osc_begin()
                    record[name] = {"anchor": T0, "q_init": r.b.read()["q"].copy()}
                    r.pose_hold(T0, ANCHOR_S, f"{name}/anchor")
                    for d in offs[n][0]:
                        r.tick_pose(apply(T0, d), f"{name}/traj")
                    print(f"    {name} done", flush=True)
                    break
                except Abort as e:
                    if not isolate:
                        raise
                    r.b.reset(qb)
                    if name not in record and attempt == 0:
                        continue
                    record.setdefault(name, {"anchor": None, "q_init": qb.copy()})["failed"] = str(e)
                    break
        r.ramp(r.b.read()["q"], home, f"{b}/to_home")


def _predict_base(args) -> tuple[str, list[dict], dict]:
    arm, b, qb, names, ocfg = args
    be = SimOSCRunnerBackend(arm, osc_cfg(arm), OSCConfig(**ocfg) if ocfg else None)
    r = CartRunner(be, arm, limits={k: 1e9 for k in ("pos_err", "rot_err", "tcp_speed", "dq_ratio", "q_drift")})
    r.check_limits = False  # a margin violation drops the trajectory (limits_ok below), it does not end the base
    rec: dict = {}
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        run(r, {b: qb}, [(b, n) for n in names], None, rec, isolate=True)
    be.stop()
    return b, r.rows, rec


def predict(arm: str, bases: dict, seq: list[tuple[str, str]], ocfg: dict | None = None, gate: str = "default") -> tuple[dict, dict]:
    """Per trajectory: peaks, limits, clearance; each base simulated from home in its own process.
    ocfg: OSCConfig overrides (None = the current controller config, osc.current_ocfg())."""
    from osc import current_ocfg

    ocfg = ocfg if ocfg is not None else current_ocfg()
    jobs = [(arm, b, bases[b], [n for bb, n in seq if bb == b], ocfg) for b in dict.fromkeys(b for b, _ in seq)]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.map(_predict_base, jobs)
    chk = Checker(arm)
    out, rows_all = {}, {}
    for b, rows, rec in res:
        rows_all[b] = rows
        for n in [n for bb, n in seq if bb == b]:
            name = f"{b}_{n}"
            tr = [x for x in rows if x["phase"].startswith(f"{name}/")]
            osc = [x for x in tr if x["mode"] == "osc"]
            pk = prediction_peaks(osc)
            clear = min((chk.clearance(x["q"])[0] for x in tr[::2]), default=0.0)
            lim_ok, lim_msg = chk.limits_ok(*[x["q"] for x in tr])
            failed = rec[name].get("failed")
            G = GATES[gate]
            traj = [x for x in tr if x["phase"].endswith("/traj")] or tr
            tau_frac = float(max((np.abs(x["tau_J_d"]) / TAU_CLAMP).max() for x in traj)) if traj else 0.0
            ok = (not failed and clear >= MIN_CLEARANCE_M and lim_ok and pk["tcp_speed"] <= G["max_tcp_speed"]
                  and pk["dq_ratio"] <= G["max_dq_ratio"] and tau_frac <= G["max_tau_frac"])
            why = [] if ok else [m for m, bad in ((f"aborted in sim: {failed}", bool(failed)),(f"clearance {clear * 100:.1f} cm", clear < MIN_CLEARANCE_M),
                                                   (lim_msg, not lim_ok),
                                                   (f"TCP speed {pk['tcp_speed']:.3f}", pk["tcp_speed"] > G["max_tcp_speed"]),
                                                   (f"dq ratio {pk['dq_ratio']:.2f}", pk["dq_ratio"] > G["max_dq_ratio"]),
                                                   (f"torque {tau_frac:.2f} of clamp", tau_frac > G["max_tau_frac"])) if bad]
            out[name] = {"peaks": pk, "limits": limits_from_prediction(pk, G["cap"]), "min_clearance_m": clear, "ok": ok, "why": why,
                         "gate": gate, "tau_frac": tau_frac,
                         "q_init": rec[name]["q_init"]}
    chk.close()
    return out, rows_all


def duration_s(seq) -> float:
    offs = offsets()
    return sum(len(offs[n][0]) * DT + JOINT_SETTLE_S + ANCHOR_S + 2.0 for _, n in seq) + 8.0 * len({b for b, _ in seq})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--arm", choices=list(ARMS), default="right")
    from task_bases import names as task_base_names
    ap.add_argument("--bases", nargs="*", default=list(CART_BASES), choices=list(CART_BASES) + task_base_names(),
                    help="built-in bases and recorded task bases (task_bases.py)")
    ap.add_argument("--families", nargs="*", default=list(FAMILIES), choices=list(FAMILIES) + list(FT_FAMILIES))
    ap.add_argument("--only", default="*", help="glob on <base>_<name>, e.g. 'side_rot_*'")
    ap.add_argument("--from", dest="start", help="resume from this trajectory (full name, e.g. fwd_rot_y_sines)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="checks + sim prediction, no run")
    ap.add_argument("--gate", choices=list(GATES), default="default",
                    help="'dynamic': raised speed gate and watchdog caps, FrankaTwin / taper families only")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "logs")
    args = ap.parse_args()

    seq = plan(args.bases, args.families, args.start, args.only)
    if args.list:
        offs = offsets()
        for b, n in seq:
            x, info = offs[n]
            print(f"  {b}_{n:18s} {info['family']:8s} {info['split']:5s} {len(x) * DT:5.1f} s  "
                  f"peak |dp| {np.abs(x[:, :3]).max() * 100:4.1f} cm  |dr| {np.abs(x[:, 3:]).max():.3f} rad")
        print(f"{len(seq)} trajectories, ~{duration_s(seq) / 60:.1f} min on the robot")
        return

    print(f"[checks] {args.arm} arm, other arm assumed at home, {OSC_CONFIG_VERSION}, {SUITE_VERSION}")
    bases = base_poses(args.arm, list(dict.fromkeys(b for b, _ in seq)))
    seq = [(b, n) for b, n in seq if b in bases]
    print(f"[prediction] {len(seq)} trajectories, RCS OSC on the joint-fit plant (sim), one process per base")
    t = time.time()
    if args.gate != "default" and any(not n.startswith("ft_") for _, n in seq):
        sys.exit(f"--gate {args.gate} is only for the ft_* families (use --families ... and/or --only)")
    print(f"[gate] {args.gate}: {GATES[args.gate]}")
    pred, _ = predict(args.arm, bases, seq, gate=args.gate)
    print(f"  {time.time() - t:.0f} s")
    for name, p in pred.items():
        pk = p["peaks"]
        print(f"  {'OK  ' if p['ok'] else 'DROP'} {name:28s} err {pk['pos_err'] * 1e3:5.1f} mm {pk['rot_err'] * 1e3:5.1f} mrad  "
              f"v {pk['tcp_speed']:.3f} m/s  dq {pk['dq_ratio']:.2f}  drift {pk['q_drift']:.3f} rad  "
              f"clear {p['min_clearance_m'] * 100:4.1f} cm  {'; '.join(p['why'])}")
    seq = [(b, n) for b, n in seq if pred[f"{b}_{n}"]["ok"]]
    if not seq:
        sys.exit("nothing left to run")
    print(f"{len(seq)} trajectories to run, ~{duration_s(seq) / 60:.1f} min")
    if args.check_only:
        return

    limits = {k: v["limits"] for k, v in pred.items()}
    if args.backend == "real":
        print(f"\nREAL ROBOT: {args.arm} arm, {SUITE_VERSION}, {len(seq)} trajectories at {sorted({b for b, _ in seq})}, "
              f"~{duration_s(seq) / 60:.1f} min.")
        print("The other arm must be at home, the workspace clear, the stop button in hand. No CPU-heavy jobs on this machine.")
        if input("Type 'go' to start: ").strip() != "go":
            sys.exit("aborted")
        backend = RealOSCBackend(args.arm)
    else:
        backend = SimOSCRunnerBackend(args.arm, osc_cfg(args.arm), OSCConfig(**current_ocfg()))

    runner, err, record = CartRunner(backend, args.arm), None, {}
    try:
        run(runner, bases, seq, limits, record)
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
    complete = [f"{b}_{n}" for b, n in seq
                if sum(r["phase"] == f"{b}_{n}/traj" for r in rows) == len(offsets()[n][0])]
    if err:
        left = [f"{b}_{n}" for b, n in seq if f"{b}_{n}" not in complete]
        if left:
            print(f"resume with: --from {left[0]}" + (f" --bases {' '.join(args.bases)}" if args.bases != list(CART_BASES) else ""))
        if args.backend == "real":
            print("If the robot is in a reflex/error state: python recover_arm.py <arm>, then home_arm.py <arm>.")

    tag = f"{time.strftime('%Y%m%d-%H%M%S')}_{args.backend}_{args.arm}"
    args.out.mkdir(parents=True, exist_ok=True)
    offs = offsets()
    meta = {**run_metadata(args.arm, args.backend, controller="osc"), "suite_version": SUITE_VERSION,
            "backend_cfg": backend.cfg, "error": err}
    save_log(args.out / f"osc_suite_{tag}", rows, meta,
             {"bases": bases, "sequence": [f"{b}_{n}" for b, n in seq], "complete": complete,
              "gate": {"name": args.gate, **GATES[args.gate]},
              "trajectories": {f"{b}_{n}": {**offs[n][1], "offsets": offs[n][0]} for b, n in seq},
              "record": record, "prediction": {k: {kk: vv for kk, vv in v.items()} for k, v in pred.items()}})
    print(f"\nlog: {args.out / f'osc_suite_{tag}'}.npz / _meta.json; {len(complete)}/{len(seq)} trajectories complete")
    if rows:
        tw = np.diff([r["t_wall"] for r in rows])
        sr = np.array([r["success_rate"] for r in rows])
        print(f"step period: mean {tw.mean() * 1e3:.1f} ms, std {tw.std() * 1e3:.2f} ms, max {tw.max() * 1e3:.1f} ms;"
              f" control success rate min {sr.min():.3f} mean {sr.mean():.4f}")


if __name__ == "__main__":
    main()
