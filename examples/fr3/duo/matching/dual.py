"""§9b.5: both duo arms at once. Do the arms affect each other's tracking, and does the matched sim
(RCS EmptyWorldFR3DuoMatched, both arms fitted) still predict them?

Pairs (same 20 Hz controller, same suite trajectories as the single-arm runs):
  both_<traj>          left and right run their own <traj> (held-out multi-joint) at the same time
                       -> compare with the single-arm real runs of <traj> (other arm at home)
  shake_by_<arm>_<traj>  <arm> runs <traj> (joint 1 / joint 2 chirp), the other arm holds home
                       -> how far the holding arm is pushed, vs. its sensor noise

Safety: every pair is replayed first in the matched sim with both arms moving; arm-vs-arm clearance
(all arm, gripper and camera geoms except base/link0) must stay >= ARM_ARM_MIN_M (10 cm) at every tick,
and each arm keeps its single-arm watchdog limits from the suite manifest.

    python dual.py check                                  # sim only: clearance + prediction
    python dual.py run --backend real [--reps 2] [--resume] [--only PAIR ...]
    python dual.py analyze
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from backends import GRIPPER_OPEN, Abort, RealBackend, save_log, sim_flange_in_base
from config import ARMS, DT, FREQ, HERE, MAX_DQ, MAX_JOINT_SPEED, MAX_TRACK_ERR, START_TOL, q_home, run_metadata
from sim_env import arm_state, get_sim, reset_arms
from suite import SUITE_DIR
from suite import load as load_traj

DUAL_VERSION = "dual-v1"
# arm vs. arm is stricter than arm vs. scene (MIN_CLEARANCE_M): the distance between the two bases
# comes from the duo config, not from a measurement, so allow for a few cm of error in it
ARM_ARM_MIN_M = 0.10
OUT = HERE / "logs" / "dual"
# multi_sines_14 is left out: the grippers come within 7.5 cm when both arms run it
HELD_OUT = ["multi_sines_12", "multi_p2p_22", "multi_p2p_24"]
SHAKERS = ["chirp_j1", "chirp_j2"]


def pairs() -> dict[str, dict[str, str | None]]:
    p = {f"both_{t}": {"left": t, "right": t} for t in HELD_OUT}
    for t in SHAKERS:
        for arm in ARMS:
            other = "right" if arm == "left" else "left"
            p[f"shake_by_{arm}_{t}"] = {arm: t, other: None}
    return p


def manifest(arm: str) -> dict:
    return json.loads((SUITE_DIR / arm / "manifest.json").read_text())["trajectories"]


def program(pair: str) -> dict:
    """Tick list for both arms: synchronized transfer home -> q0, the trajectories (shorter one or a
    holding arm keeps its last target, phase '/pad' or '/hold'), synchronized transfer back."""
    spec = pairs()[pair]
    qt, n_own, limits = {}, {}, {}
    for arm in ARMS:
        name = spec[arm]
        if name is None:
            qt[arm], n_own[arm] = None, 0
            limits[arm] = {"max_dq": [MAX_DQ] * 7, "max_track_err": [MAX_TRACK_ERR] * 7}
        else:
            e = manifest(arm)[name]
            if not e["safe"] or e["aggressive"]:
                raise Abort(f"{arm} {name} is not a safe, non-aggressive suite trajectory")
            qt[arm] = load_traj(SUITE_DIR / arm / e["file"])["q_target"]
            n_own[arm] = len(qt[arm])
            limits[arm] = e["watchdog"]
    n = max(n_own.values())
    q, ph = {}, {}
    for arm in ARMS:
        if qt[arm] is None:
            q[arm] = np.repeat(q_home(arm)[None], n, 0)
            ph[arm] = [f"{pair}/hold"] * n
        else:
            q[arm] = np.vstack([qt[arm], np.repeat(qt[arm][-1:], n - n_own[arm], 0)])
            ph[arm] = [f"{pair}/traj"] * n_own[arm] + [f"{pair}/pad"] * (n - n_own[arm])
    ticks = []
    n0 = max(1, int(np.ceil(max(np.abs(q[a][0] - q_home(a)).max() for a in ARMS) / MAX_JOINT_SPEED * FREQ)))
    for i in range(1, n0 + 1):
        ticks.append({a: (q_home(a) + (q[a][0] - q_home(a)) * i / n0, f"{pair}/to_q0") for a in ARMS})
    for k in range(n):
        ticks.append({a: (q[a][k], ph[a][k]) for a in ARMS})
    n1 = max(1, int(np.ceil(max(np.abs(q[a][-1] - q_home(a)).max() for a in ARMS) / MAX_JOINT_SPEED * FREQ)))
    for i in range(1, n1 + 1):
        ticks.append({a: (q[a][-1] + (q_home(a) - q[a][-1]) * i / n1, f"{pair}/to_home") for a in ARMS})
    return {"pair": pair, "spec": spec, "ticks": ticks, "limits": limits, "n_own": n_own}


# ---------------------------------------------------------------- backends for both arms
class DualSim:
    """RCS EmptyWorldFR3DuoMatched driven only through env.step (both arms fitted)."""

    def __init__(self):
        from rcs.envs.base import RelativeTo
        from rcs.envs.configs import EmptyWorldFR3DuoMatched

        creator = EmptyWorldFR3DuoMatched()
        cfg = creator.config()
        cfg.sim_cfg.realtime = False
        cfg.camera_cfgs = None
        cfg.headless = True
        cfg.relative_to = RelativeTo.NONE
        cfg.max_relative_movement = None
        cfg.wrapper_cfg.home_on_reset = False
        self.env = creator.create_env(cfg)
        self.env.reset()
        self.sim = get_sim(self.env)
        self.robots = {a: self.env.env.envs[a].get_wrapper_attr("robot") for a in ARMS}
        self.cfg = {"backend": "sim", "creator": "EmptyWorldFR3DuoMatched"}
        self.reset({a: q_home(a) for a in ARMS})

    def reset(self, q0: dict):
        reset_arms(self.env, q0)
        for a, q in q0.items():
            self.robots[a].set_joints_hard(np.asarray(q, dtype=float))

    def start(self):
        pass

    def command(self, q: dict):
        self.env.step({a: {"joints": np.asarray(q[a]), "gripper": GRIPPER_OPEN} for a in ARMS})

    def wait_tick(self):
        pass

    def read(self) -> dict:
        out = {}
        for a in ARMS:
            st = arm_state(self.env, a)
            out[a] = {"t_robot": float(st["t"]), "q": st["q"], "dq": st["dq"], "tau_J": st["tau_act"],
                      "tau_J_d": st["tau_act"], "success_rate": 1.0,
                      "O_T_F": sim_flange_in_base(self.sim.model, self.sim.data, a)}
        return out

    def stop(self):
        self.env.close()


class DualReal:
    def __init__(self):
        self.b = {a: RealBackend(a) for a in ARMS}
        self.cfg = {a: b.cfg for a, b in self.b.items()}

    def start(self):
        self.b["left"].start()  # one clock for both arms

    def command(self, q: dict):
        for a in ARMS:
            self.b[a].command(q[a])

    def wait_tick(self):
        self.b["left"].wait_tick()

    def read(self) -> dict:
        return {a: self.b[a].read() for a in ARMS}

    def stop(self):
        for a in ARMS:
            try:
                self.b[a].stop()
            except Exception as ex:  # noqa: BLE001
                print(f"!! stopping {a}: {ex}")


class DualRunner:
    def __init__(self, backend, limits: dict | None = None):
        self.b = backend
        self.rows = {a: [] for a in ARMS}
        self.t0 = time.perf_counter()
        self.set_limits(limits)

    def set_limits(self, limits: dict | None):
        limits = limits or {a: {"max_dq": [MAX_DQ] * 7, "max_track_err": [MAX_TRACK_ERR] * 7} for a in ARMS}
        self.max_dq = {a: np.broadcast_to(np.asarray(limits[a]["max_dq"], float), (7,)) for a in ARMS}
        self.max_err = {a: np.broadcast_to(np.asarray(limits[a]["max_track_err"], float), (7,)) for a in ARMS}

    def tick(self, tick: dict):
        self.b.command({a: tick[a][0] for a in ARMS})
        self.b.wait_tick()
        s = self.b.read()
        t = time.perf_counter() - self.t0
        for a in ARMS:
            target, phase = tick[a]
            self.rows[a].append({"t_wall": t, "phase": phase, "q_target": np.array(target), **s[a]})
            err = np.abs(s[a]["q"] - target)
            if np.any(err > self.max_err[a]):
                j = int(np.argmax(err / self.max_err[a]))
                raise Abort(f"{a}: tracking error {err[j]:.3f} rad on joint {j + 1} in {phase}")
            dq = np.abs(s[a]["dq"])
            if np.any(dq > self.max_dq[a]):
                j = int(np.argmax(dq / self.max_dq[a]))
                raise Abort(f"{a}: joint {j + 1} speed {dq[j]:.3f} rad/s in {phase}")

    def begin_at_home(self, start_tol: float):
        q_now = {a: s["q"] for a, s in self.b.read().items()}
        for a in ARMS:
            gap = np.abs(q_now[a] - q_home(a)).max()
            if gap > start_tol:
                raise Abort(f"{a} arm is not at home (max |q - home| = {gap:.3f} rad); run home_arm.py {a}")
        self.b.start()
        self.tick({a: (q_now[a], "start") for a in ARMS})
        n = max(1, int(np.ceil(max(np.abs(q_now[a] - q_home(a)).max() for a in ARMS) / MAX_JOINT_SPEED * FREQ)))
        for i in range(1, n + 1):
            self.tick({a: (q_now[a] + (q_home(a) - q_now[a]) * i / n, "to_home") for a in ARMS})

    def run(self, prog: dict):
        self.set_limits(prog["limits"])
        for t in prog["ticks"]:
            self.tick(t)
        self.set_limits(None)


# ---------------------------------------------------------------- arm-vs-arm clearance
class ArmArmChecker:
    def __init__(self, model: mj.MjModel, data: mj.MjData):
        self.m, self.d = model, data
        m = model

        def arm_of(b):
            while b != 0:
                n = m.body(b).name
                for a in ARMS:
                    if n.startswith((f"robot{a}_", f"gripper{a}_", f"{a}_d405", f"{a}_wrist")):
                        return a
                b = m.body_parentid[b]
            return None

        skip = {m.body(f"robot{a}_{b}").id for a in ARMS for b in ("base", "fr3_link0")}
        coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] not in skip]
        self.geoms = {a: [g for g in coll if arm_of(m.geom_bodyid[g]) == a] for a in ARMS}

    def distance(self) -> tuple[float, str]:
        mj.mj_kinematics(self.m, self.d)
        mj.mj_collision(self.m, self.d)
        best, pair, ft = np.inf, "", np.zeros(6)
        for g1 in self.geoms["left"]:
            for g2 in self.geoms["right"]:
                dd = mj.mj_geomDistance(self.m, self.d, g1, g2, 0.3, ft)
                if dd < best:
                    best, pair = dd, f"{self.m.body(self.m.geom_bodyid[g1]).name} <-> {self.m.body(self.m.geom_bodyid[g2]).name}"
        return best, pair


def sim_check(pair: str) -> dict:
    """Run the pair in the matched sim; arm-vs-arm clearance at every tick, peak speeds."""
    sim = DualSim()
    chk = ArmArmChecker(sim.sim.model, sim.sim.data)
    r = DualRunner(sim)
    prog = program(pair)
    r.begin_at_home(START_TOL)
    worst = (np.inf, "")
    try:
        for t in prog["ticks"]:
            r.tick(t)
            c = chk.distance()
            worst = min(worst, c, key=lambda x: x[0])
    finally:
        sim.stop()
    peak = {a: np.abs(np.array([x["dq"] for x in r.rows[a]])).max(0) for a in ARMS}
    return {"pair": pair, "min_arm_arm_clearance_m": worst[0], "closest": worst[1],
            "ok": worst[0] >= ARM_ARM_MIN_M, "peak_dq": peak, "duration_s": len(prog["ticks"]) * DT}


# ---------------------------------------------------------------- commands
def cmd_check(args):
    res = {}
    for p in args.only or pairs():
        c = sim_check(p)
        res[p] = c
        print(f"  {'OK ' if c['ok'] else 'BAD'}  {p:28s} {c['duration_s']:5.1f} s  arm-arm clearance {c['min_arm_arm_clearance_m'] * 100:5.1f} cm "
              f"({c['closest']})  peak |dq| L {c['peak_dq']['left'].max():.2f} R {c['peak_dq']['right'].max():.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps({k: {**v, "peak_dq": {a: v["peak_dq"][a].tolist() for a in ARMS}} for k, v in res.items()}, indent=1, default=float))
    bad = [p for p, c in res.items() if not c["ok"]]
    print(f"{len(res) - len(bad)}/{len(res)} pairs pass (min arm-arm clearance {ARM_ARM_MIN_M * 100:.0f} cm)" + (f"; FAIL: {bad}" if bad else ""))


def done_runs(out_dir: Path) -> set:
    d = set()
    for f in out_dir.glob("*_left_meta.json"):
        m = json.loads(f.read_text())["meta"]
        if m.get("complete"):
            d.add((m["pair"], m["rep"]))
    return d


def cmd_run(args):
    names = args.only or list(pairs())
    check = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else {}
    unchecked = [p for p in names if not check.get(p, {}).get("ok")]
    if unchecked:
        sys.exit(f"run `python dual.py check` first; not checked or failed: {unchecked}")
    out_dir = OUT / args.backend
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(rep, p) for rep in range(args.reps) for p in names]
    if args.resume:
        dn = done_runs(out_dir)
        todo = [(rep, p) for rep, p in todo if (p, rep) not in dn]
    total = sum(check[p]["duration_s"] for _, p in todo)
    print(f"{len(todo)} dual runs, ~{total / 60:.1f} min")
    if not todo:
        return
    if args.backend == "real":
        print("REAL ROBOTS: BOTH arms move. Workspace clear around both, stop buttons for both in reach.")
        if input("Type 'go' to start: ").strip() != "go":
            sys.exit("aborted")
    backend = DualReal() if args.backend == "real" else DualSim()
    err = None
    try:
        DualRunner(backend).begin_at_home(START_TOL)
        for i, (rep, p) in enumerate(todo):
            prog = program(p)
            r = DualRunner(backend)
            print(f"  [{i + 1}/{len(todo)}] rep {rep}  {p}", flush=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            run_err = None
            try:
                r.run(prog)
            except BaseException as ex:  # noqa: BLE001
                run_err = ex
            complete = run_err is None
            for a in ARMS:
                meta = {**run_metadata(a, args.backend), "dual_version": DUAL_VERSION, "pair": p, "rep": rep,
                        "spec": prog["spec"], "n_own": prog["n_own"], "watchdog": prog["limits"][a],
                        "backend_cfg": backend.cfg, "complete": complete,
                        "error": None if complete else f"{type(run_err).__name__}: {run_err}"}
                if r.rows[a]:
                    save_log(out_dir / f"{p}_{stamp}_rep{rep}_{a}", r.rows[a], meta)
            if run_err is not None:
                raise run_err
    except BaseException as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"
        print(f"\n!! stopped: {err}")
    finally:
        backend.stop()
    if err and args.backend == "real":
        print("Clear any reflex in Desk, run home_arm.py for each arm, then rerun with --resume.")
    print(f"logs in {out_dir}")


def _traj(z, pair_phase: str, n: int) -> dict:
    sel = np.array([p == pair_phase for p in z["phase"]])
    i0 = int(np.argmax(sel))
    return {k: z[k][sel][:n] for k in ("q", "q_target", "dq", "tau_J", "O_T_F")} | {"q_start": z["q"][i0 - 1]}


def cmd_analyze(args):
    import metrics as M

    out_dir = OUT / args.backend
    runs = {}
    for f in sorted(out_dir.glob("*_meta.json")):
        m = json.loads(f.read_text())["meta"]
        if not m.get("complete"):
            continue
        arm = "left" if f.name.endswith("_left_meta.json") else "right"
        runs.setdefault(m["pair"], {}).setdefault(m["rep"], {})[arm] = (np.load(str(f).replace("_meta.json", ".npz")), m)
    sim = DualSim()
    report = {}
    print("== both arms moving: per-arm RMSE over all 7 joints [mrad]")
    print(f"{'pair':24s} arm   single real-vs-real | dual vs single real | matched sim vs dual real (single-arm fitted)")
    for p in [x for x in pairs() if x.startswith("both_")]:
        for arm in ARMS:
            name = pairs()[p][arm]
            single = M.load_real(arm, [name]).get(name, [])
            dual = []
            for rep, d in sorted(runs.get(p, {}).items()):
                if arm in d:
                    z, m = d[arm]
                    dual.append(_traj(z, f"{p}/traj", m["n_own"][arm]))
            if not dual or not single:
                continue
            rms = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()) * 1e3)
            rr = [rms(a["q"], b["q"]) for i, a in enumerate(single) for b in single[i + 1:]]
            ds = [rms(dd["q"], s["q"]) for dd in dual for s in single]
            sv = []
            for rep, d in sorted(runs[p].items()):
                if len(d) < 2:
                    continue
                tr = {a: _traj(d[a][0], f"{p}/traj", d[a][1]["n_own"][a]) for a in ARMS}
                sim.reset({a: tr[a]["q_start"] for a in ARMS})
                qs = []
                for k in range(len(tr[arm]["q_target"])):
                    sim.command({a: tr[a]["q_target"][min(k, len(tr[a]["q_target"]) - 1)] for a in ARMS})
                    qs.append(sim.read()[arm]["q"])
                sv.append(rms(np.array(qs), tr[arm]["q"]))
            fitted_single = [v for c in json.loads((M.REPORT_DIR / f"baseline_{arm}.json").read_text())["per_trajectory"]["fitted"][name]
                             for v in [np.sqrt(np.mean(np.square(list(c["rmse_mrad"].values()))))]]
            report[f"{p}/{arm}"] = {"single_real_real": rr, "dual_vs_single": ds, "sim_vs_dual": sv, "fitted_single": fitted_single}
            print(f"{p:24s} {arm:5s} {np.mean(rr):10.2f}          | {np.mean(ds):10.2f}        | {np.mean(sv):8.2f} ({np.mean(fitted_single):.2f})")
    print("\n== one arm shakes, the other holds home. Holding arm, per joint J1..J7:")
    print("   vib  = max |q - 1 s moving average| [mrad] (vibration passed through the mount)")
    print("   drift = q(end) - q(start) [mrad] (slow; in sim: MuJoCo friction creep, not coupling)")
    print("   dtau = std of (tau_J - 1 s moving average) [Nm] while shaking / same in the first second (quiet)")

    def hp(x):
        k = np.ones(FREQ) / FREQ
        pad = np.pad(x, ((FREQ // 2, FREQ - 1 - FREQ // 2), (0, 0)), mode="edge")
        return x - np.column_stack([np.convolve(pad[:, j], k, "valid") for j in range(x.shape[1])])

    for p in [x for x in pairs() if x.startswith("shake_")]:
        holder = [a for a in ARMS if pairs()[p][a] is None][0]
        for rep, d in sorted(runs.get(p, {}).items()):
            if holder not in d:
                continue
            z, m = d[holder]
            sel = np.array([ph == f"{p}/hold" for ph in z["phase"]])
            q, tau = z["q"][sel], z["tau_J"][sel]
            vib = np.abs(hp(q)).max(0) * 1e3
            drift = (q[-FREQ:].mean(0) - q[:FREQ].mean(0)) * 1e3
            tq, tl = hp(tau)[:FREQ].std(0), hp(tau)[FREQ:].std(0)
            report[f"{p}/rep{rep}"] = {"holder": holder, "vib_mrad": vib.tolist(), "drift_mrad": drift.tolist(),
                                       "dtau_quiet_Nm": tq.tolist(), "dtau_shake_Nm": tl.tolist()}
            f = lambda v, n=2: np.array2string(v, precision=n, suppress_small=True, max_line_width=200)
            print(f"{p} rep{rep} (holder {holder})\n   vib  {f(vib)}\n   drift {f(drift, 1)}\n   dtau {f(tl, 3)} / quiet {f(tq, 3)}")
    sim.stop()
    (HERE / "reports" / f"dual_{args.backend}.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"\nwrote {HERE / 'reports' / f'dual_{args.backend}.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--only", nargs="*")
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=["sim", "real"], default="sim")
    r.add_argument("--reps", type=int, default=2)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--only", nargs="*")
    a = sub.add_parser("analyze")
    a.add_argument("--backend", choices=["sim", "real"], default="real")
    args = ap.parse_args()
    {"check": cmd_check, "run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
