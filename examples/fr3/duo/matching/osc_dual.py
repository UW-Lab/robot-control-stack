"""Both duo arms under RCS OSC at once (osc_sysid_plan.md §9.3): does moving both arms change the
tracking that fit-osc-v2.x was identified on (one arm moving, the other idle at home)?

Every sysid run so far moved one arm while the other sat still. Deployment moves both: two control
loops on one PC and one NIC (enp6s0), and mechanical coupling through the mount. Two kinds of run,
each arm through the unchanged single-arm machinery (osc_runner.CartRunner, the osc_suite sequence:
joint ramp to the base, settle, OSC start at the measured flange pose, 1 s anchor hold, offsets):

  both   <base>_<traj>        both arms run their own <traj> at the same base at the same time
                               -> vs the 3 single-arm passes of the same name (repeat_compare)
                               -> vs the MuJoCo replay with the fitted model (the arms are
                                  independent in the sim: no coupling modelled)
  shake  <base>_shake_by_<arm>_<traj>   <arm> runs <traj>, the other arm holds its anchor under OSC
                               -> how far the holding arm is pushed, vs its quiet anchor second

Synchronisation: each arm runs in its own thread with its own 20 Hz clock; both meet at a barrier
before every OSC start and restart their clocks from one shared instant, so the trajectories run
tick-aligned (to ~1 ms). If either arm aborts, the other stops at its next tick.

Safety:
  * each arm's trajectory is predicted in sim by osc_suite.predict (same gates: taper2 under
    --gate dynamic, the rest under the default gate) and gets its own watchdog limits from it;
  * arm-vs-arm clearance (all arm, gripper and camera geoms except base/link0) >= ARM_ARM_MIN_M at every
    tick of the two predicted, tick-aligned OSC segments, and over every pair of transfer configurations
    (the transfers are not synchronised);
  * start at home, controllers stopped and logs saved on any exit.

    python osc_dual.py check                       # sim: predictions + arm-arm clearance -> logs/dual_osc/check.json
    python osc_dual.py run --backend sim|real [--only GLOB] [--from NAME]
    python osc_dual.py analyze                     # -> reports/osc_dual.json
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from backends import Abort, save_log
from config import ARMS, DT, FREQ, OSC_CONFIG_VERSION, START_TOL, q_home, run_metadata
from osc import OSCConfig, current_ocfg, osc_cfg
from osc_hold import base_poses
from osc_runner import FLOOR, CartRunner, RealOSCBackend, SimOSCRunnerBackend
from osc_suite import ANCHOR_S, GATES, JOINT_SETTLE_S, SUITE_VERSION, apply, offsets, predict

DUAL_OSC_VERSION = "osc-dual-v1"
HERE = Path(__file__).resolve().parent
OUT = HERE / "logs" / "dual_osc"
LOGS = HERE / "logs"
ARM_ARM_MIN_M = 0.10  # as dual.py: the base-to-base transform is from the duo config, not measured yet
TAPER = ("ft_taper2_f0.6_v0.5_r1", "ft_taper2_f0.6_v0.5_r0.5")
BOTH = [(b, t) for b in ("home", "fwd", "side") for t in TAPER + ("multi",)]
SHAKE = [("home", "ft_taper2_f0.6_v0.5_r1")]
OTHER = {"left": "right", "right": "left"}


_BASES: dict = {}


def base_q(arm: str, base: str) -> np.ndarray:
    """osc_hold.base_poses (sim-checked base configuration), once per arm and base."""
    if (arm, base) not in _BASES:
        _BASES[(arm, base)] = base_poses(arm, [base])[base]
    return _BASES[(arm, base)]


def runs() -> dict[str, dict]:
    """name -> {base, arm -> trajectory name (offsets key) or None (= hold)}."""
    out = {}
    for b, t in BOTH:
        out[f"{b}_{t}"] = {"base": b, "left": t, "right": t, "kind": "both"}
    for b, t in SHAKE:
        for arm in ARMS:
            out[f"{b}_shake_by_{arm}_{t}"] = {"base": b, arm: t, OTHER[arm]: None, "kind": "shake", "shaker": arm, "traj": t}
    return out


def seg_name(run: str, arm: str) -> str:
    """Phase prefix in each arm's log. 'both' keeps the single-arm name so repeat_compare and fit_osc
    replay it unchanged; a shake run gets its own name per arm."""
    r = runs()[run]
    return run if r["kind"] == "both" else f"{run}_{'shaker' if r['shaker'] == arm else 'holder'}"


def program(run: str) -> dict[str, np.ndarray]:
    """Per arm: (N, 6) offsets after the anchor. A holding arm gets zeros as long as the mover's."""
    r, offs = runs()[run], offsets()
    n = max(len(offs[r[a]][0]) for a in ARMS if r[a] is not None)
    return {a: (offs[r[a]][0] if r[a] is not None else np.zeros((n, 6))) for a in ARMS}


# ---------------------------------------------------------------- prediction and clearance
def predictions(names: list[str]) -> dict:
    """Single-arm predictions (osc_suite.predict) of every moving arm, with each trajectory's gate."""
    out = {}
    for arm in ARMS:
        need = {}
        for n in names:
            r = runs()[n]
            if r[arm] is not None:
                need.setdefault("dynamic" if r[arm].startswith("ft_") else "default", set()).add((r["base"], r[arm]))
        for gate, seq in need.items():
            seq = sorted(seq)
            bases = base_poses(arm, sorted({b for b, _ in seq}))
            pred, rows = predict(arm, bases, seq, gate=gate)
            for (b, t) in seq:
                name = f"{b}_{t}"
                osc = [x for x in rows[b] if x["phase"] in (f"{name}/anchor", f"{name}/traj")]
                out[(arm, name)] = {**pred[name], "q_osc": np.array([x["q"] for x in osc])}
    return out


class ArmArm:
    """Minimum distance between the two arms' collision geoms in the duo scene (as dual.ArmArmChecker)."""

    def __init__(self):
        import mujoco as mj
        from dual import ArmArmChecker
        from sim_env import arm_joint_ids, get_sim, make_sim_env
        self.env = make_sim_env()
        s = get_sim(self.env)
        self.m, self.d, self.mj = s.model, s.data, mj
        self.qadr = {a: arm_joint_ids(self.m, a)[0] for a in ARMS}
        self.chk = ArmArmChecker(self.m, self.d)

    def __call__(self, q: dict) -> tuple[float, str]:
        for a in ARMS:
            self.d.qpos[self.qadr[a]] = q[a]
        return self.chk.distance()

    def close(self):
        self.env.close()


def cmd_check(args):
    names = [n for n in runs() if fnmatch.fnmatch(n, args.only)]
    print(f"[check] {len(names)} dual runs; predicting each moving arm (one process per base) ...", flush=True)
    pred = predictions(names)
    aa = ArmArm()
    res = {}
    for n in names:
        r = runs()[n]
        prog = program(n)
        n_tick = int(round(ANCHOR_S * FREQ)) + len(prog["left"])
        q_osc, why, ok = {}, [], True
        for a in ARMS:
            if r[a] is not None:
                p = pred[(a, f"{r['base']}_{r[a]}")]
                if not p["ok"]:
                    ok = False
                    why.append(f"{a}: single-arm prediction failed: {'; '.join(p['why'])}")
                q = p["q_osc"]
            else:  # holder: predicted as a hold at its base pose
                q = np.repeat(base_q(a, r["base"])[None], n_tick, 0)
            q_osc[a] = np.vstack([q, np.repeat(q[-1:], max(0, n_tick - len(q)), 0)])[:n_tick]
        worst = min((aa({a: q_osc[a][k] for a in ARMS}) for k in range(0, n_tick, 2)), key=lambda x: x[0])
        # transfers are straight joint ramps home <-> base and not synchronised: check every pair
        qb = {a: base_q(a, r["base"]) for a in ARMS}
        sub = {a: [q_home(a) + (qb[a] - q_home(a)) * s for s in np.linspace(0, 1, 12)] for a in ARMS}
        wt = min((aa({"left": ql, "right": qr}) for ql in sub["left"] for qr in sub["right"]), key=lambda x: x[0])
        if worst[0] < ARM_ARM_MIN_M:
            ok = False
            why.append(f"OSC segments: arm-arm {worst[0] * 100:.1f} cm ({worst[1]})")
        if wt[0] < ARM_ARM_MIN_M:
            ok = False
            why.append(f"transfers: arm-arm {wt[0] * 100:.1f} cm ({wt[1]})")
        lim = {a: (pred[(a, f"{r['base']}_{r[a]}")]["limits"] if r[a] is not None else None) for a in ARMS}
        res[n] = {"ok": ok, "why": why, "arm_arm_osc_m": float(worst[0]), "closest_osc": worst[1],
                  "arm_arm_transfer_m": float(wt[0]), "limits": lim, "duration_s": n_tick * DT}
        print(f"  {'OK  ' if ok else 'DROP'} {n:44s} {n_tick * DT:5.1f} s  arm-arm OSC {worst[0] * 100:5.1f} cm  "
              f"transfers {wt[0] * 100:5.1f} cm  {'; '.join(why)}", flush=True)
    aa.close()
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else {}
    (OUT / "check.json").write_text(json.dumps({**old, **res}, indent=1, default=float))
    print(f"{sum(v['ok'] for v in res.values())}/{len(res)} runs pass -> {OUT / 'check.json'}")


# ---------------------------------------------------------------- running
class SyncRunner(CartRunner):
    """CartRunner that stops when the other arm has stopped."""

    def __init__(self, backend, arm, stop: threading.Event):
        super().__init__(backend, arm)
        self.stop = stop

    def tick(self, target, phase):
        if self.stop.is_set():
            raise Abort("the other arm stopped")
        super().tick(target, phase)

    def tick_pose(self, T, phase):
        if self.stop.is_set():
            raise Abort("the other arm stopped")
        super().tick_pose(T, phase)


def sync(r: SyncRunner, q, phase: str, key: str, state: dict):
    """Meet the other arm, holding q on the joint controller (still ticking) until it arrives; then
    leave together through the barrier, whose action stamps the shared clock."""
    with state["lock"]:
        state["arrived"][key] = state["arrived"].get(key, 0) + 1
    while state["arrived"][key] < 2:
        r.tick(q, f"{phase}/wait")
    state["barrier"].wait(timeout=2.0)


def arm_worker(arm, r: SyncRunner, names, check, state, errors, record):
    barrier, clock = state["barrier"], state["clock"]
    try:
        r.begin_at_home(START_TOL)
        for n in names:
            run, prog = runs()[n], program(n)
            base = run["base"]
            qb = base_q(arm, base)
            seg = seg_name(n, arm)
            r.ramp(r.b.read()["q"], qb, f"{seg}/transfer")
            r.hold(qb, JOINT_SETTLE_S, f"{seg}/joint_settle")
            lim = check[n]["limits"][arm]
            r.lim = {**r.lim, **(lim or {})}
            sync(r, qb, seg, f"{n}/pre", state)  # both arms settled at their base
            if hasattr(r.b, "next_tick"):
                r.b.next_tick = clock["t0"]  # one shared tick grid from here on
            T0 = r.osc_begin()
            record[n] = {"anchor": T0, "q_init": r.b.read()["q"].copy()}
            r.pose_hold(T0, ANCHOR_S, f"{seg}/anchor")
            for d in prog[arm]:
                r.tick_pose(apply(T0, d), f"{seg}/traj")
            r.lim = dict(FLOOR)
            r.ramp(r.b.read()["q"], q_home(arm), f"{seg}/to_home")
            sync(r, q_home(arm), f"{seg}/to_home", f"{n}/post", state)  # both home before the next run
            print(f"    {arm}: {n} done", flush=True)
    except BaseException as e:  # noqa: BLE001
        errors[arm] = e
        r.stop.set()
        barrier.abort()


def cmd_run(args):
    check = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else {}
    names = [n for n in runs() if fnmatch.fnmatch(n, args.only)]
    if args.start:
        if args.start not in names:
            sys.exit(f"--from {args.start}: not in this selection")
        names = names[names.index(args.start):]
    bad = [n for n in names if not check.get(n, {}).get("ok")]
    if bad:
        sys.exit(f"run `python osc_dual.py check` first; not checked or dropped: {bad}")
    total = sum(check[n]["duration_s"] + 2 * JOINT_SETTLE_S + 8.0 for n in names)
    print(f"{len(names)} dual runs, ~{total / 60:.1f} min ({OSC_CONFIG_VERSION}, {DUAL_OSC_VERSION})")
    if args.backend == "real":
        print("REAL ROBOTS: BOTH arms move under OSC at the same time. Workspace clear around both, stop buttons for "
              "both in reach. No CPU-heavy jobs, browsers, IDEs or camera tools on this machine.")
        if input("Type 'go' to start: ").strip() != "go":
            sys.exit("aborted")
        be = {a: RealOSCBackend(a) for a in ARMS}
    else:
        be = {a: SimOSCRunnerBackend(a, osc_cfg(a), OSCConfig(**current_ocfg())) for a in ARMS}
    stop = threading.Event()
    clock: dict = {}
    barrier = threading.Barrier(2, action=lambda: clock.__setitem__("t0", time.perf_counter()))
    runners = {a: SyncRunner(be[a], a, stop) for a in ARMS}
    errors: dict = {}
    record = {a: {} for a in ARMS}
    state = {"barrier": barrier, "clock": clock, "lock": threading.Lock(), "arrived": {}}
    th = [threading.Thread(target=arm_worker, args=(a, runners[a], names, check, state, errors, record[a]))
          for a in ARMS]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for a in ARMS:
        try:
            be[a].stop()
        except Exception as e:  # noqa: BLE001
            print(f"!! stopping {a}: {e}")
    # the root cause first (the other arm only reports "the other arm stopped" / a broken barrier)
    root = [f"{a}: {type(e).__name__}: {e}" for a, e in errors.items() if "other arm stopped" not in str(e)
            and not isinstance(e, threading.BrokenBarrierError)]
    err = "; ".join(root or [f"{a}: {type(e).__name__}: {e}" for a, e in errors.items()]) or None
    if err:
        print(f"\n!! stopped: {err}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    done = {}
    for a in ARMS:
        rows = runners[a].rows
        complete = [seg_name(n, a) for n in names
                    if sum(r["phase"] == f"{seg_name(n, a)}/traj" for r in rows) == len(program(n)[a])]
        done[a] = {n for n in names if seg_name(n, a) in complete}
        meta = {**run_metadata(a, args.backend, controller="osc"), "suite_version": SUITE_VERSION,
                "dual_osc_version": DUAL_OSC_VERSION, "backend_cfg": be[a].cfg, "error": err}
        save_log(LOGS / f"osc_dual_{stamp}_{args.backend}_{a}", rows, meta,
                 {"runs": {n: runs()[n] for n in names}, "sequence": [seg_name(n, a) for n in names],
                  "complete": complete, "gate": {"name": "per trajectory", **GATES},
                  "record": record[a], "check": {n: check[n] for n in names}})
        if rows:
            tw = np.diff([r["t_wall"] for r in rows])
            sr = np.array([r["success_rate"] for r in rows])
            print(f"{a}: {len(complete)}/{len(names)} complete; step period mean {tw.mean() * 1e3:.1f} ms, "
                  f"max {tw.max() * 1e3:.1f} ms; success rate min {sr.min():.3f}")
    both = [n for n in names if all(n in d for d in done.values())]
    if err:
        left = [n for n in names if n not in both]
        if left:
            print(f"resume with: --from {left[0]}" + (f" --only '{args.only}'" if args.only != "*" else ""))
        if args.backend == "real":
            print("If an arm is in a reflex/error state: python recover_arm.py <arm>, then home_arm.py <arm> for BOTH arms.")
    print(f"logs: {LOGS}/osc_dual_{stamp}_{args.backend}_{{left,right}}.npz")


# ---------------------------------------------------------------- analysis
def cmd_analyze(args):
    import fit_osc2
    from metrics import REPORT_DIR
    from osc_compare import load_log
    from repeat_compare import index, real_track, rr
    from osc_runner import rot_err

    model = "v2.1" if all((REPORT_DIR / f"fit_osc21_{a}.json").exists() for a in ARMS) else "v2-rate300"
    xs = {a: (json.loads((REPORT_DIR / (f"fit_osc21_{a}.json" if model == "v2.1" else f"fit_osc2_{a}.json")).read_text())["x"])[:14]
          for a in ARMS}
    stems = {a: sorted(p.name[:-len("_meta.json")] for p in LOGS.glob(f"osc_dual_*_{args.backend}_{a}_meta.json")) for a in ARMS}
    report, out = {"model": f"fit-osc-{model}", "both": {}, "shake": {}}, []
    single = {a: index(a) for a in ARMS}
    for a in ARMS:
        for st in stems[a]:
            meta = json.loads((LOGS / f"{st}_meta.json").read_text())
            for seg in meta["complete"]:
                n = next((k for k in meta["runs"] if seg_name(k, a) == seg), None)
                if n is None:
                    continue
                kind = meta["runs"][n]["kind"]
                if kind == "both":
                    dual = real_track(st, seg)
                    vs_single = [rr(dual, real_track(single[a][p][seg], seg)) for p in single[a] if seg in single[a][p]]
                    ss = [rr(real_track(single[a][p][seg], seg), real_track(single[a][q][seg], seg))
                          for p in single[a] for q in single[a] if p < q and seg in single[a][p] and seg in single[a][q]]
                    sim = fit_osc2.score((a, st, seg, xs[a]))
                    med = lambda L, k: float(np.median([x[k] for x in L])) if L else float("nan")
                    report["both"].setdefault(n, {})[a] = {
                        "dual_vs_single": {k: med(vs_single, k) for k in ("p_mm", "r_mrad", "q_mrad")},
                        "single_vs_single": {k: med(ss, k) for k in ("p_mm", "r_mrad", "q_mrad")},
                        "sim_vs_dual": {k: sim[k] for k in ("p_mm", "r_mrad", "q_mrad")}, "stem": st}
                elif seg.endswith("_holder"):
                    rows, _ = load_log(LOGS / st)
                    ph = np.array([str(r["phase"]) for r in rows])
                    quiet = [rows[i] for i in np.where(ph == f"{seg}/anchor")[0]]
                    shake = [rows[i] for i in np.where(ph == f"{seg}/traj")[0]]
                    T0 = quiet[0]["T_target"]

                    def dev(rs):
                        p = np.array([np.linalg.norm(r["O_T_TCP"][:3, 3] - T0[:3, 3]) for r in rs]) * 1e3
                        o = np.array([np.linalg.norm(rot_err(T0[:3, :3], r["O_T_TCP"][:3, :3])) for r in rs]) * 1e3
                        q = np.array([r["q"] for r in rs])
                        return {"p_peak_mm": float(p.max()), "r_peak_mrad": float(o.max()),
                                "q_range_mrad": (np.ptp(q, 0) * 1e3).tolist(),
                                "tau_std_nm": np.std([r["tau_J"] for r in rs], 0).tolist()}
                    report["shake"][n] = {"holder": a, "quiet": dev(quiet), "while_shaking": dev(shake), "stem": st}
    print(f"== both arms moving ({report['model']}), median p/r/q [mm/mrad/mrad]")
    print(f"{'run':40s} arm   | single vs single | dual vs single | sim vs dual")
    for n, d in report["both"].items():
        for a, v in d.items():
            f3 = lambda m: "/".join(f"{v[m][k]:.1f}" for k in ("p_mm", "r_mrad", "q_mrad"))
            print(f"{n:40s} {a:5s} | {f3('single_vs_single'):>16s} | {f3('dual_vs_single'):>14s} | {f3('sim_vs_dual')}")
    print("\n== one arm shakes, the other holds its anchor under OSC (holder; peak deviation from the anchor)")
    for n, v in report["shake"].items():
        q, s = v["quiet"], v["while_shaking"]
        print(f"{n:44s} holder {v['holder']:5s}  quiet {q['p_peak_mm']:.2f} mm {q['r_peak_mrad']:.1f} mrad  "
              f"shaking {s['p_peak_mm']:.2f} mm {s['r_peak_mrad']:.1f} mrad  max joint range {max(s['q_range_mrad']):.1f} mrad")
    (REPORT_DIR / "osc_dual.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"-> {REPORT_DIR / 'osc_dual.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--only", default="*")
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=["sim", "real"], default="sim")
    r.add_argument("--only", default="*")
    r.add_argument("--from", dest="start")
    z = sub.add_parser("analyze")
    z.add_argument("--backend", choices=["sim", "real"], default="real")
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
