"""Robotiq 2F-85 timing, real vs sim (osc_sysid_plan.md §9.2). The arm does not move.

What a policy sees of the gripper is RCS's GripperWrapper: binary by default, grasp() (close at the
configured force, 50 N, and speed, 100 mm/s, FrankaDuoEnv) or open(), and the observation
get_normalized_width(). For manipulation the delay from command to closed fingers matters as much
as arm tracking, and none of it is identified yet. This measures, for the same command sequence on
the real gripper and on RCS's MuJoCo SimGripper:
  latency   command -> first width change > 1 % of the stroke
  t10-90    10 % -> 90 % of the commanded travel
  t_settle  command -> within 1 % of the final width and not moving
  final     final normalized width (vs the command; with an object: where it stopped)
  contact   (object runs) command -> obj_detected (real only)

Sequence per rep: open; grasp (empty); open; set_normalized_width 0.5, 0.25, 0.75; open. With
--object, after the empty sequence the operator places an object between the fingers (prompted),
then grasp / open, `--object-reps` times.

    python gripper_test.py real --arm right [--reps 3] [--object]   -> logs/gripper_<stamp>_real_<arm>.json
    python gripper_test.py sim  --arm right [--reps 1]               -> logs/gripper_<stamp>_sim_<arm>.json
    python gripper_test.py compare [--arm right]                     -> reports/gripper_compare.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # duo_config.py (LabFrankaDuoEnv) lives one level up
LOGS = HERE / "logs"
SEQ = [("open", None), ("grasp", None), ("open", None), ("width", 0.5), ("width", 0.25), ("width", 0.75), ("open", None)]
SETTLE_S = 0.6  # after motion stops
TIMEOUT_S = 4.0
DT_REAL = 0.002  # polling period of our loop (the driver polls the gripper at <= 200 Hz)
DT_SIM = 0.002
BACKENDS = ("real", "sim", "sim-realistic")
POLICY_DT = 0.05  # sim --realistic: the shaper ticks at the policy rate


class RealGripper:
    def __init__(self, arm: str):
        from duo_config import LabFrankaDuoEnv
        from rcs_robotiq2f85.hw import RobotiQ2F85Gripper
        creator = LabFrankaDuoEnv()
        cfg = creator.config().gripper_cfgs[arm]  # the deploy config (serial, speed, force, async)
        self.cfg = {"serial": cfg.serial_number, "speed_mm_s": cfg.speed, "force_n": cfg.force, "async": cfg.async_control}
        self.g = RobotiQ2F85Gripper(cfg)
        self.t0 = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def wait(self, dt: float):
        time.sleep(dt)

    def sample(self) -> dict:
        st = self.g.get_state().state
        return {"t": self.now(), "w": float(self.g.get_normalized_width()), "opening_mm": float(st.opening),
                "goal_mm": float(st.goal_opening), "moving": bool(st.moving), "current_ma": float(st.current),
                "obj": bool(st.obj_detected)}

    def close(self):
        self.g.close()


class SimGripper:
    """realistic: ../sim_gripper.py (width map, servo, and the command shaper ticking at POLICY_DT from
    each command, as a policy would send it)."""

    def __init__(self, arm: str, realistic: bool = False):
        from config import ARMS, q_home
        from sim_env import get_sim, make_sim_env, reset_arms
        self.realistic = realistic
        self.env = make_sim_env(realistic_gripper=realistic)
        self.sim = get_sim(self.env)
        reset_arms(self.env, {a: q_home(a) for a in ARMS})
        self.g = self.env.env.envs[arm].get_wrapper_attr("gripper")
        gc = self.g.get_config()
        self.cfg = {"seconds_between_callbacks": gc.seconds_between_callbacks, "timestep": self.sim.model.opt.timestep}
        self.steps = max(1, int(round(DT_SIM / self.sim.model.opt.timestep)))
        self.prev = None
        if realistic:
            from sim_gripper import DELAY_TICKS, MAX_SPEED_MM_S, GripperShaper
            self.shaper = GripperShaper(POLICY_DT, w0=float(self.g.get_normalized_width()))
            self.cfg.update(realistic=True, delay_ticks=DELAY_TICKS, max_speed_mm_s=MAX_SPEED_MM_S)
            self.cmd_w, self.next_tick = None, None

    def set_cmd(self, w: float):
        """realistic mode: the policy-tick loop starts at the command."""
        self.cmd_w, self.next_tick = w, self.now()
        self._tick()

    def _tick(self):
        while self.cmd_w is not None and self.now() >= self.next_tick - 1e-9:
            self.g.set_normalized_width(self.shaper(self.cmd_w))
            self.next_tick += POLICY_DT

    def now(self) -> float:
        return float(self.sim.data.time)

    def wait(self, dt: float):
        if not self.realistic:
            self.sim.step(self.steps * max(1, int(round(dt / DT_SIM))))
            return
        for _ in range(max(1, int(round(dt / DT_SIM)))):
            self.sim.step(self.steps)
            self._tick()

    def sample(self) -> dict:
        w = float(self.g.get_normalized_width())
        moving = self.prev is not None and abs(w - self.prev) > 1e-5
        self.prev = w
        return {"t": self.now(), "w": w, "moving": moving, "obj": bool(self.g.is_grasped())}

    def close(self):
        self.env.close()


def command(g, kind: str, val):
    if getattr(g, "realistic", False):
        g.set_cmd({"open": 1.0, "grasp": 0.0}.get(kind, val if val is not None else 1.0))
        return
    if kind == "open":
        g.g.open()
    elif kind == "grasp":
        g.g.grasp()
    else:
        g.g.set_normalized_width(float(val))


def run_cmd(g, kind: str, val, dt: float) -> dict:
    """Issue one command, sample until settled (or timeout); returns samples relative to the command."""
    w0 = g.sample()["w"]
    t_cmd = g.now()
    command(g, kind, val)
    samples, still_since = [], None
    while g.now() - t_cmd < TIMEOUT_S:
        g.wait(dt)
        s = g.sample()
        samples.append(s)
        moved = abs(s["w"] - w0) > 0.01
        if not s["moving"] and (moved or g.now() - t_cmd > 1.0):
            still_since = still_since if still_since is not None else s["t"]
            if s["t"] - still_since >= SETTLE_S:
                break
        else:
            still_since = None
    return {"cmd": kind, "target": val, "t_cmd": t_cmd, "w0": w0, "samples": samples}


def metrics(ev: dict) -> dict:
    t = np.array([s["t"] for s in ev["samples"]]) - ev["t_cmd"]
    w = np.array([s["w"] for s in ev["samples"]])
    if len(w) == 0:
        return {}
    w0, wf = ev["w0"], float(np.median(w[-5:]))
    travel = wf - w0
    out = {"w0": w0, "final": wf, "travel": travel}
    if abs(travel) > 0.02:
        frac = (w - w0) / travel
        first = np.argmax(np.abs(w - w0) > 0.01)
        out["latency_s"] = float(t[first]) if np.abs(w[first] - w0) > 0.01 else None
        i10, i90 = np.argmax(frac >= 0.1), np.argmax(frac >= 0.9)
        out["t10_90_s"] = float(t[i90] - t[i10]) if frac.max() >= 0.9 else None
        out["speed_stroke_per_s"] = float(0.8 * abs(travel) / out["t10_90_s"]) if out["t10_90_s"] else None
        ok = np.abs(w - wf) <= 0.01
        idx = np.where(~ok)[0]
        out["t_settle_s"] = float(t[idx[-1] + 1]) if len(idx) and idx[-1] + 1 < len(t) else float(t[0])
    objs = [s.get("obj") for s in ev["samples"]]
    if any(objs):
        out["t_contact_s"] = float(t[int(np.argmax(objs))])
    return out


def cmd_measure(args):
    g = RealGripper(args.arm) if args.backend == "real" else SimGripper(args.arm, realistic=args.realistic)
    dt = DT_REAL if args.backend == "real" else DT_SIM
    events = []
    try:
        if args.backend == "real":
            print(f"REAL gripper on the {args.arm} arm ({g.cfg}); the arm does not move. Keep fingers clear.")
            if input("Type 'go' to start: ").strip() != "go":
                return
        for rep in range(args.reps):
            for kind, val in SEQ:
                ev = run_cmd(g, kind, val, dt)
                ev.update(rep=rep, object=False, metrics=metrics(ev))
                events.append(ev)
                m = ev["metrics"]
                print(f"  rep {rep} {kind:5s} {'' if val is None else val:<4} latency {m.get('latency_s')}  "
                      f"t10-90 {m.get('t10_90_s')}  settle {m.get('t_settle_s')}  final {m.get('final', float('nan')):.3f}", flush=True)
        if args.object and args.backend == "real":
            for rep in range(args.object_reps):
                input(f"Place the test object between the {args.arm} fingers (hold it), then press Enter ")
                for kind in ("grasp", "open"):
                    ev = run_cmd(g, kind, None, dt)
                    ev.update(rep=rep, object=True, object_name=args.object_name, metrics=metrics(ev))
                    events.append(ev)
                    m = ev["metrics"]
                    print(f"  object rep {rep} {kind:5s} contact {m.get('t_contact_s')}  final {m.get('final', float('nan')):.3f}", flush=True)
    finally:
        g.close()  # (the driver's status thread may print a serial error as the port closes: harmless)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.backend + ("-realistic" if getattr(args, "realistic", False) else "")
    out = LOGS / f"gripper_{stamp}_{tag}_{args.arm}.json"
    out.write_text(json.dumps({"arm": args.arm, "backend": args.backend, "cfg": g.cfg, "sequence": SEQ,
                               "events": events}, indent=1, default=float))
    print(f"-> {out}")


def cmd_compare(args):
    from metrics import REPORT_DIR
    rep = {}
    for arm in ([args.arm] if args.arm else ["right", "left"]):
        logs = {b: sorted(LOGS.glob(f"gripper_*_{b}_{arm}.json")) for b in BACKENDS}
        logs = {b: v for b, v in logs.items() if v}
        if "real" not in logs or len(logs) < 2:
            continue
        bs = list(logs)
        data = {b: json.loads(logs[b][-1].read_text()) for b in logs}
        rows = {}
        for b, d in data.items():
            k_in_rep = {}
            for ev in d["events"]:
                if ev.get("object"):
                    key = ("object_" + ev["cmd"])
                else:  # by position in SEQ, so real and sim line up even where the sim lands elsewhere
                    i = k_in_rep[ev["rep"]] = k_in_rep.get(ev["rep"], -1) + 1
                    prev = SEQ[i - 1] if i else None
                    key = (f"{i}:{ev['cmd']}" + ("" if ev["target"] is None else f"_{ev['target']}")
                           + (f" after {prev[0]}" + ("" if prev[1] is None else f"_{prev[1]}") if prev else ""))
                m = dict(ev["metrics"])
                if ev["cmd"] == "open":
                    m.pop("t_contact_s", None)  # obj_detected is still set from the grasp when the open starts
                rows.setdefault(key, {}).setdefault(b, []).append(m)
        table = {}
        print(f"== {arm}: " + " vs ".join(f"{b} ({logs[b][-1].name})" for b in bs) + ", median over reps")
        hdr = "/".join(bs)
        print(f"{'command':28s} | latency s {hdr} | t10-90 s {hdr} | settle s {hdr} | final {hdr}")
        for key, d in rows.items():
            med = lambda b, k: (float(np.median([m[k] for m in d.get(b, []) if m.get(k) is not None]))
                                if any(m.get(k) is not None for m in d.get(b, [])) else None)
            f = lambda v: "  -  " if v is None else f"{v:5.3f}"
            table[key] = {k: {b: med(b, k) for b in bs} for k in ("latency_s", "t10_90_s", "t_settle_s", "final", "t_contact_s")}
            t = table[key]
            col = lambda k: " / ".join(f(t[k][b]) for b in bs)
            print(f"{key[:28]:28s} | {col('latency_s')} | {col('t10_90_s')} | {col('t_settle_s')} | {col('final')}")
        rep[arm] = {**{b: logs[b][-1].name for b in bs}, "table": table}
    (REPORT_DIR / "gripper_compare.json").write_text(json.dumps(rep, indent=1))
    print(f"-> {REPORT_DIR / 'gripper_compare.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for b in ("real", "sim"):
        p = sub.add_parser(b)
        p.set_defaults(backend=b)
        p.add_argument("--arm", choices=["right", "left"], required=True)
        p.add_argument("--reps", type=int, default=3 if b == "real" else 1)
        p.add_argument("--object", action="store_true")
        p.add_argument("--object-name", default="object")
        p.add_argument("--object-reps", type=int, default=3)
        if b == "sim":
            p.add_argument("--realistic", action="store_true", help="../sim_gripper.py model")
    c = sub.add_parser("compare")
    c.add_argument("--arm", choices=["right", "left"])
    a = ap.parse_args()
    cmd_compare(a) if a.cmd == "compare" else cmd_measure(a)


if __name__ == "__main__":
    main()
