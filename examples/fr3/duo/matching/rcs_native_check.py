"""§9a.6 acceptance test: plain RCS env.step on EmptyWorldFR3DuoMatched must reproduce the
harness's fitted sim (matching/backends.py SimBackend + reports/fit_<arm>.json), since §9c.1 with the
torque-level controller at the fitted torque rate (reports/fit_lag.json).

For every complete real repetition, replays the targets open loop in both and reports
  - max |q_rcs - q_harness| over the moving joints [mrad]   (acceptance: < 0.1 mrad)
  - RMSE vs. real of both [mrad]

    python rcs_native_check.py [--arm right] [--only NAME ...] [--aggressive]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from backends import GRIPPER_OPEN, SimBackend
from fit import fitted_cfg
from config import q_home
from metrics import REPORT_DIR, SUITE_DIR, load_real, moving_joints, simulate
from rcs.envs.base import RelativeTo
from rcs.envs.configs import EmptyWorldFR3DuoMatched
from sim_env import SimMatchConfig, get_sim, reset_arms

TOL_MRAD = 0.1


class RcsEnvBackend(SimBackend):
    """The matched behaviour as RCS provides it: env.step only, no harness stepping."""

    def __init__(self, arm: str):
        self.arm = arm
        self.other = "left" if arm == "right" else "right"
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
        self.robots = {a: self.env.unwrapped.envs[a].get_wrapper_attr("robot") if hasattr(self.env.unwrapped, "envs")
                       else self.env.env.envs[a].get_wrapper_attr("robot") for a in (arm, self.other)}
        self.cfg = {"backend": "rcs-env", "creator": "EmptyWorldFR3DuoMatched"}
        self.mcfg = SimMatchConfig()
        self.reset(q_home(arm))

    def reset(self, q0: np.ndarray):
        qs = {self.arm: np.asarray(q0, dtype=float), self.other: q_home(self.other)}
        reset_arms(self.env, qs)
        for a, q in qs.items():
            self.robots[a].set_joints_hard(q)  # also ends any target ramp in progress

    def command(self, q: np.ndarray):
        self.env.step({self.arm: {"joints": np.asarray(q), "gripper": GRIPPER_OPEN},
                       self.other: {"joints": q_home(self.other), "gripper": GRIPPER_OPEN}})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="right")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--aggressive", action="store_true", help="also the large (extrap) steps")
    args = ap.parse_args()
    man = json.loads((SUITE_DIR / args.arm / "manifest.json").read_text())["trajectories"]
    names = args.only or [n for n, e in man.items() if args.aggressive or not e["aggressive"]]
    rate = json.loads((REPORT_DIR / "fit_lag.json").read_text())["chosen"]
    fcfg = fitted_cfg(args.arm, tau_rate=rate["tau_rate"], tau_lag=rate["tau_lag"])
    harness, native = SimBackend(args.arm, fcfg), RcsEnvBackend(args.arm)
    real = load_real(args.arm, names)
    worst, rows = 0.0, []
    for n in names:
        if n not in real:
            continue
        js = moving_joints(man[n]["info"])
        for rp in real[n]:
            a = simulate(args.arm, fcfg, rp["q_target"], rp["q_start"], harness)["q"]
            b = simulate(args.arm, fcfg, rp["q_target"], rp["q_start"], native)["q"]
            d = np.abs(a - b)[:, js].max() * 1e3
            worst = max(worst, d)
            rh = np.sqrt(((a - rp["q"])[:, js] ** 2).mean()) * 1e3
            rn = np.sqrt(((b - rp["q"])[:, js] ** 2).mean()) * 1e3
            rows.append((n, rp["rep"], d, rh, rn))
        print(f"{n:16s} max|rcs-harness| {max(r[2] for r in rows if r[0] == n):.4f} mrad   "
              f"RMSE vs real: harness {np.mean([r[3] for r in rows if r[0] == n]):.3f}  rcs {np.mean([r[4] for r in rows if r[0] == n]):.3f}", flush=True)
    harness.stop()
    native.stop()
    print(f"\nworst max|rcs - harness| = {worst:.4f} mrad over {len(rows)} runs -> {'PASS' if worst < TOL_MRAD else 'FAIL'} (tol {TOL_MRAD})")


if __name__ == "__main__":
    main()
