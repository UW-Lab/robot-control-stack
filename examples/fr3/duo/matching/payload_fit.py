"""Configuration-dependent gravity-model error of the real arm (osc_sysid_plan.md §3, hypothesis from the
OSC hold): fit a payload correction plus a constant per-joint offset to the static torque residuals.

Observable: at rest the controller's torque tau_J_d = (true gravity - libfranka's gravity model) + friction.
Averaging over approaches from different directions cancels the friction:
  joint two-sided hold   mean over the two sides, per pose (5 poses)
  OSC hold               mean over the 12 approach directions, per base and repetition
Model (per joint, N m):
  dg(q) = b + Y(q) theta,   theta = (dm [kg], d(m c)_x, d(m c)_y, d(m c)_z [kg m])
the gravity torque of a payload mass / first-moment error at the flange (flange frame, the Desk payload's
frame), with the duo mount's tilted gravity direction from the MuJoCo scene. b is a constant per-joint
offset (torque-sensor / model bias). Least squares, weighted by 1 / (friction scatter of the mean).

    python payload_fit.py [--arm right]   -> reports/payload_fit_<arm>.json
"""

from __future__ import annotations

import argparse
import glob
import json

import mujoco as mj
import numpy as np

from backends import FLANGE_Z
from metrics import REPORT_DIR
from sim_env import arm_joint_ids, get_sim, make_sim_env, reset_arms
from config import q_home

N_LAST = 40  # last 2 s of each hold


def joint_hold_points(arm: str) -> list[dict]:
    pts = []
    for stem in sorted(glob.glob(f"logs/hold_*_real_{arm}.npz")):
        meta = stem.replace(".npz", "_meta.json")
        try:
            if json.load(open(meta))["meta"].get("error"):
                continue
        except FileNotFoundError:
            pass
        with np.load(stem) as z:
            A = {k: z[k] for k in z.files}
        ph = A["phase"].astype(str)
        for pose in sorted({p.split("/")[0] for p in ph if p.endswith("/hold")}):
            sides = [np.where(ph == f"{pose}/{s}/hold")[0][-N_LAST:] for s in ("above", "below")]
            if any(len(i) == 0 for i in sides):
                continue
            taus = np.array([A["tau_J_d"][i].mean(0) for i in sides])
            pts.append({"src": f"joint:{stem.split('_')[1]}:{pose}", "q": np.mean([A["q"][i].mean(0) for i in sides], 0),
                        "dg": taus.mean(0), "sigma": np.abs(taus[0] - taus[1]) / 2 / np.sqrt(2) + 0.02})
    return pts


def osc_hold_points(arm: str) -> list[dict]:
    pts = []
    for stem in sorted(glob.glob(f"logs/osc_hold_*_real_{arm}.npz")):
        if json.load(open(stem.replace(".npz", "_meta.json")))["meta"].get("error"):
            continue
        with np.load(stem) as z:
            A = {k: z[k] for k in z.files}
        ph = A["phase"].astype(str)
        for b in ("home", "fwd", "side"):
            holds = sorted({p for p in ph if p.startswith(b + "/") and p.endswith("/hold")})
            if not holds:
                continue
            idx = [np.where(ph == h)[0][-N_LAST:] for h in holds]
            T = np.array([A["tau_J_d"][i].mean(0) for i in idx])
            pts.append({"src": f"osc:{stem.split('_')[2]}:{b}", "q": np.mean([A["q"][i].mean(0) for i in idx], 0),
                        "dg": T.mean(0), "sigma": T.std(0) / np.sqrt(len(T)) + 0.02})
    return pts


class GravityRegressor:
    """Y(q) (7 x 4): joint torque per unit payload mass / first-moment error, gravity of the scene."""

    def __init__(self, arm: str):
        self.arm = arm
        self.env = make_sim_env()
        self.m, self.d = get_sim(self.env).model, get_sim(self.env).data
        self.qadr, self.dadr, _ = arm_joint_ids(self.m, arm)
        self.b7 = self.m.body(f"robot{arm}_fr3_link7").id
        self.other = "left" if arm == "right" else "right"

    def __call__(self, q: np.ndarray) -> np.ndarray:
        m, d = self.m, self.d
        reset_arms(self.env, {self.arm: q, self.other: q_home(self.other)})
        R7 = d.xmat[self.b7].reshape(3, 3)
        p_f = d.xpos[self.b7] + R7 @ np.array([0, 0, FLANGE_Z])
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mj.mj_jac(m, d, jacp, jacr, p_f, self.b7)
        Jv, Jw = jacp[:, self.dadr], jacr[:, self.dadr]
        g = m.opt.gravity.copy()
        # holding torque of mass dm at the flange: -Jv^T (dm g); of first moment dmc (flange frame):
        # the point moves by R7 c, extra holding torque -Jw^T ((R7 dmc) x g)
        Y = np.zeros((7, 4))
        Y[:, 0] = -Jv.T @ g
        for k in range(3):
            Y[:, 1 + k] = -Jw.T @ np.cross(R7[:, k], g)
        return Y

    def close(self):
        self.env.close()


def fit(pts: list[dict], Yq: list[np.ndarray], use_payload: bool = True):
    rows, rhs, w = [], [], []
    for p, Y in zip(pts, Yq):
        for j in range(7):
            x = np.zeros(7 + 4)
            x[j] = 1.0
            if use_payload:
                x[7:] = Y[j]
            rows.append(x / p["sigma"][j])
            rhs.append(p["dg"][j] / p["sigma"][j])
    A, y = np.array(rows), np.array(rhs)
    if not use_payload:
        A = A[:, :7]
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    b = sol[:7]
    th = sol[7:] if use_payload else np.zeros(4)
    return b, th


def predict(b, th, Y):
    return b + Y @ th


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="right")
    args = ap.parse_args()
    pts = joint_hold_points(args.arm) + osc_hold_points(args.arm)
    reg = GravityRegressor(args.arm)
    Yq = [reg(p["q"]) for p in pts]
    reg.close()
    np.set_printoptions(precision=3, suppress=True, sign=" ")
    print(f"{len(pts)} poses: {[p['src'] for p in pts]}")

    out = {"arm": args.arm, "points": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()} for p in pts], "models": {}}
    for name, use in (("constant", False), ("constant+payload", True)):
        b, th = fit(pts, Yq, use)
        res = np.array([p["dg"] - predict(b, th, Y) for p, Y in zip(pts, Yq)])
        # leave one pose out
        loo = []
        for i in range(len(pts)):
            keep = [k for k in range(len(pts)) if k != i]
            bi, thi = fit([pts[k] for k in keep], [Yq[k] for k in keep], use)
            loo.append(pts[i]["dg"] - predict(bi, thi, Yq[i]))
        loo = np.array(loo)
        m = {"b": b.tolist(), "theta": th.tolist(),
             "rms_per_joint": np.sqrt((res ** 2).mean(0)).tolist(), "loo_rms_per_joint": np.sqrt((loo ** 2).mean(0)).tolist(),
             "residuals": res.tolist(), "loo_residuals": loo.tolist()}
        if use:
            mass = 1.204
            m["dm_kg"] = float(th[0])
            m["dcom_mm"] = (np.array(th[1:]) / (mass + th[0]) * 1e3 - th[0] / (mass + th[0]) * np.array([14.9, 0.2, 42.3])).tolist()
        out["models"][name] = m
        print(f"\n== {name}: b {np.array(b)}" + (f"  dm {th[0]:+.3f} kg  d(mc) {np.array(th[1:]) * 1e3} kg mm" if use else ""))
        if use:
            print(f"   -> payload CoM change [mm] {np.array(m['dcom_mm'])} (Desk CoM 14.9, 0.2, 42.3 mm)")
        print(f"   fit RMS  [Nm] {np.sqrt((res ** 2).mean(0))}")
        print(f"   LOO RMS  [Nm] {np.sqrt((loo ** 2).mean(0))}")
        print("   J5 / J6 / J7 per pose: measured | fit | LOO residual")
        for p, Y, l in zip(pts, Yq, loo):
            f = predict(b, th, Y)
            print(f"     {p['src']:32s} {p['dg'][4:]} | {f[4:]} | {l[4:]}")
    (REPORT_DIR / f"payload_fit_{args.arm}.json").write_text(json.dumps(out, indent=1))
    print(f"\n-> {REPORT_DIR / f'payload_fit_{args.arm}.json'}")


if __name__ == "__main__":
    main()
