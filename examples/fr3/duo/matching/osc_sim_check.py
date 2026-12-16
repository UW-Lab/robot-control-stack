"""Checks and predictions for the MuJoCo port of RCS's OSC (osc.py), before any real OSC run (§10).

  jac      the controller's TCP Jacobian vs. finite differences of the TCP pose
  ideal    frictionless plant, controller M = exact plant M, no deadband / rate limit / clamp / residual
           mass: Lambda-OSC must turn the arm into the decoupled 2nd-order system
             x'' = Kp (x_d - x) - Kd x'          (translation, Kd = 2 sqrt(Kp): critically damped)
             th'' = Kr sin((th_d - th) / 2) - Kdr th'   (rotation: RCS's error is the quaternion vector)
           driven by the same pose ramp. Off-axis motion must stay ~0.
  posture  fitted plant, 20 s hold at the Cartesian suite's three base poses with the old deoxys
           nullspace posture vs. the duo home: joint drift (elbow self-motion) and TCP drift
  steps    fitted plant at home: +-1 / 3 cm per axis, +-0.05 rad about each axis, 2 s each:
           static error (friction against the Cartesian stiffness), overshoot, peak speeds
  suite    fitted plant, the 18 Cartesian suite trajectories (flange targets) open loop from q_ik[0]:
           tracking, peak TCP / joint speed (vs. the FR3 limits), torque, nullspace drift

    python osc_sim_check.py [--arm right|left|both] [--only jac ideal posture steps suite]
    -> reports/osc_sim_check_<arm>.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from config import DT, FREQ, REAL, dq_limit_ratio, q_home, run_metadata
from metrics import REPORT_DIR
from osc import DEOXYS_NULLSPACE_Q, OSCConfig, SimOSCBackend, mat2quat, osc_cfg, qconj, qmul, quat2mat
from sim_env import SimMatchConfig
from suite import CART_BASES, SUITE_DIR, MIRROR, load


def rot_err(R_d, R):
    """Rotation vector of R_d R^T [rad] (base frame)."""
    q = qmul(mat2quat(R_d), qconj(mat2quat(R)))
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, q[0]) * q[1:] / s


def run(b: SimOSCBackend, targets) -> dict:
    rows = []
    for T in targets:
        b.command(T)
        r = b.read()
        rows.append({"q": r["q"], "dq": r["dq"], "tau": r["tau_J_d"], "T": r["O_T_TCP"], "T_cmd": np.asarray(T)})
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def tcp_vel(log) -> tuple[np.ndarray, np.ndarray]:
    p = log["T"][:, :3, 3]
    return np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1) / DT], p


# ---------------------------------------------------------------- jac
def check_jac(arm: str) -> dict:
    b = SimOSCBackend(arm, osc_cfg(arm))
    d = b.sim.data
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(5):
        q = q_home(arm) + rng.uniform(-0.3, 0.3, 7)
        b.reset(q)
        T = b.tcp_pose()
        J = b.jacobian()
        Jn = np.zeros((6, 7))
        for j in range(7):
            d.qpos[b.qadr[j]] += 1e-6
            b._update()
            T2 = b.tcp_pose()
            d.qpos[b.qadr[j]] -= 1e-6
            Jn[:3, j] = (T2[:3, 3] - T[:3, 3]) / 1e-6
            Jn[3:, j] = rot_err(T2[:3, :3], T[:3, :3]) / 1e-6
        b._update()
        worst = max(worst, float(np.abs(J - Jn).max()))
    b.stop()
    return {"max_abs_diff": worst, "ok": worst < 1e-4}


# ---------------------------------------------------------------- ideal
def ideal_backend(arm: str, lambda_mode: str) -> SimOSCBackend:
    mcfg = SimMatchConfig(kp=REAL["kp"], kv=REAL["kd"], interp=True, torque_ctrl=True, tau_rate=1e9,
                          frictionloss=[0.0] * 7, damping=[0.0] * 7, bias=[0.0] * 7)
    ocfg = OSCConfig(residual_mass=[0.0] * 7, pos_deadband=0.0, ori_deadband=0.0, ctrl_mass_armature=True,
                     lambda_mode=lambda_mode)
    return SimOSCBackend(arm, mcfg, ocfg)


def ref_response(x0, xd_ticks, kp, kd, rot=False, ms=1000 // FREQ):
    """Reference 2nd-order response on the real interpolator's 500 Hz ramp (integer-ms timing)."""
    from osc import PoseInterp

    it = PoseInterp(FREQ, 500)
    x, v, t_ms, out = 0.0, 0.0, 0, []
    for xd in xd_ticks:
        it.reset(t_ms, np.array([x0, 0, 0]), np.array([1.0, 0, 0, 0]), np.array([xd, 0, 0]), np.array([1.0, 0, 0, 0]))
        for _ in range(ms):
            t_ms += 1
            p, _ = it.next_step(t_ms)
            e = p[0] - x
            a = kp * (np.sin(e / 2) if rot else e) - kd * v  # RCS: quaternion vector, ~ e / 2
            v += a * 1e-3
            x += v * 1e-3
        out.append(x)
    return np.array(out)


def check_ideal(arm: str) -> dict:
    """"full": the port's correctness check (must match the reference). "decoupled": RCS's real law on
    the same ideal plant, i.e. how far RCS's OSC itself is from the textbook decoupled response."""
    out = {mode: _ideal(arm, mode) for mode in ("full", "decoupled")}
    out["decoupled"].pop("ok")  # a property of RCS's law, not pass / fail
    return out


def _ideal(arm: str, lambda_mode: str) -> dict:
    b = ideal_backend(arm, lambda_mode)
    oc = b.ocfg
    res = {}
    for kind, ax in [(k, a) for k in ("pos", "rot") for a in range(3)]:
        b.reset(q_home(arm))
        T0 = b.read()["O_T_TCP"]
        a = 0.01 if kind == "pos" else 0.05
        prof = np.r_[np.zeros(5), np.full(30, a), np.full(30, 0.0)]
        targets = []
        for x in prof:
            T = T0.copy()
            if kind == "pos":
                T[ax, 3] += x
            else:
                e = np.zeros(3)
                e[ax] = x
                T[:3, :3] = quat2mat(np.r_[np.cos(x / 2), np.sin(x / 2) * np.eye(3)[ax]]) @ T0[:3, :3]
            targets.append(T)
        log = run(b, targets)
        if kind == "pos":
            y = log["T"][:, :3, 3] - T0[:3, 3]
            on, off_ax = y[:, ax], np.delete(y, ax, axis=1)
            ref = ref_response(0.0, prof, oc.kp_p[ax], 2 * np.sqrt(oc.kp_p[ax]))
            off_rot = np.array([np.abs(rot_err(T[:3, :3], T0[:3, :3])).max() for T in log["T"]])
        else:
            rv = np.array([rot_err(T[:3, :3], T0[:3, :3]) for T in log["T"]])
            on, off_ax = rv[:, ax], np.delete(rv, ax, axis=1)
            ref = ref_response(0.0, prof, oc.kp_r, 2 * np.sqrt(oc.kp_r), rot=True)
            off_rot = np.abs(log["T"][:, :3, 3] - T0[:3, 3]).max(1)
        res[f"{kind}_{'xyz'[ax]}"] = {
            "amp": a, "max_dev_from_ref_rel": float(np.abs(on - ref).max() / a),
            "peak": float(on.max() / a), "ref_peak": float(ref.max() / a),
            "off_axis_rel": float(np.abs(off_ax).max() / a),
            "other_channel_max": float(off_rot.max()),
        }
    b.stop()
    res["ok"] = all(v["max_dev_from_ref_rel"] < 0.03 and v["off_axis_rel"] < 0.03 for v in res.values() if isinstance(v, dict))
    return res


# ---------------------------------------------------------------- posture
def check_posture(arm: str, hold_s: float = 20.0) -> dict:
    sign = np.ones(7) if arm == "right" else MIRROR
    out = {}
    for label, ns in (("deoxys", DEOXYS_NULLSPACE_Q), ("duo_home", None)):
        b = SimOSCBackend(arm, osc_cfg(arm), OSCConfig(nullspace_q=ns))
        for bname, off in CART_BASES.items():
            qb = q_home(arm) + sign * np.asarray(off, dtype=float)
            b.reset(qb)
            T0 = b.read()["O_T_TCP"]
            log = run(b, [T0] * int(hold_s * FREQ))
            dq_ = log["q"] - qb
            out[f"{label}/{bname}"] = {
                "q_drift_max_rad": float(np.abs(dq_[-1]).max()), "q_drift_joint": int(np.abs(dq_[-1]).argmax()) + 1,
                "q_drift_rad": dq_[-1].tolist(),
                "tcp_drift_mm": float(np.linalg.norm(log["T"][-1, :3, 3] - T0[:3, 3]) * 1e3),
                "tcp_rot_drift_mrad": float(np.linalg.norm(rot_err(log["T"][-1, :3, :3], T0[:3, :3])) * 1e3),
                "still_moving_rad_s": float(np.abs(log["dq"][-int(2 * FREQ):]).max()),
            }
        b.stop()
    return out


# ---------------------------------------------------------------- steps
def check_steps(arm: str) -> dict:
    b = SimOSCBackend(arm, osc_cfg(arm))
    out = {}
    for kind, amps in (("pos", (0.01, 0.03, -0.01, -0.03)), ("rot", (0.05, -0.05))):
        for ax in range(3):
            for a in amps:
                b.reset(q_home(arm))
                T0 = b.read()["O_T_TCP"]
                T = T0.copy()
                if kind == "pos":
                    T[ax, 3] += a
                else:
                    T[:3, :3] = quat2mat(np.r_[np.cos(a / 2), np.sin(a / 2) * np.eye(3)[ax]]) @ T0[:3, :3]
                log = run(b, [T0] * 5 + [T] * 40)
                if kind == "pos":
                    y = log["T"][:, ax, 3] - T0[ax, 3]
                    off = np.linalg.norm(np.delete(log["T"][-1, :3, 3] - T[:3, 3], ax))
                else:
                    y = np.array([rot_err(Tk[:3, :3], T0[:3, :3])[ax] for Tk in log["T"]])
                    off = np.linalg.norm(np.delete(rot_err(T[:3, :3], log["T"][-1, :3, :3]), ax))
                v, _ = tcp_vel(log)
                out[f"{kind}_{'xyz'[ax]}_{a:+.2f}"] = {
                    "final_frac": float(y[-1] / a), "static_err": float(a - y[-1]), "overshoot_frac": float(max(0, y.max() / a - 1) if a > 0 else max(0, y.min() / a - 1)),
                    "off_axis": float(off), "peak_tcp_speed_m_s": float(v.max()),
                    "peak_dq_ratio": float(np.abs(dq_limit_ratio(log["q"], log["dq"])).max()),
                    "peak_tau_Nm": float(np.abs(log["tau"]).max()),
                }
    b.stop()
    return out


# ---------------------------------------------------------------- suite
def check_suite(arm: str) -> dict:
    man = json.loads((SUITE_DIR / arm / "manifest.json").read_text())["cartesian"]
    b = SimOSCBackend(arm, osc_cfg(arm))
    out = {}
    for name, e in man.items():
        tr = load(SUITE_DIR / arm / e["file"])
        Ts, q0 = tr["T_target"], tr["q_ik"][0]
        b.reset(q0)
        log = run(b, list(Ts) + [Ts[-1]] * FREQ)
        n = len(Ts)
        perr = np.linalg.norm(log["T"][:, :3, 3] - log["T_cmd"][:, :3, 3], axis=1)
        rerr = np.array([np.linalg.norm(rot_err(c[:3, :3], m[:3, :3])) for c, m in zip(log["T_cmd"], log["T"])])
        v, _ = tcp_vel(log)
        q_ik = tr["q_ik"]
        out[name] = {
            "pos_rmse_mm": float(np.sqrt(np.mean(perr[:n] ** 2)) * 1e3), "pos_max_mm": float(perr.max() * 1e3),
            "rot_max_mrad": float(rerr.max() * 1e3), "peak_tcp_speed_m_s": float(v.max()),
            "peak_dq_ratio": float(np.abs(dq_limit_ratio(log["q"], log["dq"])).max()),
            "peak_dq_rad_s": float(np.abs(log["dq"]).max()), "peak_tau_Nm": np.abs(log["tau"]).max(0).round(2).tolist(),
            "max_q_dev_from_ik_rad": float(np.abs(log["q"][:n] - q_ik[: n]).max()) if len(q_ik) == n else None,
            "final_q_dev_from_start_rad": float(np.abs(log["q"][-1] - q0).max()),
        }
    b.stop()
    return out


CHECKS = {"jac": check_jac, "ideal": check_ideal, "posture": check_posture, "steps": check_steps, "suite": check_suite}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="both", choices=["right", "left", "both"])
    ap.add_argument("--only", nargs="*", default=list(CHECKS))
    args = ap.parse_args()
    for arm in (["right", "left"] if args.arm == "both" else [args.arm]):
        path = REPORT_DIR / f"osc_sim_check_{arm}.json"
        rep = json.loads(path.read_text()) if path.exists() else {}
        rep["meta"] = {**run_metadata(arm, "sim"), "osc_default": OSCConfig().to_dict()}
        for c in args.only:
            t = time.time()
            rep[c] = CHECKS[c](arm)
            print(f"[{arm}] {c} done in {time.time() - t:.0f} s")
        path.write_text(json.dumps(rep, indent=1, default=lambda o: np.asarray(o).tolist()))
        print(f"-> {path}")


if __name__ == "__main__":
    main()
