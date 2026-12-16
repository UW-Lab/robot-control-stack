"""libfranka's model vs the MuJoCo model, at the poses of the real OSC holds (osc_sysid_plan.md §3).

Why: position holds match, rotation holds do not (band/bias, both arms). RCS's OSC scales the rotation
stiffness by Lambda_o = (Jo M^-1 Jo^T)^-1 built from libfranka's M (Desk load included); the sim port
uses the MJCF mass matrix. A different wrist / load inertia changes Lambda_o but hardly Lambda_p.

    python mass_compare.py dump --arm left       # ROBOT: connects read-only, NO motion (~1 min)
    python mass_compare.py compare --arm left    # offline -> reports/mass_compare_<arm>.json

dump: poses = the anchor and every hold (mean q over its last 4 s) of the newest complete real
osc_hold log of the arm, plus the duo home; tools/franka_model_dump (C++, linked against the same
libfranka + pinocchio that RCS loads) evaluates mass(q) / gravity(q) with the load read from the robot.
Nothing is commanded: the tool only does readOnce() + loadModel(); the arm stays in whatever mode it is.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from config import q_home
from metrics import REPORT_DIR
from osc import SimOSCBackend, osc_cfg, pinv_eps
from osc_compare import load_log

HERE = Path(__file__).resolve().parent
TOOL = HERE / "tools" / "franka_model_dump"
HOLD_TAIL = 80  # ticks = 4 s at 20 Hz


def arm_ip(arm: str) -> str:
    """The IP RealBackend connects to (same config source)."""
    from duo_config import LabFrankaDuoEnv

    return LabFrankaDuoEnv().config().robot_cfgs[arm].ip


def newest_log(arm: str) -> str:
    for f in sorted(glob.glob(str(HERE / "logs" / f"osc_hold_*_real_{arm}_meta.json")), reverse=True):
        if not json.loads(Path(f).read_text())["meta"].get("error"):
            return f.removesuffix("_meta.json")
    sys.exit(f"no complete real osc_hold log for the {arm} arm")


def hold_poses(arm: str) -> tuple[list[str], np.ndarray]:
    rows, _ = load_log(Path(newest_log(arm)))
    by = {}
    for r in rows:
        by.setdefault(str(r["phase"]), []).append(r["q"])
    names = ["home"]
    qs = [q_home(arm)]
    for ph, q in by.items():
        if ph.endswith("/anchor") or ph.endswith("/hold"):
            names.append(ph)
            qs.append(np.mean(q[-HOLD_TAIL:], axis=0))
    return names, np.array(qs)


def dump(arm: str):
    if not TOOL.exists():
        sys.exit(f"{TOOL} missing: build it (see tools/franka_model_dump.cpp)")
    names, qs = hold_poses(arm)
    pf = REPORT_DIR / f"libfranka_poses_{arm}.txt"
    REPORT_DIR.mkdir(exist_ok=True)
    np.savetxt(pf, qs, fmt="%.10f")
    print(f"{arm}: {len(qs)} poses from {Path(newest_log(arm)).name}; connecting to {arm_ip(arm)} read-only (no motion)")
    p = subprocess.run([str(TOOL), arm_ip(arm), str(pf)], capture_output=True, text=True, timeout=120)
    if p.returncode:
        sys.exit(f"franka_model_dump failed ({p.returncode}): {p.stderr.strip()}")
    out = json.loads(p.stdout)
    out["names"] = names
    out["log"] = Path(newest_log(arm)).name
    (REPORT_DIR / f"libfranka_model_{arm}.json").write_text(json.dumps(out, indent=1))
    print(f"load read back: m_total {out['m_total']:.3f} kg, F_x_Ctotal {np.round(np.array(out['F_x_Ctotal']) * 1e3, 1)} mm")
    print(f"-> {REPORT_DIR / f'libfranka_model_{arm}.json'}   (now: python mass_compare.py compare --arm {arm})")


def lam(J, M):
    return pinv_eps(J @ np.linalg.inv(M) @ J.T)


def compare(arm: str):
    real = json.loads((REPORT_DIR / f"libfranka_model_{arm}.json").read_text())
    b = SimOSCBackend(arm, osc_cfg(arm))
    m, d = b.sim.model, b.sim.data
    res = b.residual
    rows = []
    for name, P in zip(real["names"], real["poses"]):
        q = np.array(P["q"])
        b.reset(q)
        b._update()
        b.tcp_pose()
        J = b.jacobian()
        Ms = b.mass_matrix() - res  # MJCF M without rotor armature (what the port uses), no residual
        Mr = np.array(P["M"]).reshape(7, 7, order="F")  # libfranka: column-major
        d.qvel[:] = 0
        import mujoco as mj

        # libfranka's gravity(q, m, c) assumes the default gravity_earth = -z of the robot base, not the
        # tilted duo mount: evaluate the MJCF with the same base-frame vector (model check, not the plant)
        g0 = m.opt.gravity.copy()
        m.opt.gravity[:] = b.T0[:3, :3] @ np.array([0.0, 0.0, -9.81])
        mj.mj_rne(m, d, 0, b.rne)
        m.opt.gravity[:] = g0
        gs = b.rne[b.dadr].copy()
        gr = np.array(P["g"])
        Lp_s, Lp_r = lam(J[:3], Ms + res), lam(J[:3], Mr + res)
        Lo_s, Lo_r = lam(J[3:], Ms + res), lam(J[3:], Mr + res)
        rows.append({"name": name, "q": q.tolist(),
                     "M_rel_diag": ((np.diag(Mr) - np.diag(Ms)) / np.diag(Ms)).tolist(),
                     "M_wrist_real": Mr[4:, 4:].tolist(), "M_wrist_sim": Ms[4:, 4:].tolist(),
                     "Lp_diag_ratio": (np.diag(Lp_r) / np.diag(Lp_s)).tolist(),
                     "Lo_diag_ratio": (np.diag(Lo_r) / np.diag(Lo_s)).tolist(),
                     "Lo_real": Lo_r.tolist(), "Lo_sim": Lo_s.tolist(),
                     "g_real_minus_sim": (gr - gs).tolist()})
    out = {"arm": arm, "log": real["log"], "load": {k: real[k] for k in ("m_total", "F_x_Ctotal", "I_total", "m_ee", "I_ee", "m_load")},
           "poses": rows}
    for key in ("M_rel_diag", "Lp_diag_ratio", "Lo_diag_ratio", "g_real_minus_sim"):
        a = np.array([r[key] for r in rows])
        out[f"{key}_mean"], out[f"{key}_min"], out[f"{key}_max"] = a.mean(0).tolist(), a.min(0).tolist(), a.max(0).tolist()
    f = REPORT_DIR / f"mass_compare_{arm}.json"
    f.write_text(json.dumps(out, indent=1))
    np.set_printoptions(precision=3, suppress=True)
    print(f"{arm}: {len(rows)} poses ({real['log']}); load m_total {real['m_total']:.3f} kg, I_total diag "
          f"{np.round(np.diag(np.array(real['I_total']).reshape(3, 3)) * 1e3, 2)} g m^2")
    print("  (libfranka - sim) / sim, M diagonal, mean [min..max]:")
    for j in range(7):
        print(f"    J{j + 1}: {out['M_rel_diag_mean'][j]:+.3f}  [{out['M_rel_diag_min'][j]:+.3f} .. {out['M_rel_diag_max'][j]:+.3f}]")
    for key, lab in (("Lp_diag_ratio", "Lambda_p (x,y,z)"), ("Lo_diag_ratio", "Lambda_o (rx,ry,rz)")):
        print(f"  {lab} libfranka / sim, mean {np.array(out[key + '_mean'])}  min {np.array(out[key + '_min'])}  max {np.array(out[key + '_max'])}")
    for base in ("home", "fwd", "side"):
        sel = [r for r in rows if r["name"].startswith(f"{base}/")]
        if sel:
            print(f"  [{base}] Lambda_o ratio {np.mean([r['Lo_diag_ratio'] for r in sel], 0)}  Lambda_p ratio "
                  f"{np.mean([r['Lp_diag_ratio'] for r in sel], 0)}")
    print(f"  gravity libfranka - sim [Nm], mean {np.array(out['g_real_minus_sim_mean'])}  "
          f"max |.| {np.abs(np.array([r['g_real_minus_sim'] for r in rows])).max(0)}")
    print(f"-> {f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dump", "compare"])
    ap.add_argument("--arm", default="right")
    a = ap.parse_args()
    dump(a.arm) if a.cmd == "dump" else compare(a.arm)


if __name__ == "__main__":
    main()
