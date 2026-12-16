"""Export a fitted FR3 duo OSC model as one YAML file, and load it back (osc_sysid_plan.md §5.3).

The YAML is the hand-off for anything outside this folder (IsaacLab port, other MuJoCo scenes): per arm
the joint plant (friction with stick-slip, damping, armature, bias), the 1 kHz torque path (rate limit,
clamp), the joint controller used between OSC segments, the RCS OSC config (osc-20hz-v2), the flange
payload as one rigid body, and the held-out scores it was validated with.

    python export_sysid.py --model v2-rate300   -> ../sysid/fr3_duo_osc_fit-osc-v2-rate300.yaml
    python export_sysid.py --model v2.1         -> ../sysid/fr3_duo_osc_fit-osc-v2.1.yaml

    from export_sysid import load_sysid
    mcfg, ocfg = load_sysid(path, "right")   # SimMatchConfig, OSCConfig, as the replays use them
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "sysid"
ARMS = ("right", "left")
OSC_LOG = {"right": "osc_suite_20261215-190055_real_right", "left": "osc_suite_20261215-193019_real_left"}

MODELS = {
    # fit-osc-v2 armature/damping with the torque rate limit pinned back at 300 Nm/s: v2 did not identify
    # the rate (§5.2 ablation), and the warm start of v2.1 scores the same as v2 on the training set.
    "v2-rate300": {"version": "fit-osc-v2 (tau_rate pinned at 300 Nm/s)", "report": "fit_osc2_{arm}.json",
                   "x": lambda rep: rep["x"][:14], "status": "intermediate; superseded by fit-osc-v2.1 when it lands"},
    "v2.1": {"version": "fit-osc-v2.1", "report": "fit_osc21_{arm}.json", "x": lambda rep: rep["x"],
             "status": "current"},
}


def payload(arm: str) -> dict:
    """Everything beyond link7 as one rigid body in the flange frame: mass, COM, inertia about the COM."""
    import mujoco as mj
    from config import q_home
    from sim_env import get_sim, make_sim_env, reset_arms
    from backends import FLANGE_Z
    env = make_sim_env()
    reset_arms(env, {a: q_home(a) for a in ARMS})
    m, d = get_sim(env).model, get_sim(env).data
    mj.mj_forward(m, d)
    l7 = m.body(f"robot{arm}_fr3_link7").id
    R7, p7 = d.xmat[l7].reshape(3, 3), d.xpos[l7]
    pf = p7 + R7 @ np.array([0, 0, FLANGE_Z])
    bodies, M, mc = [], 0.0, np.zeros(3)
    for b in range(m.nbody):
        p = b
        while p not in (0, l7):
            p = m.body_parentid[p]
        if p == l7 and b != l7 and m.body_mass[b] > 0:
            bodies.append(b)
            M += m.body_mass[b]
            mc += m.body_mass[b] * (R7.T @ (d.xipos[b] - pf))
    com = mc / M
    I = np.zeros((3, 3))
    for b in bodies:
        Rb = R7.T @ d.ximat[b].reshape(3, 3)
        r = R7.T @ (d.xipos[b] - pf) - com
        I += Rb @ np.diag(m.body_inertia[b]) @ Rb.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    gc = float(sum(m.body_mass[b] * m.body_gravcomp[b] for b in bodies))
    env.close()
    return {"frame": "flange (link7 + %.4f m along z), at the duo home" % FLANGE_Z, "mass_kg": float(M),
            "com_m": com.tolist(), "inertia_about_com_kgm2": I.tolist(), "gravity_compensated_kg": gc,
            "bodies": [m.body(b).name for b in bodies]}


def scores(model: str, arm: str, rep: dict) -> dict:
    """Pass-3 (held-out) medians the model was checked with."""
    def med(rows, kind):
        rs = [r for r in rows if r.get("kind") == kind]
        return {k: round(float(np.median([r[k] for r in rs])), 2) for k in ("p_mm", "r_mrad", "q_mrad")} if rs else None
    out = {}
    if "test" in rep and rep["test"]["fit"] and "kind" in rep["test"]["fit"][0]:
        for kind in ("taper2", "train", "test"):
            out[{"taper2": "fast_taper2", "train": "slow_suite_train_split", "test": "slow_suite_test_split"}[kind]] = {
                "fit-osc-v1": med(rep["test"]["start"], kind), "this": med(rep["test"]["fit"], kind)}
    if model == "v2-rate300":
        out["note"] = ("'this' = fit-osc-v2 with its fitted rate; pinning 300 Nm/s changes pass-3 taper2 mean q by "
                       "+0.5 mrad (right) / 0.0 (left), §5.2 ablation")
    return out


def export(model: str) -> Path:
    import fit_osc2
    from config import q_home
    from metrics import REPORT_DIR
    from osc import ocfg_from_meta
    spec = MODELS[model]
    doc = {"model": spec["version"], "status": spec["status"],
           "created": datetime.datetime.now().isoformat(timespec="seconds"),
           "source": "examples/fr3/duo/matching (osc_sysid_plan.md §5), reports/" + spec["report"].format(arm="<arm>"),
           "units": "SI: rad, rad/s, Nm, Nm s/rad, kg m^2, Nm/s, m, kg",
           "plant_notes": [
               "Joint plant on top of the rigid-body FR3 + Robotiq 2F-85 + D405 mount model (MuJoCo scene "
               "EmptyWorldFR3Duo); armature = reflected rotor inertia added to each dof's diagonal.",
               "Friction: Coulomb (MuJoCo frictionloss) at 'kinetic' while |dq| >= stick_vel, at 'static' while "
               "|dq| < stick_vel, switched every physics step.",
               "bias: constant joint torque added to the plant (gravity-model / torque-sensor offset of the real arm).",
               "Torque path at 1 kHz: tau_cmd -> rate limit (|dtau| <= tau_rate*dt, franka::limitRate) -> clamp.",
               "The OSC's mass matrix is the rigid-body one WITHOUT armature (libfranka's model has no rotor "
               "inertia), plus residual_mass on the diagonal."],
           "arms": {}}
    for arm in ARMS:
        rep = json.loads((REPORT_DIR / spec["report"].format(arm=arm)).read_text())
        c = fit_osc2.cfg_from_x(arm, spec["x"](rep))
        if model == "v2-rate300":
            assert abs(c.tau_rate - 300.0) < 1e-9
        meta = json.loads((HERE / "logs" / f"{OSC_LOG[arm]}_meta.json").read_text())
        oc = ocfg_from_meta(meta).to_dict()
        if oc["nullspace_q"] is None:
            oc["nullspace_q"] = [float(v) for v in q_home(arm)]
        f = lambda v: [round(float(a), 6) for a in v]
        doc["arms"][arm] = {
            "joint_plant": {"friction_kinetic_nm": f(c.frictionloss),
                            "friction_static_nm": f(np.array(c.frictionloss) * np.array(c.static_ratio)),
                            "stick_vel_rad_s": f(c.stick_vel), "damping_nms_rad": f(c.damping),
                            "armature_kgm2": f(c.armature), "bias_nm": f(c.bias)},
            "torque_path": {"rate_hz": 1000, "tau_rate_nm_s": float(c.tau_rate), "tau_lag_cycles": int(c.tau_lag),
                            "torque_limit_nm": f(c.torque_limit), "physics_timestep_s": float(c.torque_timestep)},
            "joint_controller": {"kp": f(c.kp), "kd": f(c.kv), "interp": "linear 500 Hz ramp per 20 Hz target",
                                 "use": "joint-space moves between OSC segments (homing), not the policy"},
            "osc": {"config_version": meta.get("meta", {}).get("osc_config_version", "osc-20hz-v2"), **oc},
            "payload": payload(arm),
            "validation_pass3": scores(model, arm, rep),
        }
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"fr3_duo_osc_fit-osc-{model}.yaml"
    out.write_text(yaml.safe_dump(doc, sort_keys=False, width=120, default_flow_style=None))
    return out


def load_sysid(path, arm: str):
    """(SimMatchConfig, OSCConfig) for one arm of an exported YAML, as fit_osc / fit_osc2 replay them."""
    from fit import fitted_cfg
    from osc import OSCConfig
    from sim_env import SimMatchConfig
    d = yaml.safe_load(Path(path).read_text())["arms"][arm]
    jp, tp = d["joint_plant"], d["torque_path"]
    base = fitted_cfg(arm)  # gains/interp/fixed fields of the joint fit
    kin = np.array(jp["friction_kinetic_nm"])
    mcfg = SimMatchConfig(**{**base.__dict__, "kp": d["joint_controller"]["kp"], "kv": d["joint_controller"]["kd"],
                             "interp": True, "frictionloss": list(kin),
                             "static_ratio": list(np.array(jp["friction_static_nm"]) / kin),
                             "stick_vel": jp["stick_vel_rad_s"], "damping": jp["damping_nms_rad"],
                             "armature": jp["armature_kgm2"], "bias": jp["bias_nm"], "torque_ctrl": True,
                             "tau_rate": tp["tau_rate_nm_s"], "tau_lag": tp["tau_lag_cycles"],
                             "torque_limit": tp["torque_limit_nm"], "torque_timestep": tp["physics_timestep_s"]})
    oc = {k: v for k, v in d["osc"].items() if k != "config_version"}
    return mcfg, OSCConfig(**oc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS), required=True)
    a = ap.parse_args()
    out = export(a.model)
    # round trip: the loaded config must reproduce the fit's config
    import fit_osc2
    from metrics import REPORT_DIR
    spec = MODELS[a.model]
    for arm in ARMS:
        ref = fit_osc2.cfg_from_x(arm, spec["x"](json.loads((REPORT_DIR / spec["report"].format(arm=arm)).read_text())))
        got, _ = load_sysid(out, arm)
        for k in ("frictionloss", "damping", "armature", "bias", "kp", "kv", "torque_limit", "stick_vel"):
            assert np.allclose(getattr(ref, k), getattr(got, k), atol=1e-5), (arm, k)
        assert np.allclose(np.array(ref.frictionloss) * ref.static_ratio, np.array(got.frictionloss) * got.static_ratio, atol=1e-5)
        assert ref.tau_rate == got.tau_rate and ref.tau_lag == got.tau_lag and ref.interp == got.interp
    print(f"-> {out}  (round trip ok)")


if __name__ == "__main__":
    main()
