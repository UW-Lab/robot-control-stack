"""Ball physics in MuJoCo vs Isaac (e2erl: Isaac Lab 3 + Newton / MuJoCo-Warp) through the same props.

    python physics_compare.py runs/<run>/props.xml --inputs runs/<run>/inputs --out physics_compare_out

The props MJCF minus everything but the desk and the ball (ball_scene.xml) goes to both backends: MuJoCo
directly, Isaac through isaac_check.convert (MJCF -> USD, as e2erl's own assets). Tests, from the ball at rest
(settled 0.5 s): roll at 0.1 / 0.2 / 0.3 m/s toward +y (rolling without slip), and a 5 cm drop. Recorded at
100 Hz for 4 s; metrics: roll distance and time to stop (< 2 mm/s), mean deceleration, sideways drift (x), drop
rebound height and settle time.

Variants (each runs every test):
  mujoco_matched_world / _desk   props.xml in MuJoCo with e2erl's solver options (2.5 ms = 100 Hz x 4 substeps,
                                 implicitfast, elliptic cone, impratio 20); gravity world -z / normal to the desk
  mujoco_task                    as policy_env / nudge_catch_sim (1 ms, level desk), astra's friction values
  isaac_world / isaac_desk       e2erl's Newton settings (BaseEnvCfg().sim); gravity world -z (e2erl's default)
                                 / normal to the desk
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E2ERL = Path.home() / "e2erl"
E2ERL_PY = Path.home() / "miniforge3/envs/e2erl/bin/python"
RCS_PY = Path.home() / "miniforge3/envs/rcs/bin/python"
E2ERL_FROM_RCS = np.array([0.0369, 0.0, 1.1028 - 0.342])
BALL = "baseball"
KEEP = ("worktop", BALL)
TESTS = [("roll_0.1", 0.1), ("roll_0.2", 0.2), ("roll_0.3", 0.3), ("drop_5cm", None)]
SETTLE_S, RECORD_S, REC_DT = 0.5, 4.0, 0.01
STOP_V = 0.002


def ball_scene(props: Path, out: Path) -> Path:
    import xml.etree.ElementTree as ET
    tree = ET.parse(props)
    wb = tree.getroot().find("worldbody")
    for b in list(wb.findall("body")):
        if b.get("name") not in KEEP:
            wb.remove(b)
    for el in tree.getroot().iter():
        f = el.get("file")
        if f and not Path(f).is_absolute():
            el.set("file", str((props.parent / f).resolve()))
    p = out / "ball_scene.xml"
    tree.write(p)
    return p


def desk_normal(inputs: Path) -> np.ndarray:
    tp = json.loads((inputs / "meta.json").read_text())["table_plane"]
    n = np.mean([v["normal_world"] for v in tp.values()], 0) if "point_world" not in tp else np.array(tp["normal_world"])
    return n / np.linalg.norm(n)


def initial_state(r, v, n):
    """Linear and angular velocity for rolling without slip at speed v along +y projected onto the desk."""
    d = np.array([0.0, 1.0, 0.0])
    d = d - n * (d @ n)
    d /= np.linalg.norm(d)
    return v * d, np.cross(n, v * d) / r  # omega x (-r n) = -v d  ->  omega = (n x v d) / r


# ------------------------------------------------------------------ MuJoCo
def run_mujoco(scene_xml: Path, inputs: Path, variant: str) -> dict:
    import mujoco
    n = desk_normal(inputs)
    if variant == "mujoco_task":
        sys.path.insert(0, str(HERE))
        from task_scene import build
        meta = json.loads((inputs / "meta.json").read_text())
        m, d, bname = build(scene_xml, meta, BALL, {})
    else:
        m = mujoco.MjModel.from_xml_path(str(scene_xml))
        m.opt.timestep = 0.0025
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 20.0
        m.opt.gravity[:] = -9.81 * (n if variant.endswith("desk") else np.array([0, 0, 1.0]))
        d = mujoco.MjData(m)
        bname = BALL
    bid = m.body(bname).id
    j = m.body_jntadr[bid]
    qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
    r = float(next(m.geom_size[g][0] for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_type[g] == 2))
    q0 = d.qpos.copy()
    res = {"timestep": float(m.opt.timestep), "gravity": m.opt.gravity.tolist(), "radius": r}
    for name, v in TESTS:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)
        for _ in range(int(SETTLE_S / m.opt.timestep)):
            mujoco.mj_step(m, d)
        rest = d.qpos[qa:qa + 3].copy()
        if v is None:
            d.qpos[qa + 2] += 0.05
            d.qvel[va:va + 6] = 0
        else:
            lin, ang = initial_state(r, v, n)
            # MuJoCo free joint: linear velocity in world, angular in the body frame
            R = d.xmat[bid].reshape(3, 3)
            d.qvel[va:va + 3], d.qvel[va + 3:va + 6] = lin, R.T @ ang
        tr = []
        per = int(round(REC_DT / m.opt.timestep))
        for k in range(int(RECORD_S / m.opt.timestep)):
            if k % per == 0:
                tr.append([k * m.opt.timestep, *d.qpos[qa:qa + 3], *d.qvel[va:va + 3]])
            mujoco.mj_step(m, d)
        res[name] = {"rest": rest.tolist(), "trace": np.round(np.array(tr), 6).tolist()}
    return res


# ------------------------------------------------------------------ Isaac
def run_isaac(props_usd: Path, inputs: Path, variant: str, out_json: Path) -> None:
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device="cuda:0").app  # noqa: F841
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass
    sys.path.insert(0, str(E2ERL))
    from e2erl.envs.isaac.task.base_env_cfg import BaseEnvCfg

    n = desk_normal(inputs)

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        props = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Props", spawn=sim_utils.UsdFileCfg(usd_path=str(props_usd)),
                             init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(E2ERL_FROM_RCS.tolist())))
        ball = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Props/Geometry/" + BALL, spawn=None)

    sim_cfg = BaseEnvCfg().sim
    sim_cfg.gravity = tuple((-9.81 * (n if variant.endswith("desk") else np.array([0, 0, 1.0]))).tolist())
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=0.0))
    sim.reset()
    ball = scene["ball"]
    dt = sim.get_physics_dt()

    def T(x):
        return x.torch if hasattr(x, "torch") else x

    pose0 = T(ball.data.root_link_pose_w).clone()
    res = {"timestep": dt, "substeps": getattr(sim_cfg.physics, "num_substeps", None), "gravity": list(sim_cfg.gravity)}
    for name, v in TESTS:
        ball.write_root_pose_to_sim_index(root_pose=pose0)
        ball.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=pose0.device))
        scene.write_data_to_sim()
        for _ in range(int(SETTLE_S / dt)):
            sim.step(render=False)
            scene.update(dt)
        p = T(ball.data.root_link_pose_w).clone()
        rest = (p[0, :3].cpu().numpy() - E2ERL_FROM_RCS)
        if v is None:
            p[0, 2] += 0.05
            ball.write_root_pose_to_sim_index(root_pose=p)
            ball.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=p.device))
        else:
            lin, ang = initial_state(RADIUS, v, n)
            ball.write_root_velocity_to_sim_index(root_velocity=torch.tensor([[*lin, *ang]], dtype=torch.float32, device=p.device))
        scene.write_data_to_sim()
        tr = []
        for k in range(int(RECORD_S / dt)):
            pw = T(ball.data.root_link_pose_w)[0, :3].cpu().numpy() - E2ERL_FROM_RCS
            vw = T(ball.data.root_com_lin_vel_w)[0].cpu().numpy()
            tr.append([k * dt, *pw, *vw])
            sim.step(render=False)
            scene.update(dt)
        res[name] = {"rest": rest.tolist(), "trace": np.round(np.array(tr), 6).tolist()}
    out_json.write_text(json.dumps(res))  # before app.close(), which ends the interpreter
    app.close()


RADIUS = 0.035325


# ------------------------------------------------------------------ metrics
def metrics(rec: dict) -> dict:
    out = {}
    for name, v in TESTS:
        tr = np.array(rec[name]["trace"])
        t, p, vel = tr[:, 0], tr[:, 1:4], tr[:, 4:7]
        rest = np.array(rec[name]["rest"])
        sp = np.linalg.norm(vel[:, :2], axis=1)
        if v is not None:
            moving = sp > STOP_V
            k = int(np.argmax(~moving[1:])) + 1 if (~moving[1:]).any() else len(t) - 1
            out[name] = {"stop_s": round(float(t[k]), 2) if k < len(t) - 1 else None,
                         "distance_mm": round(float(np.linalg.norm(p[k, :2] - p[0, :2])) * 1e3, 1),
                         "decel_m_s2": round(float(v / t[k]), 3) if k < len(t) - 1 and t[k] > 0 else None,
                         "speed_at_1s": round(float(sp[min(len(t) - 1, int(1.0 / (t[1] - t[0])))]), 4),
                         "drift_x_mm": round(float(p[k, 0] - p[0, 0]) * 1e3, 1),
                         "z_change_mm": round(float(p[k, 2] - p[0, 2]) * 1e3, 2)}
        else:
            z = p[:, 2] - rest[2]
            first_contact = int(np.argmax(z < 0.002))
            reb = float(z[first_contact:].max()) if first_contact else float("nan")
            settled = np.nonzero(np.abs(z) > 0.0005)[0]
            out[name] = {"rebound_mm": round(reb * 1e3, 2), "settle_s": round(float(t[settled[-1]]), 2) if len(settled) else 0.0,
                         "rest_drift_mm": round(float(np.linalg.norm(p[-1, :2] - rest[:2])) * 1e3, 1),
                         "penetration_mm": round(float(-z.min()) * 1e3, 2)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("physics_compare_out"))
    ap.add_argument("--step", default="all")
    a = ap.parse_args()
    out, inputs = a.out.resolve(), a.inputs.resolve()
    out.mkdir(parents=True, exist_ok=True)
    me = str(Path(__file__).resolve())
    if a.step.startswith("mujoco"):
        (out / f"{a.step}.json").write_text(json.dumps(run_mujoco(out / "ball_scene.xml", inputs, a.step)))
    elif a.step.startswith("isaac"):
        usd = sorted((out / "isaac_usd" / "usd").glob("*.usd*"))[0]
        run_isaac(usd, inputs, a.step, out / f"{a.step}.json")
    elif a.step == "report":
        rep = {}
        for f in sorted(out.glob("*_*.json")):
            if f.stem.startswith(("mujoco", "isaac")):
                rec = json.loads(f.read_text())
                rep[f.stem] = {"timestep": rec["timestep"], "gravity": np.round(rec["gravity"], 3).tolist(), **metrics(rec)}
        (out / "report.json").write_text(json.dumps(rep, indent=1))
        for name, v in TESTS:
            print(f"\n{name}")
            for var, r in rep.items():
                print(f"  {var:22s} {r[name]}")
    else:  # all
        ball_scene(a.props.resolve(), out)
        envs = {"e2erl": dict(os.environ, PYTHONPATH=str(E2ERL), OMNI_KIT_ACCEPT_EULA="YES"), "rcs": dict(os.environ, MUJOCO_GL="egl")}
        subprocess.run([str(E2ERL_PY), str(HERE / "isaac_check.py"), str(out / "ball_scene.xml"), "--inputs", str(inputs),
                        "--out", str(out / "isaac_usd"), "--step", "convert"], check=True, env=envs["e2erl"])
        for step in ("mujoco_matched_world", "mujoco_matched_desk", "mujoco_task"):
            subprocess.run([str(RCS_PY), me, str(a.props), "--inputs", str(inputs), "--out", str(out), "--step", step], check=True, env=envs["rcs"])
        for step in ("isaac_world", "isaac_desk"):
            subprocess.run([str(E2ERL_PY), me, str(a.props), "--inputs", str(inputs), "--out", str(out), "--step", step], check=True, env=envs["e2erl"])
        subprocess.run([str(RCS_PY), me, str(a.props), "--inputs", str(inputs), "--out", str(out), "--step", "report"], check=True)


if __name__ == "__main__":
    main()
