"""Export the rig calibration (calib.py, calib_cam.py) for the e2erl FR3 duo assets.

e2erl's world frame is RCS's duo shared frame shifted by (0.0369, 0, 1.1028) m (checked against the CAD bases of
e2erl's fr3_duo_robot.xml). Writes, in that frame:

  robot_bases   robotright_base pos / quat (wxyz): the calibrated mount (duo_config.CALIBRATED_ROBOT_TO_SHARED_BASE);
                the left base is the reference and keeps its CAD pose
  table         the touched table plane (point + normal) from each arm, and their mean
  cameras       wrist D405 extrinsics (hand-eye, calib_cam.py) as T_flange_cam (OpenCV camera axes) and as a
                MuJoCo camera pose in the link7 frame (pos, quat wxyz), with the factory intrinsics; keyed by
                e2erl's camera names (gripper_rgb = right wrist, overview_rgb = left wrist)

    python export_rig_calibration.py --out ~/e2erl/e2erl/envs/isaac/robot/fr3_duo_rig_calibration.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

E2ERL_FROM_SHARED = np.array([0.0369, 0.0, 1.1028])  # e2erl world = shared + this
RCS_SIM_FROM_SHARED = np.array([0.0, 0.0, 0.342])  # RCS EmptyWorldFR3Duo world = shared + this (calib.json "world")
FLANGE_Z = 0.107
CV_TO_MJ = np.diag([1.0, -1.0, -1.0])  # OpenCV camera axes (z forward, y down) -> MuJoCo camera (looks along -z, y up)
CAMERAS = {"gripper_rgb": ("right", "robotright_fr3_link7"), "overview_rgb": ("left", "robotleft_fr3_link7")}


def quat_wxyz(R):
    import mujoco as mj
    q = np.zeros(4)
    mj.mju_mat2Quat(q, np.ascontiguousarray(R, float).reshape(9))
    return q


def mj_camera(T_flange_cam):
    T7F = np.eye(4)
    T7F[2, 3] = FLANGE_Z
    T = T7F @ np.asarray(T_flange_cam, float)
    return T[:3, 3], quat_wxyz(T[:3, :3] @ CV_TO_MJ)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", type=Path, help="e2erl fr3_duo_calibration.json: verify the camera convention on it")
    a = ap.parse_args()
    from duo_config import CALIBRATED_ROBOT_TO_SHARED_BASE

    if a.check:  # the source cameras' T (flange, OpenCV) and pos/quat (link7, MuJoCo) must map onto each other
        src = json.loads(a.check.read_text())["cameras"]
        for name in CAMERAS:
            pos, q = mj_camera(src[name]["T"])
            q_src = np.asarray(src[name]["quat"], float) / np.linalg.norm(src[name]["quat"])
            assert np.allclose(pos, src[name]["pos"], atol=2e-6), (name, pos, src[name]["pos"])
            assert min(np.abs(q - q_src).max(), np.abs(q + q_src).max()) < 1e-4, (name, q, q_src)
        print("camera convention matches", a.check)

    calib = json.loads((HERE / "reports" / "calib.json").read_text())
    cams = json.loads((HERE / "reports" / "calib_cam.json").read_text())
    Tr = CALIBRATED_ROBOT_TO_SHARED_BASE["right"].pose_matrix()
    out = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": "UW-Lab/robot-control-stack controller-matching, examples/fr3/duo/matching/export_rig_calibration.py "
                  "(calib.py touch calibration, calib_cam.py hand-eye, 2026-12-16)",
        "frame": "e2erl world = RCS duo shared frame + (0.0369, 0, 1.1028) m",
        "robot_bases": {
            "robotright_base": {"pos": (Tr[:3, 3] + E2ERL_FROM_SHARED).tolist(), "quat": quat_wxyz(Tr[:3, :3]).tolist(),
                                "note": "calibrated: 17.0 / 2.9 / 5.8 mm and 1.41 deg from CAD; robotleft_base is the "
                                        "reference (CAD). Desk mounting still CAD."}},
        "table": {},
        "cameras": {},
    }
    shift = E2ERL_FROM_SHARED - RCS_SIM_FROM_SHARED
    pts, nrm = [], []
    for side in ("right", "left"):
        t = calib[f"table_from_{side}"]
        p = np.asarray(t["point_world"]) + shift
        n = np.asarray(t["normal_world"]) / np.linalg.norm(t["normal_world"])
        out["table"][f"from_{side}"] = {"point": p.tolist(), "normal": n.tolist(), "tilt_deg": t["tilt_vs_world_z_deg"]}
        pts.append(p)
        nrm.append(n)
    n = np.mean(nrm, axis=0)
    n /= np.linalg.norm(n)
    out["table"]["plane"] = {"point": np.mean(pts, axis=0).tolist(), "normal": n.tolist(),
                             "tilt_deg": float(np.degrees(np.arccos(n[2]))),
                             "note": "top surface; mean of the two arms' touch planes (fingertip ends on the table)"}
    for name, (side, parent) in CAMERAS.items():
        c = cams[f"wrist_{side}"]
        m = c["methods"][c["best"]]
        view = json.loads((HERE / "logs" / "calib" / c["file"]).read_text())
        pos, q = mj_camera(m["T_flange_cam"])
        out["cameras"][name] = {
            "parent_body": parent, "pos": pos.tolist(), "quat": q.tolist(), "T_flange_cam": m["T_flange_cam"],
            "K": view["views"][0]["K"], "dist": view["views"][0]["dist"], "resolution": [1280, 720],
            "serial": view["camera"].split(":")[-1], "method": c["best"], "n_views": c["n_views"],
            "board_spread_mm": m["board_spread_mm"], "board_spread_deg": m["board_spread_deg"],
            "vs_source_mm": c.get("vs_sim_mm"), "vs_source_deg": c.get("vs_sim_deg")}
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"-> {a.out}")
    print(json.dumps({"right_base": out["robot_bases"]["robotright_base"]["pos"], "table": out["table"]["plane"]}, indent=1))


if __name__ == "__main__":
    main()
