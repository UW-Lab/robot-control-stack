"""Run a stack_sim.py plan on the real robot: the planned arm's joint waypoints + its Robotiq. MOVES THE ARM.

Only the planned arm is commanded; the other arm is only read (it must be where the plan assumed it). Each arm
move is RCS's synchronous libfranka joint motion (hw.Franka.set_joint_position, async_control off: blocking,
straight line in joint space, the path stack_sim.py checked for clearance) at a low speed factor. The gripper
uses the deploy config (50 N, 100 mm/s).

Checks before anything moves, each one aborts:
  - the plan is ok (stacked in sim, no unexpected contacts, >= 5 cm clearance to the other arm and mount)
  - the planned arm is at the start of the first step to run (|dq| < 0.01 rad), the other arm at the plan's
    q_other (|dq| < 0.01 rad)
After each arm move the reached q is checked (< 0.005 rad). After the grasp the gripper must report an object
and an opening within 6 mm of the sim's; otherwise it stops with the arm where it is (fingers stay closed).

    python stack_real.py runs/<run>/stack/stack.json --dry-run          # reads both arms' q, prints the plan
    python stack_real.py runs/<run>/stack/stack.json [--from STEP] [--to STEP] [--speed 0.1] [--yes]

Without --yes it asks for 'go' before the first move. Stop at any time with the user stop / e-stop.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DUO = HERE.parent
sys.path.insert(0, str(DUO))

START_TOL = 0.01  # rad
REACH_TOL = 0.005  # rad
GRASP_TOL_MM = 6.0
MAX_SPEED = 0.2


def read_q(arm: str) -> np.ndarray:
    from duo_config import LabFrankaDuoEnv
    from rcs_fr3._core import hw
    rcfg = LabFrankaDuoEnv().config().robot_cfgs[arm]
    return np.array(hw.Franka(rcfg).get_state().robot_state.q)


def wait_gripper(g, timeout=4.0):
    t0 = time.time()
    time.sleep(0.15)
    while time.time() - t0 < timeout:
        st = g.get_state().state
        if not st.moving:
            return st
        time.sleep(0.05)
    return g.get_state().state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--speed", type=float, default=0.1, help="libfranka speed factor")
    ap.add_argument("--from", dest="start", help="first step to run (default: the first)")
    ap.add_argument("--to", dest="end", help="last step to run (default: the last)")
    ap.add_argument("--dry-run", action="store_true", help="read q, check, print; nothing moves")
    ap.add_argument("--yes", action="store_true", help="skip the 'go' prompt")
    a = ap.parse_args()
    assert 0 < a.speed <= MAX_SPEED, f"keep the speed factor at or below {MAX_SPEED}"

    res = json.loads(a.plan.read_text())
    plan = res["plan"]
    arm, other = plan["arm"], ("left" if plan["arm"] == "right" else "right")
    if not res.get("plan_ok"):
        sys.exit(f"plan not ok: stacked={res.get('stacked')} contacts={res.get('unexpected_contacts_mm')} "
                 f"min clearance={res.get('min_clearance_m')}")
    steps = plan["steps"]
    names = [s["name"] for s in steps]
    i0 = names.index(a.start) if a.start else 0
    i1 = names.index(a.end) if a.end else len(steps) - 1
    run = steps[i0:i1 + 1]
    q_expected = np.array(plan["q_start"])
    for s in steps[:i0]:
        if s["kind"] == "arm":
            q_expected = np.array(s["q"])
    grasped_before = any(s["kind"] == "gripper" and s["command"] == "grasp" for s in steps[:i0]) and \
        not any(s["kind"] == "gripper" and s["command"] == "open" for s in steps[:i0])

    np.set_printoptions(precision=3, suppress=True)
    q_arm, q_oth = read_q(arm), read_q(other)
    d_arm = float(np.abs(q_arm - q_expected).max())
    d_oth = float(np.abs(q_oth - np.array(plan["q_other"])).max())
    print(f"{arm} arm q {q_arm}  vs plan start of '{run[0]['name']}': max |dq| {d_arm:.4f} rad")
    print(f"{other} arm q {q_oth}  vs plan: max |dq| {d_oth:.4f} rad (must not have moved)")
    print(f"plan: {res['source']} -> {res['target']}, sim xy offset {res['xy_offset_mm']} mm, min clearance "
          f"{res['min_clearance_m'] * 100:.1f} cm, speed factor {a.speed}")
    q = q_expected
    for s in run:
        if s["kind"] == "arm":
            dq = float(np.abs(np.array(s["q"]) - q).max())
            print(f"  {s['name']:14s} arm      max joint change {dq:.3f} rad")
            q = np.array(s["q"])
        else:
            print(f"  {s['name']:14s} gripper  {s['command']}")
    if d_arm > START_TOL:
        sys.exit(f"{arm} arm is not at the start of '{run[0]['name']}'")
    if d_oth > START_TOL:
        sys.exit(f"{other} arm is not where the plan assumed")
    if a.dry_run:
        print("dry run: nothing moved")
        return
    if not a.yes and input(f"Run these {len(run)} steps on the {arm} arm? Type 'go': ").strip() != "go":
        sys.exit("aborted")

    from duo_config import LabFrankaDuoEnv
    from rcs_fr3._core import hw
    from rcs_robotiq2f85.hw import RobotiQ2F85Gripper
    creator = LabFrankaDuoEnv()
    cfg = creator.config()
    rcfg = cfg.robot_cfgs[arm]
    rcfg.async_control = False
    rcfg.speed_factor = a.speed
    robot = hw.Franka(rcfg)
    log = {"plan": str(a.plan.resolve()), "speed": a.speed, "stamp": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}
    g = None
    if any(s["kind"] == "gripper" for s in run) or grasped_before:
        g = RobotiQ2F85Gripper(cfg.gripper_cfgs[arm])  # note: the driver resets (opens) on connect
        if grasped_before:
            sys.exit("resuming after the grasp would re-open the gripper on connect: not supported")
    sim_open_mm = res.get("pad_distance_mm")
    try:
        for s in run:
            t0 = time.time()
            if s["kind"] == "arm":
                print(f"{s['name']} ...", flush=True)
                robot.set_joint_position(np.array(s["q"]))
                q_now = np.array(robot.get_state().robot_state.q)
                err = float(np.abs(q_now - np.array(s["q"])).max())
                log["steps"].append({"name": s["name"], "seconds": round(time.time() - t0, 2), "reach_err_rad": round(err, 5)})
                print(f"  reached, max |dq| {err:.4f} rad, {time.time() - t0:.1f} s")
                if err > REACH_TOL:
                    raise RuntimeError(f"{s['name']}: did not reach the waypoint ({err:.4f} rad)")
            else:
                print(f"{s['name']} ({s['command']}) ...", flush=True)
                g.grasp() if s["command"] == "grasp" else g.open()
                st = wait_gripper(g)
                entry = {"name": s["name"], "opening_mm": round(float(st.opening), 1), "obj_detected": bool(st.obj_detected)}
                log["steps"].append(entry)
                print(f"  opening {st.opening:.1f} mm, object detected {bool(st.obj_detected)}")
                if s["command"] == "grasp":
                    exp = res.get("grasp_opening_mm")
                    if not st.obj_detected or (exp and abs(float(st.opening) - exp) > GRASP_TOL_MM):
                        raise RuntimeError(f"grasp check failed (expected ~{exp} mm with an object)")
    except Exception as e:
        log["error"] = str(e)
        print(f"STOPPED: {e}. The arm stays where it is.")
    finally:
        out = a.plan.with_name(f"real_{time.strftime('%Y%m%d-%H%M%S')}.json")
        out.write_text(json.dumps(log, indent=1))
        print(f"log -> {out}")
        if g is not None:
            g.close()


if __name__ == "__main__":
    main()
