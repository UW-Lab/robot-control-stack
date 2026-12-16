"""Payload values to enter in Franka Desk (end effector / load), computed from the sim model.

Combines every body attached beyond link7 (Robotiq 2F-85 + D405 mount + D405) into one
rigid body and expresses it in libfranka's flange frame F: link7's frame shifted 0.107 m
along its z axis, no rotation. Fingers are taken at their current (open) pose.

Usage: python desk_payload.py [left|right]
"""

from __future__ import annotations

import sys

import mujoco as mj
import numpy as np
from sim_env import SimMatchConfig, get_sim, make_sim_env

FLANGE_Z = 0.107  # m, FR3 link7 -> flange


def payload_in_flange(arm: str) -> dict:
    env = make_sim_env(SimMatchConfig())
    sim = get_sim(env)
    m, d = sim.model, sim.data
    mj.mj_forward(m, d)
    link7 = m.body(f"robot{arm}_fr3_link7").id
    R7 = d.xmat[link7].reshape(3, 3)
    p_flange = d.xpos[link7] + R7 @ np.array([0, 0, FLANGE_Z])

    bodies = []
    for b in range(m.nbody):
        p = b
        while p not in (0, link7):
            p = m.body_parentid[p]
        if p == link7 and b != link7 and m.body_mass[b] > 0:
            bodies.append(b)

    mass = sum(m.body_mass[b] for b in bodies)
    # CoM in flange frame
    coms = {b: R7.T @ (d.xipos[b] - p_flange) for b in bodies}
    com = sum(m.body_mass[b] * coms[b] for b in bodies) / mass
    # inertia about the combined CoM, in flange axes (parallel axis theorem)
    inertia = np.zeros((3, 3))
    for b in bodies:
        Ri = R7.T @ d.ximat[b].reshape(3, 3)  # body inertial frame -> flange axes
        Ib = Ri @ np.diag(m.body_inertia[b]) @ Ri.T
        r = coms[b] - com
        inertia += Ib + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    env.close()
    return {
        "bodies": [m.body(b).name for b in bodies],
        "mass_kg": float(mass),
        "com_m": com.tolist(),
        "inertia_kgm2": inertia.tolist(),
    }


if __name__ == "__main__":
    arm = sys.argv[1] if len(sys.argv) > 1 else "right"
    r = payload_in_flange(arm)
    np.set_printoptions(precision=5, suppress=True)
    print(f"{arm}: {len(r['bodies'])} bodies: {', '.join(r['bodies'])}")
    print(f"mass      {r['mass_kg']:.3f} kg")
    print(f"CoM (F)   {np.array(r['com_m'])} m")
    print(f"inertia about CoM, flange axes [kg m^2]:\n{np.array(r['inertia_kgm2'])}")
