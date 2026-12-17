"""Clearance of one arm's planned joint paths to the other arm and the mount, in a real2sim scene. No robot.

matching/backends.Checker assumes the other arm at its home pose and counts the desk; a pick needs to touch the
desk region, and the other arm may be parked elsewhere. This measures, with the other arm at a given q, the
minimum distance between the moving arm (link2 onwards, gripper, wrist camera) and the other arm, its gripper
and the mount, sampled densely along straight joint-space segments (what libfranka's joint motion generator
follows). Desk and props contacts are the dynamic sim's job (stack_sim.py: unexpected_contacts_mm).
"""

from __future__ import annotations

import mujoco
import numpy as np

import pick_sim as P

MIN_CLEARANCE_M = 0.05  # same margin as matching/config.py


class Clearance:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, arm: str):
        self.m, self.arm = model, arm
        self.other = "right" if arm == "left" else "left"
        self.d = mujoco.MjData(model)
        self.d.qpos[:] = data.qpos
        m = model

        def side(b, a):
            n = m.body(b).name
            return n.startswith((f"robot{a}_", f"gripper{a}_", f"{a}_d405", f"{a}_wrist"))

        def chain(b, a):
            while b > 0:
                if side(b, a):
                    return True
                b = m.body_parentid[b]
            return False

        coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        fixed = {m.body(f"robot{arm}_{b}").id for b in ("fr3_link0", "fr3_link1") if _has(m, f"robot{arm}_{b}")}
        self.own = [g for g in coll if chain(m.geom_bodyid[g], arm) and m.geom_bodyid[g] not in fixed]
        props = {b for b in range(m.nbody) if m.body(b).name.startswith("props_")}
        self.others = [g for g in coll if not chain(m.geom_bodyid[g], arm) and m.geom_bodyid[g] not in props
                       and m.geom_bodyid[g] != 0]
        self.qa = P._arm_ids(m, arm)[0]
        self.qo = P._arm_ids(m, self.other)[0]
        self._ft = np.zeros(6)

    def at(self, q, q_other) -> tuple[float, str]:
        self.d.qpos[self.qa], self.d.qpos[self.qo] = q, q_other
        mujoco.mj_kinematics(self.m, self.d)
        best, pair = np.inf, ""
        for g1 in self.own:
            for g2 in self.others:
                dist = mujoco.mj_geomDistance(self.m, self.d, g1, g2, 0.2, self._ft)
                if dist < best:
                    best = dist
                    pair = f"{self.m.body(self.m.geom_bodyid[g1]).name} <-> {self.m.body(self.m.geom_bodyid[g2]).name}"
        return float(best), pair

    def path(self, qa, qb, q_other, step: float = 0.02) -> tuple[float, str]:
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        n = max(2, int(np.abs(qb - qa).max() / step) + 1)
        worst = (np.inf, "")
        for s in np.linspace(0, 1, n):
            c = self.at(qa + s * (qb - qa), q_other)
            if c[0] < worst[0]:
                worst = c
        return worst


def _has(m, name):
    try:
        m.body(name)
        return True
    except KeyError:
        return False
