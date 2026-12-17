"""Ball tracking from the head camera's depth image (sim render or real ZED) + roll prediction. No robot.

BallTracker.detect(depth, robot_depth) -> world centre of a ball of known radius:
  1. back-project the depth pixels inside a world ROI box (precomputed crop), heights above the desk plane;
  2. keep points between MIN_HEIGHT and 2r + slack above the desk (the ball, not the desk or the track),
     opened (3x3) and the largest connected blob only (depth noise lets scattered desk pixels through);
  3. drop robot pixels: where a render of the robot alone at its current joint angles (the calibrated twin,
     props hidden) has the same depth (|d - d_robot| < ROBOT_TOL); on the real rig that render comes from the
     sim model at the measured q, so the same code applies;
  4. fixed-radius sphere fit (Gauss-Newton, then inliers only) -> centre.

RollEstimator keeps the timestamped centres: rest position, motion onset, velocity from a linear fit over the
last VEL_WINDOW seconds, and a prediction p(t) = p + v t - 1/2 a t^2 v_hat (a >= 0, the rolling deceleration,
stopping when the speed reaches 0).
"""

from __future__ import annotations

import numpy as np

MIN_HEIGHT = 0.02  # [m] above the desk plane: ignores the desk, track sleepers and rails, and depth noise
ROBOT_TOL = 0.02  # [m]
MIN_PIXELS = 40
VEL_WINDOW = 0.15  # [s]
MOVE_THRESHOLD = 0.008  # [m] from the rest position: the ball has started moving ...
MOVE_FRAMES = 3  # ... in this many consecutive frames


class BallTracker:
    def __init__(self, K: np.ndarray, T_world_cam_cv: np.ndarray, size: tuple[int, int], plane_point, plane_normal,
                 radius: float, roi_min, roi_max):
        self.K, self.T = np.asarray(K, float), np.asarray(T_world_cam_cv, float)
        self.h, self.w = size
        self.p0 = np.asarray(plane_point, float)
        n = np.asarray(plane_normal, float)
        self.n = n / np.linalg.norm(n)
        self.r = float(radius)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        u, v = np.meshgrid(np.arange(self.w), np.arange(self.h))
        rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1)  # camera frame, z = 1
        # ROI: pixels whose ray meets the plane lifted by r inside the world box (grown by r)
        R, t = self.T[:3, :3], self.T[:3, 3]
        dw = rays @ R.T
        lift = self.p0 + self.n * self.r
        s = ((lift - t) @ self.n) / np.where(np.abs(dw @ self.n) < 1e-9, 1e-9, dw @ self.n)
        hit = t + dw * s[..., None]
        lo, hi = np.asarray(roi_min, float) - self.r, np.asarray(roi_max, float) + self.r
        m = (s > 0) & np.all((hit[..., :2] >= lo[:2]) & (hit[..., :2] <= hi[:2]), -1)
        vs, us = np.nonzero(m)
        if len(vs) == 0:
            raise ValueError("ROI is not in the camera view")
        self.crop = (slice(max(vs.min() - 10, 0), vs.max() + 11), slice(max(us.min() - 10, 0), us.max() + 11))
        self.rays = rays[self.crop]
        self.roi_lo, self.roi_hi = lo, hi

    def detect(self, depth: np.ndarray, robot_depth: np.ndarray | None = None) -> dict | None:
        d = depth[self.crop]
        X = self.rays * d[..., None]
        W = X @ self.T[:3, :3].T + self.T[:3, 3]
        hgt = (W - self.p0) @ self.n
        m = (d > 0) & (hgt > MIN_HEIGHT) & (hgt < 2 * self.r + 0.015)
        m &= np.all((W[..., :2] >= self.roi_lo[:2]) & (W[..., :2] <= self.roi_hi[:2]), -1)
        if robot_depth is not None:
            rd = robot_depth[self.crop]
            m &= ~((rd > 0) & (np.abs(d - rd) < ROBOT_TOL))
        # depth noise lets scattered desk pixels through: open (3x3) and keep the largest connected blob
        import cv2
        mm = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(mm, connectivity=8)
        if n_lab < 2:
            return None
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        pts = W[lab == k]
        if len(pts) < MIN_PIXELS:
            return None
        cam = self.T[:3, 3]
        c = pts.mean(0)
        c = c + (c - cam) / np.linalg.norm(c - cam) * self.r * 0.5  # visible cap -> centre is behind it
        for keep in (None, 0.006):
            p = pts
            if keep is not None:
                res = np.linalg.norm(pts - c, axis=1) - self.r
                p = pts[np.abs(res) < keep]
                if len(p) < MIN_PIXELS:
                    return None
            for _ in range(15):
                dv = p - c
                dist = np.linalg.norm(dv, axis=1)
                res = dist - self.r
                J = -dv / dist[:, None]
                step = np.linalg.lstsq(J, -res, rcond=None)[0]
                c = c + step
                if np.linalg.norm(step) < 1e-5:
                    break
        res = np.linalg.norm(p - c, axis=1) - self.r
        return {"p": c, "pixels": int(len(p)), "rms_mm": float(np.sqrt(np.mean(res**2)) * 1e3),
                "height_mm": float(((c - self.p0) @ self.n) * 1e3)}


class RollEstimator:
    def __init__(self):
        self.t: list[float] = []
        self.p: list[np.ndarray] = []
        self.rest: np.ndarray | None = None
        self.t_move: float | None = None

    def add(self, t: float, p: np.ndarray):
        self.t.append(float(t))
        self.p.append(np.asarray(p, float))
        if self.rest is None and len(self.p) >= 3:
            self.rest = np.median(np.array(self.p[-3:]), 0)
        # onset: MOVE_FRAMES consecutive samples beyond MOVE_THRESHOLD (one noisy frame is not motion);
        # the rest position follows the ball until then
        if self.rest is not None and self.t_move is None:
            far = [np.linalg.norm(q[:2] - self.rest[:2]) > MOVE_THRESHOLD for q in self.p[-MOVE_FRAMES:]]
            if len(far) == MOVE_FRAMES and all(far):
                self.t_move = self.t[-MOVE_FRAMES]
            elif len(self.p) >= 5 and not any(far):
                self.rest = np.median(np.array(self.p[-5:]), 0)

    def state(self, window: float = VEL_WINDOW):
        """(position, velocity) at the latest sample from a linear fit over the last `window` seconds."""
        t = np.array(self.t)
        k = t >= t[-1] - window - 1e-9
        if k.sum() < 3:
            return self.p[-1], np.zeros(3)
        P = np.array(self.p)[k]
        A = np.column_stack([np.ones(k.sum()), t[k] - t[-1]])
        coef = np.linalg.lstsq(A, P, rcond=None)[0]
        v = coef[1].copy()
        v[2] = 0.0
        return coef[0], v

    def speed_history(self, window: float = VEL_WINDOW, n: int = 4) -> list[float]:
        """Speeds from the linear fit at the last n sample times (newest last)."""
        out = []
        for j in range(n, 0, -1):
            if len(self.t) - j + 1 < 3:
                continue
            e = RollEstimator()
            e.t, e.p = self.t[: len(self.t) - j + 1], self.p[: len(self.p) - j + 1]
            out.append(float(np.linalg.norm(e.state(window)[1])))
        return out

    def travelled(self) -> float:
        return 0.0 if self.rest is None else float(np.linalg.norm(self.p[-1][:2] - self.rest[:2]))

    def still(self, seconds: float = 0.3, tol: float = 0.004) -> bool:
        t = np.array(self.t)
        if len(t) < 3 or t[-1] - t[0] < seconds:
            return False
        P = np.array(self.p)[t >= t[-1] - seconds]
        return bool(np.max(np.linalg.norm(P[:, :2] - P[:, :2].mean(0), axis=1)) < tol)

    @staticmethod
    def predict(p, v, decel: float, dt: float):
        """Position after dt with constant deceleration `decel` along v (stops at speed 0)."""
        s = float(np.linalg.norm(v))
        if s < 1e-6:
            return np.asarray(p, float).copy()
        vh = v / s
        t_stop = s / max(decel, 1e-9)
        tt = min(dt, t_stop)
        return np.asarray(p, float) + vh * (s * tt - 0.5 * decel * tt * tt)
