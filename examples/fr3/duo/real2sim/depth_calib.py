"""Per-camera depth correction against the fingertip-touched desk plane.

The D405s read 1.5-2.3 % farther than the touched plane at ~0.58 m, and the error tilts across the image
(depth scale + a small extrinsic/sensor tilt). Model: measured = true * (a + b*x + c*y), x = (u-cx)/fx and
y = (v-cy)/fy, fitted robustly on pixels near the plane. Bare desk dominates those pixels; objects on it are
trimmed as outliers. A depth scale error and a small camera tilt both look like this to first order.

Writes cameras.<cam>.depth_correction into meta.json (capture.py runs it automatically):

    python depth_calib.py inputs/<stamp>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

NEAR_PLANE = 0.04  # m: candidate desk pixels in the first pass
DEPTH_RANGE = (0.07, 1.5)  # m


def pixel_rays(cm: dict) -> tuple[np.ndarray, np.ndarray]:
    """Normalized image coordinates x, y (z = 1) of every pixel."""
    h, w = int(cm["height"]), int(cm["width"])
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    return (u - cm["cx"]) / cm["fx"], (v - cm["cy"]) / cm["fy"]


def plane_depth(cm: dict, plane: dict) -> np.ndarray:
    """Optical-axis depth of the table plane at every pixel (inf where the ray misses it)."""
    T = np.array(cm["T_world_cam_cv"])
    R, t = T[:3, :3], T[:3, 3]
    p0, n = np.array(plane["point_world"]), np.array(plane["normal_world"])
    x, y = pixel_rays(cm)
    d = np.stack([x, y, np.ones_like(x)], -1) @ R.T
    denom = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        z = ((p0 - t) @ n) / denom
    return np.where(z > 0, z, np.inf)


def load_depth(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path)).astype(np.float64) / 1000.0


def fit(rd: np.ndarray, zp: np.ndarray, cm: dict) -> dict:
    x, y = pixel_rays(cm)
    valid = (rd > DEPTH_RANGE[0]) & (rd < DEPTH_RANGE[1]) & np.isfinite(zp)
    mask = valid & (np.abs(rd - zp) < NEAR_PLANE)
    before = (rd - zp)[mask]
    coef = np.array([1.0, 0.0, 0.0])
    for _ in range(6):
        A = np.stack([zp[mask], zp[mask] * x[mask], zp[mask] * y[mask]], -1)
        coef, *_ = np.linalg.lstsq(A, rd[mask], rcond=None)
        res = rd / (coef[0] + coef[1] * x + coef[2] * y) - zp
        r = res[mask]
        mad = np.median(np.abs(r - np.median(r)))
        tol = max(4 * 1.4826 * mad, 0.004)
        mask = valid & (np.abs(res) < tol)
    after = res[mask]
    return {"a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2]),
            "model": "true = measured / (a + b*x + c*y), x=(u-cx)/fx, y=(v-cy)/fy",
            "fit_px": int(mask.sum()),
            "plane_residual_before_mm": {"median": round(float(np.median(before)) * 1e3, 2),
                                         "mad": round(float(np.median(np.abs(before - np.median(before)))) * 1e3, 2)},
            "plane_residual_after_mm": {"median": round(float(np.median(after)) * 1e3, 2),
                                        "mad": round(float(np.median(np.abs(after - np.median(after)))) * 1e3, 2)},
            "source": "desk pixels vs the fingertip-touched table plane (depth_calib.py)"}


def apply(rd: np.ndarray, cm: dict) -> np.ndarray:
    c = cm.get("depth_correction")
    if not c:
        return rd
    x, y = pixel_rays(cm)
    return rd / (c["a"] + c["b"] * x + c["c"] * y)


def calibrate(inputs: Path) -> dict:
    meta = json.loads((inputs / "meta.json").read_text())
    plane = meta.get("table_plane")
    if not plane:
        raise SystemExit("meta.json has no table_plane")
    out = {}
    for cam, cm in meta["cameras"].items():
        if not cm.get("depth") or not (inputs / cm["depth"]).exists():
            continue
        c = fit(load_depth(inputs / cm["depth"]), plane_depth(cm, plane), cm)
        cm["depth_correction"] = c
        out[cam] = c
        print(f"{cam}: scale {c['a']:.4f} tilt x {c['b']:+.4f} y {c['c']:+.4f} on {c['fit_px']} px; plane residual "
              f"{c['plane_residual_before_mm']['median']:+.1f} -> {c['plane_residual_after_mm']['median']:+.1f} mm "
              f"(mad {c['plane_residual_after_mm']['mad']:.1f})")
    (inputs / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


if __name__ == "__main__":
    calibrate(Path(sys.argv[1]))
