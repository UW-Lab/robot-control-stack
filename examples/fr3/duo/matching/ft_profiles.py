"""FrankaTwin's excitation profiles (vendored, unmodified: third_party/frankatwin_excitation) as
osc_suite offsets, at an amplitude scale s (every amplitude x s; frequencies, phases, envelopes unchanged).

  ft_chirp_low   CHIRP_BANDS["low"]:  0.1 -> 0.7 Hz linear, 8 s, 6 DOF at k pi/3, 10/10/15 cm, 0.5/0.25/0.5 rad  (their fit run)
  ft_chirp_high  CHIRP_BANDS["high"]: 0.7 -> 3.0 Hz, (f0/f)^0.5 taper, 8 s                                      (their optional add-on)
  ft_multiband   MULTIBAND_PROFILES["heldout"]: 3 tones per axis 0.15-2 Hz, 12 s, 6 cm, yaw 0.25, tilt 0.20/0.15 (their held-out run)

Time grid exactly as their examples/cart_impedance.py builds it: t = arange(round(duration * rate)) / rate,
at rate = 20 Hz (RCS's OSC policy rate; theirs defaults to 50). Frames: their "world" is the robot base
(O_T_EE), so offsets are in our base frame, like the rest of the suite. Their compositions are all
left-multiplied offsets (chirp: q_off (x) q_anchor; multiband: q_yaw (x) q_tilt (x) q_anchor, roll off),
so evaluating them at the identity anchor gives the offset exactly: dr = rotvec(q_des), dp = x_des.
Note: on the duo mount base z is tilted ~50 deg from vertical; their "z carries gravity" rationale for the
larger z amplitude does not hold here, the waveform is kept as is.
"""

from __future__ import annotations

import numpy as np

from config import FREQ
from third_party.frankatwin_excitation.chirp import CHIRP_BANDS, build_chirp_trajectory
from third_party.frankatwin_excitation.multiband import MULTIBAND_PROFILES, build_multiband_trajectory

CHIRP_AMPS = {"amp_x": 0.10, "amp_y": 0.10, "amp_z": 0.15, "amp_rx": 0.50, "amp_ry": 0.25, "amp_rz": 0.50}  # build_chirp_trajectory defaults
DURATION = {"ft_chirp_low": 8.0, "ft_chirp_high": 8.0, "ft_multiband": 12.0}  # cart_impedance.py defaults
SCALES = (0.25, 0.5, 1.0)


def _rotvec_xyzw(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(q[:, 3:4] < 0, -q, q)
    s = np.linalg.norm(q[:, :3], axis=1)
    ang = 2 * np.arctan2(s, q[:, 3])
    return np.where(s[:, None] < 1e-12, 0.0, q[:, :3] * (ang / np.maximum(s, 1e-12))[:, None])


def ft_offsets(name: str, scale: float) -> tuple[np.ndarray, dict]:
    n = int(round(DURATION[name] * FREQ))
    t = np.arange(n, dtype=np.float64) / FREQ
    x0, q0 = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    if name.startswith("ft_chirp"):
        band = dict(CHIRP_BANDS[name.removeprefix("ft_chirp_")])
        amps = {k: v * scale for k, v in CHIRP_AMPS.items()}
        x, _, q, _ = build_chirp_trajectory(t, x0, q0, **band, **amps)
        kw = {**band, **amps}
    else:
        prof = dict(MULTIBAND_PROFILES["heldout"])
        assert prof["amp_roll"] == 0.0
        for k in ("amp_x", "amp_y", "amp_z", "amp_yaw", "amp_rx", "amp_ry"):
            prof[k] *= scale
        x, _, q, *_ = build_multiband_trajectory(t, x0, q0, **prof)
        kw = prof
    d = np.hstack([x, _rotvec_xyzw(q)])
    info = {"family": name, "scale": scale, "source": "frankatwin acf1600 (vendored)", "rate_hz": FREQ,
            "duration_s": DURATION[name], "kwargs": kw,
            "ref_peak_speed_m_s": float(np.linalg.norm(np.diff(d[:, :3], axis=0), axis=1).max() * FREQ),
            "ref_peak_ang_rate_rad_s": float(np.linalg.norm(np.diff(d[:, 3:], axis=0), axis=1).max() * FREQ)}
    return d, info


# ---------------------------------------------------------------- taper variants (osc_sysid_plan.md §2.7)
# More speed per unit of excursion: FrankaTwin's own chirp generator with other bands / taper exponents.
# amp(t) = A (f0 / f_inst)^p, so p = 1 holds the reference velocity constant along the sweep and p = 0.5 is
# their high band's choice. A is set so the translational reference peaks at v_ref [m/s]; rotation
# amplitudes keep their default ratio to translation (0.5/0.25/0.5 rad vs 0.10/0.10/0.15 m). 8 s, as theirs.
TAPER_BANDS = {
    "lo1": {"f0": 0.3, "f1": 1.5, "amp_taper_exp": 1.0, "ramp_up_s": 2.0, "ramp_down_s": 1.0},
    "lo05": {"f0": 0.3, "f1": 1.5, "amp_taper_exp": 0.5, "ramp_up_s": 2.0, "ramp_down_s": 1.0},
    "hi1": {"f0": 0.7, "f1": 3.0, "amp_taper_exp": 1.0, "ramp_up_s": 2.0, "ramp_down_s": 1.0},
    "hi05": {"f0": 0.7, "f1": 3.0, "amp_taper_exp": 0.5, "ramp_up_s": 2.0, "ramp_down_s": 1.0},
}
TAPER_VREF = (0.3, 0.45, 0.6)  # [m/s] translational reference peak


def taper_offsets(band: str, v_ref: float) -> tuple[np.ndarray, dict]:
    n = int(round(8.0 * FREQ))
    t = np.arange(n, dtype=np.float64) / FREQ
    x0, q0 = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    kw = dict(TAPER_BANDS[band])

    def build(scale):
        amps = {k: v * scale for k, v in CHIRP_AMPS.items()}
        x, _, q, _ = build_chirp_trajectory(t, x0, q0, **kw, **amps)
        return np.hstack([x, _rotvec_xyzw(q)]), amps

    d1, _ = build(1.0)
    v1 = float(np.linalg.norm(np.diff(d1[:, :3], axis=0), axis=1).max() * FREQ)
    scale = v_ref / v1
    d, amps = build(scale)
    info = {"family": "ft_taper", "band": band, "v_ref": v_ref, "scale": scale, "source": "frankatwin acf1600 chirp generator",
            "rate_hz": FREQ, "duration_s": 8.0, "kwargs": {**kw, **amps},
            "ref_peak_speed_m_s": float(np.linalg.norm(np.diff(d[:, :3], axis=0), axis=1).max() * FREQ),
            "ref_peak_ang_rate_rad_s": float(np.linalg.norm(np.diff(d[:, 3:], axis=0), axis=1).max() * FREQ),
            "ref_max_dp_m": float(np.abs(d[:, :3]).max()), "ref_max_dr_rad": float(np.linalg.norm(d[:, 3:], axis=1).max())}
    return d, info


# second round, aimed at FrankaTwin's x1 actual speed (chirp_low x1: ~0.42 m/s) with less excursion: start
# the sweep nearer the OSC bandwidth (~0.8 Hz) so less amplitude is needed for the same speed, constant
# reference velocity (p = 1), and optionally half the rotation (rotation drives most of the wrist excursion).
TAPER2_F0 = (0.4, 0.5, 0.6)
TAPER2_VREF = (0.6, 0.75)
TAPER2_ROT = (1.0, 0.5)


def taper2_offsets(f0: float, v_ref: float, rot: float, z: float = 1.5) -> tuple[np.ndarray, dict]:
    """z: amp_z / amp_x (FrankaTwin: 1.5, for gravity on an upright arm; on the duo mount it loads J2)."""
    n = int(round(8.0 * FREQ))
    t = np.arange(n, dtype=np.float64) / FREQ
    x0, q0 = np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])
    kw = {"f0": f0, "f1": 1.5, "amp_taper_exp": 1.0, "ramp_up_s": 2.0, "ramp_down_s": 1.0}

    def build(scale):
        amps = {k: v * scale * (rot if k in ("amp_rx", "amp_ry", "amp_rz") else 1.0) for k, v in CHIRP_AMPS.items()}
        amps["amp_z"] = amps["amp_x"] * z
        x, _, q, _ = build_chirp_trajectory(t, x0, q0, **kw, **amps)
        return np.hstack([x, _rotvec_xyzw(q)]), amps

    d1, _ = build(1.0)
    scale = v_ref / float(np.linalg.norm(np.diff(d1[:, :3], axis=0), axis=1).max() * FREQ)
    d, amps = build(scale)
    info = {"family": "ft_taper2", "f0": f0, "v_ref": v_ref, "rot": rot, "z_ratio": z, "scale": scale,
            "source": "frankatwin acf1600 chirp generator", "rate_hz": FREQ, "duration_s": 8.0, "kwargs": {**kw, **amps},
            "ref_peak_speed_m_s": float(np.linalg.norm(np.diff(d[:, :3], axis=0), axis=1).max() * FREQ),
            "ref_peak_ang_rate_rad_s": float(np.linalg.norm(np.diff(d[:, 3:], axis=0), axis=1).max() * FREQ),
            "ref_max_dp_m": float(np.abs(d[:, :3]).max()), "ref_max_dr_rad": float(np.linalg.norm(d[:, 3:], axis=1).max())}
    return d, info


def all_ft() -> dict[str, tuple[np.ndarray, dict]]:
    out = {f"{n}_x{s:g}": ft_offsets(n, s) for n in DURATION for s in SCALES}
    out.update({f"ft_taper_{b}_v{v:g}": taper_offsets(b, v) for b in TAPER_BANDS for v in TAPER_VREF})
    out.update({f"ft_taper2_f{f:g}_v{v:g}_r{r:g}": taper2_offsets(f, v, r) for f in TAPER2_F0 for v in TAPER2_VREF for r in TAPER2_ROT})
    # z = 1 (equal z amplitude) was tried and loads J2 more (x/y carry the speed instead): not kept
    out.update({f"ft_taper2_f0.6_v{v:g}_r{r:g}": taper2_offsets(0.6, v, r) for v in (0.5, 0.55) for r in TAPER2_ROT})
    return out
