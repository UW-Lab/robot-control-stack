"""Real osc_suite runs vs. the sim (osc_sysid_plan.md §3): replay every OSC segment (anchor + trajectory)
from the real q at its start, streaming the real T_targets (osc_compare.replay), then per trajectory:

  track    RMS of (commanded - measured) offset, real and sim  [pos mm | rot mrad]
  rmse     real vs. sim measured pose                          [pos mm | rot mrad]
  sines    along-axis gain and phase lag at 0.25 / 1 Hz (least-squares sinusoid fit), real and sim
  steps    fraction of each step level reached (mean of its last 0.5 s), real and sim
  chirp    gain along the commanded direction per frequency band, real and sim
  multi    gain per channel at each tone (least squares on the 18 tones)
  drift    joint motion over the trajectory (nullspace), real and sim

    python osc_suite_compare.py [LOG ...] [--stiction]   (default: newest real osc_suite log)
      -> reports/osc_suite_compare_<log>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from config import DT
from metrics import REPORT_DIR
from osc import ocfg_from_meta
from osc_compare import load_log, replay
from osc_runner import rot_err

HERE = Path(__file__).resolve().parent


def offset_meas(rows, idx, T0) -> np.ndarray:
    """(N, 6) measured offset from the anchor: [p - p0, rotvec(R R0^T)] in the base frame."""
    return np.array([np.r_[rows[i]["O_T_TCP"][:3, 3] - T0[:3, 3], rot_err(rows[i]["O_T_TCP"][:3, :3], T0[:3, :3])] for i in idx])


def sine_fit(x, f, t):
    """amplitude, phase of x ~ a sin(2 pi f t + phi) + c."""
    A = np.c_[np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)]
    s, c, _ = np.linalg.lstsq(A, x, rcond=None)[0]
    return np.hypot(s, c), np.arctan2(c, s)


def tone_fit(x, freqs, t):
    A = np.column_stack([g(2 * np.pi * f * t) for f in freqs for g in (np.sin, np.cos)] + [np.ones_like(t)])
    co = np.linalg.lstsq(A, x, rcond=None)[0]
    return np.array([np.hypot(co[2 * k], co[2 * k + 1]) for k in range(len(freqs))]), \
        np.array([np.arctan2(co[2 * k + 1], co[2 * k]) for k in range(len(freqs))])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def analyze_traj(name, info, cmd, real, sim, q_r, q_s) -> dict:
    """cmd / real / sim: (N, 6) offsets over the trajectory phase."""
    pre = int(round(info["pre_s"] / DT))
    t = np.arange(len(cmd)) * DT
    sc = np.r_[[1e3] * 3, [1e3] * 3]  # mm | mrad
    unit = lambda x: (x * sc)  # noqa: E731
    out = {"family": info["family"], "split": info["split"]}
    for lab, m in (("real", real), ("sim", sim)):
        e = unit(cmd - m)
        out[f"track_{lab}"] = [float(np.sqrt((e[:, :3] ** 2).sum(1).mean())), float(np.sqrt((e[:, 3:] ** 2).sum(1).mean()))]
    d = unit(real - sim)
    out["rmse_real_sim"] = [float(np.sqrt((d[:, :3] ** 2).sum(1).mean())), float(np.sqrt((d[:, 3:] ** 2).sum(1).mean()))]
    out["drift_real_mrad"] = ((q_r[-1] - q_r[0]) * 1e3).round(1).tolist()
    out["drift_sim_mrad"] = ((q_s[-1] - q_s[0]) * 1e3).round(1).tolist()
    fam = info["family"]
    if fam in ("sines", "steps_s", "steps_l"):
        c = (0 if info["channel"] == "pos" else 3) + "xyz".index(info["axis"])
    if fam == "sines":
        n = int(10 / DT)
        res = {}
        for k, f in enumerate(info["freqs_hz"]):
            sl = slice(pre + k * n + int(1 / DT), pre + (k + 1) * n - int(1 / DT))  # skip the 1 s tapers
            ac, pc = sine_fit(cmd[sl, c], f, t[sl])
            r = {}
            for lab, m in (("real", real), ("sim", sim)):
                a, p = sine_fit(m[sl, c], f, t[sl])
                r[lab] = {"gain": float(a / ac), "lag_deg": float(np.degrees(wrap(pc - p)))}
            res[f"{f}Hz"] = r
        out["sines"] = res
    elif fam in ("steps_s", "steps_l"):
        n = int(2 / DT)
        lv = []
        for k, level in enumerate((1, 0, -1, 0)):
            sl = slice(pre + (k + 1) * n - int(0.5 / DT), pre + (k + 1) * n)
            a = info["amp"]
            if level == 0:
                lv.append({lab: float(np.mean(m[sl, c]) / a) for lab, m in (("real", real), ("sim", sim))} | {"level": 0})
            else:
                lv.append({lab: float(np.mean(m[sl, c]) / (level * a)) for lab, m in (("real", real), ("sim", sim))} | {"level": level})
        out["steps"] = lv
    elif fam == "chirp":
        ch = slice(0, 3) if info["channel"] == "pos" else slice(3, 6)
        f0, f1, T = info["f0_hz"], info["f1_hz"], info["duration_s"]
        k = np.log(f1 / f0) / T
        bands = []
        for fa, fb in ((0.1, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 0.7)):
            ta, tb = np.log(fa / f0) / k, np.log(fb / f0) / k
            sl = slice(pre + int(ta / DT), pre + int(tb / DT))
            g = {lab: float(np.linalg.norm(m[sl, ch]) / max(np.linalg.norm(cmd[sl, ch]), 1e-12)) for lab, m in (("real", real), ("sim", sim))}
            bands.append({"band_hz": [fa, fb], **g})
        out["chirp"] = bands
    elif fam == "multi":
        sl = slice(pre + int(3 / DT), pre + int((info["duration_s"] - 3) / DT))
        res = {}
        for c in range(6):
            fr = info["freqs_hz"][c]
            ac, pc = tone_fit(cmd[sl, c], fr, t[sl])
            r = {}
            for lab, m in (("real", real), ("sim", sim)):
                a, p = tone_fit(m[sl, c], fr, t[sl])
                r[lab] = {"gain": (a / ac).round(3).tolist(), "lag_deg": np.degrees(wrap(pc - p)).round(1).tolist()}
            res[["pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z"][c]] = {"freqs_hz": fr, **r}
        out["multi"] = res
    return out


def compare(stem: Path, mcfg=None, label="fit-v1") -> dict:
    rows, meta = load_log(stem)
    arm = meta["meta"]["arm"]
    sim_rows = replay(arm, rows, mcfg, ocfg_from_meta(meta))
    res = {}
    phases = np.array([str(r["phase"]) for r in rows])
    for name in meta["complete"]:
        info = meta["trajectories"][name]
        cmd = np.asarray(info["offsets"])
        idx = np.where(phases == f"{name}/traj")[0]
        T0 = np.asarray(meta["record"][name]["anchor"])
        res[name] = analyze_traj(name, info, cmd, offset_meas(rows, idx, T0), offset_meas(sim_rows, idx, T0),
                                 np.array([rows[i]["q"] for i in idx]), np.array([sim_rows[i]["q"] for i in idx]))
    sr = np.array([r["success_rate"] for r in rows])
    low = [(str(rows[i]["phase"]), float(sr[i])) for i in np.where(sr < 0.95)[0]]
    return {"log": stem.name, "arm": arm, "sim": label, "low_success_ticks": low, "trajectories": res}


def report(out: dict):
    tr = out["trajectories"]
    print(f"{out['log']} ({out['arm']}), sim = {out['sim']}; ticks with success rate < 0.95: {out['low_success_ticks'][:5]}")
    print(f"{'trajectory':26s} {'split':5s}  track real | sim  (mm, mrad)     real-vs-sim (mm, mrad)   drift J1/J3/J5 real | sim [mrad]")
    for n, r in tr.items():
        dr, ds = r["drift_real_mrad"], r["drift_sim_mrad"]
        print(f"{n:26s} {r['split']:5s}  {r['track_real'][0]:5.2f} {r['track_real'][1]:5.1f} | {r['track_sim'][0]:5.2f} {r['track_sim'][1]:5.1f}"
              f"      {r['rmse_real_sim'][0]:5.2f} {r['rmse_real_sim'][1]:5.1f}        "
              f"{dr[0]:+6.1f} {dr[2]:+6.1f} {dr[4]:+6.1f} | {ds[0]:+6.1f} {ds[2]:+6.1f} {ds[4]:+6.1f}")
    print("sines, along-axis gain / lag [deg], real | sim:")
    for n, r in tr.items():
        if "sines" in r:
            print(f"  {n:24s} " + "   ".join(f"{f}: {v['real']['gain']:.3f}/{v['real']['lag_deg']:5.1f} | {v['sim']['gain']:.3f}/{v['sim']['lag_deg']:5.1f}"
                                            for f, v in r["sines"].items()))
    print("steps, fraction reached at +a / 0 / -a / 0 (0-levels: residual / a), real | sim:")
    for n, r in tr.items():
        if "steps" in r:
            print(f"  {n:24s} " + "  ".join(f"{v['real']:+.2f}|{v['sim']:+.2f}" for v in r["steps"]))
    print("chirp gain per band, real | sim:")
    for n, r in tr.items():
        if "chirp" in r:
            print(f"  {n:24s} " + "  ".join(f"{b['band_hz'][0]}-{b['band_hz'][1]} Hz {b['real']:.2f}|{b['sim']:.2f}" for b in r["chirp"]))
    for n, r in tr.items():
        if "multi" in r:
            print(f"multisine {n}, gain per tone real | sim:")
            for c, v in r["multi"].items():
                print(f"  {c}: " + "  ".join(f"{f}Hz {a:.2f}|{b:.2f}" for f, a, b in zip(v["freqs_hz"], v["real"]["gain"], v["sim"]["gain"])))
    tracks = np.array([[r["rmse_real_sim"][0], r["rmse_real_sim"][1]] for r in tr.values()])
    print(f"all trajectories, real-vs-sim RMSE median: {np.median(tracks[:, 0]):.2f} mm, {np.median(tracks[:, 1]):.1f} mrad")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--stiction", action="store_true", help="sim with fit_stiction_v2.json")
    a = ap.parse_args()
    stems = [Path(str(x).removesuffix("_meta.json").removesuffix(".npz")) for x in a.logs] or \
        [Path(str(sorted((HERE / "logs").glob("osc_suite_*_real_*_meta.json"))[-1]).removesuffix("_meta.json"))]
    mcfg, label = None, "fit-v1"
    for s in stems:
        if a.stiction:
            from fit_stiction import stiction_cfg

            mcfg, label = stiction_cfg(json.loads(Path(f"{s}_meta.json").read_text())["meta"]["arm"]), "stiction-v2"
        out = compare(s, mcfg, label)
        report(out)
        f = REPORT_DIR / f"osc_suite_compare_{s.name}{'_stiction' if a.stiction else ''}.json"
        f.write_text(json.dumps(out, indent=1))
        print(f"-> {f}")


if __name__ == "__main__":
    main()
