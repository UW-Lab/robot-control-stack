"""Metrics and the baseline table (§5/§6 of the matching plan).

Open-loop replay: for every complete real repetition, the sim starts from that repetition's measured
state at the start of the trajectory (q at the end of the transfer, zero velocity) and is fed the
identical 20 Hz target sequence, with no feedback from the real log.

Metrics, each computed on every run and compared between runs:
  tracking     per-joint RMSE / max of q_a - q_b [mrad] on the joint(s) the trajectory moves
  ee           flange position error |p_a - p_b| from the logged O_T_F [mm], RMSE / max
  step         per level (+a, 0, -a, 0): rise time 10->90 % of the realised change [ms], overshoot [% of
               the change], settling time into a band of max(5 % change, 2 mrad) around the final
               value [ms], steady-state error final - target [mrad]
  chirp        gain [dB] and phase [deg] of q vs q_target at fixed frequencies, by a local least-squares
               fit of sin/cos of the known chirp phase over ~2 periods
  lag          cross-correlation delay of q behind q_target, sub-sample (parabolic peak) [ms]

Comparisons (rows of the tables):
  real vs real       every pair of repetitions (the noise floor)
  <sim> vs real      sim started from repetition k vs repetition k, for every k
Sims: "default" (RCS as is), "gains-only" (sim actuators set to the real Kp/Kd); §7 adds fitted ones.

Usage: python metrics.py baseline [--arm right]   -> reports/baseline_<arm>.md + .json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import time
from pathlib import Path

import numpy as np
from backends import Runner, SimBackend
from config import DT, FREQ, HERE, REAL, run_metadata
from sim_env import SimMatchConfig
from suite import PRE_S, SUITE_DIR
from suite import load as load_traj

REPORT_DIR = HERE / "reports"
CHIRP_FREQS = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5]  # the sweep ends in a 2 s taper: ~2.53 Hz is the last usable frequency
SIMS = {
    "default": SimMatchConfig(),
    "gains-only": SimMatchConfig(kp=REAL["kp"], kv=REAL["kd"]),
}


# ---------------------------------------------------------------- data
def moving_joints(info: dict) -> list[int]:
    return [info["joint"] - 1] if info.get("joint") else list(range(7))


def load_real(arm: str, names: list[str]) -> dict[str, list[dict]]:
    """name -> complete repetitions, each {q, dq, q_target, O_T_F, tau_J, q_start, rep}."""
    man = json.loads((SUITE_DIR / arm / "manifest.json").read_text())["trajectories"]
    out = collections.defaultdict(dict)
    for f in sorted(glob.glob(str(HERE / "logs" / "suite" / f"real_{arm}" / "*_meta.json"))):
        meta = json.loads(Path(f).read_text())["meta"]
        n, rep = meta.get("trajectory"), meta.get("rep")
        if n not in names or meta.get("error"):
            continue
        z = np.load(f.replace("_meta.json", ".npz"))
        ph = z["phase"]
        sel = np.array([p.endswith("/traj") for p in ph])
        if sel.sum() != round(man[n]["duration_s"] / DT):
            continue
        i0 = np.argmax(sel)
        out[n][rep] = {"rep": rep, "q": z["q"][sel], "dq": z["dq"][sel], "q_target": z["q_target"][sel],
                       "O_T_F": z["O_T_F"][sel], "tau_J": z["tau_J"][sel], "q_start": z["q"][i0 - 1]}
    return {n: [reps[k] for k in sorted(reps)] for n, reps in out.items()}


def simulate(arm: str, mcfg: SimMatchConfig, q_target: np.ndarray, q_start: np.ndarray, backend: SimBackend | None = None) -> dict:
    own = backend is None
    b = backend or SimBackend(arm, mcfg)
    b.reset(q_start)
    r = Runner(b, arm, np.inf, np.inf)
    for q in q_target:
        r.tick(q, "traj")
    if own:
        b.stop()
    return {k: np.array([x[k] for x in r.rows]) for k in ("q", "dq", "q_target", "O_T_F", "tau_J")}


# ---------------------------------------------------------------- single-run metrics
def step_metrics(run: dict, info: dict) -> list[dict]:
    """Per level of a step trajectory, for its joint."""
    j = info["joint"] - 1
    q, qt = run["q"][:, j], run["q_target"][:, j]
    changes = np.where(np.abs(np.diff(qt)) > 1e-9)[0] + 1
    bounds = list(changes) + [len(qt)]
    out = []
    for k, i0 in enumerate(changes):
        i1 = bounds[k + 1]
        seg = q[i0:i1]
        y0 = q[max(0, i0 - 5):i0].mean()
        yf = seg[-10:].mean()
        dlt = yf - y0
        s = np.sign(qt[i0] - qt[i0 - 1])
        rel = (seg - y0) / dlt if abs(dlt) > 1e-6 else np.zeros_like(seg)
        t = (np.arange(len(seg)) + 1) * DT  # sample k is taken one tick after the command

        def cross(level):
            idx = np.argmax(rel >= level)
            if rel[idx] < level:
                return np.nan
            if idx == 0:
                return t[0] * level / max(rel[0], 1e-9)
            return t[idx - 1] + (level - rel[idx - 1]) / (rel[idx] - rel[idx - 1]) * DT

        band = max(0.05 * abs(dlt), 0.002)
        outside = np.where(np.abs(seg - yf) > band)[0]
        overshoot = max(0.0, np.max(s * (seg - yf))) / abs(dlt) * 100 if abs(dlt) > 1e-6 else np.nan
        out.append({"level": k, "commanded_change": float(qt[i0] - qt[i0 - 1]), "change": float(dlt),
                    "rise_ms": (cross(0.9) - cross(0.1)) * 1e3, "overshoot_pct": overshoot,
                    "settle_ms": (t[outside[-1]] if len(outside) else 0.0) * 1e3,
                    "ss_err_mrad": (yf - qt[i0]) * 1e3,
                    # along the direction of the move: negative = stopped short (friction), positive = overshot
                    "ss_short_mrad": s * (yf - qt[i0]) * 1e3})
    return out


def chirp_phase(info: dict, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Phase and instantaneous frequency of the chirp at every row of the trajectory."""
    f0, f1, T = info["f0_hz"], info["f1_hz"], info["duration_s"]
    t = np.arange(n) * DT - PRE_S
    k = f1 / f0
    tc = np.clip(t, 0, T)
    phase = 2 * np.pi * f0 * T / np.log(k) * (k ** (tc / T) - 1)
    return phase, f0 * k ** (tc / T)


def chirp_bode(run: dict, info: dict) -> dict:
    j = info["joint"] - 1
    y, x = run["q"][:, j], run["q_target"][:, j]
    phase, f = chirp_phase(info, len(y))
    t = np.arange(len(y)) * DT - PRE_S
    content = (t > 2.0) & (t < info["duration_s"] - 2.0)  # skip the 2 s tapers
    out = {}
    for fc in CHIRP_FREQS:
        half = max(1.0 / fc, 0.5)  # +-1 period, at least +-0.5 s
        ic = np.argmin(np.abs(np.where(content, f, np.inf) - fc))
        w = content & (np.abs(t - t[ic]) <= half)
        if w.sum() < 8:
            continue
        A = np.column_stack([np.sin(phase[w]), np.cos(phase[w]), np.ones(w.sum()), t[w]])
        cx = np.linalg.lstsq(A, x[w], rcond=None)[0]
        cy = np.linalg.lstsq(A, y[w], rcond=None)[0]
        X, Y = cx[0] + 1j * cx[1], cy[0] + 1j * cy[1]
        H = Y / X
        out[fc] = {"gain_db": 20 * np.log10(abs(H)), "phase_deg": float(np.degrees(np.angle(H)))}
    return out


def lag_ms(run: dict, j: int) -> float:
    x = run["q_target"][:, j] - run["q_target"][:, j].mean()
    y = run["q"][:, j] - run["q"][:, j].mean()
    c = np.correlate(y, x, "full")
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        a, b, d = c[i - 1], c[i], c[i + 1]
        i = i + 0.5 * (a - d) / (a - 2 * b + d)
    return (i - (len(x) - 1)) * DT * 1e3


# ---------------------------------------------------------------- pair comparison
def compare_runs(a: dict, b: dict, info: dict) -> dict:
    js = moving_joints(info)
    e = (a["q"] - b["q"])[:, js]
    pe = np.linalg.norm(a["O_T_F"][:, :3, 3] - b["O_T_F"][:, :3, 3], axis=1)
    out = {"joints": [j + 1 for j in js],
           "rmse_mrad": dict(zip([j + 1 for j in js], (np.sqrt((e**2).mean(0)) * 1e3).tolist())),
           "max_mrad": dict(zip([j + 1 for j in js], (np.abs(e).max(0) * 1e3).tolist())),
           "ee_rmse_mm": float(np.sqrt((pe**2).mean()) * 1e3), "ee_max_mm": float(pe.max() * 1e3),
           "lag_ms_a": {j + 1: lag_ms(a, j) for j in js}, "lag_ms_b": {j + 1: lag_ms(b, j) for j in js}}
    if info["family"] == "step":
        out["step_a"], out["step_b"] = step_metrics(a, info), step_metrics(b, info)
    if info["family"] == "chirp":
        out["bode_a"], out["bode_b"] = chirp_bode(a, info), chirp_bode(b, info)
    return out


# ---------------------------------------------------------------- baseline
def evaluate(arm: str, sims: dict[str, SimMatchConfig], names: list[str] | None = None) -> dict:
    man = json.loads((SUITE_DIR / arm / "manifest.json").read_text())["trajectories"]
    names = names or [n for n, e in man.items() if not e["aggressive"]]
    real = load_real(arm, names)
    res = {"real": {}, **{s: {} for s in sims}}
    backends = {s: SimBackend(arm, c) for s, c in sims.items()}
    for n in names:
        reps = real.get(n, [])
        if len(reps) < 2:
            continue
        info = man[n]["info"]
        res["real"][n] = [compare_runs(a, b, info) for i, a in enumerate(reps) for b in reps[i + 1:]]
        for s, b in backends.items():
            res[s][n] = []
            for rp in reps:
                sim = simulate(arm, sims[s], rp["q_target"], rp["q_start"], b)
                res[s][n].append(compare_runs(sim, rp, info))
    for b in backends.values():
        b.stop()
    return {"manifest": man, "results": res, "n_reps": {n: len(v) for n, v in real.items()}}


def _med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else np.nan


def summarize(ev: dict) -> dict:
    man, res = ev["manifest"], ev["results"]
    S = {}
    for row, per in res.items():
        S[row] = {}
        for split in ("all", "test"):
            ns = [n for n in per if split == "all" or man[n]["info"]["split"] == "test"]
            jr = {j: _med([c["rmse_mrad"][j] for n in ns for c in per[n] if j in c["rmse_mrad"]]) for j in range(1, 8)}
            jm = {j: _med([c["max_mrad"][j] for n in ns for c in per[n] if j in c["max_mrad"]]) for j in range(1, 8)}
            S[row][split] = {"rmse_mrad": jr, "max_mrad": jm,
                             "ee_rmse_mm": _med([c["ee_rmse_mm"] for n in ns for c in per[n]]),
                             "ee_max_mm": _med([c["ee_max_mm"] for n in ns for c in per[n]]),
                             "by_family": {f: _med([v for n in ns if man[n]["info"]["family"] == f for c in per[n] for v in c["rmse_mrad"].values()])
                                           for f in ("step", "chirp", "ramp", "multi")}}
        # absolute characteristics of the "a" side (sim for sim rows, a real rep for the real row)
        lag = {j: _med([c["lag_ms_a"][j] for n in per for c in per[n] if man[n]["info"]["family"] in ("chirp", "multi") and j in c["lag_ms_a"]]) for j in range(1, 8)}
        steps = {}
        for amp in (0.05, 0.2):
            for j in range(1, 8):
                n = f"step_j{j}_a{amp}"
                if n not in per:
                    continue
                lv = [m for c in per[n] for m in c["step_a"] if m["level"] in (0, 2)]  # moves away from center
                steps[f"{amp}/{j}"] = {k: _med([m[k] for m in lv]) for k in ("rise_ms", "overshoot_pct", "settle_ms", "ss_short_mrad")}
                steps[f"{amp}/{j}"]["ss_bias_mrad"] = float(np.mean([m["ss_err_mrad"] for m in lv])) if lv else np.nan
        bode = {}
        for j in range(1, 8):
            n = f"chirp_j{j}"
            if n in per:
                bode[j] = {fc: {k: _med([c["bode_a"][fc][k] for c in per[n] if fc in c["bode_a"]]) for k in ("gain_db", "phase_deg")}
                           for fc in CHIRP_FREQS}
        S[row]["lag_ms"], S[row]["steps"], S[row]["bode"] = lag, steps, bode
    return S


def fmt(v, p=2):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{p}f}"


def report(arm: str, S: dict, ev: dict, meta: dict) -> str:
    rows = list(S)
    label = {"real": "Real vs. real (noise floor)", "default": "Default sim vs. real", "gains-only": "Gains-only sim vs. real",
             "gains+ramp": "Gains + ramp sim vs. real", "fitted": "**Fitted sim vs. real**"}
    L = [f"# Baseline: FR3 {arm} arm, real vs. sim (config {meta['config_version']})", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `metrics.py baseline`. Real data: {len(ev['n_reps'])} trajectories × "
         f"{min(ev['n_reps'].values())}–{max(ev['n_reps'].values())} repetitions. Sims start from each repetition's measured start state "
         "(zero velocity) and replay the same targets open loop. Real vs. real compares every pair of repetitions. "
         "Values are medians over trajectories and repetitions; joint errors are counted only on joints the trajectory moves.", "",
         "- **Default sim:** RCS `EmptyWorldFR3Duo` as is (MJCF actuators kp 4500/4500/3500/3500/2000/2000/2000, kv = kp/10).",
         "- **Gains-only sim:** the same, with the actuators set to the real Kp/Kd (100/100/100/100/75/150/50, 20/20/20/20/7.5/15/5). Not fitted.",
         "- **Gains + ramp sim:** gains-only plus the real controller's 50 ms linear target ramp (`interp`). Not fitted.",
         "- **Fitted sim:** gains + ramp, plus per-joint frictionloss, damping, armature and bias torque fitted by `fit.py` "
         "on training trajectories only (see `fit_<arm>.json`).", ""]
    for split, title in (("all", "all trajectories"), ("test", "held-out test trajectories only")):
        L += [f"## Tracking error, {title}", "",
              "Per-joint RMSE of q [mrad] and flange position RMSE [mm].", "",
              "| Comparison | " + " | ".join(f"J{j}" for j in range(1, 8)) + " | EE [mm] |", "|---|" + "---:|" * 8]
        for r in rows:
            d = S[r][split]
            L.append(f"| {label.get(r, r)} | " + " | ".join(fmt(d["rmse_mrad"][j]) for j in range(1, 8)) + f" | {fmt(d['ee_rmse_mm'], 3)} |")
        L += ["", "Per-joint max error [mrad] and flange max error [mm]:", "",
              "| Comparison | " + " | ".join(f"J{j}" for j in range(1, 8)) + " | EE [mm] |", "|---|" + "---:|" * 8]
        for r in rows:
            d = S[r][split]
            L.append(f"| {label.get(r, r)} | " + " | ".join(fmt(d["max_mrad"][j], 1) for j in range(1, 8)) + f" | {fmt(d['ee_max_mm'], 2)} |")
        L += ["", "By family (RMSE, mrad):", "", "| Comparison | step | chirp | ramp | multi |", "|---|---:|---:|---:|---:|"]
        for r in rows:
            d = S[r][split]["by_family"]
            L.append(f"| {label.get(r, r)} | " + " | ".join(fmt(d[f]) for f in ("step", "chirp", "ramp", "multi")) + " |")
        L.append("")
    src = {"real": "Real", "default": "Default sim", "gains-only": "Gains-only sim", "gains+ramp": "Gains + ramp sim", "fitted": "Fitted sim"}
    L += ["## Step response", "",
          "Moves away from center only (+a and −a levels). Rise: 10→90 % of the realised change. "
          "Settling: into max(5 % of the change, 2 mrad) around the final value. "
          "Shortfall: median of (final − target) along the direction of the move, negative = stopped short (friction). "
          "Bias: mean of the signed final − target over both directions (a constant offset, e.g. a torque bias).", ""]
    for amp in (0.05, 0.2):
        L += [f"**{amp} rad steps**", "", "| Joint | Source | Rise [ms] | Overshoot [%] | Settling [ms] | Shortfall [mrad] | Bias [mrad] |", "|---|---|---:|---:|---:|---:|---:|"]
        for j in range(1, 8):
            for r in rows:
                s = S[r]["steps"].get(f"{amp}/{j}")
                if s:
                    L.append(f"| J{j} | {src.get(r, r)} | {fmt(s['rise_ms'], 0)} | {fmt(s['overshoot_pct'], 1)} | {fmt(s['settle_ms'], 0)} | {fmt(s['ss_short_mrad'], 1)} | {fmt(s['ss_bias_mrad'], 1)} |")
        L.append("")
    L += ["## Chirp: gain [dB] / phase [deg] of q vs. q_target", ""]
    L += ["| Joint | Source | " + " | ".join(f"{f} Hz" for f in CHIRP_FREQS) + " |", "|---|---|" + "---:|" * len(CHIRP_FREQS)]
    for j in range(1, 8):
        for r in rows:
            b = S[r]["bode"].get(j)
            if b:
                L.append(f"| J{j} | {src.get(r, r)} | " + " | ".join(f"{fmt(b[f]['gain_db'], 1)} / {fmt(b[f]['phase_deg'], 0)}" for f in CHIRP_FREQS) + " |")
    L += ["", "## Lag of q behind q_target (cross-correlation, chirps and multi-joint) [ms]", "",
          "| Source | " + " | ".join(f"J{j}" for j in range(1, 8)) + " |", "|---|" + "---:|" * 7]
    for r in rows:
        L.append(f"| {src.get(r, r)} | " + " | ".join(fmt(S[r]["lag_ms"][j], 0) for j in range(1, 8)) + " |")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["baseline"])
    ap.add_argument("--arm", default="right")
    args = ap.parse_args()
    t0 = time.time()
    sims = dict(SIMS)
    sims["gains+ramp"] = SimMatchConfig(kp=REAL["kp"], kv=REAL["kd"], interp=True)
    fit_file = REPORT_DIR / f"fit_{args.arm}.json"
    if fit_file.exists():
        fit = json.loads(fit_file.read_text())
        sims["fitted"] = SimMatchConfig(**fit["fixed"], **fit["params"])
        print(f"fitted row from {fit_file} ({fit['fit_version']})")
    ev = evaluate(args.arm, sims)
    S = summarize(ev)
    meta = run_metadata(args.arm, "analysis")
    REPORT_DIR.mkdir(exist_ok=True)
    md = report(args.arm, S, ev, meta)
    (REPORT_DIR / f"baseline_{args.arm}.md").write_text(md)
    with open(REPORT_DIR / f"baseline_{args.arm}.json", "w") as f:
        json.dump({"meta": meta, "sims": {k: v.to_dict() for k, v in sims.items()}, "summary": S,
                   "per_trajectory": ev["results"], "n_reps": ev["n_reps"]}, f, indent=1,
                  default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    print(md)
    print(f"\nwrote {REPORT_DIR}/baseline_{args.arm}.md/.json in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
