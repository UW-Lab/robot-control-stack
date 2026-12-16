"""Compare a real OSC hold log (osc_hold.py) with the sim (osc_sysid_plan.md §2.3 / §3).

Two comparisons:
  prediction  the pre-run sim prediction stored in the log (starts exactly at home)
  replay      open-loop sim replay of THIS run: each OSC phase restarts the sim at the real joint
              state where the OSC started, then streams the real commanded targets. Compared tick by
              tick (TCP position / orientation, joints, tau_J_d), and with the same hold analysis.

    python osc_compare.py [log stem or _meta.json]   (default: newest real osc_hold log)
    -> reports/osc_compare_<stem>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from metrics import REPORT_DIR
from osc import ocfg_from_meta, osc_cfg
from osc_hold import AMP, analyze
from osc_runner import SimOSCRunnerBackend, rot_err

HERE = Path(__file__).resolve().parent


def load_log(stem: Path) -> tuple[list[dict], dict]:
    with np.load(f"{stem}.npz") as z:
        arrays = {k: z[k] for k in z.files}  # NpzFile re-reads an array on every z[k]: load each once
    n = len(arrays["phase"])
    rows = [{k: a[i] for k, a in arrays.items()} for i in range(n)]
    meta = json.loads(Path(f"{stem}_meta.json").read_text())
    return rows, meta


def osc_segments(rows: list[dict]) -> list[tuple[int, int]]:
    """[start, end) index ranges of consecutive OSC ticks."""
    segs, s = [], None
    for i, r in enumerate(rows):
        if r["mode"] == "osc" and s is None:
            s = i
        if r["mode"] != "osc" and s is not None:
            segs.append((s, i))
            s = None
    if s is not None:
        segs.append((s, len(rows)))
    return segs


def replay(arm: str, rows: list[dict], mcfg=None, ocfg=None) -> list[dict]:
    """ocfg: the controller settings of the log (osc.ocfg_from_meta); None = OSCConfig defaults (v1)."""
    b = SimOSCRunnerBackend(arm, mcfg or osc_cfg(arm), ocfg)
    sim_rows = [None] * len(rows)
    for s, e in osc_segments(rows):
        b.reset(rows[s - 1]["q"])  # the real joint state when the OSC was started
        for i in range(s, e):
            b.command_pose(rows[i]["T_target"])
            st = b.read()
            sim_rows[i] = {**rows[i], **{k: st[k] for k in ("q", "dq", "tau_J_d", "O_T_TCP")}, "mode": "osc"}
    b.stop()
    return sim_rows


def tick_errors(rows, sim_rows) -> dict:
    """Real vs. replay, per phase kind, over all OSC ticks."""
    out: dict[str, dict] = {}
    for kind in ("anchor", "settle", "ramp_in", "hold"):
        idx = [i for i, r in enumerate(rows) if r["mode"] == "osc" and str(r["phase"]).endswith(kind)]
        if not idx:
            continue
        dp = np.array([rows[i]["O_T_TCP"][:3, 3] - sim_rows[i]["O_T_TCP"][:3, 3] for i in idx])
        dr = np.array([rot_err(rows[i]["O_T_TCP"][:3, :3], sim_rows[i]["O_T_TCP"][:3, :3]) for i in idx])
        dq = np.array([rows[i]["q"] - sim_rows[i]["q"] for i in idx])
        dt = np.array([rows[i]["tau_J_d"] - sim_rows[i]["tau_J_d"] for i in idx])
        out[kind] = {"tcp_pos_rmse_mm": float(np.sqrt((dp ** 2).sum(1).mean()) * 1e3),
                     "tcp_pos_max_mm": float(np.linalg.norm(dp, axis=1).max() * 1e3),
                     "tcp_rot_rmse_mrad": float(np.sqrt((dr ** 2).sum(1).mean()) * 1e3),
                     "q_rmse_mrad": (np.sqrt((dq ** 2).mean(0)) * 1e3).round(2).tolist(),
                     "tau_J_d_rmse_Nm": np.sqrt((dt ** 2).mean(0)).round(3).tolist()}
    return out


def step_shapes(rows, sim_rows, anchors) -> dict:
    """The settle phase is a 1 cm / 0.05 rad step away from the anchor: fraction reached vs. time."""
    out = {}
    phases = sorted({str(r["phase"]) for r in rows if str(r["phase"]).endswith("/settle")})
    for ph in phases:
        b, key, side = ph.split("/")[:3]
        ch, ax = key.split("_")
        ax = "xyz".index(ax)
        T0 = anchors[b]
        sg = 1.0 if side == "plus" else -1.0
        idx = [i for i, r in enumerate(rows) if str(r["phase"]) == ph]

        def frac(rr):
            if ch == "pos":
                return (rr["O_T_TCP"][ax, 3] - T0[ax, 3]) / (sg * AMP[ch])
            return rot_err(rr["O_T_TCP"][:3, :3], T0[:3, :3])[ax] / (sg * AMP[ch])

        fr = np.array([frac(rows[i]) for i in idx])
        fs = np.array([frac(sim_rows[i]) for i in idx])
        out[ph] = {"real": fr.round(3).tolist(), "sim": fs.round(3).tolist(),
                   "real_final": float(fr[-1]), "sim_final": float(fs[-1]),
                   "t10_90_real_s": _rise(fr), "t10_90_sim_s": _rise(fs)}
    return out


def _rise(f):
    f = np.asarray(f)
    fin = f[-1]
    if fin <= 0.05:
        return None
    try:
        a, b = np.argmax(f >= 0.1 * fin), np.argmax(f >= 0.9 * fin)
        return float((b - a) / 20)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?")
    args = ap.parse_args()
    if args.log:
        stem = Path(str(args.log).removesuffix("_meta.json").removesuffix(".npz"))
    else:
        stem = Path(str(sorted((HERE / "logs").glob("osc_hold_*_real_*_meta.json"))[-1]).removesuffix("_meta.json"))
    rows, meta = load_log(stem)
    arm = meta["meta"]["arm"]
    anchors = {b: np.asarray(T) for b, T in meta["anchors"].items()}
    bases = {b: np.asarray(q) for b, q in meta["bases"].items()}
    sim_rows = replay(arm, rows, None, ocfg_from_meta(meta))
    filled = [s if s is not None else r for s, r in zip(sim_rows, rows)]
    res_real = analyze(rows, anchors, bases)
    res_replay = analyze([{**s, "phase": r["phase"]} for s, r in zip(filled, rows)], anchors, bases)
    res_pred = meta["prediction"]
    rep = {"log": str(stem), "arm": arm, "real": res_real, "replay": res_replay, "prediction": res_pred,
           "tick_errors": tick_errors(rows, filled), "steps": step_shapes(rows, filled, anchors)}
    out = REPORT_DIR / f"osc_compare_{stem.name}.json"
    out.write_text(json.dumps(rep, indent=1, default=lambda o: np.asarray(o).tolist()))

    tw = np.diff([r["t_wall"] for r in rows])
    sr = np.array([r["success_rate"] for r in rows])
    print(f"{stem.name}: {len(rows)} ticks, period {tw.mean() * 1e3:.2f} +- {tw.std() * 1e3:.2f} ms (max {tw.max() * 1e3:.1f}),"
          f" success rate min {sr.min():.3f}")
    for b in res_real:
        print(f"\n[{b}] along-axis bias / band  (pos mm, rot mrad)      real            replay          prediction")
        for key in [k for k in res_real[b] if k.startswith(("pos", "rot"))]:
            g = lambda r: (r[b][key]["bias"] * 1e3, r[b][key]["band"] * 1e3)  # noqa: E731
            (rb, rw), (sb, sw), (pb, pw) = g(res_real), g(res_replay), g(res_pred)
            print(f"  {key}:  bias {rb:+6.2f} {sb:+6.2f} {pb:+6.2f}   band {rw:5.2f} {sw:5.2f} {pw:5.2f}"
                  f"   off-axis real {res_real[b][key]['plus']['err_off_axis'] * 1e3:5.2f}/{res_real[b][key]['minus']['err_off_axis'] * 1e3:5.2f}"
                  f" sim {res_replay[b][key]['plus']['err_off_axis'] * 1e3:5.2f}/{res_replay[b][key]['minus']['err_off_axis'] * 1e3:5.2f}")
        for lab, r in (("real", res_real), ("replay", res_replay)):
            d = np.asarray(r[b]["q_drift_osc_phase"])
            print(f"  joint drift over the OSC phase, {lab:6s} [mrad] {np.array2string(d * 1e3, precision=1)}")
    print("\nreal vs. replay, per tick:")
    for k, v in rep["tick_errors"].items():
        print(f"  {k:8s} TCP pos RMSE {v['tcp_pos_rmse_mm']:.2f} mm (max {v['tcp_pos_max_mm']:.2f}), rot RMSE {v['tcp_rot_rmse_mrad']:.1f} mrad,"
              f" q RMSE {v['q_rmse_mrad']} mrad")
        print(f"           tau_J_d RMSE {v['tau_J_d_rmse_Nm']} Nm")
    print("\nsteps (settle phase, fraction of the 1 cm / 0.05 rad step reached at 1.5 s; 10-90% rise):")
    for ph, v in rep["steps"].items():
        print(f"  {ph:22s} real {v['real_final']:5.2f}  sim {v['sim_final']:5.2f}   rise real {v['t10_90_real_s']} s  sim {v['t10_90_sim_s']} s")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
