"""Real-vs-real noise floor of the OSC hold and sim-vs-real against it (osc_sysid_plan.md §2.3 / §3).

Uses every complete real osc_hold log of an arm (same protocol). Per base, the OSC part of each
repetition is expressed relative to its own anchor (TCP position - anchor, rotation vector vs. the
anchor, q - q at the OSC start), aligned tick by tick by phase. Then:
  real vs. real    RMSE between repetitions (the noise floor, mostly stick-slip scatter)
  real vs. replay  RMSE between each repetition and its own open-loop sim replay (osc_compare.replay)
and the hold metrics (bias / band per channel and axis, joint drift) for every repetition and replay.

    python osc_reps.py [--arm right]  -> reports/osc_reps_<arm>.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from metrics import REPORT_DIR
from osc import ocfg_from_meta
from osc_compare import load_log, osc_segments, replay
from osc_hold import analyze
from osc_runner import rot_err

HERE = Path(__file__).resolve().parent


def relative_tracks(rows: list[dict], anchors: dict) -> dict[str, dict]:
    """base -> {phases (list), pos (N,3) [m], rot (N,3) [rad], q (N,7) [rad]} relative to the anchor."""
    out = {}
    for s, e in osc_segments(rows):
        b = str(rows[s]["phase"]).split("/")[0]
        T0, q0 = anchors[b], rows[s - 1]["q"]
        seg = rows[s:e]
        out[b] = {"phases": [str(r["phase"]) for r in seg],
                  "pos": np.array([r["O_T_TCP"][:3, 3] - T0[:3, 3] for r in seg]),
                  "rot": np.array([rot_err(r["O_T_TCP"][:3, :3], T0[:3, :3]) for r in seg]),
                  "q": np.array([r["q"] - q0 for r in seg])}
    return out


def rmse(a: dict, b: dict) -> dict:
    n = min(len(a["pos"]), len(b["pos"]))
    assert a["phases"][:n] == b["phases"][:n], "protocols differ"
    return {"pos_mm": float(np.sqrt(((a["pos"][:n] - b["pos"][:n]) ** 2).sum(1).mean()) * 1e3),
            "rot_mrad": float(np.sqrt(((a["rot"][:n] - b["rot"][:n]) ** 2).sum(1).mean()) * 1e3),
            "q_mrad": (np.sqrt(((a["q"][:n] - b["q"][:n]) ** 2).mean(0)) * 1e3).round(2).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="right")
    ap.add_argument("--stiction", action="store_true", help="sim with the stick-slip fit (fit_stiction_v2.json)")
    args = ap.parse_args()
    mcfg = None
    if args.stiction:
        from fit_stiction import stiction_cfg

        mcfg = stiction_cfg(args.arm)
    runs = []
    for mf in sorted((HERE / "logs").glob(f"osc_hold_*_real_{args.arm}_meta.json")):
        stem = Path(str(mf).removesuffix("_meta.json"))
        rows, meta = load_log(stem)
        if meta["meta"]["error"]:
            print(f"skip {stem.name}: {meta['meta']['error']}")
            continue
        anchors = {b: np.asarray(T) for b, T in meta["anchors"].items()}
        bases = {b: np.asarray(q) for b, q in meta["bases"].items()}
        sim = replay(args.arm, rows, mcfg, ocfg_from_meta(meta))
        sim = [s if s is not None else r for s, r in zip(sim, rows)]
        runs.append({"name": stem.name, "real": relative_tracks(rows, anchors), "sim": relative_tracks(sim, anchors),
                     "hold_real": analyze(rows, anchors, bases), "hold_sim": analyze(sim, anchors, bases)})
        print(f"loaded + replayed {stem.name}: bases {list(anchors)}")

    bases = sorted({b for r in runs for b in r["real"]}, key=["home", "fwd", "side"].index)
    rep = {"arm": args.arm, "sim": "stiction" if args.stiction else "fit-v1", "runs": [r["name"] for r in runs], "bases": {}}
    for b in bases:
        rr = [r for r in runs if b in r["real"]]
        rr_pairs = [rmse(x["real"][b], y["real"][b]) for x, y in itertools.combinations(rr, 2)]
        rs = [rmse(x["real"][b], x["sim"][b]) for x in rr]
        hold = {}
        for key in [k for k in rr[0]["hold_real"][b] if k.startswith(("pos", "rot"))]:
            hold[key] = {"bias_real": [x["hold_real"][b][key]["bias"] for x in rr], "bias_sim": [x["hold_sim"][b][key]["bias"] for x in rr],
                         "band_real": [x["hold_real"][b][key]["band"] for x in rr], "band_sim": [x["hold_sim"][b][key]["band"] for x in rr]}
        drift = {"real": [np.asarray(x["hold_real"][b]["q_drift_osc_phase"]).tolist() for x in rr],
                 "sim": [np.asarray(x["hold_sim"][b]["q_drift_osc_phase"]).tolist() for x in rr]}
        rep["bases"][b] = {"n_reps": len(rr), "real_vs_real": rr_pairs, "real_vs_sim": rs, "hold": hold, "drift": drift}

        print(f"\n[{b}] {len(rr)} repetitions")
        for lab, lst in (("real vs real", rr_pairs), ("real vs sim ", rs)):
            for v in lst:
                print(f"  {lab}: TCP pos {v['pos_mm']:.2f} mm, rot {v['rot_mrad']:.1f} mrad, q {v['q_mrad']} mrad")
        print("  bias / band per repetition (pos mm, rot mrad):  real | sim replay")
        for key, v in hold.items():
            f = lambda xs: " ".join(f"{x * 1e3:+6.2f}" for x in xs)  # noqa: E731
            print(f"    {key}: bias {f(v['bias_real'])} | {f(v['bias_sim'])}    band {f(v['band_real'])} | {f(v['band_sim'])}")
        for lab in ("real", "sim"):
            for d in drift[lab]:
                print(f"  drift {lab:4s} [mrad] {np.array2string(np.asarray(d) * 1e3, precision=1)}")
    out = REPORT_DIR / f"osc_reps_{args.arm}{'_stiction' if args.stiction else ''}.json"
    out.write_text(json.dumps(rep, indent=1, default=lambda o: np.asarray(o).tolist()))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
