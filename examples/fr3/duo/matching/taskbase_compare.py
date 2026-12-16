"""Score fit-osc-v1 and v2.1 on the held-out task-base suite pass (osc_sysid_plan.md §9.4).

Real runs at the task_bases.json poses (osc-20hz-v3), replayed in the MuJoCo twin per trajectory exactly as
the pass-3 validation (fit_osc.score: each segment from its measured start q, the logged OSC config).
Reports medians per base and split next to the home/fwd/side pass-3 numbers of the same model.

    python taskbase_compare.py [--arm right] [--logs STEM ...] [--workers 12]   -> reports/taskbase_compare.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import defaultdict

import numpy as np

import fit_osc2
from fit_osc import LOGS

KEYS = ("p_mm", "r_mrad", "q_mrad")


def split(name: str) -> str:
    if "taper2" in name:
        return "taper2"
    return "test" if any(f"_{f}" in name for f in ("steps_l", "multi")) else "train"


def base_of(name: str) -> str | None:
    """The longest known base name that prefixes the trajectory name (low_center_hi before low_center)."""
    from suite import CART_BASES
    from task_bases import names as task_base_names
    known = sorted(set(CART_BASES) | set(task_base_names()), key=len, reverse=True)
    return next((b for b in known if name.startswith(b + "_")), None)


def find_logs(arm: str, bases: list[str]) -> list[str]:
    """Real v3 suite logs of the arm with trajectories at the given bases, oldest first."""
    out = []
    for meta_f in sorted(LOGS.glob(f"osc_suite_*_real_{arm}_meta.json")):
        meta = json.loads(meta_f.read_text())
        if (meta.get("meta") or {}).get("config_version") != "osc-20hz-v3":
            continue
        if any(base_of(n) in bases for n in meta.get("complete", [])):
            out.append(meta_f.name[: -len("_meta.json")])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["right", "left"], nargs="*", default=["right", "left"])
    ap.add_argument("--bases", nargs="*", default=["low_center", "low_twist"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    from metrics import REPORT_DIR

    rep = {}
    pool = mp.get_context("spawn").Pool(a.workers)
    for arm in a.arm:
        runs: dict[str, list[str]] = {}  # trajectory -> logs it completed in, oldest first
        for stem in find_logs(arm, a.bases):
            for n in json.loads((LOGS / f"{stem}_meta.json").read_text())["complete"]:
                if base_of(n) in a.bases:
                    runs.setdefault(n, []).append(stem)
        items = {n: st[0] for n, st in runs.items()}  # the models are scored on the first run
        models = {"fit-osc-v1": np.zeros(14),
                  "fit-osc-v2.1": np.asarray(json.loads((REPORT_DIR / f"fit_osc21_{arm}.json").read_text())["x"], float)}
        res = {}
        for mname, x in models.items():
            jobs = [(arm, stem, n, x) for n, stem in sorted(items.items())]
            res[mname] = pool.map(fit_osc2.score, jobs, chunksize=1)
        p3 = json.loads((REPORT_DIR / f"fit_osc21_{arm}.json").read_text())
        from repeat_compare import real_track, rr
        reps = [{"stem": st[0], "repeat": st[-1], "name": n, **rr(real_track(st[0], n), real_track(st[-1], n))}
                for n, st in sorted(runs.items()) if len(st) > 1]
        res_all = dict(res)
        if reps:
            res_all["real-vs-real"] = reps
        tab = defaultdict(dict)
        for mname, rs in res_all.items():
            groups = defaultdict(list)
            for r in rs:
                base = base_of(r["name"])
                groups[(base, split(r["name"]))].append(r)
                groups[("all", split(r["name"]))].append(r)
            for g, rr in groups.items():
                tab[f"{g[0]}/{g[1]}"][mname] = {k: float(np.median([r[k] for r in rr])) for k in KEYS} | {"n": len(rr)}
        rep[arm] = {"logs": sorted({s for st in runs.values() for s in st}), "table": dict(tab), "per_traj": res_all,
                    "pass3_home_fwd_side": p3.get("test_by_kind") or p3.get("pass3")}
        print(f"== {arm}: {len(items)} trajectories from {rep[arm]['logs']}")
        cols = [c for c in ("real-vs-real", "fit-osc-v1", "fit-osc-v2.1") if any(c in t for t in tab.values())]
        print(f"{'group':26s} " + " | ".join(f"{c + ' (n) p/r/q':>28s}" for c in cols))
        f = lambda d: "-" if d is None else f"({d['n']:2d}) {d['p_mm']:5.2f} /{d['r_mrad']:5.1f} /{d['q_mrad']:5.1f}"  # noqa: E731
        for g in sorted(tab):
            print(f"{g:26s} " + " | ".join(f"{f(tab[g].get(c)):>28s}" for c in cols))
    pool.close()
    (REPORT_DIR / "taskbase_compare.json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"-> {REPORT_DIR / 'taskbase_compare.json'}")


if __name__ == "__main__":
    main()
