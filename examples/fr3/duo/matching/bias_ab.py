"""A/B of the joint-fit bias torque on the task-base and home pass-3 replays (osc_sysid_plan.md §9.4) -> reports/bias_ab.json."""
import json, sys, numpy as np, multiprocessing as mp
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import fit_osc, fit_osc2
from fit_osc2 import items
VARIANTS = {"v2.1": None, "bias0": "all", "bias0_J1J3": [0, 2]}
def job(args):
    arm, stem, name, x, var = args
    base = fit_osc2.cfg_from_x
    def cfg(a, xx):
        c = base(a, xx)
        if var:
            b = np.array(c.bias, float)
            b[list(range(7)) if var == "all" else var] = 0.0
            c.bias = list(b)
        return c
    fit_osc.cfg_from_x = cfg
    return fit_osc.score((arm, stem, name, x))
if __name__ == "__main__":
    rep = json.load(open('reports/taskbase_compare.json'))
    pool = mp.get_context("spawn").Pool(12)
    out = {}
    for arm in ('right', 'left'):
        x = np.asarray(json.load(open(f'reports/fit_osc21_{arm}.json'))['x'], float)
        tb = [(r['stem'], r['name']) for r in rep[arm]['per_traj']['fit-osc-v2.1']]
        home = [(i['stem'], i['name']) for i in items(arm)['test']]  # pass 3, home/fwd/side
        for setname, its in (("task", tb), ("home_p3", home)):
            for v, var in VARIANTS.items():
                rs = pool.map(job, [(arm, s, n, x, var) for s, n in its], chunksize=1)
                out[(arm, setname, v)] = rs
                def med(f):
                    sel = [r for r in rs if f(r['name'])]
                    return "n=%2d %5.2f/%5.1f/%5.1f" % (len(sel), *[np.median([r[k] for r in sel]) for k in ("p_mm", "r_mrad", "q_mrad")])
                tap = lambda n: "taper2" in n
                slow = lambda n: "taper2" not in n
                print(f"{arm:5s} {setname:8s} {v:11s} slow {med(slow)}   taper2 {med(tap)}", flush=True)
    json.dump({"|".join(k): v for k, v in out.items()}, open('reports/bias_ab.json', 'w'), default=float)
