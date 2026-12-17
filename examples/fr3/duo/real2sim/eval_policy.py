"""Held-out evaluation of a code-as-policy policy (policy_env.py) over seeds and physics / camera variants.

    python eval_policy.py <policy.py> runs/<run>/props.xml --inputs runs/<run>/inputs --out eval.json [-j 6]
        [--backend isaac]   # isaac_policy_env.py, one e2erl-python process per episode (use -j 1: ~20 GB each)

Each variant changes one thing from nominal (rolling resistance 0.0005 m, camera noise 4 mm, latency 70 ms);
the seeds (camera noise draws) are not the ones given to the policy's author. Episodes run in parallel
processes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2ERL_PY = Path.home() / "miniforge3/envs/e2erl/bin/python"

NOMINAL = {"params": {"mu_roll": 0.0005}, "cam_noise": 0.004, "cam_latency": 0.07}
VARIANTS = (
    [(f"nominal seed {s}", {"seed": s}) for s in (101, 102, 103, 104, 105)]
    + [(f"mu_roll {v}", {"params": {"mu_roll": v}}) for v in (0.0002, 0.001, 0.0015)]
    + [(f"mu_slide {v}", {"params": {"mu_roll": 0.0005, "mu_slide": v}}) for v in (0.5, 1.0)]
    + [("bounce_damping 0.5", {"params": {"mu_roll": 0.0005, "bounce_damping": 0.5}})]
    + [("cam_noise 0.008", {"cam_noise": 0.008}), ("cam_latency 0.12", {"cam_latency": 0.12})]
)


def _one_isaac(policy, props, inputs, kw, video):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "res.json"
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=20G", "-p", "MemorySwapMax=0",
               str(E2ERL_PY), str(HERE / "isaac_policy_env.py"), policy, props, "--inputs", inputs,
               "--params", json.dumps(kw["params"]), "--seed", str(kw["seed"]), "--cam-noise", str(kw["cam_noise"]),
               "--cam-latency", str(kw["cam_latency"]), "--out", str(out)] + (["--video", video] if video else [])
        env = dict(os.environ, PYTHONPATH=str(Path.home() / "e2erl"), OMNI_KIT_ACCEPT_EULA="YES", MUJOCO_GL="egl")
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
        if not out.exists():
            raise RuntimeError(f"isaac episode failed (exit {p.returncode}): {p.stderr[-800:]}")
        return json.loads(out.read_text())


def _one(args):
    policy, props, inputs, name, over, video, backend = args
    kw = {"seed": 100, **NOMINAL, **over}
    try:
        if backend == "isaac":
            res = _one_isaac(policy, props, inputs, kw, video)
            res["variant"] = name
            return res
        import policy_env as E
        res = E.run_episode(policy, props, inputs, params=kw["params"], seed=kw["seed"], cam_noise=kw["cam_noise"],
                            cam_latency=kw["cam_latency"], video=video)
    except Exception as ex:  # harness failure: report, don't count as a policy result
        res = {"harness_error": repr(ex)}
    res["variant"] = name
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", type=Path)
    ap.add_argument("props", type=Path)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--videos", type=Path, help="directory for one video per variant")
    ap.add_argument("--backend", choices=["mujoco", "isaac"], default="mujoco")
    a = ap.parse_args()
    jobs = [(str(a.policy.resolve()), str(a.props.resolve()), str(a.inputs.resolve()), n, o,
             str(a.videos / (n.replace(" ", "_") + ".mp4")) if a.videos else None, a.backend) for n, o in VARIANTS]
    with ProcessPoolExecutor(a.j) as ex:
        res = list(ex.map(_one, jobs))
    keys = ("success", "grasped_while_rolling", "abort", "policy_error", "harness_error")
    for r in res:
        g = r.get("grasp") or {}
        print(f"{r['variant']:22s} success {str(r.get('success')):5s} rolling {str(r.get('grasped_while_rolling')):5s} "
              f"v_grasp {g.get('ball_speed_m_s', float('nan')):.3f} t {g.get('t', float('nan')):5.2f} "
              f"lift {r.get('ball_lift_mm', float('nan')):6.1f} clr {r.get('min_arm_clearance_m', float('nan')):.3f} "
              + " ".join(f"{k}={str(r[k])[:80]}" for k in keys[2:] if r.get(k)))
    n = len(res)
    print(f"\nsuccess {sum(bool(r.get('success')) for r in res)}/{n}, "
          f"rolling catch {sum(bool(r.get('success') and r.get('grasped_while_rolling')) for r in res)}/{n}, "
          f"aborts {sum(bool(r.get('abort')) for r in res)}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
