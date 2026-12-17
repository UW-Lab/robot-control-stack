"""Set up an agent run workspace from a capture: inputs (head view masked beyond the desk), ./check, TASK.md.

The head camera sees the room and people behind the desk. Before the images go to an external agent, every
head pixel whose surface is > 15 cm above or > 5 cm below the touched desk plane (or not connected to the
desk region) is greyed out and its depth zeroed; head_mask.png records it.

    python make_run.py inputs/<stamp> runs/<name> [--no-head]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECK = """#!/usr/bin/env bash
# Validate a props MJCF against the real observation: ./check props.xml  (report + renders in check_out/)
here="$(cd "$(dirname "$0")" && pwd)"
MUJOCO_GL=egl exec /home/xxl/miniforge3/envs/rcs/bin/python /home/xxl/rcs_duo/real2sim/check.py "${1:-$here/props.xml}" \\
  --inputs "$here/inputs" --out "$here/check_out" "${@:2}" 2> >(grep -v "impratio\\|Attach conflict\\|spec.compile" >&2)
"""


def head_mask(inputs: Path, meta: dict, above: float = 0.15, below: float = 0.05) -> np.ndarray:
    import cv2
    import check
    import depth_calib

    cm = meta["cameras"]["head"]
    raw = depth_calib.load_depth(inputs / cm["depth"])
    h = check._heights(depth_calib.apply(raw, cm), cm, meta["table_plane"])
    keep = ((raw > 0) & (h < above) & (h > -below)).astype(np.uint8)
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))  # fill holes on the desk
    n, lab, st, _ = cv2.connectedComponentsWithStats(keep)
    keep = lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])  # the desk region only
    return cv2.dilate((~keep).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)


def main():
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--no-head", action="store_true", help="wrist views only")
    a = ap.parse_args()
    out = a.run / "inputs"
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((a.inputs / "meta.json").read_text())
    for cam in ("left_wrist", "right_wrist"):
        for f in (f"{cam}.png", f"{cam}_depth_mm.png"):
            shutil.copy(a.inputs / f, out / f)
    head = meta["cameras"]["head"]
    if not a.no_head and head.get("image"):
        mask = head_mask(a.inputs, meta)
        img = np.asarray(Image.open(a.inputs / head["image"]).convert("RGB")).copy()
        img[mask] = 128
        Image.fromarray(img).save(out / "head.png")
        d = np.asarray(Image.open(a.inputs / head["depth"])).copy()
        d[mask] = 0
        Image.fromarray(d).save(out / "head_depth_mm.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / "head_mask.png")
        head["privacy_mask"] = "head_mask.png: grey / depth 0 where the surface is beyond the desk (room, people)"
        print(f"head masked: {mask.mean():.1%} of the image")
    else:
        for k in ("image", "depth"):
            head.pop(k, None)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (a.run / "check").write_text(CHECK)
    (a.run / "check").chmod(0o755)
    shutil.copy(HERE / "TASK_TEMPLATE.md", a.run / "TASK.md")
    print(f"-> {a.run}")


if __name__ == "__main__":
    main()
