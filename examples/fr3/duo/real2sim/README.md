# real2sim: scene building for the FR3 duo

The robot side of the scene is fixed by RCS (calibrated arm bases, matched joint dynamics, ZED Mini head
camera, D405 wrist cameras with the hand-eye calibration from `matching/calib_cam.py`). An agent (astra = Codex,
`gpt-6.3-astra`) writes only the **props MJCF**: desk, objects, everything else. It goes into RCS through
`SimEnvCreatorConfig.world_frame_objects`, so the result is a normal RCS gym env (`scene.make_env`).

| file | what |
|---|---|
| `scene.py` | compose RCS duo + props: `build()` (MjModel/MjData at q, real intrinsics, gripper closure), `make_env()` (RCS gym env) |
| `capture.py` | freeze one real observation: D405 RGB + depth (undistorted), ZED Mini (if available), q (readOnce), extrinsics, table plane. Nothing moves. |
| `zed_grab.py` | ZED Mini grab; runs under `/usr/bin/python3` (has pyzed) |
| `calib_head.py` | head (ZED Mini) extrinsics from one capture: board via both calibrated wrist cameras, snapped to the touched desk plane, joint fit with the ZED desk depth -> `head_calib.json` (applied by `scene.build`; `capture.py --refresh <dir>` updates an old capture) |
| `pick_sim.py` | scripted top-down sim pick of a props cube (no robot) and a one-at-a-time physics-parameter sweep (`--sweep`): success, push while closing, slip, tilt |
| `stack_sim.py` | scripted sim stack (pick one props cube, place it on another) rendered to mp4 (head + side view): waypoint plan checked for >= 5 cm clearance to the other arm, placement metrics, plan for `stack_real.py` |
| `plan_check.py` | clearance of one arm's joint-space paths to the other arm (at its actual q) and the mount; used by `stack_sim.py` |
| `stack_real.py` | **moves the arm**: replays a `stack_sim.py` plan (`plan_ok` only) on the real arm with libfranka joint motion at speed <= 0.2; checks both arms' q first, reach after every move, the grasp; `--dry-run` reads q only |
| `nudge_catch_sim.py` | scripted two-arm sim task (no robot): the right arm nudges a ball across the desk; the left arm waits at a ready pose, reacts to the head camera only (`ball_tracker.py`, simulated ZED rate/latency/noise), drops its fingers in front of the rolling ball, then picks it; libfranka-like joint profiles, both arms moving at once, reaction moves gated on clearance and joint margin; mp4 + `--sweep` over ball/pad physics, push/reaction speed, camera noise/latency |
| `ball_tracker.py` | ball of known radius from a head depth image (sim render or ZED): height band above the desk plane, robot removed with a render of the robot twin, largest blob, fixed-radius sphere fit; `RollEstimator` for motion onset, velocity, roll prediction |
| `zed_gravity.py` | ZED Mini IMU accelerometer at rest (system python3 + pyzed): gravity direction in the camera frame, to compare with the desk normal and the world frame |
| `gripper_latency.py` | Robotiq 2F-85 command latency and closing profile over Modbus (gripper only, arms untouched) |
| `task_scene.py` | Shared task scene: `build` (props + physics variants), `RobotiqProfile` (the real gripper's measured timing in front of the sim servo) |
| `policy_env.py` | Code-as-policy harness: a `Policy` module drives both arms at 20 Hz through the fitted OSC from head-camera frames (latency, noise); safety aborts; task graders (`nudge_catch`) |
| `isaac_check.py` | The check.py view metrics in Isaac Sim (e2erl's duo, Isaac Lab 3 + Newton + RTX): props MJCF -> USD, calibrated right base, captured q, real cameras; flange poses checked against RCS |
| `physics_compare.py` | Ball roll / drop physics through the same props in MuJoCo and Isaac (Newton), with world vs desk-normal gravity |
| `grasp_compare.py` | Fingers-down baseball grasp, lift and shake on the same joint plan in MuJoCo (RCS / e2erl pads) and Isaac (e2erl gripper, both pad settings, RCS or e2erl arm gains): placement, close timing, slip, hold |
| `isaac_gripper.py` | The real Robotiq timing (dead time + speed / accel ramp, as task_scene.RobotiqProfile) on e2erl's Isaac gripper: driver angle -> pad gap table (`isaac_gripper_table.json`), velocity feed-forward fitted to the measured traces (pad-gap RMS 1.4 / 1.6 mm close / open) |
| `isaac_policy_env.py` | The code-as-policy harness on Isaac (e2erl's duo, Newton, RTX head camera): same Policy API / obs / aborts / graders as policy_env (a MuJoCo mirror of the Isaac state runs its contact and abort code), e2erl's OSC with RCS goal interpolation, Robotiq-timed gripper, per-variant props USD; `eval_policy.py --backend isaac` |
| `eval_policy.py` | Held-out evaluation of a code-as-policy policy over seeds and physics / camera variants (parallel) |
| `make_run.py` | set up `runs/<name>/` from a capture: inputs (head view masked beyond the desk), `./check`, `TASK.md` from `TASK_TEMPLATE.md` |
| `depth_calib.py` | per-camera depth scale + tilt fitted to the fingertip-touched desk plane, stored in meta.json (capture.py runs it) |
| `check.py` | score a props MJCF against a capture: load (MuJoCo + RCS env), interpenetration, settle drift; per camera, depth agreement after correction and real objects missing from the sim (raised-above-desk blobs); per object, depth error pooled over the cameras |
| `inputs/<stamp>/` | captures |
| `runs/<name>/` | agent workspaces: `TASK.md`, `inputs/` copy, `./check`, the agent's `props.xml` / `NOTES.md`, its event log |

    source ~/miniforge3/bin/activate rcs
    python capture.py --gripper 1 0                      # left closed, right open (by eye; Robotiq not read)
    python check.py runs/<name>/props.xml --inputs inputs/<stamp>
    python scene.py runs/<name>/props.xml                # viewer

    # an agent run (prompt BEFORE -i: -i is variadic)
    cd runs/<name> && codex exec "Read TASK.md ..." -C "$PWD" -s workspace-write --skip-git-repo-check \
        --json -o final_message.md -i inputs/left_wrist.png inputs/right_wrist.png < /dev/null > astra_events.jsonl

Depth: D405 at ~0.6 m over the desk reads 1.1-2.8 % long (corrected) and jitters ~13 mm per frame, and single
frames make up depth on surfaces with no texture (a plain cube top read 7 cm too far). capture.py uses the default preset,
a 30-frame median, and invalidates pixels valid in < 80 % of the frames or with std > 25 mm: ~70 % coverage,
desk MAD ~3-4 mm. Top faces with no texture stay invalid, so a missing plain object can go undetected; its
per-object depth error still counts where its edges are visible. Each pipeline session saves and restores the
depth sensor's options. If a D405 stops delivering frames ("Frame didn't arrive"), hardware_reset() it.

Head camera: ZED Mini serial 17392595 (if it shows only its HID interface 2b03:f681, reseat/flip the USB-C cable).
Its depth is far better than the D405s' (desk MAD ~1 mm vs 3-4 mm; the D405s misread plain cube faces by 1-3 cm),
so trust the head where it sees an object. The head view shows the room and people behind the desk: mask it
(beyond the desk plane, see runs/astra-zeroshot-v3/inputs/head_mask.png) before giving it to an external agent.
Head calibration is ~+-5 mm / 0.5 deg (the two wrist hand-eyes disagree ~10 mm in plane).

Known gaps: gripper closure is set by eye. make_env() keeps RCS's CAD camera poses (build() applies the calibrations).
