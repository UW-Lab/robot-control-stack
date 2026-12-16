# FR3 duo: OSC policy deployment on RCS

Dec 16, 2026 · @daphc · RCS fork `controller-matching` (`b42b2748` nullspace, `9af7c319` sysid YAML, `835be456` calibration and §9 tools) · companion to `osc_sysid_plan.md`

Status 2026-12-16, late: most rig-side prerequisites are done on the robot (`osc_sysid_plan.md` §9). Changes from that work are marked **[§9]**.

| Prerequisite | State |
|---|---|
| TCP | **Done.** CAD closed fingertip ends, 173.3 mm from the flange, confirmed by ruler |
| Base-to-base + table | **Done.** Right base 18 mm / 1.4° off the CAD mount; applied in `duo_config.CALIBRATED_ROBOT_TO_SHARED_BASE` (sim and real env). Table at world z ≈ 56 mm, ~1° tilt, in `reports/calib.json` |
| Gripper | **Done, both arms.** Real: 56–121 ms dead time, ~100 mm/s, widths on target. Sim fixed to match (`sim_gripper.py`) |
| Sysid model | **fit-osc-v2.1 exported** (`sysid/fr3_duo_osc_fit-osc-v2.1.yaml`); pass-3 taper2 right 1.00 mm / 7.5 / 13.5 mrad, left 0.91 / 4.7 / 11.5 |
| Task bases | **Recorded:** `low_center`, `low_twist` (right recorded, left mirrored). Suite pass pending (unblocked) |
| Both arms under OSC | Sim-checked (9/11 runs pass); real run pending |
| Cameras | Pending: needs the camera list/serials and the camera extensions |

Revision of the Dec 16 draft ("FR3 duo deployment plan on RCS") against what the sysid actually identified on this rig: an angled duo mount, Desk mounting and payload, friction and stiction on some joints, osc-20hz-v2, and flange control. Changes from the draft are marked **[changed]**.

## Summary

Deploy on RCS's FrankaDuoEnv, through our `LabFrankaDuoEnv`, in `ControlMode.CARTESIAN_TQuat` with async control. RCS's own 1 kHz `osc()` then runs on each arm, under the configuration the sysid was identified with: **osc-20hz-v3 at 20 Hz, controlling the flange** **[changed]** (v3 = v2's gains with the nullspace target at each episode's start posture **[§9]**).

One thin layer goes on top: an action adapter. It owns the clock, converts the policy's TCP poses to flange poses, clips, runs the safety checks, and logs in a format the sysid tools can replay. Only the action source changes between stages: log replay, precomputed chunks, live policy.

No new RCS change is needed. The per-arm nullspace posture and its gain/damping are already in the fork (`b42b2748`). **[changed]**

Goals:
- Run a policy closed loop on both FR3s under `osc()` in the configuration that `fit-osc-v2.1` describes (`sysid/fr3_duo_osc_fit-osc-v2.1.yaml`).
- Make each stage swap only the action source, never the control path.
- Log every stage so that it replays in the MuJoCo twin with the existing tools (`fit_osc`, `repeat_compare`). Real-vs-sim residuals from deployment then feed the sysid directly.

Scope:
- Hardware: FR3 duo on the angled duo mount, Robotiq 2F-85 and D405 mount on each wrist.
- Software: RCS fork `controller-matching`, deploy code in `examples/fr3/duo/deploy/` **[changed]**.
- Actions: end-effector poses (translation + quaternion) in the shared duo frame.

Sim side **[§9]**: this plan uses the MuJoCo OSC twin in `matching/` (Python, fitted plant) as the reference sim for every real-vs-sim exit. Its scene now uses the calibrated right-arm mount; with `make_sim_env(realistic_gripper=True)` + `sim_gripper.GripperShaperWrapper` its gripper matches the real one. The Isaac scene needs the same three things: the right-arm mount pose, the gripper model (delay, rate limit, width map) and the table. The RCS sim backend for Isaac, with the same OSC, is developed in parallel (`osc_sysid_plan.md` §7). When it lands it replaces or joins the twin in those comparisons, and nothing in the adapter or the stages changes. RCS's own MuJoCo `SimRobot` still has no OSC (Cartesian mode = IK), so it is not used here.

## The configuration the sysid holds for

Everything below is what `fit-osc-v2.x` was identified and validated under: three full passes per arm, with pass 3 held out. Deviating from any row means running outside the model. It is pinned in one place (see "One OSC config"), checked at connect, and written into every episode.

| Setting | Value | Why it matters / where it comes from |
|---|---|---|
| Controller | `osc()`, `async_control=True`, `CARTESIAN_TQuat` | Sync mode runs libfranka's Cartesian generator, a different closed loop |
| Rate **[changed]** | **20 Hz** `policy_rate` = env step = adapter tick; 500 Hz interpolator | Every sysid log and fit is at 20 Hz. The interpolator's velocity staircase depends on the rate, so 30 Hz is unvalidated. IsaacLab trains at 20 Hz too |
| Control point **[changed]** | **Flange**: `tcp_offset = identity`, Desk F_T_EE = identity | The sysid runner enforces both. A TCP offset changes J and Λ, and with them the closed-loop dynamics. The policy's TCP poses are converted in the adapter |
| Task gains | kp_p 150 per axis, kp_r 250, kd = 2√kp | The closed loop is ≈ 2 Hz; it sets the lag (see tracking error) |
| Nullspace **[changed]** | **q_ns = the joint posture when the OSC starts (each episode)**, **kp 10, kd 2√10 = 6.32** | FrankaDuoEnv sets q_ns = duo home and leaves kp 1 / kd 0 (osc-v1). With v1 the elbow drifts 51 mrad on the multisine; with v2, 17. **[§9]** With q_ns = home, an arm working at the table (up to 1 rad from home) drifts 0.4–0.5 rad per 20–40 s while the TCP holds; with q_ns = start posture, 0.05–0.1 rad (`osc-20hz-v3`). Set `FrankaConfig.nullspace_q` = measured q via `set_config` right before each OSC start (as `RealOSCBackend` does) |
| Internal constants | residual mass [0,0,0,0,0.1,0.5,0.5], deadbands 0.1 mm / 5 mrad, Coriolis on, joint-limit avoidance on | In the twin and the YAML; not exposed in FrankaConfig (fine, they are constants) |
| Torque path | 87 / 12 Nm clamp; effective rate limit 300 Nm/s | Part of the plant model |
| Desk: mounting **[changed]** | right roll 51.2°, pitch −10°, yaw 26.6°; left mirrored (−51.2 / −10 / −26.6) | The control box's gravity compensation uses this. Wrong values bias every hold. **[§9]** The calibrated relative pose of the bases is 1.4° from CAD; that's ≤ 2 % of gravity torque, absorbed by the fitted bias, so Desk stays at CAD |
| Desk: payload **[changed]** | 1.204 kg, CoM (0.0149, 0.0002, 0.0423) m in the flange frame, on **both** arms | Robotiq 0.893 + D405 mount 0.235 + D405 0.076 kg. Not just the 2F-85 |
| Sysid model | `fit-osc-v2.1` | Recorded per episode with the config version `osc-20hz-v3` |

### One OSC config [changed]

Today two places configure the OSC:
- FrankaDuoEnv sets q_ns and the 2F-85 TCP.
- `osc_runner.RealOSCBackend._configure` overrides the gains, the nullspace kp/kd and the TCP, and asserts them.

A deploy env built on the stock FrankaDuoEnv would silently run osc-v1 with a TCP offset. Fix:
- Move the osc-20hz-v3 settings into one function, `osc_config(rcfg, arm)` in `duo_config.py`, used by both the sysid runner and `deploy/env.py`.
- At connect, assert:
  - kp_p, kp_r, nullspace kp/kd, and q_ns == the measured start posture
  - `tcp_offset == identity` and Desk F_T_EE == identity
  - policy_rate == 20
  - the Desk mounting and payload read back over the Desk API (read-only)
- Refuse to start on a mismatch.

## What RCS already gives us

| Piece | Where | Note for this rig |
|---|---|---|
| OSC `osc()` | `extensions/rcs_fr3/src/hw/Franka.cpp` | As identified. Nullspace now configurable (`FrankaConfig.nullspace_q/kp/kd`, fork) |
| Pose interpolator | `include/rcs/LinearPoseTrajInterpolator.h` | Linear + slerp over 1/policy_rate from the previous goal, then hold. A late target stops the arm at the last goal. The twin copies it (`osc.PoseInterp`) |
| Start ramp | `blocking_move_on_start`, 0.1 m/s / 0.5 rad/s | On for every stage. Not part of the sysid; exclude it from comparisons |
| Dual-arm env | `rcs_fr3/configs.py` FrankaDuoEnv, `MultiRobotWrapper` | Use `LabFrankaDuoEnv` (`duo_config.py`): left 192.168.1.12, right 192.168.1.11, gripper serials DAA5HEDG / DAANTHLK, `ignore_realtime` **[changed]** |
| Shared frame | `robot_to_shared_base_frame`, `FR3_DUOMOUNT_*` | **[§9]** Calibrated: the right base is 18 mm / 1.4° off `FR3_DUOMOUNT_RIGHT_ROBOT` (left kept at CAD). `LabFrankaDuoEnv.config()` applies the calibrated pose; accuracy ~5 mm (fingertip touch) |
| Step clipping | `LimitedAbsoluteAction` | Second clip behind the adapter |
| Error recovery | `FR3HW.step` → `automatic_error_recovery()` | The adapter ends the episode and waits for the operator. Re-home with `matching/home_arm.py`, **never `rcs_fr3 home`** (single-arm home) **[changed]** |
| Recording | `StorageWrapper` (parquet) | Logs the action *before* the wrappers: not enough to replay (see logging) |
| `RobotState.time` | fork (`b42b2748`) | Robot-side timestamp per step, used for timing and replay |
| Inference loop | `examples/inference/franka.py` | Reference only. Ships in JOINTS mode, blocking, no timeout |
| MuJoCo OSC twin **[changed]** | `examples/fr3/duo/matching/osc.py`, `osc_runner.py`, `export_sysid.load_sysid()` | Torque-level port of the same law, interpolator, nullspace and constants, plus the fitted plant: stick-slip friction, armature, damping, bias, 300 Nm/s rate. Stages 1–2 compare against it now |

The draft's sim caveat ("RCS's MuJoCo has no OSC") is outdated for MuJoCo. It still holds for **IsaacLab**: the OSC port there plus a MuJoCo↔Isaac sim-to-sim check (`osc_sysid_plan.md` §4) is a prerequisite before an Isaac-trained policy reaches stage 2.

## Architecture: the action adapter

Every stage runs the same loop:
1. A source hands per-arm TCP pose targets to the adapter.
2. The adapter converts them to flange poses, clips and checks them, and owns the 20 Hz clock.
3. RCS does the rest.

```
examples/fr3/duo/deploy/
  sources.py     # ActionSource: LogReplaySource, ChunkSource, PolicySource
  adapter.py     # ActionAdapter: 20 Hz clock, TCP->flange, resampling, clipping, watchdog
  safety.py      # workspace box (shared frame), inter-arm distance, joint margin, joint speed, tracking envelope
  env.py         # make_env(): LabFrankaDuoEnv + osc_config(), CARTESIAN_TQuat, asserts
  logging.py     # StorageWrapper settings + replay npz (osc_suite format)
  run.py         # --stage replay|chunk|policy --arms left|right|both
```

It lives in the fork next to `matching/`, so deploy and sysid share `duo_config.py`, `config.py` (OSC config, q_home), the frames and the twin. **[changed]**

```python
@dataclass
class ArmTarget:
    tquat: np.ndarray                 # (7,) xyz [m] + quat xyzw, policy TCP pose, SHARED frame
    gripper: float                    # 0 closed, 1 open
    t_plan: float                     # time the target was planned for [s]

class ActionSource(Protocol):
    def reset(self, obs: dict) -> None: ...
    def next(self, obs: dict, t: float) -> dict[str, ArmTarget] | None: ...
```

Use one frame convention: policies emit **shared-frame** TCP poses. **[changed]** Each robot's base is tilted by about 51°, so base-frame actions, and base-frame workspace boxes, are not comparable between the arms. The adapter converts each target to that robot's base frame and flange: `T_base_flange = T_base_shared · T_shared_tcp · T_tcp_flange`, with the **calibrated** TCP and base-to-base transform **[§9]** (`duo_config.CALIBRATED_ROBOT_TO_SHARED_BASE`, `calib.py` / `reports/calib.json`), not the RCS defaults (`GRIPPER_TCP_OFFSETS` 149.3 mm, CAD `FR3_DUOMOUNT_RIGHT_ROBOT`). The env then runs with identity frame transforms.

TCP **[§9]**: measured candidates on the gripper axis, from the flange: closed fingertip ends **173.3 mm** (CAD, ruler-confirmed), pad centre **154.6 mm** (where a grasped object sits). RCS's default 149.3 mm matches neither. The pads also move along the axis as the gripper opens (the driver's finger-link geometry gives ~14 mm). Pick one fixed point for the policy (pad centre is the usual grasp TCP) and use it in training, sim, the dataset and the adapter. A policy trained with an opening-dependent TCP needs the same function here.

```python
@dataclass
class AdapterConfig:
    rate_hz: float = 20.0                    # [changed] = policy_rate, the sysid rate
    max_lin_vel: float = 0.30                # m/s TCP; validated <= 0.5 commanded (~0.4 actual)
    max_ang_vel: float = np.deg2rad(90)      # rad/s; validated <= 106 deg/s commanded
    max_lin_acc: float = 1.0                 # m/s^2; check against the taper2 envelope (TODO)
    max_ang_acc: float = np.deg2rad(360)
    max_dq_ratio: float = 0.6                # [new] |dq|/dq_max per joint; J2 is binding (0.57 at 0.4 m/s)
    stale_after_s: float = 0.10              # 2 ticks: hold
    abort_after_s: float = 0.50
    track_env: tuple = (0.02, 0.12)          # [changed] pos err < a + b*|v_cmd| [m, s]; fit from logs (TODO)
    track_env_rot: tuple = (0.05, 0.12)      # [changed] rot err < a + b*|w_cmd| [rad, s]
    joint_limit_margin: float = 0.15         # rad, abort before OSC's 0.1 rad cutoff
    q_drift_max: float = 0.3                 # [new] rad, nullspace drift from the episode start
```

What the adapter does per tick, in order:
1. Read the obs and the robot time (`RobotState.time`) for both arms.
2. Ask the source for a target. If it is late, hold the last sent pose; after `abort_after_s`, abort.
3. Resample chunk poses to the tick time (linear + slerp). Fix the quaternion hemisphere against the last target.
4. Clip linear and angular velocity and acceleration against the last sent target.
5. Convert shared-frame TCP → base-frame flange.
6. Run the safety checks:
   - workspace box per arm in the shared frame
   - minimum link distance between the arms (FK on measured q)
   - joint margin, joint-speed ratio, nullspace drift
   - the tracking envelope (below)
7. `env.step()` both arms. Log the per-arm send time and the exact flange target sent.

### Tracking error: abort on an envelope, judge on real vs sim [changed]

With Kp 150 the closed loop is about 2 Hz, so a large lag is how this controller behaves, not a fault. Measured today against the commanded 20 Hz target, which runs about 50 ms ahead by construction:

| Run | Commanded | Peak / RMS position error | Peak / RMS rotation error |
|---|---|---|---|
| taper2 r1 (both arms, all bases) | 0.50 m/s, 106°/s | 75–78 / 45–47 mm | 17–20 / 9.5–9.7° |
| slow suite steps_l | 0.6 m/s step peaks | 34–36 / 7–8 mm | 2–2.8 / 1.2–1.7° |

The draft's 3 cm / 10° abort would fire on ordinary motion, and its stage 1 exit (5 mm / 2° RMS) can't be met. Instead:
- **Abort** when the error exceeds a speed-dependent envelope, `|e_p| > a + b·|v_cmd|`, measured against the target 1–2 ticks back. Fit a and b on the suite and taper2 logs with margin (TODO, a short script on the existing logs).
- **Judge** tracking by **real vs sim** on the same target stream, which is what the sysid predicts. Today's real-vs-sim values: about 1 mm / 5–6 mrad on the slow suite and 1–1.2 mm / 5–8 mrad on taper2 (fit-osc-v2).

### Logging that the sysid tools can replay [changed]

The replays (`fit_osc.score`, `repeat_compare`) need, per OSC segment:
- the measured q at the segment start
- the exact pose that reached `osc()` each tick, i.e. **after** the adapter and the RCS clips (not the policy action)
- the measured flange pose and q
- `RobotState.time` and `control_command_success_rate`

Beyond the policy-level StorageWrapper (stage tag in `info`), `logging.py` also writes our `osc_suite` npz/meta format, carrying `osc_config_version` and the sysid model version. Deployment data then drop straight into `repeat_compare.py` and the next fit.

## Rig-specific risks and how the plan handles them

1. **Communication reflexes** **[new, highest risk]**.
   - Evidence: three `communication_constraints_violation` aborts so far, each with load on this PC (a CPU-heavy fit, ZED_Diagnostic at 85 %, Chrome and VS Code).
   - Context: the kernel is non-RT (`ignore_realtime = True`). Both arms share `enp6s0`, which shows 359k RX drops.
   - Deployment adds cameras, GPU inference and image logging.
   - Mitigations:
     - a PREEMPT_RT kernel, or at least the `rt_setup/` limits, robot processes from a fresh `sudo -iu xxl` login, pinned cores, and NIC IRQ affinity and ring buffers on `enp6s0`
     - inference on a separate GPU machine if possible
     - no browsers, IDEs or ZED tools on the control PC during runs
   - Gate: stage 0 runs its hold **under the full deployment load**.
2. **Angled mount and gravity** **[new]**.
   - libfranka's client-side `Model::gravity()` and `O_ddP_O` assume an upright base, so they are wrong here. Nothing in deploy may compute gravity torques client-side.
   - The robot-side compensation relies on the Desk mounting and payload rows above. The left arm's Desk mounting and payload must be confirmed: the notes only record the right arm.
3. **Joint speed, not just TCP speed** **[new]**. On the tilted mount, J2 saturates first: 0.57 of its max speed at 0.4 m/s at the home and side bases. Hence the dq ratio and q drift checks.
4. **Wrist stiction and deadband** **[new]**.
   - Right J5 holds up to about 1.1 Nm static (fit-osc-v1), and the rotation deadband is 5 mrad. Small wrist corrections therefore lag and show 5–10 mrad of hysteresis. The side-base hold sits about 7 mrad off in rotation.
   - Set the hold thresholds per base from the hold data, not 0.5° flat.
   - In IsaacLab, PhysX has no stick-slip friction: train with a custom friction actuator or randomized wrist friction, or the policy expects a smooth wrist.
5. **Gripper timing** **[§9]**. Real: 56–121 ms before the fingers move, then ~100 mm/s (left ~5 % slower than right). A full close takes ~0.9 s = 18 policy ticks; a 30–40 mm object is contacted ~11 ticks after the command. RCS's stock sim gripper is ~3× faster on full strokes and misses widths; `sim_gripper.py` fixes it (sim-only). Training should randomize speed (~95–110 mm/s) and delay (1–2 ticks). Observation mismatch to settle: RCS's real binary gripper wrapper reports the **last command** as the gripper observation, while the continuous sim reports the **measured width**. Use the same signal in training and deployment.
6. **Grasped objects** change the flange payload. That is outside the Desk load and the sysid: expect sag or a rotation offset with heavy objects.
7. **Validated envelope.** The model is validated up to 0.5 m/s and 106°/s commanded, with content up to 1.5 Hz, at the home, fwd and side bases. Beyond that is extrapolation; the adapter limits stay inside it.

## Staged rollout

Each stage is gated on the previous one. Thresholds are starting values, to be set from the first runs.

### Stage 0: bring-up (about a day) **[§9]**
- **Calibration** (`osc_sysid_plan.md` §9.1; the arm floats under FCI zero-torque, moved by hand):
  - **Done:** TCP = CAD closed fingertip ends, ruler-confirmed. The pivot fit was dropped: a hand-held pointer in a parallel gripper gave 4–10 mm residuals.
  - **Done:** base-to-base from 7 shared touch points (residual 4.8 mm rms, limited by the fingertip edge); cross-checked by the two arms' table points agreeing to 1.2 mm. The right base is 18 mm / 1.4° off CAD; the sim scene and `LabFrankaDuoEnv` now use the calibrated pose.
  - **Done:** table plane, now in every sim clearance check.
  - cameras (`calib_cam.py`; needs `rcs_realsense` / `rcs_zed` installed): wrist hand-eye per arm, then scene cameras via the board. Exit: board spread < 2 mm / 0.5° across views; compared with the sim cameras.
  - The table plane also defines the workspace boxes.
- **Gripper timing** (§9.2): **done**, both arms; sim gripper fixed (`sim_gripper.py`, within ~30 ms of real per move).
- **Both arms under OSC** (§9.3, `osc_dual.py run --backend real`, ~6 min, after the load test). Sim check with the calibrated mount: 9/11 runs pass; the two fwd taper2 runs are dropped (grippers within 6.2 cm). Exit: dual-vs-single within the single-arm scatter, the holding arm's peak deviation during the other arm's taper2 small (< 1 mm / 2 mrad as a starting gate), no reflex. Without this, stage 3b has no evidence that the single-arm model holds bimanually.
- `deploy/env.py` connects, and every assert in the config table passes, including the Desk mounting and payload on both arms. **[changed]**
- Load test: a 60 s hold per arm, then both, at 20 Hz, **with cameras, inference process and logging running**. Log `control_command_success_rate`, the step period and the NIC drop counter. **[changed]**
- Small steps per arm (±2 cm, ±5°) through the deploy path. Replay them in the MuJoCo twin: real vs sim must match the suite (about 1 mm / 5 mrad). This checks that the deploy path equals the sysid path.
- Exit:
  - step period 50 ms ± 2 ms at p99, no reflex errors under load
  - hold within each base's known offset (about 2 mm, rotation per base)
  - real vs sim at the suite's level

### Stage 1: open-loop replay of task-like trajectories
- Source: LogReplaySource on teleop or task-like TCP paths. The sysid excitation trajectories are already covered by the three suite passes, so this stage is for task-like motion only. **[changed]**
- First the held-out suite pass at the recorded task bases (§9.4): `low_center` (fingertips ~8 cm above the table, pointing down) and `low_twist` (~11 cm, tilted 35°, twisted 67°), right recorded and left mirrored, via `osc_suite.py --bases low_center low_twist`. That's the model check where the policy actually works, scored with the existing replays.
- One arm at time scale 0.5, then 1.0, then both arms.
- Exit: inside the tracking envelope, no dq ratio or joint margin events, and **real vs MuJoCo twin** within about 1.5× the suite residuals. **[changed]** Residuals go to the next sysid refit.

### Stage 2: open-loop policy actions
- Source: ChunkSource, precomputed on recorded observations.
- Tests the action space (absolute vs delta, quaternion order and sign), the shared frame, the TCP→flange conversion, gripper mapping, chunk timing and resampling at 20 Hz.
- Free space first. Compare against the MuJoCo twin. Once the Isaac port passes sim-to-sim, also compare against Isaac on the same chunks.
- Exit: no velocity, dq ratio or joint margin events; TCP and joint paths match the twin; gripper events at the expected steps.

### Stage 3a: closed loop, one arm
- Source: PolicySource; inference in a worker thread or on a remote GPU, never blocking the 20 Hz tick.
- The other arm holds under `osc()`.
- Exit: 10 consecutive episodes with no watchdog abort and no reflex; inference latency p99 below `stale_after_s` (100 ms).

### Stage 3b: closed loop, both arms
- The nullspace change is already in place. **[changed]** Turn on the inter-arm distance check and both workspace boxes.
- The inter-arm minimum starts at 10 cm **[§9]**. The scene now uses the calibrated mount (±5 mm), and the arms are closer than CAD said: the fwd-base taper2 brings the grippers within 6.2 cm (7.8 cm with CAD). Fast motion with both arms forward is where this check fires first.
- Separate table halves first, then shared space.
- Exit: 10 consecutive bimanual episodes with no safety stop; per-arm send skew below one tick. Each arm interpolates from receipt, so a few ms of skew is harmless.

## Safety layers, outermost first

1. Franka reflexes and collision thresholds (`set_default_robot_behavior`, `allow_high_collision=False`).
2. `osc()`: torque rate and torque limits, nullspace joint-limit avoidance, torque cutoff within 0.1 rad of a limit.
3. `LimitedAbsoluteAction`: per-step clip at 20 Hz, about 1.5 cm and 4.5° per step (0.3 m/s, 90°/s). **[changed]** The draft's 1 cm / 3° was sized for 30 Hz.
4. Adapter: velocity and acceleration clip, dq ratio, joint margin, q drift, workspace box (shared frame), inter-arm distance, tracking envelope, stale-source hold.
5. Operator: e-stop in hand for every run, keyboard stop. After any reflex or auto-recovery: end the episode, `recover_arm.py` if needed, `home_arm.py`, operator restart.

OSC has no joint-space target, so near singularities or joint limits the joints can wander while the TCP tracks fine. Watch the joints in every stage.

## RCS changes

- Done in the fork: `FrankaConfig.nullspace_q/kp/kd` (`b42b2748`); `RobotState.time`. An upstream PR is optional.
- To do here: `osc_config()` shared by the sysid runner and deploy (see "One OSC config"). This is in our code, not RCS.
- Optional: expose the deadbands and residual mass in FrankaConfig. They are constants in both the real controller and the twin, so not blocking.

## Later options

- 1 kHz logging of tau, q and the OSC error from the controller thread would sharpen deployment residuals. RCS does not log at that rate.
- Joint-space deployment (jsc) stays a fallback, with its own sysid (`fr3_real2sim_controller_matching.md`).
- An RCS sim backend for Isaac (`osc_sysid_plan.md` §7) would let the deploy code itself run against Isaac.

## Open questions

- [ ] Policy action space: absolute or delta TCP pose, and which rotation representation? The adapter assumes absolute shared-frame poses; deltas are integrated in the source.
- [ ] Policy chunk size and native rate. If not 20 Hz, the ChunkSource resamples, but training at 20 Hz avoids that.
- [ ] Inference on this PC or on a separate GPU box? Given the reflex history, prefer a separate box.
- [ ] Left arm Desk mounting (−51.2 / −10 / −26.6) and payload: confirm they are set. (The left arm floated without sag during calibration, so they're at least close.)
- [ ] PREEMPT_RT kernel on this PC, or accept the `rt_setup/` mitigation plus a load-test gate?
- [ ] Tracking envelope a, b and acceleration limits: fit from the suite and taper2 logs (a short script).
- [ ] **[§9]** Which cameras does the policy observe (wrist D405s, head ZED, others), with serials? Needed to install the camera extensions and run `calib_cam.py`.
- [ ] **[§9]** TCP for the policy: pad centre (154.6 mm, proposed) or fingertip ends (173.3 mm), fixed or opening-dependent?
- [ ] **[§9]** Gripper action: binary (RCS default, 50 N / 100 mm/s) or continuous width? The sim gripper fix handles both (a binary policy's 0/1 is shaped the same way).
- [ ] **[§9]** Gripper observation: last command (RCS real binary wrapper) or measured width (sim continuous)? Must match between training and deployment.
- [ ] **[§9]** Sim object grasp with the stiffer finger servo (kp 1000): grip stability and contact timing vs the real 0.51–0.61 s are unchecked.
