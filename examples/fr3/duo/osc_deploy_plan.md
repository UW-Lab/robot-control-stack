# FR3 duo: OSC policy deployment through e2erl on RCS

Dec 17, 2026 · @daphc · RCS fork `controller-matching` (sysid, `rcs.sim.franka_osc`), e2erl branch `rcs-osc-deploy` off `rcs-envs` (local, not pushed) · companion to `osc_sysid_plan.md`

**Revision (Dec 17):** the deployment now runs through e2erl's rcs backend (`e2erl/envs/rcs`), with our RCS fork as its submodule. Training, the MuJoCo sim backend and the real robot use one controller interface: the policy outputs a TCP delta, and RCS runs `osc()` on the flange. The earlier stand-alone adapter in `examples/fr3/duo/deploy/` is dropped. Its pieces are now e2erl wrappers. Changes from the Dec 16 version are marked **[e2erl]**.

| Prerequisite | State |
|---|---|
| TCP | **Done.** CAD closed fingertip ends, 173.3 mm from the flange, ruler-confirmed. e2erl's `ee_tip_offset` (0.2806 m from link7 = 173.6 mm from the flange) is the same point |
| Base-to-base + table | **Done.** Right base 18 mm / 1.4° off CAD. Table top plane from both arms, 1.29° tilt. **[e2erl]** Exported to e2erl's frame (`fr3_duo_rig_calibration.json`) |
| Gripper | **Done, both arms.** Real: 56–121 ms dead time, ~100 mm/s. Sim fix in `sim_gripper.py` (our twin only; not yet in e2erl) |
| Sysid model | **fit-osc-v2.2** (`sysid/fr3_duo_osc_fit-osc-v2.2.yaml`): v2.1 + gravity tilt + J1–J4 bias refit. Task-base errors roughly halved vs v2.1, still 2–5× the real-vs-real floor (`osc_sysid_plan.md` §9.4) |
| OSC + plant in a package **[e2erl]** | **Done.** `rcs.sim.franka_osc`: the twin's OSC law, torque path and fitted plant for any MuJoCo scene, plus `SimOSCRobot` / `OSCSimEnv` for the RCS env stack. Matches the twin to ≤ 0.004 mrad on logged trajectories, both arms, under MuJoCo 4.0.1 and 3.12 (`matching/franka_osc_check.py`) |
| e2erl rcs backend, OSC **[e2erl]** | **Runs** (`RCS-TB-Rotate-OSC-v0`). The ZIP's MJCF meshes are rebuilt from the tracked USDs (`restore_fr3_duo_mjcf_assets.py`). Probe: full action moves ~2.5 mm/step (measured-TCP deltas against a ~2 Hz loop); zero action creeps ~0.5–1.3 mm/s |
| Real env **[e2erl]** | **Written, not run** (`e2erl/envs/rcs/task/real_env.py`). Never connected; the first run is stage 0 below |
| Wrist cameras | **Done.** Hand-eye right 2.8 mm / 1.6° spread, left 5.6 mm / 1.1° (left less certain, see §9). Exported with the factory intrinsics |
| Both arms under OSC | Sim-checked; real run pending. Not needed for the left-locked task |

## Summary

The policy is trained in IsaacLab and checked on e2erl's rcs backend (MuJoCo). It is then deployed with e2erl's `RealEnv`. All three share these pieces:

- **Action [e2erl]:** a 6-D TCP delta on the **measured** TCP pose in the arm's base frame. It is xyz [m] plus axis-angle [rad], with the rotation left-multiplied, like e2erl's `RelCartesianOSCAction`. Config: `FrankaOSCActionCfg` (`e2erl/envs/isaac/controller/franka_osc.py`). The wrapper `RelativeTCPOSCWrapper` (`e2erl/envs/rcs/controller/osc.py`) turns it into an absolute **flange** target and hands it to RCS `RobotWrapper(CARTESIAN_TQuat)`. It is the same wrapper in sim and on hardware.
- **Controller:** RCS `osc()` at 20 Hz on the flange (`tcp_offset = identity`), osc-20hz-v3. The sim runs its exact port (`SimOSCRobot`, 1 kHz, fitted plant); the real arm runs the C++ original.
- **One source of truth:** the sysid YAML. `load_sysid(yaml, arm)` gives the sim its plant and OSC config. `apply_osc_config()` configures the real `FrankaConfig` from the same YAML, and `check_real_osc_config()` refuses to run on a mismatch. **[e2erl]**
- **Rate:** 20 Hz everywhere (`sim.dt × decimation = 0.05`; asserted). e2erl's tasks are at 25 Hz today (decimation 4), so OSC tasks need decimation 5.

Goals:
- Run a policy closed loop on the right FR3 (left arm parked) under `osc()` in the configuration that `fit-osc-v2.2` describes. Then both arms.
- Make each stage swap only the action source, never the control path.
- Log every real episode in the format of the sysid replays (`fit_osc`, `repeat_compare`). Real-vs-sim residuals from deployment then feed the next fit.

## The configuration the sysid holds for

Everything below is what `fit-osc-v2.x` was identified and validated under. Deviating from any row means running outside the model. It comes from the YAML and is checked at connect (`check_real_osc_config`) **[e2erl]**.

| Setting | Value | Why it matters / where it comes from |
|---|---|---|
| Controller | `osc()`, `async_control=True`, `CARTESIAN_TQuat` | Sync mode runs libfranka's Cartesian generator, a different closed loop |
| Rate | **20 Hz** `policy_rate` = env step; 500 Hz interpolator | Every sysid log and fit is at 20 Hz |
| Control point | **Flange**: `tcp_offset = identity`, Desk F_T_EE = identity | A TCP offset changes J and Λ. The policy's TCP ↔ flange conversion is in `RelativeTCPOSCWrapper` |
| Task gains | kp_p 150 per axis, kp_r 250, kd = 2√kp | The closed loop is ≈ 2 Hz; it sets the lag |
| Nullspace | **q_ns = the posture at each OSC start**, kp 10, kd 2√10 | `start_real_osc()` sets it from the measured q after the reset move; the sim's `start_osc()` does the same **[e2erl]** |
| Internal constants | residual mass [0,0,0,0,0.1,0.5,0.5], deadbands 0.1 mm / 5 mrad, Coriolis, joint-limit avoidance | In `rcs.sim.franka_osc` and the real controller |
| Torque path | 87 / 12 Nm clamp; rate limit 300 Nm/s | Part of the plant model |
| Desk: mounting | right roll 51.2°, pitch −10°, yaw 26.6°; left mirrored | Stays at CAD. The fitted gravity tilt (§9.4) is a model term, not a Desk change |
| Desk: payload | 1.204 kg, CoM (0.0149, 0.0002, 0.0423) m, on both arms | Robotiq + D405 mount + D405 |
| Sysid model | `fit-osc-v2.2` | YAML path in `FrankaOSCActionCfg.sysid_fp`, written into every real log **[e2erl]** |

## Architecture **[e2erl]**

```
Isaac training        FrankaOSCActionCfg ─> FrankaOSCAction (Isaac term: TODO, Isaac thread)
e2erl rcs sim         RelativeTCPOSCWrapper ─> RobotWrapper(CARTESIAN_TQuat) ─> SimOSCRobot ─> OSCSimEnv (1 kHz, fitted plant)
e2erl RealEnv         RelativeTCPOSCWrapper ─> RealSafetyWrapper ─> RobotWrapper(CARTESIAN_TQuat) ─> rcs_fr3 Franka osc()
```

### RCS fork (`controller-matching`)

| File | What |
|---|---|
| `python/rcs/sim/franka_osc.py` | `FrankaPlant`, `FrankaOSCConfig`, `load_sysid()`; `FrankaOSCArm` (the OSC law, interpolator, torque path, stick-slip friction, bias, gravity tilt, `extra_qfrc` for DR offsets, the joint controller for homing); `SimOSCRobot(SimRobot)`; real-arm helpers `apply_osc_config`, `check_real_osc_config`, `start_real_osc` |
| `python/rcs/envs/sim.py` | `OSCSimEnv`: steps physics 1 ms at a time, the controllers before each step; refreshes kinematics afterwards so observations are current (MuJoCo leaves body poses 1 ms stale after `mj_step`) |
| `examples/fr3/duo/matching/franka_osc_check.py` | twin vs package, directly and through the RCS stack |
| `examples/fr3/duo/matching/export_rig_calibration.py` | rig calibration → e2erl frame (e2erl world = shared frame + (0.0369, 0, 1.1028) m) |

### e2erl (`rcs-osc-deploy`)

| File | What |
|---|---|
| `envs/isaac/controller/franka_osc.py` | `FrankaOSCActionCfg` (joint names, `sysid_fp`, `arm`, scales); the Isaac term is a stub |
| `envs/rcs/controller/osc.py` | `RelativeTCPOSCWrapper` |
| `envs/rcs/task/base_env.py` | OSC branch: loads the YAML, 1 ms timestep, 20 Hz assert, `SimOSCRobot` + `OSCSimEnv` + `CARTESIAN_TQuat`; arm-sysid DR scales the plant (kinetic and static friction together); actuation-offset DR goes to `extra_qfrc` (the plant rewrites `qfrc_applied` every step); PD-gain DR refused on the torque motors; ported to RCS's new `SimCameraConfig` (no `CameraType`) |
| `envs/rcs/robot/base.py`, `fr3_duo.py` | `configure_spec` hook; calibrated `robotright_base`; OSC reset = `start_osc()` at the written state |
| `envs/rcs/scene/fr3_duo.py` | table top on the calibrated plane (tilt + height) at the cfg's table xy; wrist cameras' pose and intrinsics from the hand-eye results |
| `envs/isaac/robot/fr3_duo_rig_calibration.json` | the exported calibration |
| `envs/rcs/task/real_env.py` | `RealEnv` + `RealEnvCfg` + `RealSafetyWrapper` (below) |

### RealEnv

- **Robot:** `LabFrankaDuoEnv`'s config, read from the submodule's `examples/fr3/duo/duo_config.py` (IPs, gripper and camera serials, calibrated mount). `apply_osc_config` sets the FrankaConfig from the YAML. Built with `RCSFR3ConfigEnvCreator`, one arm, `CARTESIAN_TQuat`, `RelativeTo.NONE`, `frequency = policy_rate`, `home_on_reset`.
- **Controllers:** the cfg's own terms (`RelativeTCPOSCWrapper`, `BinaryGripperWrapper`), the same classes as in sim.
- **Reset:** RCS reset + a blocking libfranka move to `q_home` (= e2erl's right default pose). Then `start_real_osc()` stops any controller and sets q_ns = measured q. The first step starts `osc()`.
- **Safety:**
  - `RealSafetyWrapper` sits directly above the RCS stack. It clips the flange target against the **last sent** target (default 1.5 cm / 4.5° per tick = 0.3 m/s, 90°/s; inactive for normal policy steps). It aborts if the TCP target is less than 1 cm above the calibrated table plane. It logs exactly what it sends.
  - After each step, the env aborts on joint margin (0.15 rad before the OSC's limit table), joint-speed ratio > 0.6, or nullspace drift > 0.25 rad: |n(q)·(q − q_start)|, n the flange Jacobian's 1-D nullspace. Measured: real 2 cm moves 0.038, sim full-scale moves 0.081, sim with the nullspace spring off 1.3. Raw joint change is not a drift signal (full-scale moves turn the wrist 0.9 rad); the check is a linearization and reads high when the joints are > 1 rad from the start posture.
  - An abort stops the controller thread (the arm holds), saves the log and raises `SafetyAbort`.
- **Observations:** `agent.joint_pos_arm` and `agent.action` from the robot. Task state (`state.*`, `goal.*`) comes from `task_obs_fn(ee_tip_pos_w, ee_tip_quat_w)`, which deployment must supply (block pose estimation). It is not built yet.
- **Logs:** one npz + meta per episode in the `osc_suite` format: phase, mode, q, dq, τ, `O_T_F`, `T_target` (= the sent flange target), `t_robot`, success rate, action. The meta carries the OSC config and the YAML path. `fit_osc._segment` / `repeat_compare` read them directly.

### Tracking error: judge on real vs sim

With Kp 150 the closed loop is about 2 Hz, so tens of mm of lag during fast motion is how the controller behaves (taper2 at 0.5 m/s: 75–78 mm peak, 45–47 mm RMS against the 20 Hz target). Tracking is judged by **real vs sim** on the same target stream (`T_target` from the real log, replayed through `SimOSCRobot`), which is what the sysid predicts: today about 1 mm / 5–6 mrad on the home suite, 1.3–2.2 mm / 6–12 mrad at the task bases (v2.2). A speed-dependent abort envelope `|e_p| > a + b·|v_cmd|` is still a TODO; the RealEnv does not have it yet.

## Rig-specific risks and how the plan handles them

1. **Communication reflexes** (highest risk). Three `communication_constraints_violation` aborts so far, each with load on this PC. Non-RT kernel; both arms on `enp6s0`. Deployment adds cameras, inference and logging.
   - Mitigations: robot processes from `sudo -iu xxl`, no browsers / IDEs / ZED tools during runs, inference on a separate GPU machine if possible. A PREEMPT_RT kernel is still open.
   - **[e2erl]** The e2erl env pulls in torch and IsaacLab at import (`isaaclab.utils` in the cfgs). That's more memory and threads in the control process than the sysid runner. Set `torch.set_num_threads(1)` and measure in the stage-0 load test.
2. **Angled mount and gravity.** Nothing in deploy computes gravity client-side. Desk mounting and payload stay as identified. The fitted gravity tilt (0.7–1.2°, mirrored on the two arms) is in the sim plant only.
3. **Joint speed, not just TCP speed.** On the tilted mount J2 saturates first; hence the joint-speed-ratio abort.
4. **Wrist stiction and deadband.** In the sim plant (stick-slip); 5–10 mrad wrist hysteresis is expected. **[e2erl]** IsaacLab needs the same friction model or wide wrist-friction randomization.
5. **Gripper timing.** Real 56–121 ms dead time, ~100 mm/s. **[e2erl]** e2erl's rcs sim gripper is RCS's stock tendon servo, which is faster. Port `sim_gripper.py` (width map, servo, command shaper) into the e2erl backend before judging grasp timing.
6. **Grasped objects** change the payload; outside the sysid.
7. **Validated envelope.** Up to 0.5 m/s and 106°/s commanded, content to 1.5 Hz. Validated at the home, fwd, side and task bases (`*_hi`); the low task bases only at slow speeds.
8. **[e2erl] Geometry mismatch between Isaac and the rcs backend.** Table and wrist cameras are calibrated on both backends; the right base only on rcs (the Isaac USD still has CAD, 18 mm / 1.4° off).
9. **[e2erl] Left arm park pose.** The left-locked task fuses the left arm at e2erl's park pose (`fr3_duo_calibration.json` home, ≈ [−0.02, −1.72, −1.00, −2.53, −0.36, 1.61, 0.14]), not at RCS's duo home. Before right-arm episodes, move the real left arm to exactly that pose and leave it braked. The RealEnv does not do this yet.

## Staged rollout

Each stage is gated on the previous one. Thresholds are starting values.

### Commands **[e2erl]**

From `~/e2erl`, env `e2erl`, each python under `systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0`. Real runs from `sudo -iu xxl`.

| Step | Command |
|---|---|
| Park the left arm (path-checked in sim, asks `go`) | `python scripts/deploy/park_left.py [--check-only]` |
| Dry run in sim | `python scripts/deploy/run.py --backend sim --mode hold\|moves` |
| Stage 0 hold (60 s zero action, under full load) | `python scripts/deploy/run.py --backend real --mode hold` |
| Stage 0 moves (per signed axis: 10 steps at 2 cm / 0.1 rad lead, 10 at zero; ends ~5 cm from start) | `python scripts/deploy/run.py --backend real --mode moves` |
| Stage 1 task-like paths (rotate-task approach, arc around a block spot with the gripper turning, retreat; no block) | `python scripts/deploy/task_streams.py` writes `deploy_paths/`, then `python scripts/deploy/run.py --backend real --mode track --path-fp deploy_paths/<stream>.npz` |
| Stage 2 open-loop target stream from an Isaac rollout (fit-osc-v2.3; track a path, or an action stream with `--mode replay --actions-fp`) | `python scripts/deploy/isaac_rollout.py --mode track --path-fp deploy_paths/<stream>.npz` writes `deploy_paths/isaac/<run>/{run,tcp_path}.npz`; dry run `python scripts/deploy/run.py --backend sim --mode track --path-fp deploy_paths/isaac/<run>/tcp_path.npz`, then the same with `--backend real` |
| Target stream from any other run.npz (rcs sim, real) | `python scripts/deploy/rollout_path.py --run-fp <run>/run.npz --out-fp deploy_paths/<name>.npz` |
| Real vs sim on any real run | `python scripts/deploy/compare.py --log-stem deploy_logs/<run>/deploy_<...>_ep0` |

`compare.py` on a v3 suite segment (`low_center_pos_x_steps_l`) in the e2erl scene: 0.88 mm / 5.8 mrad RMS, the same as the sysid's own scene.

### Stage 0: bring-up
- **Sim first [e2erl]:** the rcs OSC rotate env (`RCS-TB-Rotate-OSC-v0`). Check:
  - Holding still at the default pose for 5 s gives < 0.5 mm drift.
  - The calibrated table and wrist cameras render where expected.
  - A logged real trajectory (`T_target` stream) replayed through the e2erl scene reproduces the twin's real-vs-sim numbers. Differences would come from the scene (e2erl's MJCF vs RCS's EmptyWorldFR3Duo: masses, gripper, mount).
- **Left arm park:** move to the park pose (operator).
- **Connect:** `RealEnv(...)` connects; `check_real_osc_config` passes (gains, nullspace gains, policy rate, async, flange TCP, Desk F_T_EE). Desk mounting and payload confirmed on both arms.
- **Load test:** 60 s hold at 20 Hz with zero actions, with cameras, inference and logging running. Exit: `control_command_success_rate`, the step period at p99 within 50 ± 2 ms, no reflex.
- **Small steps** (±2 cm, ±5°) as scripted actions through RealEnv; replay the log in sim. Exit: real vs sim at the suite level (≈ 1–1.5 mm / 5–8 mrad).

### Stage 1: open-loop replay of task-like trajectories
- Scripted action sequences (delta streams) through RealEnv: first the task-base motions, at half then full speed.
- Exit: no safety aborts; real vs e2erl-sim within 1.5× the suite residuals. Residuals go to the next fit.

### Stage 2: open-loop policy actions
- **Replay targets, not actions.** An action is a lead on the *measured* TCP. The arm covers about 17% of a translation lead per step and about 8% of a rotation lead, so an action stream replayed open-loop integrates the sim-vs-real per-step difference.
  - Measured (2026-12-16): the 4 stage-1 real track runs' actions, replayed open-loop in the rcs sim, drift 65–85 mm RMS (up to 198 mm and 0.8 rad) from the real TCP. The sim reaches −5 to 11 mm above the table and a −0.019 rad joint margin.
  - Closed-loop, the same runs agree within 1.8–2.8 mm.
  - So `--mode replay` is not a sim-vs-real test. Open-loop streams go through `--mode track` as absolute TCP targets (`rollout_path.py`, `isaac_rollout.py`).
  - `--mode track` sends goal = measured + clip(target − measured, 75 mm / 0.35 rad), i.e. exactly the target while unclipped. No stage-1 step clipped.
- Checks (2026-12-16, arc+60):
  - `rollout_path.py` on the real track runs reproduces the source paths to 7e-16.
  - The rcs sim tracking Isaac's exported targets reproduces Isaac within 0.06 mm / 0.2 mrad.
  - Isaac vs real on the same source path: 1.84 mm / 25.4 mrad RMS.
- Policy actions precomputed on recorded observations, rolled out in Isaac, and sent to RealEnv as the rollout's `tcp_path`.
- Tests the action interface end to end: delta frame and sign, TCP ↔ flange, gripper mapping, 20 Hz timing.
- Exit: no aborts; TCP and joint paths match the rcs sim.

### Stage 3a: closed loop, right arm (left parked)
- Needs `task_obs_fn` (block and goal pose from perception).
- Inference never blocks the 20 Hz tick; latency p99 < 100 ms.
- Exit: 10 consecutive episodes without an abort or reflex.

### Stage 3b: both arms
- Needs a two-arm RealEnv (MultiRobotWrapper with the calibrated shared frame), the inter-arm distance check (10 cm), and both arms' sysid. Not built.

## Safety layers, outermost first

1. Franka reflexes and collision thresholds (`allow_high_collision=False`).
2. `osc()`: torque rate and limits, nullspace joint-limit avoidance, torque cut within 0.1 rad of a limit.
3. `RealSafetyWrapper`: per-tick clip against the last sent target, table clearance.
4. RealEnv state checks: joint margin, joint-speed ratio, nullspace drift.
5. Operator: e-stop in hand. After any abort or reflex: end the episode, recover, re-home, restart.

## Configs (applied Dec 17) **[e2erl]**

- `FR3DuoCfg.controllers`: `arm_osc_gripper_binary` and `arm_osc_gripper_closed`, one `FrankaOSCActionCfg` per arm (`arm` = side, `sysid_fp` = `FR3_DUO_SYSID_FP`, the v2.2 YAML in the rcs submodule), scale 0.015 m / 0.075 rad per step (0.3 m/s, 86°/s at |a| = 1, inside the validated envelope; to be tuned with the task). The left-locked cfg keeps the right terms. The rcs backend refuses more than one OSC arm.
- `RotateEnvOSCCfg`: rotate with `arm_osc_gripper_closed`, decimation 5 (20 Hz), 6 s = 120 steps. Gym ids `RCS-TB-Rotate-OSC-v0` and `Isaac-TB-Rotate-OSC-v0` (the Isaac one fails until the term exists).
- `FR3DuoSceneCfg.use_rig_calibration`: table top on the calibrated plane at the cfg's table xy, on both backends (top 1.8 mm above the flat table there, tilted 1.29°).
- `calibrated_camera()`: the wrist cameras' pose and intrinsics come from the rig calibration on both backends; the head camera stays at the source ZIP's.

Still open on the Isaac side:
- The Isaac `FrankaOSCAction` term (Isaac thread): the same law as `rcs.sim.franka_osc` at the physics rate, and the plant's stick-slip friction, bias and tilt. Then an Isaac ↔ rcs sim-to-sim check on the same action streams.
- The calibrated right base: the rcs backend applies it to the MJCF; the Isaac USD still has CAD. Override the base transform (regenerating the USD would need the ZIP).

## Open questions

- [x] Asset source ZIP: not needed; `python -m e2erl.envs.isaac.robot.usd.restore_fr3_duo_mjcf_assets` rebuilds the meshes and camera XML from the USDs (one declared-but-unused mesh is a placeholder).
- [x] Action scale: 7.5 cm / 0.35 rad per step (Dec 17; full action = the largest validated lead; sim 0.3 m/s, 53°/s). RealEnv caps the lead at 8 cm / 0.35 rad in norm; the sim caps per axis only.
- [x] Policy action space: **TCP delta on the measured TCP, arm base frame** (decided Dec 17). Scales open.
- [ ] Block / goal pose source for the real rotate task (`task_obs_fn`).
- [ ] Inference on this PC or a separate GPU box? Prefer separate.
- [ ] Left arm Desk mounting and payload: confirm.
- [ ] PREEMPT_RT kernel, or the `rt_setup/` mitigation plus the load-test gate?
- [ ] Tracking abort envelope a, b: fit from the suite and taper2 logs.
- [ ] Which cameras does the policy observe? The wrist D405s are calibrated; the head camera is not ours yet (`real2sim/` has a head calibration in progress).
- [ ] Gripper observation (last command vs measured width) and action (binary vs continuous): must match between training and deployment.
- [ ] e2erl's rcs sim gripper vs `sim_gripper.py`: port the fix.
