# FR3 real-to-sim controller matching with RCS

Dec 10, 2026 · @daphc · RCS `488742a7`

## Use async control on both sides

Controller matching should run with async control on both the real FR3 and the MuJoCo sim, because RCS's default synchronous mode has no step-by-step dynamics to compare.

In the default sim config (`async_control=False`), each `env.step()` keeps stepping the sim until the arm reaches the target, up to `max_convergence_steps=500`. The default real config is also synchronous, using a blocking libfranka motion generator (`Franka.cpp: set_joint_position`). Both sides then just go to the pose and stop. Policies stream targets, so use these settings instead:

- **Real:** `async_control=True`, `policy_rate=20` and env `frequency=20`. `frequency` defaults to `None` (no rate limiting, `creators.py`), and `policy_rate` and `frequency` are separate settings that must be kept equal by hand.
- **Sim:** `SimConfig(async_control=True, realtime=False, frequency=20)`. Each `step()` then advances exactly 1/20 s of sim time (`base.py: step_sim`), and `realtime=False` lets replay and fitting run faster than wall-clock time.

### What the real controller actually does

The real joint controller (`Franka.cpp: joint_controller`) runs at 1 kHz:

```
tau = Kp·(q_d − q) − Kd·dq + coriolis      (libfranka adds gravity compensation)
```

with `Kp = 100/100/100/100/75/150/50`, `Kd = 20/20/20/20/7.5/15/5`. `q_d` comes from `LinearJointPositionTrajInterpolator`:

- Each new target starts a linear ramp from the **previous goal** (not from the current interpolated point) to the new goal over 1/policy_rate.
- `q_d` is updated at 500 Hz (`traj_rate`), as a staircase.
- If a step arrives late, `q_d` sits at the goal. If it arrives early, `q_d` jumps.

The torque then passes through `franka::limitRate`, a per-joint clamp (87/12 Nm), and is **zeroed within 0.1 rad of a hardcoded joint-limit table** (`joint_max_/joint_min_`), which differs from both `cfg.joint_limits` and the MJCF ranges.

Timing jitter therefore changes the commanded signal itself, not just when it is sampled.

### What the sim does

Position actuators set `ctrl = target` once per env step. There is no interpolation and no Coriolis feedforward. Gains are kp 4500/4500/3500/3500/2000/2000/2000 with kv = kp/10, about 20–45× stiffer than real. The stock `fr3.xml` has no gravity compensation, but `EmptyWorldFR3Duo` turns it on (`add_gravcomp=True`) for the arms and everything attached to them.

`SimEnv.step` advances physics *before* applying the action (`base.py: SimEnv.step`): the physics for action k runs at the start of step k+1. Replays need a trailing no-op step so the last action is simulated.

This plan uses the RCS stack mostly as-is. OSC control and an Isaac backend come later and reuse the same trajectory suite and metrics.

## 0. Prerequisites (before any data collection)

These items would otherwise dominate the error or make the fit impossible. Code lives in `rcs_duo/matching/`.

1. **Gravity compensation in sim.** ✅ Already on in `EmptyWorldFR3Duo` (`add_gravcomp=True`); only the stock `fr3.xml` lacks it. `sim_env.make_sim_env()` builds the frozen matching env on top of it. `check_sim_prereqs.py` result: with gravcomp, both arms hold home and a leaning pose to ~1e-10 rad for 10 s, even at the real gains (Kp 100). Without it they sag 0.17–0.28 rad.
2. **Payload and mounting.** Sim side ✅: `EmptyWorldFR3Duo` attaches the Robotiq 2F-85 and the D405 wrist mount + camera (both arms have D405 mounts), 1.204 kg per flange, gravity-compensated. Desk values from `desk_payload.py`: mass 1.204 kg, CoM (0.0149, 0.0002, 0.0423) m in the flange frame, inertia about CoM Ixx 0.00108, Iyy 0.00158, Izz 0.00141, Ixz −0.00021 kg·m².
   - **Right arm ✅ (2026-12-10):** payload entered in Desk (`m_ee` 1.204 kg, `m_load` 0). At home, measured `tau_J` matches the sim gravity torque (tilted base + payload) within 0.6 Nm per joint, 1.5–3% on joints 1–4 (`logs/payload_right.json`). The sim's gravity model is right for this arm.
   - **Right arm mounting ✅ (stored), ⏳ (in effect):** set via the Desk API `PUT /api/configuration/arm-mounting`. Read back: roll 51.20°, pitch −10.00°, yaw 26.60°, identical to the sim's `FR3_DUOMOUNT_RIGHT_ROBOT` (same gravity direction in the base frame under the Z·Y·X RPY convention). Whether Desk applies the angles in that order is confirmed by the §2 static hold (the other order would be ~17° off). `O_ddP_O` can't help: libfranka hardcodes it to (0, 0, −9.81), and `Model::gravity(robot_state)` uses it, so don't use that on this rig (RCS computes it in OSC but never adds it to the torque).
   - **Right arm two-sided hold ✅ (2026-12-10, `logs/hold_20261210-193949_real_right*`):** mount and payload confirmed. Gravity-model error ≤0.8 Nm on every joint at all 5 poses (wrong RPY order would give ~4/7.5/3 Nm on joints 1–3; mount ignored ~10/2/22 Nm). The residual is nearly pose-independent, ≈ (−0.2, +0.3, +0.55, −0.7, +0.1, −0.15, +0.05) Nm, and matches the brakes-on `tau_J` − sim-gravity difference at home. A payload mass/CoM fit does not explain it (RMS 0.38 → 0.32 Nm, implausible CoM), so Desk keeps 1.204 kg. Treat it as a per-joint constant torque bias (≤8 mrad static offset at Kp 100), a candidate free parameter in §7.
   - **Right arm static friction (lower bound):** ≈ 0.9, 0.77, 0.55, 0.65, 0.85, 0.29, 0.37 Nm, consistent across poses. MJCF frictionloss: 1.14 ×4, 0.76, 0.44, 0.25.
   - **Realtime under `sudo -iu xxl`:** 2 SCHED_FIFO threads at priority 99, step period 50.00 ± 0.01 ms, robot-clock step exactly 50.0 ms, `control_command_success_rate` min 0.99 / mean 0.9999, no errors in 96 s. Good enough for now on the stock kernel.
   - Left arm ⏳: enter the same payload and the mirrored mount (roll −51.20°, pitch −10.00°, yaw −26.60°), then rerun `read_real_payload.py left`.
3. **Realtime.** Decision (2026-12-10): **no PREEMPT_RT kernel**; `ignore_realtime` stays True. The NVIDIA RTX 4080 (595 DKMS driver) must keep working, and NVIDIA doesn't support PREEMPT_RT.
   - libfranka only accepts a kernel as realtime if `/sys/kernel/realtime` is 1 (PREEMPT_RT only), so `preempt=full` on the stock kernel wouldn't change that.
   - With `ignore_realtime=True`, libfranka still sets the constructing thread to max SCHED_FIFO; the RCS control thread inherits it. This failed silently because `ulimit -r` was 0. ⏳ Fix: `sudo bash ~/rcs_duo/rt_setup/01_rt_limits.sh` (realtime group, rtprio 99, memlock), then log out and back in; `ulimit -r` should print 99.
   - `two_sided_hold.py` records whether the control thread runs SCHED_FIFO, plus `control_command_success_rate` and step timing, so every run shows the realtime quality it got.
   - Done: `robot_state.time` exposed in the rcs_fr3 bindings, rcs_fr3 rebuilt.
4. **Sim reset.** ✅ `sim_env.reset_arms(env, {arm: q0})` sets qpos and ctrl, zeroes qvel/qacc/act/applied forces and calls `mj_forward`. Replaces `SimRobot.set_joints_hard`, which leaves qvel untouched.
5. **Arm choice.** ✅ Right arm (192.168.1.11) first. Note the arms are close: a pose that folds both inward puts the grippers into each other. The trajectory suite must be collision-checked in sim before it runs on hardware (the hold check already refuses start poses with contacts).

## 1. Freeze one configuration

✅ Frozen as `CONFIG_VERSION = "jsc-20hz-v1"` in `matching/config.py`; `matching/backends.py` builds both backends from it, and every script uses them (`two_sided_hold.py`, `kinematics_check.py`, later the trajectory replay). Change a value only with a new `CONFIG_VERSION`, and never mix versions in one comparison.

- **Control:** absolute joint targets at 20 Hz on both sides.
- **Real:** RCS joint impedance controller (`async_control=True`, `policy_rate=20`, `blocking_move_on_start=False`), Kp 100/100/100/100/75/150/50, Kd 20/20/20/20/7.5/15/5, torque limit 87×4/12×3, default collision behavior, `ignore_realtime=True` with SCHED_FIFO 99 via rtprio limits (run from `sudo -iu xxl` until a full re-login). The script holds 20 Hz itself (`RealBackend.wait_tick`, absolute schedule, no catch-up).
- **Desk:** payload 1.204 kg, CoM (0.0149, 0.0002, 0.0423) m, F_T_EE identity, mount RPY right (51.20°, −10.00°, 26.60°).
- **Sim:** `EmptyWorldFR3Duo` via `sim_env.make_sim_env()`: async, 20 Hz (25 × 2 ms physics steps per env step), `realtime=False`, headless, gravcomp on, Robotiq + D405 mount attached, MJCF actuator gains unless a fit overrides them. The other arm is held at home.
- **Not used:** gripper commands (gripper mounted, held open), cameras, the other arm.
- **Safety:** sim-checked poses and paths (≥5 cm clearance to the mount and the other arm), ≥0.15 rad from the controller's hardcoded limits, transfers ≤0.15 rad/s, start within 0.1 rad of home, watchdog (tracking error >0.15 rad or |dq| >0.5 rad/s), controller stopped and log saved on any exit. Use `home_arm.py`, never `rcs_fr3 home`.
- **Every log stores `run_metadata()`:** config version, backend settings, Desk values and the payload read back from the robot at connect time, RCS version and commit, local RCS changes (dirty files + diff hash), hashes of the matching code, kernel, rtprio limit, and the control thread's scheduling. Per tick: wall time, libfranka time, target, q, dq, tau_J, tau_J_d, success rate, flange pose.

## 2. Sanity checks before dynamics

Kinematics and static behavior are checked first, since errors here later look like dynamics error.

- **Kinematics ✅ right arm (2026-12-10, `logs/kin_20261210-201337_real_right*`):** at all 10 poses, MuJoCo and RCS Pinocchio FK match libfranka `O_T_EE` to ≤5×10⁻⁵ mm and ≤1×10⁻⁵° (float precision): same joint conventions, flange frame (MJCF `attachment_site` = libfranka F) and link lengths. Run was clean (SCHED_FIFO 99, 50.00 ± 0.01 ms steps, success rate ≥0.99). The Robotiq TCP offset and the mount transform remain unverified.
- **Kinematics method** (`matching/kinematics_check.py`): 10 sim-checked poses covering every joint (each joint alone, then two combined poses), visited from home and back. At each pose it compares the flange pose in the base frame from libfranka `O_T_EE` (Desk F_T_EE is identity), MuJoCo FK and RCS's Pinocchio FK at the same measured q. Sim dry run: MuJoCo and Pinocchio FK agree exactly. It can't check the Robotiq TCP offset or the mount transform (no ground truth on the robot side). Original intent: for about 10 joint configurations, compare the sim flange pose against real `O_T_EE` with Desk's EE frame accounted for (`F_T_EE`), or against `get_cartesian_flange_position()`. Comparing flange to flange keeps TCP-offset differences from looking like FK errors. Also check `robot_to_shared_base_frame` against the physical mount.
- **Two-sided hold** (`matching/two_sided_hold.py`, same protocol on `--backend sim|real`): at 5 sim-checked poses (≥13 cm clearance, ≥0.15 rad from the controller's hardcoded limits), approach each pose from +0.05 rad and from −0.05 rad, then hold 5 s. Mean controller torque over the two sides = the robot's gravity-model error (mount + payload); half the difference = static friction (a lower bound: a joint can stick anywhere inside its friction band). Sim dry run with real gains recovers 0 Nm gravity error and the MJCF frictionloss (1.14/0.76/0.44/0.25 Nm) to ≤0.01 Nm at most poses. Also logs step timing and `control_command_success_rate`.
- **Static hold ✅ right arm:** covered by the two-sided hold (§0.2): 5 poses × 2 sides, sim and real. Real holds are steady (q std ≤0.1 mrad), and offsets are explained by friction plus a ≤0.8 Nm constant bias. Originally planned as: command the current q and hold for 10 s on both sides. Real drift or sag shows the gravity-comp and payload baseline. The sim will not hold perfectly either: it settles where `frictionloss` and any residual gravity error leave it. Treat both as measurements.

## 3. Backend-agnostic trajectory suite

✅ Built for the right arm (`suite-v1`, `matching/suite.py build`, files in `matching/suite/right/`). Each trajectory is a plain `.npz` (`t`, `q_target` (N×7) at 20 Hz, `q0`, `info`), and `manifest.json` holds each one's sim validation and watchdog limits. Any backend replays a file with `run_trajectory(runner, traj)`: ramp home → q0, stream the targets, ramp back home. Phases are logged as `<name>/to_q0`, `<name>/traj` and `<name>/to_home`.

| Family | Content | Count | Time |
|---|---|---|---|
| step | per joint ±0.05 / 0.2 / 0.5 rad, 2 s per level (center shifted along the joint where ±a from home would hit a limit: joint 4 at 0.5 rad) | 21 | 3.9 min |
| chirp | per joint, exponential 0.1 → 3 Hz over 40 s, amplitude min(0.1 rad, 0.4 rad/s ÷ 2πf), tapered | 7 | 5.0 min |
| ramp | per joint, triangle ±0.1 rad at 0.02 / 0.05 / 0.1 rad/s (1/2/2 cycles), friction and reversals | 7 | 5.8 min |
| multi | 4 sums of sines (0.1–0.8 Hz, ≤0.4 rad/s) + 4 min-jerk point-to-point (6 moves) | 8 | 2.6 min |
| cartesian | flange per-axis steps (±1, 3 cm) and sines (2 cm at 0.25 / 1 Hz) at 3 bases; IK-checked | 18 | for the later OSC config, not run under jsc-20hz-v1 |

- **Split:** steps at 0.2 rad and every second multi-joint trajectory are test: 11/43 trajectories (26 %), 15 % of the time (the chirps and ramps are all train, since per-joint fits need them). No teleop or policy rollouts exist yet; add them as `multi` files when they do.
- **Validation:** every trajectory passes joint limits (≥0.15 rad from the controller's hardcoded limits) and ≥13 cm sim clearance along the path and the transfer. A sim replay with the real Kp/Kd sets each trajectory's per-joint watchdog (1.5 × sim peak speed and tracking error, floored at 0.5 rad/s and 0.15 rad, capped at 50 % of the FR3 velocity limits). That sim applies steps without the 50 ms ramp, so it over-predicts speeds.
- **Aggressive tier:** the seven 0.5 rad steps reach 1.6 rad/s (joints 1–4) and ~3.7 rad/s (wrist) in sim at real gains, over 50 % of the FR3 limit, and joint 6 saturates its 12 Nm torque. `run` skips them without `--allow-aggressive` (their speed cap is then 80 % of the limit). Run them last, after checking real vs. predicted speeds on the 0.2 rad steps.
- **Robot time:** ~16 min of content per repetition without the aggressive tier (+1.3 min with it); 3 repetitions ≈ 50 min.
- **Watchdog only on real.** Sim runs log without aborting: the stiff default sim moves faster (1.4 rad/s on a 0.2 rad joint-1 step) than the real-gains prediction. Sim dry run of the full non-aggressive suite: 36/36 logs, 20 s of compute.
- Original intent, kept: conservative amplitudes, near home, collision-free.

## 4. Collect real data

**Status, right arm (2026-12-10):** `suite.py run --backend real --reps 3` completed rep 0 (36/36) and 27/36 of rep 1. It stopped in rep 1 at `ramp_j7` on a `communication_constraints_violation` reflex: 22 packets lost in a row, while the Python 50 ms loop stayed exact (max 50.3 ms over 37k ticks). That's a stall of the 1 kHz control thread, which realtime priority can't prevent on the stock kernel. Earlier smaller dips: success rate 0.93 (`step_j3_a0.05`, rep 1) and 0.98 (`chirp_j1`, rep 0). Likely contributors on this shared machine: another user's GPU policy evaluation (`eval_droid_policy`, 13.8 GB), the `falcon-sensor` agent, and the `powersave` CPU governor. 45 runs remain for 3 repetitions.
- The runner now has `--resume` (skips (trajectory, rep) pairs with a complete log) and automatic recovery from `communication_constraints_violation` only: clear the reflex, sim-check the straight path home, ramp home, retry once, then skip. Max 5 recoveries per run; any other error stops the run. Each log records `complete` and `error`.
- Partial logs stay on disk with `complete: false`; analysis must use complete logs only.
- **✅ Done (2026-12-10):** after `--resume`, all 36 non-aggressive trajectories × 3 repetitions are complete (108 logs, `logs/suite/real_right/`). The resume session had no reflexes: steps ≤50.9 ms, success rate min 0.87 (4 ticks <0.99). The aggressive 0.5 rad tier is not collected yet.
- **Noise floor and first baseline** (`logs/baseline_preview_right.json`; RMSE of the moving joint(s) vs. the mean of the 3 real repetitions, open-loop sim replay from home):

| Family | Real vs. real (median) | Default sim | Sim with real Kp/Kd only |
|---|---|---|---|
| step | 0.44 mrad | 11.4 mrad (35×) | 6.6 mrad (15×) |
| chirp | 0.27 mrad | 21.8 mrad (66×) | 4.3 mrad (23×) |
| ramp | 0.46 mrad | 12.8 mrad (29×) | 4.5 mrad (11×) |
| multi | 0.34 mrad | 17.1 mrad (52×) | 5.8 mrad (18×) |

  Real-vs-real is worst where friction makes stick points vary: `step_j1_a0.05` 1.26, `ramp_j7` 1.27 mrad. With real gains, joint 4 is the worst sim joint on every family (8.5–8.8 mrad on steps), consistent with its −0.7 Nm constant bias from the hold test (≈7 mrad at Kp 100). So the §7 fit needs per-joint friction plus a per-joint bias torque.


Each trajectory runs 3–5 times on the real robot, and the real-vs-real spread sets the noise floor for "matched".

- Log at env rate: commanded target, q, dq, `tau_J`, `tau_J_d`, `q_d` (interpolator output), wall-clock and libfranka timestamps. Torques and `O_T_EE` are not in the env obs; read them from `robot.get_state().robot_state`.
- Extend the existing recorder (`storage_wrapper.py`, which already stores `rcs_version`) rather than writing a new logger.
- Sim-vs-real error at the real-vs-real level means the match is done.

## 5. Replay in sim open loop

The sim replays the identical target sequence from the real start state, with no feedback from the real logs.

- Reset the sim to the real q0 with zero velocity (helper from §0), then feed the same target sequence, plus one trailing no-op step.
- Optionally replay with the real step timestamps instead of the ideal 50 ms grid, to separate timing effects from dynamics.
- Write the replay as a function `run(backend, trajectory) → log`, so Isaac later becomes just another backend.

## 6. Metrics and baseline

The default RCS sim (with gravcomp and payload from §0) is scored first, giving the out-of-the-box baseline before any fitting.

- Per-joint tracking: RMSE and max error.
- Step response: rise time, overshoot, settling time, steady-state error.
- Chirp: gain and phase versus frequency.
- Lag: cross-correlation delay.
- End-effector position error via FK.

Expect a large initial gap: the sim actuators are 20–45× stiffer than the real PD and take step targets instead of ramps.

### Baseline result, right arm (2026-12-10)

✅ `matching/metrics.py baseline` → `matching/reports/baseline_right.md` (+ `.json` with every per-trajectory comparison). 108 real runs; 216 open-loop sim replays, each started from the matching repetition's measured start state. The full tables (tracking per joint + EE for all and test-only, step metrics, chirp gain/phase, lag) are in the report. Headline (median RMSE of the moving joints):

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.30 | 0.54 | 0.38 | 0.24 | 0.22 | 0.06 | 0.29 | 0.28 |
| Default sim vs. real | 21.2 | 20.1 | 20.0 | 20.3 | 13.1 | 6.0 | 11.9 | 8.86 |
| Gains-only sim vs. real (not fitted) | 3.15 | 4.03 | 4.80 | 7.16 | 5.62 | 3.82 | 6.75 | 2.09 |
| Fitted sim vs. real, held-out | (§7) | | | | | | | |

What the gains-only residual consists of, i.e. what §7 must fit:
- **Friction** (step shortfall along the move): real J1–4 stop 6–9 mrad short vs. sim 9–11 (MJCF frictionloss 1.137 Nm is too high); real J7 9–11 vs. sim 5 (0.248 Nm too low); J5 10–16 vs. 10. Matches the hold-test static friction.
- **Constant bias** (signed steady-state error, same sign in both directions): J4 +6–7 mrad, J2/J3 −3 to −5, J5 −7 at 0.05 rad. Matches the hold-test residual torques → per-joint bias torque.
- **Missing target interpolation** (high-frequency phase): J1–4 match the real gain/phase up to ~0.5 Hz, but at 2–2.5 Hz the real phase is −102 to −119° vs. −86 to −95° in sim, and the real lag is 10–15 ms longer. That's the size of the real controller's 50 ms linear ramp (~25 ms effective delay) → add the interpolation callback before fitting gains.
- **Wrist dynamics:** the real J5–7 lag more than the sim at all frequencies (lag 102–132 ms vs. 77–106; J6 phase −68° vs. −47° at 2.5 Hz) → effective inertia/armature and damping on the wrist.
- **Metric notes:** steady-state error must be split into shortfall (direction-relative) and bias (signed mean); a signed median over ± moves cancels to 0. The chirp sweep ends in a 2 s taper, so 2.5 Hz is the highest usable frequency.

## 7. Fit with existing knobs

The fit uses parameters the current stack exposes, plus one small structural fix, with about 30% of trajectories held out for testing.

Structural fix before fitting:

- **Sim target interpolation.** Register a sim callback (`register_cb`) at 500 Hz that ramps `ctrl` from the previous goal to the new goal over 1/policy_rate, the same way the real interpolator does. This is cheap and keeps the fitted gains physically meaningful.

Free parameters:

- `SimRobotConfig.kp`/`kv` per joint, acting as effective gains.
- MJCF damping, armature and frictionloss per joint. These are not config fields: write `model.dof_damping`, `model.dof_armature` and `model.dof_frictionloss` in place and log the vectors.
- Optionally an action delay of k steps, applied by a small wrapper. Check the step ordering from "What the sim does" first, so the fit doesn't pick up a spurious one-step delay.

Fit per joint with CMA-ES or Nelder–Mead on the steps, sines and ramps, then refine all joints together on the multi-joint trajectories.

Effective gains should land near, but not exactly at, the real 100/20 values. With interpolation modeled, the remaining gap mostly comes from the missing Coriolis feedforward, which is acceptable for this phase.

**As implemented (`matching/fit.py`, fit-v1):** the target ramp lives in `SimBackend` (`SimMatchConfig.interp`), which steps physics itself 25 × 2 ms per tick and sets `ctrl` on each substep. This is equivalent to the 500 Hz callback above, but it isn't in RCS yet; see §9. Kp/Kd are held at the real values, not fitted, because they are set exactly in software. Fitted per joint: frictionloss, damping, armature, and a constant **bias torque** (`qfrc_applied`), added because the hold test and the step bias showed a per-joint offset of up to 0.7 Nm. Nelder–Mead runs per joint on the joint's training trajectories (step 0.05, chirp, ramp; repetition 0). The 0.2 rad steps and the multi-joint test trajectories are never seen by the fit. The ramp alone matches the first-tick response of a 0.2 rad step (real 4.6 mrad, sim 15.6 → 5.3) and takes joint 2's RMSE from 5.9 to 3.3 mrad before any fitting. The joint refinement on multi-joint training trajectories runs only if the multi-joint test error stays well above the single-joint results.

### Fit result, right arm (2026-12-10)

✅ `fit.py joints` (fit-v1, ~7 min, 7 joints in parallel) → `matching/reports/fit_right.json`; scored by `metrics.py baseline` → `reports/baseline_right.md`.

| Joint | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| frictionloss [Nm] (MJCF) | 0.96 (1.137) | 0.84 (1.137) | 0.76 (1.137) | 0.71 (1.137) | 0.86 (0.763) | 0.37 (0.44) | 0.45 (0.248) |
| Static friction, hold test (lower bound) | 0.9 | 0.77 | 0.55 | 0.65 | 0.85 | 0.29 | 0.37 |
| damping [Nm s/rad] (MJCF 0.21) | 1.20 | 1.36 | 0.48 | 0.95 | ≈0 | 0.61 | 0.26 |
| armature [kg m²] (MJCF) | 0.026 (0.195) | ≈0 (0.195) | ≈0 (0.195) | 0.052 (0.195) | 0.007 (0.074) | 0.032 (0.074) | 0.014 (0.074) |
| bias [Nm] | +0.16 | −0.34 | −0.41 | +0.63 | −0.26 | +0.14 | −0.04 |
| −(hold-test gravity-model error) [Nm] | +0.2 | −0.3 | −0.55 | +0.7 | −0.1 | +0.15 | −0.05 |

Held-out RMSE [mrad] (EE [mm]):

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real | 0.24 | 0.58 | 0.39 | 0.24 | 0.20 | 0.05 | 0.24 | 0.29 |
| Gains + ramp (not fitted) | 2.71 | 3.81 | 4.94 | 6.02 | 3.71 | 0.94 | 5.42 | 3.42 |
| **Fitted** | 1.42 | 1.20 | 1.34 | 1.26 | 2.88 | 0.47 | 1.74 | 1.22 |

- **No overfitting:** held-out and training errors are about the same (all trajectories: 1.16/1.12/1.29/1.19/2.79/0.44/1.33, EE 1.09 mm). The multi-joint test trajectories (1.28 mrad), which the per-joint fit never saw, score like the single-joint ones (1.35), so the joint refinement on multi-joint data is skipped for now.
- **Independent checks:** fitted friction sits just above the hold test's static lower bounds on every joint, and the fitted bias torques reproduce the hold test's gravity-model error (opposite sign, as expected) within ~0.15 Nm, except J5. Lag now matches within 4 ms on J1–J4 (230/242/223/221 vs. real 226/239/221/218 ms) and exactly on J5–J7.
- **Remaining gap ≈ 3–5× the noise floor (1.2 mrad, 1.2 mm).** The largest residual is J5 (2.9 mrad): its real steady-state offset depends on position (−6.9 mrad on the 0.05 rad steps, −0.7 on the 0.2 rad steps), which a constant bias can't represent. The likely cause is a configuration-dependent gravity-model error (payload CoM or wrist link parameters) on the tilted base. Next knobs if needed: a configuration-dependent bias (payload CoM/mass in the sim, or a gravity-torque error term) and Stribeck/stiction friction.
- **Effective, not physical, values:** the armature collapsed to ≈0 on J2/J3 and damping to ≈0 on J5. They absorb other effects (joint elasticity, the missing Coriolis feedforward, interactions with the frictionloss soft constraint), so don't read them as hardware properties.

## 8. Report and carry forward

Results go in one table per joint and for the end-effector, which later OSC and Isaac runs extend with new rows.

| Comparison | Error |
|---|---|
| Real vs. real (noise floor) | 0.24/0.58/0.39/0.24/0.20/0.05/0.24 mrad, EE 0.29 mm |
| Default sim (gravcomp + payload) vs. real | 21.9/20.9/21.9/23.0/13.4/6.2/13.3 mrad, EE 12.5 mm |
| Fitted sim vs. real, held-out trajectories | J1–7 RMSE 1.42/1.20/1.34/1.26/2.88/0.47/1.74 mrad, EE 1.22 mm (right arm, fit-v1) |

The trajectory suite, metric code, replay function, sim reset helper, interpolation callback and this table carry forward. The fitted MuJoCo parameters do not: they are effective values tied to this controller, arm and backend.

## 9. Port into RCS and repeat on the left arm

After §8, the matched behaviour exists only in the test harness (`matching/backends.py` + `fit_<arm>.json`). This step makes it the default in RCS and covers the second arm.

### 9a. Port the matched sim into RCS

1. **Target ramp in `SimRobot`.** Add an option to `SimRobotConfig` (e.g. `joint_interpolation: bool`, default off for backward compatibility) that makes `set_joint_position` record previous/new goal and the time, and register a 2 ms callback (`register_cb`) that sets `ctrl` along the linear ramp over 1/`SimConfig.frequency`, matching `LinearJointPositionTrajInterpolator` (staircase at 500 Hz, `traj_interpolation_time_fraction` 1.0). It has to be in C++ (or a callback) because sync mode and `step_until_convergence` don't go through the matching harness.
2. **Gains.** Set the FR3 sim robot configs' `kp`/`kv` to the real controller's Kp/Kd for JSC envs. The MJCF gains (4500…) are effectively a different, much stiffer controller.
3. **Fitted dof parameters.** Put frictionloss, damping and armature per arm into the duo scene. Preferred: an MJCF/`ModelComposer` override per arm (left/right differ), not edits to the shared `fr3.xml`. Record the fit version in the asset.
4. **Bias torque.** Add an optional per-joint constant torque to `SimRobotConfig` (applied via `qfrc_applied` on reset and kept), default zero. It is real-arm specific (gravity-model or torque-sensor offset), so it lives in the per-arm duo config, not the model.
5. **Duo config.** A `matched=True` (or `EmptyWorldFR3DuoMatched`) variant of `EmptyWorldFR3Duo` that turns on 1–4 with the fitted values, so existing users keep the old behaviour.
6. **Acceptance test.** Rerun `metrics.py baseline` with the sim backend replaced by plain `env.step` on the new RCS config (no harness stepping). It must reproduce the "fitted" row within ~0.1 mrad. Then add a small regression test in RCS (one step + one chirp replay against stored real logs, with a tolerance) so later model or RCS changes don't silently break the match.
7. **Out of scope for the port:** the Coriolis feedforward (missing in sim, small at these speeds) and real timing jitter. Document both as known gaps.

**Status (2026-12-11): ✅ ported, uncommitted in `robot-control-stack` (branch `master`):**
- `src/sim/SimRobot.{h,cpp}`: new `SimRobotConfig` fields `joint_interpolation_time` (0 = jump, the old default; < 0 = 1 / `SimConfig.frequency`; ramps from the previous target, updated every physics step by a per-step callback, dropped on reset and on `set_joints_hard`), `joint_frictionloss`, `joint_damping`, `joint_armature` (written into the model like `kp`/`kv`), and `joint_bias_torque` (the position actuators' constant bias term `biasprm[0]`, so it needs no per-step callback and survives `mj_resetData`). Bindings in `src/pybind/rcs.cpp`, stubs in `python/rcs/_core/sim.pyi`.
- `python/rcs/envs/configs.py`: `FR3_REAL_JOINT_KP/KD`, `FR3_DUO_MATCHED_PARAMS` (right = fit-v1, left = `None`: gains and ramp only), `EmptyWorldFR3DuoMatched` (async 20 Hz, JOINTS, gravcomp on), gym id `rcs/duo-matched`. `EmptyWorldFR3Duo` is unchanged.
- Differences from the plan above: the dof parameters went into the per-arm robot config instead of an MJCF override (simpler, already per arm, no asset edits); the bias goes through the actuator instead of `qfrc_applied`.
- ✅ Acceptance: `matching/rcs_native_check.py` replays all 108 runs through plain `env.step` on `EmptyWorldFR3DuoMatched`; the worst difference from the harness's fitted sim is 0.0013 mrad (tolerance 0.1), so RMSE vs. real is identical (`matching/logs/rcs_native_check_right.log`).
- Tests: `python/tests/test_sim_matching.py` (8 tests: default still jumps, ramp shape over 25 steps, ramp from the previous target, `set_joints_hard` ends the ramp, parameters written into the model, size check, and replay of two recorded real runs from `python/tests/data/fr3_duo_right_matching.npz`, 25 KB, with RMSE < 2 mrad: matched 1.15/1.30, default sim 27.7/23.1). The existing sim tests still pass (`test_sim_envs`, `test_multi_sim`, `test_gravcomp`, `test_replayer`, `test_envs`: 45 passed). clang-format and ruff aren't installed in the env, so formatting hasn't been checked by the tools.

### 9b. Left arm

1. **Desk:** enter the same payload as the right arm (1.204 kg, CoM (0.0149, 0.0002, 0.0423) m, same inertia; both arms carry the Robotiq + D405 mount). Check mounting via the Desk API: roll −51.20°, pitch −10.00°, yaw −26.60°.
2. **Prereqs and checks:** `read_real_payload.py left`, `home_arm.py left`, `two_sided_hold.py --arm left`, `kinematics_check.py --arm left`. Same pass criteria as the right arm.
3. **Suite:** `suite.py build --arm left` (mirrored: the left arm has its own limits and clearance checks), sim dry run, smoke test, then `run --backend real --arm left --reps 3 --resume`.
4. **Baseline and fit:** `metrics.py baseline --arm left`, `fit.py joints --arm left`. Expect different friction and bias values from the right arm. If they turn out to be close, a shared parameter set can be tested as a third row (one set for both arms vs. per-arm), which would simplify 9a.3.
**Status, left arm (2026-12-11):** ✅ Desk mount (−51.20/−10.00/−26.60°, via Desk API) and payload (1.204 kg, read back through libfranka) were already set; gravity torque at rest is within 0.33 Nm of the sim. ✅ Suite built for the left arm (`suite/left`, 0 unsafe) and dry-run in sim. ✅ Homed. ✅ Two-sided hold (`logs/hold_20261211-170100_real_left*`): clean, 50.00 ± 0.05 ms, success ≥ 0.99. Gravity-model error ≤ 0.51 Nm at every pose and nearly constant across poses (mean +0.01/−0.43/−0.10/−0.36/+0.21/−0.32/−0.06 Nm), which confirms mount and payload. Static friction lower bound ≈ 0.9/1.1/0.9/1.1–1.4/0.6/0.3–0.5/0.35 Nm. That's clearly higher than the right arm on J2–J4 (0.77/0.55/0.65) and lower on J5 (0.85), so a shared parameter set for both arms is unlikely: fit per arm. ✅ Kinematics (`logs/kin_20261211-170239_real_left*`): MuJoCo and Pinocchio vs. libfranka ≤ 6.5e-5 mm, ≤ 9.2e-6° over 10 poses.

**Collection and fit, left arm (2026-12-11):** ✅ 36 × 3 repetitions complete (`logs/suite/real_left`), with one communication dropout (`chirp_j2`) that the runner recovered from by itself. ✅ `fit.py joints --arm left` → `reports/fit_left.json`; `metrics.py baseline --arm left` → `reports/baseline_left.md`. Held-out RMSE [mrad] (EE [mm]):

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real | 0.27 | 0.25 | 0.28 | 0.56 | 0.54 | 0.33 | 0.26 | 0.33 |
| Default sim | 22.4 | 22.5 | 23.2 | 25.7 | 11.0 | 6.6 | 11.1 | 12.2 |
| Gains + ramp (not fitted) | 2.01 | 3.85 | 2.32 | 3.90 | 2.97 | 1.84 | 3.09 | 1.72 |
| **Fitted** | 1.53 | 1.11 | 0.94 | 1.76 | 1.47 | 0.51 | 0.99 | 1.23 |

Fitted friction (1.03/1.13/0.95/1.41/0.64/0.41/0.39 Nm) sits at or just above the hold test's static lower bounds. Fitted bias (−0.17/+0.37/+0.18/+0.36/−0.18/+0.29/+0.03 Nm) matches the sign-flipped hold-test gravity error within 0.16 Nm. Lag is within 3 ms on every joint. Right-arm values are worse than gains + ramp on the left arm's J2–J4, so the per-arm sets stay. ✅ Ported: `FR3_DUO_MATCHED_PARAMS["left"]` filled in, the regression test covers both arms (10 tests pass), and `rcs_native_check.py --arm left` gives worst 0.0011 mrad over 108 runs. Committed as `39e28b6d` and pushed to `UW-Lab/robot-control-stack` `controller-matching`.

5. **Both arms together (optional):** one dual-arm trajectory run to confirm that the arms don't affect each other's tracking (shared base, shared control PC timing). It is not needed for single-arm matching.

**Dual-arm check (2026-12-11):** ✅ `matching/dual.py` (dual-v1). Pairs were checked in the matched sim with both arms moving; arm-vs-arm clearance ≥ 10 cm, because the base-to-base distance comes from the config, not a measurement. That excluded `multi_sines_14`, where the grippers come within 7.5 cm. Real run: 7 pairs × 2 repetitions, all complete, 50 ms ± 0.015, success ≥ 0.99, no reflexes. Results in `matching/reports/dual_real.json`.
- **Tracking with both arms moving:** the matched sim (`EmptyWorldFR3DuoMatched`, both arms in one env, open loop from the measured start states) predicts the dual runs as well as it predicts single-arm runs: 1.1–1.7 mrad RMSE over all 7 joints vs. 1.2–1.9 for the same trajectories single-arm. The raw difference between dual and single real runs (1.8–5.1 mrad) comes from different start states: friction leaves J4/J5/J7 up to 27 mrad apart after the transfer. It falls to 0.7–3 mrad after the first 2 s, and the sim reproduces it from the start states, so there's no sign of coupling in tracking.
- **Shake (one arm chirps J1 or J2, the other holds home):** the holding arm's vibration is ≤ 0.14 mrad (sim: ≤ 0.08). Its joint torque sensors do pick up the reaction through the mount, at 2–4× the quiet level, but that's ≤ 0.1 Nm std, far below the ~1 Nm static friction. One repeatable effect: during the left arm's J1 chirp, the holding right arm moves by 1–2 mrad (J1 +1.2, J3 −1.6 to −1.9) in both repetitions. That's consistent with the vibration releasing stiction, so the joint settles closer to its equilibrium. Small (about the step noise floor), not modeled (the sim mount is rigid), and acceptable.
- **Known sim gap found here:** MuJoCo's frictionloss is a soft constraint, so a joint held right at the friction limit creeps slowly toward its target (13 mrad over 43 s in the sim shake run), where the real joint stays stuck. It matters for long holds near the friction limit, not for tracking.

### 9c. Extensions: outline

Four independent extensions. Each reuses the suite → collect → baseline → fit → port pipeline and adds rows to the §8 table. Proposed order: cheapest and most informative first.

| # | Extension | Robot time | New code | Main risk |
|---|---|---|---|---|
| 1 | Aggressive 0.5 rad steps | ~15 min | small | torque saturation, speed-dependent friction |
| 2 | Isaac backend | none (reuses the logs) | medium | PhysX friction/drive model differs from MuJoCo |
| 3 | Cartesian / OSC | ~1 h | large (OSC in sim) | the sim has no OSC; nullspace posture |
| 4 | Contact and grasping | several hours + fixtures | large | needs absolute calibration and fixtures |

#### 9c.1 Aggressive tier (0.5 rad steps)

Question: does the fit, made on ≤ 0.4 rad/s data, extrapolate to ~1.6 rad/s (J1–4) and ~3.7 rad/s (wrist)?

1. **Sim prerequisites.** The real controller clamps torque (`torque_limit` 87/87/87/87/12/12/12 Nm) and rate-limits it (`franka::limitRate`, 1000 Nm/s). The sim actuators have neither, and the sim prediction saturates J6. Add an optional `joint_torque_limit` to `SimRobotConfig` (actuator `forcerange`) and set it in `EmptyWorldFR3DuoMatched`. Check whether the rate limit matters at these speeds before modeling it. Also check the Coriolis feedforward the real controller adds (missing in sim): estimate its size along the predicted trajectories with Pinocchio. If it's > ~0.5 Nm, add it as an option too.
2. **Safety gate (already met).** Real 0.2 rad steps peak within ~10% of the predicted speed on both arms. Re-predict with the matched sim (not gains-only); watchdog at 0.8 × predicted limits (`--allow-aggressive`).
3. **Collect.** One repetition of one joint first (J4), check it, then 7 trajectories × 3 repetitions per arm (~1.3 min of content per repetition).
4. **Evaluate as held-out only.** Score the existing fit on them, without refitting. If it fails, the likely missing pieces are viscous friction growing with speed (MuJoCo `damping` is linear; check the residual vs. |dq|) and torque saturation. Refit including them only if the residual is systematic, and then keep a separate held-out set.

**Status (2026-12-11), pre-collection:**
- **Matched-sim prediction for the 0.5 rad steps (both arms):** peak 1.55–1.64 rad/s on J1–4 and 3.7–3.9 on J5–7. No torque saturation, but J6 reaches 10.7–11.2 of 12 Nm. The demanded torque rate hits libfranka's 1000 Nm/s on J1–4 and 1500–1770 Nm/s on J6. Coriolis torque reaches 1.3–1.8 Nm.
- **Do the missing controller pieces matter?** I simulated the real control law at torque level in the harness (PD + `limitRate` 1000 Nm/s + clamp + Coriolis feedforward, every 2 ms). Rate limit and Coriolis change the predicted motion by ≤ 0.1 mrad, so neither needs modeling. (Switching to the torque-level law at all shifts the prediction by 0.5–1 mrad, from implicit vs. explicit damping integration, not from these effects.)
- **Wrist amplitude reduced to 0.35 rad (suite-v1.1):** at 0.5 rad the matched sim predicts J6 at 3.7 rad/s, above its watchdog cap (0.8 × 4.18 = 3.34), and J5/J7 within 9% of theirs, while the real arm ran ~10% faster than predicted on small steps. At 0.35 rad: 2.57–2.65 rad/s, ≥ 26% headroom. J1–4 stay at 0.5 rad (1.6 rad/s vs. a 2.1 cap). All large steps are in a new split `extrap` (never fitted, always behind `--allow-aggressive`). Rebuilding changed no other trajectory.

- **First real run (right `step_j4_a0.5`), stopped by the robot:** `joint_velocity_violation` reflex at q4 = −2.515 rad, dq4 = −1.787 rad/s, on the way to −2.912 (0.14 rad from the end stop). The FR3's joint velocity limits depend on position (libfranka `computeLower/UpperLimitsJointVelocity`). At −2.515 the allowed speed is −1.765 rad/s (101%), and at the target only 0.74 rad/s. The suite only knew the flat datasheet limits. The arm stopped by itself, the reflex cleared (kIdle), and it ended 0.08 rad from home. The partial log is kept (`complete: false`).
- **Fix (suite-v1.2):** `config.fr3_dq_limits` / `dq_limit_ratio` (the libfranka formulas). `sim_validate` now records the peak ratio over the whole run, including transfers, with the fitted sim. A trajectory is unsafe above 0.7 of the position-dependent limit, which leaves room for the real arm running ~10% faster than predicted. Large steps over that are re-centered away from the near end stop (`vel_safe_step`): J4 by +0.30/+0.35 rad (right/left) to center −2.11/−2.06, J2 by +0.10/+0.15 rad; all large steps are now ≤ 0.70. No other trajectory changed. Every collected real run stayed ≤ 0.44, and the worst non-extrap trajectory is 0.43 (`step_j4_a0.2`).

- **Second real run (right, 3 reps requested):** rep 0 of J1–J5 completed. Real vs fitted sim, moving joint:

  | Step | Peak dq real / sim | Limit ratio real / sim | RMSE / max error |
  |---|---|---|---|
  | J1 0.5 | 1.65 / 1.55 | 0.63 / 0.59 | 7.4 / 34 mrad |
  | J2 0.5 | 1.63 / 1.58 | 0.73 / 0.70 | 10.0 / 42 mrad |
  | J3 0.5 | 1.62 / 1.58 | 0.62 / 0.60 | 10.1 / 36 mrad |
  | J4 0.5 | 1.75 / 1.59 | 0.78 / 0.69 | 8.3 / 39 mrad |
  | J5 0.35 | 2.15 / 2.54 | 0.41 / 0.48 | 5.4 / 29 mrad |

  Final positions agree to 1–3 mrad; the error is in the transient (the real arm rises ~20 ms faster on J1–4).
- **J6 0.35 stopped by the suite watchdog:** 3.59 rad/s against a cap of 3.34, i.e. 1.0 of the position-dependent limit. The sim predicted 2.43. The real commanded torque hit ±12 Nm, and the real dq swung back and forth (3.19 → −0.05 → 1.30 rad/s at 20 Hz) while the position tracked the sim within ~20 mrad without ringing. This looks like high-frequency vibration in the measured velocity, fed back through Kd, which a rigid sim cannot show. Ruled out: fitted J6 damping/armature (zero → 2.56 rad/s), 12 Nm clamp + 1000 Nm/s rate limit + Coriolis, and 1–3 ms loop delay at a 1 ms timestep. At 0.2 rad the real/sim peak ratio is 0.99, so the effect only appears with torque saturation. **suite-v1.3:** the J6 large step is 0.25 rad (sim 1.74 rad/s, ratio 0.47; even 1.5× stays under the cap). No other trajectory changed.

- **Right arm, aggressive tier complete (suite-v1.3, 3 reps each, no reflexes or watchdog stops).** Moving-joint RMSE against the fitted sim, per rep (gains-only mean in brackets):
  - J1 7.4/7.6/7.5 (20.0); J2 10.0/10.3/9.7 (22.4); J3 10.1/10.5/10.0 (20.3); J4 8.3/7.9/7.6 (19.6)
  - J5 5.4/5.5/5.4 (12.9); J6 0.25 rad 1.0/1.1/0.9 (7.5); J7 3.5/3.4/3.4 (13.5)
  - Max error 22–43 mrad mid-move (8 on J6). Peak limit ratio real ≤ 0.78. Real rep-to-rep spread 0.3–3 mrad.
  - Reading: the fitted sim is 2–4× better than gains-only, but on J1–5 it is 3–7× worse than on the held-out small steps, and the gap is systematic (well above the rep spread). Scaling one fitted parameter on the moving joint doesn't close it: damping or friction at zero, or friction halved, all get worse, and armature at zero is unchanged. So it isn't simply "too much damping". Next candidates: velocity-dependent (Stribeck) friction, or refitting with the large steps included, then checking that the small-step held-out error stays put.

- **Left arm, aggressive tier complete (suite-v1.3, 3 reps each, no reflexes or watchdog stops).** Moving-joint RMSE against the fitted sim, per rep (gains-only mean in brackets):
  - J1 8.2/7.8/7.7 (18.8); J2 12.8/12.5/12.4 (22.3); J3 7.5/7.4/7.4 (19.2); J4 10.3/10.0/9.9 (20.1)
  - J5 2.5/2.3/2.3 (10.8); J6 1.0/1.0/1.0 (7.8); J7 2.6/2.6/2.6 (11.8)
  - Max error 7–48 mrad mid-move. Peak limit ratio real ≤ 0.76. Real rep-to-rep spread 0.1–1.9 mrad.
  - Same picture as the right arm: J1–4 are 7–13 mrad, a systematic transient gap; the wrist is 1–3 mrad. 9c.1 data collection is done for both arms.

- **Large-step gap on J1–4: it's the torque rate limit, not friction.** Error shape: the sim is *ahead* of the real arm by up to 35–46 mrad around 100 ms into the move; at the first 50 ms sample, real dq is 0.3–0.5 rad/s against 0.8–1.2 in the sim. Then the real arm catches up, which is why its peak speed looks higher. The real `tau_J_d` at that sample is 18 Nm, where an unlimited PD gives 28–43 Nm. On 0.2 rad steps the two agree (14 vs 15 Nm).
  - Mechanism: RCS calls `franka::limitRate(1000 Nm/s, tau, robot_state.tau_J_d)`. If the reported `tau_J_d` is k cycles stale, each 1 ms cycle can add only 1 Nm on top of a stale value, so the effective rate is ~1000/k Nm/s. Real torque rose ~370 Nm/s. Small steps need < ~400 Nm/s, which is why the fit on small steps never saw the effect.
  - Test (`matching/ratelag_probe.py`): a 1 kHz torque-level model = PD on the 500 Hz ramp, limitRate against tau_J_d `lag` cycles old, then the 12/87 Nm clamp; fitted friction/damping/armature/bias unchanged. Moving-joint RMSE in mrad, lag 0 → lag 2:
    - Right J1–4 0.5 rad: 7.4/10.0/10.0/8.2 → 2.4/2.8/4.3/2.8.
    - Left J1–4 0.5 rad: 8.2/12.8/7.5/10.3 → 3.7/4.0/3.4/4.1.
    - Wrist steps, 0.2 rad steps, 0.05 rad steps, multi_sines and multi_p2p: unchanged or slightly better.
    - A plain 350 Nm/s rate limit with no lag fits about as well.
  - Speed-dependent friction is not needed for this gap. Remaining 2.5–4 mrad, and J5 on the right arm (5.4), are open.
  - Next: make the lag (or effective rate) a harness option and fit it jointly per arm; then decide how to bring it into RCS. The RCS sim uses MuJoCo position actuators, so this needs a torque-level actuator path in SimRobot.

- **Fit in the harness (`fit.py lag` → `reports/fit_lag.json`).** `SimMatchConfig.torque_ctrl` / `tau_rate` / `tau_lag` / `torque_limit` make `SimBackend` run the real joint controller at 1 kHz on torque actuators: PD on the 500 Hz ramp, limitRate, clamp. In position mode it reproduces the earlier results exactly.
  - Candidates: lag 0–5 cycles at 1000 Nm/s, and rate 250–700 Nm/s at lag 0, on top of the unchanged §7 parameters. Scored on rep 0 of the J1–4 0.5 rad steps.
  - Best: a plain **300 Nm/s rate limit, no lag**, the same on each arm alone (lag 2 is second best: 3.48 mrad).
  - J1–4 large-step RMSE goes from 8.98 → 2.77 mrad on the right arm and 9.90 → 3.41 on the left; reps 1–2 match rep 0. Chosen on one arm and scored on the other: 2.77 / 3.41 vs 8.94 / 9.71 without it. Refine: 280/300/320 Nm/s → 3.23/3.11/3.16 mrad.
  - Wrist large steps are unchanged (3.8 / 2.2 mrad).
  - Full non-aggressive suite, all reps: per-joint and EE medians within ±0.1 mrad of position mode, worst single trajectory +0.14 mrad (`step_j7_a0.2` left), so the §7 joint parameters need no refit. Right test J1–7 1.43/1.18/1.26/1.24/2.87/0.47/1.69 mrad, EE 1.18 mm; left 1.54/1.12/0.93/1.77/1.43/0.47/0.97, EE 1.21 mm.
  - Reading: the real arm's torque rises at most ~300 Nm/s (vs libfranka's 1000), consistent with limitRate working against a tau_J_d that lags the command. Whether it's a lag or a hard rate can't be told apart at 20 Hz.
  - Open: bring this into RCS (torque-level actuator path in SimRobot); the remaining 2.8–3.4 mrad and right J5.

- **Ported into RCS (uncommitted, branch `controller-matching`).** `SimRobotConfig` options:
  - `joint_torque_control`: the joint PD runs every physics step as a torque-level controller. The arm's actuators become torque motors (gain 1, no bias, no ctrl limits); `joint_bias_torque` is added after the limits.
  - `joint_torque_rate` [Nm/s]: like `franka::limitRate`, against the torque of the previous step.
  - `joint_torque_limit` [Nm]: the clamp.
  - `joint_interpolation_period` [s]: the ramp setpoint updates on a fixed grid (0.002 = the real 500 Hz).
  - `set_config` now starts from the MJCF actuators each time, so the modes can be switched back and forth.
  - `EmptyWorldFR3DuoMatched` / `rcs/duo-matched` turns all of this on with `FR3_DUO_TORQUE_RATE = 300` and `FR3_REAL_TORQUE_LIMIT`, at a 1 ms physics step (`create_model` sets the MjSpec timestep). The 2 ms step was up to 0.3 mrad worse on the large steps.
  - Acceptance (`rcs_native_check.py --aggressive`, now against the torque-mode harness at the fitted rate): RCS env.step vs harness, worst 0.0020 mrad (right) / 0.0016 mrad (left) over 129 runs each, all 43 + 7 large-step trajectories × reps. PASS (tol 0.1).
  - Tests: `test_sim_matching.py` 18 pass. Interpolation tests now run with torque control off; new `TestTorqueControl` covers setup, rate limit, clamp, the PD on the 500 Hz setpoint, and switching back. A real `step_j4_a0.5` replay is added per arm (< 5 mrad; ~3 with the rate limit, ~8–10 without).
  - Other sim test files pass when run file by file. Run together in one pytest process, 15 tests fail with "Failed to make the EGL context current", with or without the matching tests: a render-context issue on this machine, not this change.

#### 9c.2 Isaac backend

Question: can Isaac Sim/Lab reproduce the same real logs, and with which parameters?

1. **Decide the stack first:** Isaac Lab version, where it runs (it needs an RTX GPU; this machine's GPU is shared and often fully used), and whether it lives in RCS or next to it. RCS has no Isaac integration today.
2. **Backend.** An `IsaacBackend` with the same interface as `SimBackend` (`reset(q0)`, `command(q)` at 20 Hz, `read()`): FR3 + Robotiq + D405 mount articulation on the tilted duo base, gravity off for the payload or gravity compensation equivalent, joint drives with the real Kp/Kd (PhysX drives are implicit PD: verify that the effective gains match an explicit PD at the chosen physics rate), the 50 ms target ramp in the decimation loop, joint friction, armature and a constant bias effort.
3. **Same pipeline.** `metrics.py` (an Isaac row) and `fit.py` with the Isaac backend, on the existing 216 real runs. No robot time.
4. **Expect different values.** PhysX joint friction isn't MuJoCo's frictionloss, so the fitted numbers won't transfer. Report per-simulator parameter sets.

#### 9c.3 Cartesian control (OSC)

**Continued in `osc_sysid_plan.md` (2026-12-14):** option B (RCS OSC on the robot, its law ported to every sim), MuJoCo port done (`matching/osc.py`), then real OSC tests, sim-to-sim with IsaacLab, Isaac sysid, and later an RCS Isaac backend.

Question: in Cartesian mode the real arm runs a different controller. How well can the sim reproduce it?

What the real controller does (`rcs_fr3` `Franka::osc`, async mode): a 1 kHz torque-level operational-space controller. Kp 150 N/m translation and 250 Nm/rad rotation, Kd = 2√Kp, task-space inertia from the libfranka mass matrix plus a residual mass (0.1/0.5/0.5 on J5–7), error deadbands (0.1 mm, 5 mrad), a nullspace pull towards a **hardcoded single-arm posture** (`static_q_task_`), a joint-limit avoidance potential, Coriolis feedforward, and a linear pose ramp over 1/policy_rate. What the sim does: IK to joint targets, then the joint position actuators. These are different controllers, so a joint-space fit can't close this gap.

1. **Baseline as is:** run the 18 Cartesian trajectories (built, IK-checked) in the current sim, to get the "IK path" row.
2. **Prerequisite on the real side:** `static_q_task_` is a single-arm posture. On the tilted duo mount, the nullspace term may pull the elbow away from the duo home. Measure the nullspace drift in the real logs. If it's large, make the posture configurable in `rcs_fr3` (set to `FR3_DUO_<ARM>` home); that's a real-controller change, so decide it before collecting.
3. **OSC in the sim:** a Cartesian mode in `SimRobot` that computes the same control law every physics step (2 ms) from MuJoCo's mass matrix, Jacobian and bias forces, and applies torques (motor actuators or `qfrc_applied`), with the same pose ramp, deadbands, nullspace and avoidance terms. The plant (friction, armature, bias) comes from the joint fit unchanged. If the OSC sim then matches without refitting, that's strong evidence the plant model is right.
4. **Suite additions:** the current Cartesian suite is translation only. Add orientation steps and sines (roll/pitch/yaw, ≤ 0.1 rad), since Kp_r differs. Small amplitudes first (1 cm, 0.05 rad).
5. **Safety:** OSC has no joint-space target to watchdog. Watch EE error, EE speed, joint speed and elbow drift. Predict every trajectory with the OSC sim first, and refuse anything outside the margins.
6. **Metrics:** per-axis EE position and orientation error, Cartesian step and chirp metrics, and the nullspace joint drift.
7. **Port:** `ControlMode.CARTESIAN_*` in `EmptyWorldFR3DuoMatched` maps to the sim OSC.

**Nullspace posture ✅ (2026-12-14, uncommitted in `rcs_fr3`):** `FrankaConfig.nullspace_q` / `nullspace_kp` (defaults: the old hardcoded deoxys posture, gain 1) replace `static_q_task_` in `Franka::osc`. `FrankaDuoEnv` sets each arm's `nullspace_q` to its `FR3_DUO_<ARM>` home (the arms are tilted ~50° on the duo mount; the old posture was up to 0.92 rad (right J5) and 1.73 rad (left J7) from home). Rebuilt and read back through `LabFrankaDuoEnv`. Not yet run on hardware.

**RCS OSC vs. FrankaTwin `osc_shm` (FrankaTwin v0.3, `src/osc_shm.cpp`, sim `isaaclab_sysid/.../franka_sysid/control.py`):**

| | RCS `Franka::osc` | FrankaTwin `osc_shm` (real) and `task_impedance` (sim) |
|---|---|---|
| Law | `τ = Jpᵀ Λp (Kp ep − Kd Jp q̇) + Joᵀ Λo (Kr eo − Kd Jo q̇)`: decoupled apparent mass | `τ = Jᵀ [Kp ep − Kd v; Kr eo − Kd ω]`: no Λ |
| Gain units | Kp acts on acceleration (scaled by Λ): 150 / 250 | stiffness directly: 200 N/m, 20 Nm/rad (sysid runs at 200/20 and 500/30) |
| Kd | 2√Kp | 2√Kp |
| Mass matrix | libfranka M + residual 0.1/0.5/0.5 on J5–7 | not used |
| Orientation error | `−R·vec(q_des⁻¹ q_cur)` ≈ θ/2, so the effective rotational stiffness is Kr/2 | `2·vec(q_des q_cur⁻¹)` ≈ θ |
| Deadbands | 0.1 mm position, 5e-3 on the quaternion vector (≈10 mrad) | none |
| Nullspace | `N·kp_ns(q_ns − q)`, no damping (now duo home, see above) | none (sim has an optional one, off) |
| Joint limits | avoidance potential 0.1–0.25 rad from limits, torque cut within 0.1 rad | none (libfranka's own limits) |
| Coriolis | yes | yes (optional) |
| Target | linear pose ramp from the previous goal over 1/policy_rate, 500 Hz stairs | zero-order hold, no ramp |
| Command rate | 20 Hz | 50 Hz |
| Torque rate | `franka::limitRate` 1000 Nm/s against the reported `tau_J_d` | own slew 800 Nm/s against its previous command |
| Clamp | 87/12 Nm | 87/12 Nm real, 100 Nm in sim |
| Collision thresholds | RCS default (20) unless `allow_high_collision` (100) | 100 Nm / 100 N |
| EE frame | `tcp_offset` (duo default: Robotiq, 0.1493 m) passed as F_T_EE | Desk EE (`kEndEffector`); identity on this rig, so the flange. Sim uses the Franka Hand fingertip |
| Payload | Desk | Desk or `setLoad` |

The two controllers are different control laws, so FrankaTwin's fitted plant is only valid under the law used in its sim, and the sim law must match the law the real robot runs at deploy time.

FrankaTwin's sysid differs from ours too: IsaacLab/PhysX (not MuJoCo), gravity off on the arm, a Franka Hand USD (the Robotiq + D405 payload is not modeled), an upright base (irrelevant with gravity off), 29 parameters (per joint: armature, static Coulomb, dynamic ratio, viscous; plus one global 0–4 ms motor delay), CMA-ES with a loss on q, q̇ and EE pose, and chirp and multiband excitation. There is no bias torque and no target ramp. Logs: 50 Hz or 1 kHz CSV with a JSON sidecar (`q_init`, anchor pose, gains).

#### 9c.4 Contact and grasping

Question: does the matched sim behave like the real arm when it touches things and carries things?

1. **Prerequisite, absolute calibration:** contact needs object poses in the robot frame, and the base-to-base distance and TCP are still unmeasured (§2). Touch-probe with the TCP (guide the arm by hand to ≥ 3 points on the table and a fixture, record `O_T_EE`). That gives the table plane, the fixture pose and, from both arms probing the same points, the base-to-base transform. It also lets the dual-arm clearance limit drop back from 10 cm.
2. **Gripper:** command open and close at several speeds and forces and record the width over time (Robotiq status). Compare with `SimGripper`, and fit the actuator gain, damping, force range and command-to-width mapping.
3. **Grasp and carry:** grasp calibrated masses (e.g. 0.2/0.5/1.0 kg, not entered in Desk, the same as a policy would) and rerun a few held-out multi-joint trajectories. Neither controller knows the object, so the sim must not gravity-compensate it either: check how `add_gravcomp` treats attached objects. No refit; the bias and tracking change should follow from the object mass.
4. **Static contact:** low-speed joint targets that press the fingertips onto a rigid fixture (a few mm past contact). Compare the steady-state `tau_J` and `O_F_ext_hat_K` with the sim's contact forces, and fit `solref`/`solimp` of the contact pair. Use conservative collision thresholds (no `allow_high_collision`) and small penetration targets.
5. **Out of scope here:** deformable and articulated objects, friction and slip of specific objects, and tactile sensing (`rcs_tacto`/`rcs_taxim`).
