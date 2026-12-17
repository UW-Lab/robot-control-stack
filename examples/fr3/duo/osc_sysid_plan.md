# FR3 duo: OSC matching, sim-to-sim and IsaacLab sysid

Dec 14, 2026 (status updated Dec 16) · @daphc · RCS fork `controller-matching` (`b42b2748` nullspace, `9af7c319` sysid YAML; this file lives in `examples/fr3/duo/`) · follows `fr3_real2sim_controller_matching.md` (§1–9, joint space)

## Goal and decisions

Policies are trained in **IsaacLab** and deployed on the real duo FR3s through **RCS's OSC** (`rcs_fr3` `Franka::osc`, async, 20 Hz). Before sim2real, the IsaacLab plant has to be identified **under that controller**, so that the policy sees the same closed loop in training and on hardware.

- **Controller (option B, decided 2026-12-14).** The real robot keeps RCS's OSC. Every simulator gets an exact port of that law. FrankaTwin's `osc_shm` (`τ = Jᵀ F`, no Λ, no nullspace, 50 Hz zero-order hold) is **not** used on the robot. Its sysid tooling (IsaacLab replay, CMA-ES) is reused with RCS's law plugged in.
- **Two simulators, one law.** MuJoCo (RCS's sim, already matched in joint space to ~1.2 mrad) is the reference implementation. IsaacLab is checked against it sim-to-sim, then fitted and validated directly against **real** RCS-OSC logs. Sim-to-sim is for finding port bugs and simulator differences. It never replaces validation against real data, because fitting Isaac only to MuJoCo would stack MuJoCo's residual (and its frictionloss artifacts) on top of Isaac's.
- **Two threads (decided 2026-12-16).** The RCS Isaac backend with the OSC controller (§4, §7) is developed in parallel by a separate thread and merged later. This thread finishes the MuJoCo/real side: the identified model (§5, exported as `sysid/*.yaml`), the rig calibration, gripper, dual-arm and task-workspace checks (§9), and the deployment plan (`osc_deploy_plan.md`). The pieces here (control-law port, suite, metrics, acceptance checks, YAML) are written so the Isaac thread can consume them unchanged.
- **Frame for identification:** the flange (`tcp_offset` = identity on the real arm during matching runs). Flange FK is verified to float precision (§2 of the joint plan). The Robotiq TCP is not, so the TCP comes back only for deployment, once it's calibrated (§8).
- **Nullspace posture:** each arm's `FR3_DUO_<ARM>` home, not deoxys' single-arm upright posture (the arms are tilted ~50° on the duo mount).

## Controller diff: RCS OSC vs. FrankaTwin

Full table: §9c.3 of the joint plan. What matters for the port:

| | RCS `Franka::osc` (deploy) | FrankaTwin `osc_shm` / sim `task_impedance` |
|---|---|---|
| Law | `Jpᵀ Λp (Kp ep − Kd Jp q̇) + Joᵀ Λo (Kr eo − Kdr Jo q̇)`: **separate** translation and rotation Λ blocks, not the full 6×6 Λ | `Jᵀ [Kp ep − Kd v; Kr eo − Kdr ω]`, no Λ |
| Gains | Kp 150 (×3), Kr 250, Kd = 2√Kp, in acceleration units | 200 N/m, 20 Nm/rad, in stiffness units |
| Mass matrix | libfranka model (rigid body, Desk payload) + residual 0.1/0.5/0.5 on J5–7 | not used |
| Orientation error | `−R·vec(q_d⁻¹ q)` ≈ θ/2, so Kr acts as Kr/2 per rad | `2·vec(q_d q⁻¹)` ≈ θ |
| Deadbands | 0.1 mm, 5e-3 on the quaternion vector (≈10 mrad) | none |
| Nullspace | `N·kp_ns·(q_ns − q)`, kp_ns 1, **no damping** | none |
| Joint limits | avoidance potential 0.1–0.25 rad from the limit table, torque cut within 0.1 rad | none |
| Target | linear / slerp ramp from the previous goal over 1/policy_rate, 500 Hz steps | zero-order hold |
| Torque | Coriolis feedforward, `limitRate` 1000 Nm/s against reported `tau_J_d` (effective ~300 Nm/s per the joint fit), 87/12 Nm clamp | Coriolis, own 800 Nm/s slew, 87/12 Nm clamp (100 Nm in sim) |

## 1. MuJoCo port of RCS's OSC ✅ (2026-12-14)

Code: `matching/osc.py` (`SimOSCBackend`, `OSCConfig`), checks in `matching/osc_sim_check.py` → `matching/reports/osc_sim_check_{right,left}.json`.

- Runs the real law every 1 ms physics step on the joint-fit plant (`fit.fitted_cfg` + the fitted 300 Nm/s effective rate limit, motor actuators, gravcomp as libfranka's gravity compensation, constant bias torque).
- Controller mass matrix = MuJoCo's arm mass matrix **minus the dof armature** + residual mass, because libfranka's model is rigid-body only. This is a modelling assumption (sim-only switch `ctrl_mass_armature`) to revisit if real data disagree. The same rule applies to the Isaac port: the controller must not see the fitted armature, or every sysid iteration would also change the controller.
- Interpolator: an exact copy of `LinearPoseTrajInterpolator` in integer milliseconds, including its timing quirk: the ramp starts one tick after the command and reaches 49/50 of the step by the next command.
- **Correctness check (`ideal`):** frictionless plant, controller M = plant M, no deadbands, rate limit or residual mass, and the full 6×6 Λ. This must give the decoupled linear system `ẍ = Kp(x_d − x) − Kd ẋ` (rotation: `θ̈ = Kr sin((θ_d − θ)/2) − Kdr θ̇`). Result on both arms, all six axes: within 0.06% of the reference, off-axis ≤ 0.2%. The Jacobian matches finite differences to 2.4e-7.
- **RCS's real law on the same ideal plant** (separate translation/rotation Λ): 2–7% from the ideal response, up to 8% off-axis and 3.6% overshoot (translation along x). The Isaac port has to reproduce this, so it is a check item for §3, not something to fix.

### Predictions with the fitted plant (both arms, flange, Kp 150 / Kr 250)

- **Friction dominates.** 1 cm steps stop at 32–76% of the way (2–7 mm static error), 3 cm steps at 75–95%. Rotation steps of 0.05 rad stop at 0–80% (up to 50 mrad short). Rotation is stiff only to Kr/2 and sits behind the 10 mrad deadband. Expect the real data to be stick-slip dominated as well, which is good for identifying friction and bad for millimetre tracking.
- **Suite tracking:** 6–8 mm RMSE on steps, 9–11 mm on sines, 22–57 mrad peak orientation error.
- **Safety margins:** peak TCP 0.12 m/s, joint speed ≤ 0.43 rad/s (≤ 20% of the position-dependent FR3 limit), torque ≤ 9 Nm, clearance along the **predicted** joint path ≥ 13.1 cm (right) / 18.9 cm (left), all within the joint-limit margins.
- **Nullspace drift** (resolved by `osc-20hz-v2`, §2.6: kp 10, kd 2√10). Holds are stable with either posture (≤ 2 mrad, ≤ 1 mm in 20 s; friction holds the elbow). During motion, though, the elbow self-motion drifts 0.1–0.7 rad (mostly J1) and stays there:

| right / left, final J1-dominant drift [rad] | `side_y_sines` | `home_y_sines` | `side_x_steps` |
|---|---|---|---|
| deoxys posture | 0.73 / 0.16 | 0.39 / 0.03 | 0.16 / 0.02 |
| duo home posture | 0.38 / 0.28 | 0.14 / 0.06 | 0.10 / 0.06 |
| no nullspace term | 0.48 / 0.13 | 0.31 / 0.18 | 0.05 / 0.02 |

  The duo posture halves the drift on the right arm but not on the left. The cause is that the nullspace term is 1 Nm/rad with no damping, which is weaker than the ~1 Nm joint friction, so friction decides where the elbow ends up. For a policy that means the arm configuration depends on history. Options at the time: raise `nullspace_kp` and add nullspace damping, or accept the drift and randomize it in training. **Decided 2026-12-15: the former (`osc-20hz-v2`, §2.6).** Either way, the sim must reproduce it, and the per-trajectory joint-path clearance has to come from the OSC prediction, not the IK path.

## 2. Real OSC tests (same structure as the joint tests)

Freeze **`osc-20hz-v1`** in `matching/config.py` (new `CONFIG_VERSION`, logs never mixed with `jsc-20hz-v1`): async, `policy_rate` 20, kp_p 150, kp_r 250, `nullspace_q` = duo home, `nullspace_kp` 1, `tcp_offset` identity, default collision behavior, torque limit 87/12. Desk is unchanged (payload, mount, F_T_EE identity).

1. **Backend and runner.** `RealOSCBackend` with `set_cartesian_position` (flange in base). Transfers (home ↔ start pose) stay on the joint controller: stop it, then start the OSC fresh at the current pose (`blocking_move_on_start` False, so there's no approach move). The Cartesian runner logs per tick: wall and robot time, target pose, `O_T_EE`, q, dq, `tau_J`, `tau_J_d`, success rate. Watchdog: TCP error (> 5 cm / 0.3 rad), TCP speed (> 1.5 × predicted, floor 0.15 m/s), joint speed (> 1.5 × predicted and ≤ 50% of the FR3 limit), elbow drift (> predicted + 0.2 rad). Each trajectory gets its limits from the §1 sim prediction, like the joint suite.
2. **Sim dry run** of the exact runner on `SimOSCBackend`, then a 10 s real smoke test (OSC hold at home).
3. **OSC hold** (the analogue of the two-sided hold): at the suite's 3 base poses, approach each from ±1 cm per axis and ±0.05 rad about each axis, then hold 10 s. This gives static offsets vs. approach direction (the Cartesian friction band), the deadband effect, and nullspace drift at rest. Compare with the sim prediction before running the suite.
4. **Suite `osc-suite-v1`.** The 18 existing translation trajectories plus:
   - orientation steps (±0.05, ±0.1 rad) and sines (0.05 rad at 0.25 / 1 Hz) about each axis at the 3 bases
   - FrankaTwin-style excitation at the deploy gains: a low chirp (0.1 → 0.7 Hz) and a multiband (3 tones per axis), scaled to ≤ 0.12 m/s TCP and ≤ 20% of the joint speed limit in the §1 prediction
   - Split: steps at 3 cm and every multiband run are held out. Every trajectory is checked on the predicted OSC joint path (clearance ≥ 5 cm, limit margin), not just the IK path.
5. **Collect** 3 repetitions per arm (right first). `--resume` and the communication-violation recovery from `suite.py` carry over. The real-vs-real spread is the noise floor.
6. **Converter** (Isaac thread only; not needed for the MuJoCo/real side) from our logs to FrankaTwin's CSV + sidecar (`schema_version` 2: `q_init`, anchor pose, gains, and an added `controller: rcs_osc` block with the full `OSCConfig`). We keep our `.npz` as the source of truth.

**Status (2026-12-14, historical): steps 1–3 ready in sim. All of §2 has since run on both arms; see the dated blocks below.**
- `config.py`: `OSC_CONFIG_VERSION = "osc-20hz-v1"` + `OSC`; `run_metadata(..., controller="osc")` tags logs with it.
- `osc_runner.py`: `RealOSCBackend` (joint controller for transfers, RCS OSC for poses, `stop_control_thread` on every switch; refuses to start unless `nullspace_q` is the duo home and Desk F_T_EE is identity), `SimOSCRunnerBackend` (same switching on the torque-level sim), and `CartRunner` (watchdog on TCP position/orientation error, TCP speed, joint speed as a fraction of the FR3 limit, joint drift since the OSC phase started, joint-limit margins; limits = 1.5 × the sim prediction, with floors and caps). `backends.RealBackend` got a `_configure` hook; the joint path is unchanged.
- `osc_hold.py`: the §2.3 protocol. It sim-checks the base poses, predicts the whole run in sim, derives the watchdog limits, checks clearance along the predicted joint path, then asks before moving the robot. Sim run and prediction agree exactly. Watchdog aborts and controller switches were tested in sim (largest torque change across a switch 1.3 Nm, |dq| ≤ 0.001 rad/s).
- Prediction (right / left, all 3 bases, ~5.5 min): peak TCP error 15 mm / 77 mrad, TCP speed ≤ 0.04 m/s, joint speed ≤ 7% of the limit, joint drift ≤ 0.06 rad, clearance ≥ 13.2 / 18.9 cm. Expected Cartesian friction band 0.6–3 mm and 5–15 mrad, biases up to 3 mm / 11 mrad.
- First real run: `python osc_hold.py --backend real --arm right --bases home` (~2 min), from `sudo -iu xxl`, after `home_arm.py right`.

**First real OSC hold ✅ (2026-12-14, right arm, home base, `logs/osc_hold_20261214-221112_real_right*`, `reports/osc_compare_osc_hold_20261214-221112_real_right.json`):** clean run (50.00 ± 0.01 ms, success rate 1.000, SCHED_FIFO 99), no watchdog trips. `osc_compare.py` replays it open loop in sim (joint-fit plant, **no refit**) from the measured OSC start state:
- **Translation matches:** bias within 0.3 mm on every axis (real −0.88/+0.79/−2.25 mm vs. sim −0.92/+1.07/−2.30), friction band within 0.6 mm (2.90/2.15/1.44 vs. 3.05/1.63/2.07), fraction of the 1 cm step reached within 0.06, rise times within ~0.1 s. TCP position RMSE over the whole run 0.8 mm (max 2 mm); tau_J_d RMSE ≤ 0.27 Nm.
- **Rotation mostly matches:** rot_y/rot_z bias and band within 1.4 mrad. **rot_x is the exception:** real band 3.9 vs. sim 9.4 mrad, bias −6.3 vs. −8.5. TCP orientation RMSE 6 mrad, on the scale of the 10 mrad orientation deadband, where friction and the deadband together decide where the arm stops.
- **Nullspace drift: same joints and signs, the sim drifts ~1.5× more** (J1/J3/J5 real +15/−18/−11 mrad, sim +24/−25/−15 over the 91 s OSC phase).
- The pre-run prediction (started exactly at home) is within 0.1 mm / 0.1 mrad of the replay, so start-state differences don't matter here.
- So far, the joint-space plant carries over to the OSC without refitting, as hoped in §3. Still missing: the real-vs-real noise floor (one repetition), the fwd/side bases and the left arm.

**fwd + side bases ✅ (2026-12-14, right arm, `logs/osc_hold_20261214-221957_real_right*`):** clean (success rate ≥ 0.99, no trips). Open-loop replay with no refit:
- **Translation matches at all three bases:** bias within 0.8 mm, band within 0.8 mm, fraction of the step reached mostly within 0.1, TCP RMSE 1.1 mm.
- **Rotation:** the rot_y band is ≈10 mrad in real and sim at every base. That is the orientation deadband (5e-3 on the quaternion vector ≈ 10 mrad), not friction, so it carries no information. The rot_x band is about half the sim's at all three bases (3.9/3.0/7.9 vs. 9.4/6.0/14.6 mrad). rot_z is mixed (side: bias +7.2 vs. −0.6 mrad, band 2.9 vs. 8.9).
- **Nullspace drift is history-dependent:** at side it matches closely (J1/J2/J3 +48/+27/−42 real vs. +49/+26/−41 sim); at fwd it doesn't (J1 +6 vs. +22, J6 +20 vs. 0).
- **A per-joint friction sensitivity test (sim, each joint's friction × 0.5) is inconclusive.** Running only the rotation channel already changes the sim's rot_x band from 9.4 to 5.1 mrad at home, because the stick state left over from earlier phases changes. Halving one joint's friction moves the bands non-monotonically (J5 × 0.5: rot_x 5 → 18 mrad). Rotation offsets inside the deadband depend on history, so one repetition can't show whether the rot_x gap is systematic. Next: repetitions for the noise floor. For identification, rely on the moving trajectories (suite, chirp/multiband) rather than the static OSC bands.

**Repetitions and noise floor ✅ (2026-12-14, right arm, 2 repetitions per base, `matching/osc_reps.py` → `reports/osc_reps_right.json`):** the full-protocol run `osc_hold_20261214-223513` plus the two partial ones. Tick by tick, relative to each run's anchor:

| Base | Real vs. real: TCP pos / rot | Real vs. sim replay: TCP pos / rot |
|---|---|---|
| home | 1.09 mm / 5.1 mrad | 0.82–1.12 mm / 5.4–6.0 mrad |
| fwd | 0.48 mm / 5.7 mrad | 1.27–1.28 mm / 5.4–6.7 mrad |
| side | 0.49 mm / 3.0 mrad | 0.83–0.88 mm / 9.9–11.3 mrad |

- **Translation is at or near the noise floor (1–2.7×) with no refit.** One small systematic offset: fwd pos_x bias real −0.28 vs. sim −1.05 mm in both repetitions.
- **Real rotation offsets are reproducible** (e.g. side rot_x bias −15.96 / −15.75 mrad, rot_z +7.15 / +7.95), so the sim's gap is systematic, not scatter: side rot_x bias −9.3, rot_z −0.6, rot_z band 8.9 vs. 2.9; the rot_x band is larger in sim at every base (6–15 vs. 3–8 mrad).
- **Real nullspace drift is reproducible** where it is large (side: J1–J4 within 2 mrad between repetitions, and the sim matches J1–J4), but the sim misses the **wrist** (side J5/J6/J7 real −16/−30/+21 vs. sim −30/−39/+16; fwd J6 real +19 vs. sim −0.5 mrad).
- **Sensitivity (sim, frictionless RCS OSC):** a 0.1 Nm constant torque error on J5 moves the TCP orientation by 6.4 mrad (J6/J7 2.4, J1–J4 0.4–2.1) but the position by ≤ 0.5 mm, at all three bases. So the OSC's rotation channel is a very sensitive probe of wrist torque errors, while translation barely sees them. The side-base rotation gap (6.5 / 7.7 mrad) corresponds to about 0.1 Nm on J5. This matches the joint fit's known weak point: J5's real steady-state offset depended on configuration, and a constant bias couldn't represent it (§7 of the joint plan). **Hypothesis:** a configuration-dependent wrist torque error (payload CoM or wrist inertial parameters on the tilted mount), not friction. Test it offline by fitting a payload mass/CoM correction (or a gravity-torque error term) jointly to the joint two-sided hold, the joint suite's static offsets and these OSC biases.
- **Consequence for the IsaacLab sysid (§5):** FrankaTwin's parameters (armature, Coulomb, viscous, delay) can't represent this. A per-joint constant bias isn't enough either, because the error changes with the pose. Add a configuration-dependent term, or fit the payload, and weight the orientation loss.

**Payload / gravity-model hypothesis: rejected (2026-12-14, `matching/payload_fit.py` → `reports/payload_fit_right.json`).**
- **Data:** 11 static poses, i.e. the 5 two-sided joint holds plus 6 OSC-hold bases. tau_J_d is averaged over the approach directions to cancel friction. Model: per-joint constant + payload mass and first-moment error (gravity of the tilted mount). The payload (1.204 kg in Desk) is the Robotiq 2F-85 (0.893 kg) + D405 mount (0.235) + D405 (0.076) from the MJCF, so the coupling plate and cables aren't included.
- **Result:** the payload correction makes the leave-one-pose-out error worse (J5 0.119 → 0.148 Nm) with an implausible CoM shift (−28 mm y, +47 mm z), and wants only −0.04 kg of mass. Link 5 / link 6 first-moment errors help J5 slightly (LOO 0.08) but hurt J2/J3, and none explains the outliers.
- **Confound found:** during the OSC holds J5 barely moves (7–16 mrad range, moving 2–3% of the time) and its torque (−0.35…+0.25 Nm) stays inside its ~0.83 Nm friction band. The OSC-hold J5 "gravity error" is leftover stiction, not gravity. The only clean pose dependence is the joint hold's `wrist` pose (J5 +0.33 vs. ~+0.08 Nm elsewhere), a single pose.
- **Creep: not the cause either.** Over the last 4 s of each hold, the joints move ~1 mrad in both: the sim's J1 creeps ~1.1 mrad (real 0.1), the real J6 0.5–1.2 mrad (sim 0.4–1.2). TCP rotation drift within holds is 0.6–1.3 mrad real vs. 1.1–1.5 sim, far below the 7 mrad gap.
- **Remaining explanation:** where the wrist sticks after each approach, i.e. the stick-slip transition (static vs. kinetic friction). MuJoCo's frictionloss has one level. FrankaTwin's parameterization (μ_static + dynamic ratio + viscous) targets exactly this. Next test: a static/kinetic friction model on the wrist joints in the harness's torque loop (it already runs per 1 ms), fitted on the joint data, then rescored on the OSC holds. A dedicated static gravity dataset (two-sided holds over many wrist orientations, ~8 min per arm) only if the friction model doesn't close the gap.

**Stick-slip friction: rejected too (2026-12-14, `matching/fit_stiction.py` → `reports/fit_stiction.json`; rescoring → `reports/osc_reps_{right,left}_stiction.json`).** Static level = ratio × kinetic while |dq| < stick_vel, switched every 1 ms step and fitted per joint on the joint TRAIN data of both arms. Ratio ≈ 1.00–1.05 on 13 of 14 joints (only right J4 reaches 1.59), held-out RMSE unchanged within ±0.04 mrad. Rescored OSC holds of both arms are unchanged within ~0.2 mrad. The joint data show no stick-slip, and it isn't what causes the OSC rotation gap.
**Left arm (2 runs, 225001 + 230909; the 225938 run aborted on a communication reflex while the fit loaded the CPU, so don't run fits during robot runs):** real-vs-real 0.23–0.61 mm / 1.1–4.8 mrad. Same pattern as the right arm: translation is near the floor; at side, real rot_x band 3.1–3.6 vs. sim 7.5 and rot_z bias −10.5/−12.3 vs. −14.8. The elbow nullspace drift is 1.2–1.5× too large in sim.
**Next hypothesis: rotational apparent mass.** Translation matches but rotation doesn't, on both arms. Rotational stiffness goes through Λo, which depends on the wrist and payload inertia (libfranka uses Desk's I_load, the sim uses the MJCF inertias). Test: compare libfranka's mass matrix (read at the logged poses, no motion) with the sim's.

**Model check: libfranka = MJCF (2026-12-14, `matching/mass_compare.py` + `tools/franka_model_dump.cpp`, read-only on both arms; `reports/mass_compare_{right,left}.json`).** At the 40 hold poses per arm, libfranka's mass matrix (with Desk load: 1.204 kg, I diag 1.08/1.58/1.41 g m²) matches the MJCF's to ≤0.1% (J7 −0.1%). Λp and Λo ratios are 1.000, and gravity agrees within 1 mNm under the same gravity vector. Rotational apparent mass is rejected. Real `Franka::osc` and the port are identical (deadbands per base-frame component, 1e-4 / 5e-3). Model and law being identical, the rotation gap is in the plant: wrist joint friction / torque tracking in the low-torque regime the OSC holds exercise.
**Caveat on the stick-slip fit:** its parameterization forced static ≥ kinetic (ratio = 1 + e^x). Nearly every joint ended at the boundary (ratio ≈ 1, stick_vel → 0), which suggests the optimum lies on the other side: lower friction near zero velocity (smaller band, as observed). Next test: refit with the ratio free on both sides.

**Stick-slip v2, ratio free (2026-12-14, `reports/fit_stiction_v2.json`, `osc_reps_{right,left}_stiction.json` now = v2).** The fit picks static < kinetic on most joints: wrist J5/J6 right 0.75/0.73, left J6 0.78, J7 0.89; elbow J2/J4 0.79–0.92. stick_vel is mostly 0.1–1 mrad/s. TRAIN RMSE −2…−8%, but held-out 0.2 rad steps are mixed (right J5 3.95 → 4.25, left J5 1.70 → 1.82): the joint data barely constrain this. On the OSC holds the right arm improves partly (side rot 10.8–12.1 → 8.7–10.0 mrad, side rot_x band 14.8 → 12.7 vs. real 5.8–7.9; home 6.4–7.0 → 5.7–5.8). The left arm is unchanged (side 6.5–7.2 → 6.2–6.9). The direction is right, but a ±10–25% low-velocity friction tweak identified from joint trajectories doesn't close the gap.
**Conclusion of §3 so far:** model, law, payload and gravity are verified identical. Translation is at the noise floor. Rotation has a 2–3× floor gap that is a wrist friction effect specific to the low-torque OSC hold regime. The joint-space data can't identify it, so it has to be fitted on OSC data itself, which is what §5 does in Isaac (FrankaTwin-style, on real RCS-OSC logs).

**Suite `osc-suite-v1` ready (2026-12-14, `matching/osc_suite.py`).** 63 trajectories per arm, ~24 min. Per base (home/fwd/side): small steps (1 cm / 0.05 rad, train) and large steps (3 cm / 0.1 rad, held out) and sines (2 cm / 0.05 rad, 0.25 + 1 Hz, train) per axis and channel; one chirp per channel (0.1 → 0.7 Hz, 3 axes at 120°, train); one 6-DOF multisine (18 tones 0.11–1.43 Hz, held out). Every trajectory starts fresh: joint ramp to the base pose, settle, new OSC at the measured pose, 1 s anchor (q_init and anchor are logged). Prediction, both arms: all 63 pass. Peak TCP speed 0.122 m/s, joint speed ≤ 20% of the limit, min clearance 13.0 cm (right) / 18.9 (left), largest elbow drift 0.37 rad (right side_pos_chirp; watchdog capped at 0.5). A sim dry run through the real path logs and records completion correctly; `--from` resumes after an abort.

**First suite run (right arm, home base, 2026-12-15, log 000439, `osc_suite_compare.py` → `reports/osc_suite_compare_osc_suite_20261215-000439_real_right.json`).** 21/21 trajectories, 50.00 ms. One success-rate dip to 0.79 inside home_rot_x_sines, no abort. With no refit, the sim reproduces the tracking dynamics: real-vs-sim median 0.81 mm / 4.7 mrad. Sine gains are within 0.02 (pos) / 0.03 (rot_y, rot_z), lag within 1–4° (sim slightly more). Chirp and multisine gains are within 0.02–0.07; steps match within ~0.05 of the amplitude. Two findings:
- **rot_x at home barely tracks, real and sim alike:** sine gain 0.10 / 0.06 at 0.25 / 1 Hz, steps reach 11–15% of 0.05 rad. At kp_r 250 the wrist torques stay inside the joint friction. This is a property of RCS-OSC at the deploy gains, not a sim gap, and it matters for the policy: orientation commands about this axis are largely ignored. Decide later (gains or friction compensation in the real controller, which needs a new config version).
- **Elbow (nullspace) drift during motion: the sim gives 2–3× the real** (pos_y sines J1 127 vs. 42 mrad, pos chirp 209 vs. 94, multi 129 vs. 51). The holds gave 1.2–1.5×. The watchdog prediction is therefore conservative, but J1/J3 friction under OSC motion is a sysid target.

**Right arm fwd+side suite (2026-12-15, log 002140):** 42/42, real-vs-sim median 0.93 mm / 5.9 mrad, the same picture as home. rot_x barely tracks at every base (sine gain 0.09–0.13 real). At side the real elbow drift is large too (J1 242 / 283 mrad on y sines / pos chirp); the sim there is only 1.1–1.5× the real.
**FrankaTwin profiles (2026-12-15).** Vendored unmodified (`third_party/frankatwin_excitation`, acf1600, Apache-2.0). `ft_profiles.py` reproduces their targets exactly (0 error vs. their functions at a real anchor), on their own grid at 20 Hz. They are opt-in suite families (`ft_chirp_low`, `ft_chirp_high`, `ft_multiband`) at scales 0.25/0.5/1.0. `ft_predict.py` → `reports/ft_predict.json` (sim, both arms, 3 bases). The sim's 1 ms loop now records peak raw torque and the rate-limit / clamp activity per tick.
- **x0.25:** like our suite (0.07–0.15 m/s), passes the current gate except left fwd chirp_high (0.153 m/s). Only the high chirp adds new content.
- **x0.5:** 0.14–0.32 m/s, tracking error 3–6 cm / 0.17–0.22 rad, elbow drift 0.13–0.46 rad, clearance ≥ 13.1 cm right / ≥ 16 cm left, torque ≤ 0.18 of the clamp. The high chirp is rate-limited 17–21% of the time at the plant's fitted 300 Nm/s, which is exactly the extrapolated part of the model. Needs raised caps.
- **x1:** not with the current controller. Joint excursion 0.64–0.93 rad, left fwd chirp_low clearance 7.7 cm, and left home/fwd chirp_high go unstable in sim (joint limit → avoidance/torque cut, negative clearance).
- ~~Deploy-relevant: nullspace drift grows with motion size … ~1 rad~~ **Retracted (2026-12-15):** `ft_predict`'s "drift" (and the watchdog's `q_drift`) is the peak |q − q_ref| during the trajectory, mostly the task's own joint motion, not self-motion. It is still the right quantity for the watchdog cap, but not evidence of elbow wander. Self-motion = |q_end − q_init| after returning to the anchor (as in `osc_suite_compare`); see the nullspace sweep (§2.6, `ns_sweep.py`).

**§2.6 Nullspace damping + gain → `osc-20hz-v2` (2026-12-15).** RCS: `FrankaConfig.nullspace_kd` added, law `τ += N (kp (q_ns − q) − kd q̇)`, default 0 = old behaviour (Franka.h/.cpp, pybind, stub; rebuilt). Sim port identical. Replays read each log's gains (`osc.ocfg_from_meta`), so v1 logs keep replaying with kp 1 / kd 0. Predictions use `config.OSC` (`osc.current_ocfg`).

**§2.7 Nullspace target = posture at OSC start → `osc-20hz-v3` (2026-12-16).** With the target fixed at the duo home, the sim predicted 0.39–0.49 rad of posture drift per suite run at the task bases (which are up to 1 rad from home), vs 0.04–0.09 rad at home: the kp-10 spring pulls the elbow toward home while the TCP holds, and moves links toward the table. v3 keeps kp 10 / kd 2√10 but sets the target to the joint posture at each OSC start: predicted drift at the task bases falls to 0.045–0.097 rad, and predictions at home are unchanged.
  - Real: `RealOSCBackend.command_pose` sets `FrankaConfig.nullspace_q` to the measured q (`get_config` / `set_config`) right before each OSC start; `Franka::osc()` reads it when its thread starts. No `load_parameters` in the config, so `set_config` doesn't touch Desk's payload.
  - Sim: `OSCConfig.nullspace_q_mode = "osc_start"` (fresh OSC in `SimOSCRunnerBackend.command_pose`; `reset(q0)` in replays).
  - Logs record `nullspace_q_mode`; logs without it replay as `"fixed"` (home), so every v1/v2 comparison is unchanged. The fitted plant (v2.1) doesn't depend on the target; the nullspace part of the dynamics was identified at home only, so the task-base suite pass also validates it elsewhere.
  - Not yet run on the real robot: the first `osc_suite.py --backend real` run exercises the `set_config` path.
Sweep (`ns_sweep.py` → `reports/ns_sweep.json`, sim, both arms, home/side, 4 FrankaTwin + 4 suite trajectories). Self-motion = |q_end − q_init| after the 2 s hold back at the anchor; spread = history dependence of the end configuration at a base:
- **home** (start = posture target): kp 1/kd 0 self-motion 0.14–0.21 rad, spread 0.10–0.14. **kp 10/kd 6.3: ≤ 0.03–0.06, spread 0.05**, tracking unchanged (6.40 vs 6.38 mm, 24.9 vs 24.3 mrad). kp 20/40 give little more. kd matters little (2…12 similar). kd alone at kp 1 does not help. No oscillation (jerk, dq unchanged).
- **side** (start 0.36 rad from the posture target): with kp ≥ 5 the arm is pulled ~0.2 rad toward the posture in every trajectory (consistent, so spread falls from 0.26–0.28 to ~0.10 at kp 10). Cost: suite tracking at side gets worse, pos 6.5–7.1 → 7.0–8.2 mm, rot 26 → 32–38 mrad (the pull leaks through friction / the decoupled law). Deploy-relevant: away from the posture target a stiffer nullspace costs task accuracy. Option for later: a posture target nearer the task workspace.
- Chosen: **kp 10, kd 2√10 = 6.32** (config.OSC, RealOSCBackend sets and logs both; refuses an rcs_fr3 without nullspace_kd). The v1 OSC data (holds, suite) stays valid for the plant / friction comparison; new runs are v2.

**v2 predictions (2026-12-15).** Predictions now isolate trajectories (fresh sim at the base pose per trajectory; an abort is recorded as a drop). Before this, an unstable x1 high chirp contaminated the following trajectory (the left multiband x0.25 "clearance −0.3 / 6.8 cm" anomalies). Suite: 63/63 pass on both arms (0.122 m/s, dq ≤ 0.22, clearance 13.2 / 18.9 cm). Hold: passes; at side the elbow is pulled 0.16–0.18 rad toward the posture over the OSC phase (watchdog 0.24–0.27). FrankaTwin x0.25: all 18 per arm pass the current gate. x0.5: min clearance 13.1 cm, torque ≤ 0.18 of the clamp; needs caps pos_err 9.2 cm, rot_err 0.335 rad, TCP speed 0.46 m/s, dq ratio 0.59, excursion (q_drift) 0.72 rad. x1 high chirp unstable on both arms in sim → excluded.

**First v2 run: right hold at home (2026-12-15, log 005440).** Clean: success rate 1.000, gains logged (kp 10, kd 6.32). Replayed with v2: 0.91 mm / 4.4 mrad in the hold phase, bias/band like v1. OSC-phase drift J1/J3 +4.6/−11.5 mrad (v1 runs: +15.3/−18.3 and +6.2/−11.0); the sim gives +14/−20. Holds barely exercise the nullspace, so the decisive v2 test is a moving run (home suite: v1 real end-to-start drift was 94 / 42 / 51 mrad on pos_chirp / pos_y_sines / multi).

**§2.7 Taper variants (2026-12-15, `ft_profiles.TAPER_BANDS`, `ft_predict.py --families ft_taper` → `reports/ft_taper_predict.json`).** FrankaTwin's chirp generator, 8 s, bands 0.3–1.5 (lo) / 0.7–3 Hz (hi), taper exponent p = 1 / 0.5, amplitude set for a translational reference peak of 0.3 / 0.45 / 0.6 m/s. Both arms, 3 bases, v2 controller. No instability anywhere, clearance ≥ 13.1 cm, torque ≤ 0.17 of the clamp.
- **The OSC loop caps the actual speed, not the reference:** hi05 at 0.6 m/s commanded moves at 0.25 m/s, hi1 at 0.36. Only the low band converts reference speed into motion (lo1_v0.6: 0.51 m/s), at the cost of joint excursion 0.55–0.62 rad and 9.7 cm / 0.42 rad tracking error.
- **Best actual speed within the x0.5 caps (all 6 base/arm cases):** `hi1_v0.45` 0.26–0.27 m/s, 0.56–0.64 rad/s, excursion 0.22–0.24 rad, rate limit 8–9%; `lo1_v0.3` 0.24–0.26 m/s, 0.66–0.70 rad/s, excursion 0.31–0.32. Compare FrankaTwin chirp_low x0.5: 0.21 m/s at excursion 0.30–0.48. `hi05_v0.3` (0.11–0.13 m/s) passes the current gate.
- Above ~0.3 m/s actual, caps beyond the x0.5 set are needed (lo1_v0.45: 0.38 m/s, dq 0.53, pos err 7.3 cm, rot 0.32 rad, excursion 0.47).
- Wrist excitation is asymmetric between the mirrored arms: RMS dq of J4/J5 is 0.14–0.62 rad/s on the right vs. 0.02–0.20 on the left for the same base-frame profile. The left wrist needs its own check of what it gets excited by.
- Deploy implication: a policy streaming 20 Hz targets through RCS-OSC at these gains cannot move the arm faster than this loop allows either, so the sysid data only needs to cover up to ~the same actual speeds the policy can produce.

**v2 home suite, right (2026-12-15, log 010451): aborted** by a communication_constraints_violation reflex (21 packets lost) in home_rot_y_sines, 15/21 done. No sim job of ours was running (last ended 00:58); cause not found. On the 15 done: real-vs-sim median 0.76 mm / 4.1 mrad; elbow drift with v2: pos_chirp J1/J3 +8.4/−13.9 mrad, pos_y_sines +10.7/−12.1 (v1 end-to-start: 94 / 42 mrad), sim +10.9/−20.0 and +14.1/−15.9. rot_x still tracks with gain 0.05–0.08.

**§2.8 Dynamic gate + taper round 2 (2026-12-15).** `osc_suite.GATES["dynamic"]`, opt-in with `--gate dynamic`, ft_* families only: drop unless predicted TCP ≤ 0.60 m/s, dq ratio ≤ 0.60, torque ≤ 0.5 of clamp, clearance ≥ 5 cm, joint margins as before; watchdog = 1.5 × prediction capped at pos 15 cm, rot 0.6 rad, TCP 0.9 m/s, dq 0.85, excursion 1.0 rad. `ft_taper2` (`reports/ft_taper2_predict.json`): FrankaTwin chirp, f1 1.5 Hz, p = 1, f0 0.4–0.6 Hz, rotation × 1 or 0.5. The binding limit is J2 speed at home and side (fwd has margin); z = 1 instead of FrankaTwin's 1.5 makes it worse. `f0.6_v0.5_r1` / `_r0.5` pass all 6 arm×base cases: 0.37–0.40 m/s, ~0.9 × FrankaTwin's chirp_low x1 actual (~0.42), excursion 0.19–0.41 rad, err ≤ 7.6 cm / 0.32 rad, torque ≤ 0.15 of clamp. `v0.6` reaches 0.45–0.48 m/s but J2 at 0.64–0.68 at home/side. The FrankaTwin high chirp at x1 stays out (unstable through J4's limit).

**First dynamic-gate run: right home, ft_taper2 f0.6_v0.5 r1 / r0.5 (2026-12-15, log 011501).** Clean (success ≥ 0.97, no watchdog trip). Real peak TCP 0.41 / 0.40 m/s (sim 0.39 / 0.39), J2 dq ratio 0.57 (sim 0.52–0.54), excursion 0.30 / 0.22 rad (sim 0.32 / 0.21), tracking error 7.9 cm / 0.35 rad (sim 7.6 / 0.32). Real-vs-sim RMSE 2.3 mm / 13.5 mrad and 2.0 / 9.2, ~2.5× the slow suite in absolute terms, small next to the 45 mm tracking error. In-phase gain along the sweep (0.6 → 1.5 Hz) real 0.40 → 0.10, sim 0.41 → 0.14–0.15: sim slightly too responsive at the top of the band. Commanded torque peak 0.20 / 0.16 of clamp real vs 0.12 / 0.11 sim. Closest watchdog margins ~73% (rot err, TCP speed). Elbow drift J1/J3 +12/−17 and +6/−9 mrad.

**Right taper2 fwd/side (log 011819) + v2 home suite resume (log 012149), 2026-12-15.** Both clean (success ≥ 0.99). taper2: real 0.39–0.42 m/s vs sim 0.38–0.40, J2 dq ratio real 0.44 (fwd) / 0.55–0.59 (side) vs sim 0.40–0.41 / 0.52–0.54; watchdog use ≤ 73%. Real-vs-sim 2.1–2.4 mm, 9–14 mrad. Same top-of-band over-response in sim as at home (gain at 1.5 Hz real 0.11–0.13, sim 0.14–0.15). Commanded torque: RMS within ~10% except J2 (real +12%) and J5 (+25%); tick-to-tick J6/J7 real ≈ 2× sim, so the higher real peaks are high-frequency wrist content, not a level offset. Side: J1/J3/J5 end − start ≈ +0.20/−0.17/−0.10 rad, same in sim: the known pull of the v2 nullspace from the side anchor posture toward duo home. v2 suite rest: real-vs-sim median 1.13 mm / 5.3 mrad; home_multi drift J1/J3 +17/−18 mrad (v1 51 mrad norm), sim +26/−27.

**Left v2 home suite (log 013535) + taper2 (log 013645), 2026-12-15.** Both complete; success ≥ 0.94 (the 0.94 is one tick in the start ramp, before any trajectory). Suite real-vs-sim median 0.75 mm / 4.2 mrad; sine, chirp and multisine gains within ~0.04 except rot_x 1 Hz (real 0.094, sim 0.038, the wrist-friction gap again) and one level of pos_z_steps_s (−a: real 0.60, sim 0.38). rot_x tracks better than on the right (0.25 Hz gain 0.16 vs ~0.08). Elbow drift small (home_multi J1/J3 −13/+26 mrad, sim −18/+31). taper2: real 0.385–0.387 m/s vs sim 0.378, J2 dq ratio 0.54–0.55 vs 0.53, watchdog use ≤ 75%, real-vs-sim 2.1–2.2 mm / 7.6–8.2 mrad. Unlike the right, no top-of-band over-response in sim (1.5 Hz gain real 0.16, sim 0.17), and wrist torque matches except J7 peak (real 0.09–0.10, sim 0.05). So the right arm's extra 1.5 Hz attenuation and high-frequency wrist torque are arm-specific: fit per arm.

**Left v2 fwd/side suite (log 015538, 42/42) + taper2 (log 015726, 4/4), 2026-12-15.** Clean (success ≥ 0.99). Suite real-vs-sim median 1.14 mm / 6.5 mrad; gains within ~0.04 except rot_x 1 Hz again (real 0.10–0.12, sim 0.04–0.05). taper2: real 0.38–0.39 m/s vs sim 0.37–0.39, J2 0.43 / 0.55–0.56 vs 0.42–0.43 / 0.53–0.54, watchdog use ≤ 77%, real-vs-sim 2.2–2.5 mm / 9–12 mrad, top-of-band gain real 0.15–0.17 vs sim 0.17–0.18 (left: no over-response). New fit target: at the side base the nullspace pulls the elbow toward duo home during each trajectory, and the sim pulls further than the real arm: J1 end − start real −26…−160 mrad vs sim −38…−173, by up to 2× on the small-motion rot_y/rot_z trajectories (side_rot_y_sines J1/J3 real −29/+16, sim −60/+46). Real J1/J3 resist the 10 Nm/rad posture pull more: joint friction at low speed, observable in the null space without the wrist.

**Right v2 fwd/side suite (log 021756, 42/42), 2026-12-15.** Clean (success ≥ 0.99). Median 1.10 mm / 9.8 mrad; fwd like home (rot_x still barely tracks, real step reach 0.15 vs sim 0.37 on rot_x_steps_l). **Side: rotation mismatch 9–35 mrad**, real rot tracking error up to 2× sim (side_pos_z_sines 62 vs 32 mrad, side_rot_z_sines 57 vs 38). Cause: the real right J5 does not move. Over side sines its range is 3–5 mrad vs 30–48 in sim, stuck (|dq| < 5 mrad/s) 98–100% of the time, while the controller commands J5 0.81–0.92 Nm RMS (sim 0.39–0.47). Stiction-v2 replay does not change it (median 1.07 mm / 8.9 mrad). Commanded |tau_J_d| on J5 while stuck, slow suite at fwd/side: right p95 0.77–1.04, max 1.26–1.51 Nm; left p95 0.58–0.93, max 0.86–1.05 Nm. The joint-space fit puts J5 breakaway at 0.66 (right) / 0.63 (left) Nm. So under OSC the wrist breakaway is ~1.5–2× the joint-space value, more on the right. Fit wrist (J4–J7) static friction on OSC data in §5, per arm. 20 Hz snapshots: peaks are a lower bound.

**§5 first OSC fit, fit-osc-v1 (2026-12-15, `matching/fit_osc.py`, `reports/fit_osc_<arm>.json`, loader `fit_osc.fit_osc_cfg(arm)`).** Per arm, from stiction-v2 with stick_vel 5 mrad/s: 7 static-friction multipliers, one J4–J7 kinetic multiplier, one global armature multiplier; Nelder–Mead, 220 evals, both converged (last costs flat). Train = suite train split + taper2 r1 (45 trajectories), test = steps_l, multi, taper2 r0.5 (24). Cost from start → fit: right 4.34 → 2.28, left 3.80 → 2.77.
- Right: J5 static 0.66 → 1.14 Nm (matches the 1.0–1.5 Nm J5 holds under OSC), wrist kinetic ×1.20, J7 static 0.45 → 0.33, armature ×1.32. Median train p/r/q 1.07/8.4/11.8 → 0.95/4.9/9.3 mm/mrad; **test** 1.07/8.2/13.9 → 1.12/6.5/11.6. Side rot y/z test r 17.0 → 7.3, rot_x test 12–18 → 6 mrad. Side pos/multi test q worse (16.4 → 19.2 mrad).
- Left: J1 static 0.76 → 1.29 Nm (the side-base nullspace pull), J5 static 0.63 → 0.53, wrist kinetic ×1.09, armature ×1.48. Train r 5.7 → 4.9, q 10.0 → 10.0; **test** r 6.3 → 5.6, q 11.7 → 11.3; side rot y/z test q 22.6 → 12.1 mrad.
- taper2 improves only slightly (p 2.0–2.6 → 1.8–2.4 mm, r ~unchanged): the high-speed residual is not friction; armature alone does not close it. The right arm's 1.5 Hz attenuation is not checked against the fitted model yet.
- Remaining largest residual: right side position/multisine trajectories (train r 11.6 mrad, q 21 mrad).

**§5.1 repeat passes (2026-12-15 evening, `matching/repeat_compare.py`, `reports/repeat_compare.json`).** Two more full v2 passes per arm (suite + taper2 at all 3 bases); left pass 3 aborted once (communication reflex, ZED_Diagnostic at 85 % CPU, enp6s0 = robot NIC, rx_dropped 291k → 359k) and was resumed. 69 trajectories × 3 passes per arm. Median p/r/q (mm/mrad/mrad):

| | real-real | stiction-v2, held-out passes 2–3 | fit-osc-v1, held-out passes 2–3 |
|---|---|---|---|
| right slow train | 0.9/4.4/8.0 | 1.0/7.0/11.2 | 1.0/5.6/9.1 |
| right slow test | 0.9/2.8/5.0 | 1.1/9.6/14.2 | 1.1/7.1/11.2 |
| right taper2 | 1.8/7.3/9.7 | 2.2/12.0/23.0 | 2.0/11.0/21.9 |
| left slow train | 0.9/3.9/5.0 | 1.0/6.2/9.0 | 1.1/5.7/9.2 |
| left slow test | 0.9/5.1/6.7 | 1.1/6.7/10.8 | 1.1/6.4/11.1 |
| left taper2 | 0.5/2.9/5.6 | 2.2/8.9/22.0 | 2.1/9.0/21.2 |

- The right fit holds on new data (r −20 to −26 %, q −19 to −21 %); the left fit only gives a small r gain, q unchanged. Errors on passes 2–3 ≈ pass 1, so neither fit overfits the pass-1 noise.
- Slow-suite position error (1.0–1.1 mm) is at the real run-to-run floor (0.9 mm); the remaining slow gap is in orientation and joints (≈1.3–2× the floor).
- taper2 joint error (~21–22 mrad) is 2–4× real-real even on the right arm and ~8× between passes 2–3 run back-to-back (2–3 mrad): the high-speed gap is model, not noise → fit round 2 target.
- Real scatter is larger between pass 1 (early morning) and passes 2–3 (evening, back-to-back) than between 2–3 (e.g. right slow q 7.4/6.2 vs 3.6). Right home taper2 pass 2 is an outlier (q 20–21 mrad vs passes 1 and 3).

**§5.2 fast-motion fit, fit-osc-v2 (2026-12-15, `matching/fit_osc2.py`, `reports/fit_osc2_<arm>.json`, loader `fit_osc2.fit_osc2_cfg(arm)`).** Diagnosis: on taper2 the real arm lags fit-osc-v1 by 10–25 ms on some joints only (right J1/J3/J5/J7, left J2/J4), gains 0.85–1.05 → per-joint inertia/damping, not a transport delay (closed loop ≈ 2 Hz at Kp 150, taper2 tops out at 1.5 Hz). On top of fit-osc-v1: additive armature per joint, additive damping per joint, log torque-rate multiplier (15 params); train = taper2 passes 1–2 (12) + 14 slow guard trajectories, Nelder–Mead 450 evals (~3 h, both arms in parallel). Pass 3 (held out), median p/r/q:
- right taper2 1.98/10.9/22.2 → **1.13/8.0/15.6** (real-real 1.8/7.3/9.7); slow train 0.96/5.4/8.9 → 0.91/5.2/8.7, slow test 1.11/7.0/11.0 → 1.13/6.5/11.4
- left taper2 2.01/8.9/20.9 → **0.98/4.8/11.5** (real-real 0.5/2.9/5.6); slow train 1.05/5.3/8.9 → 1.02/5.3/8.0, slow test 1.17/5.9/10.7 → 1.07/6.0/10.6
- What carries it: more armature. Total over 7 joints right 0.17 → 0.69, left 0.17 → 0.63 kg m²; J3 the largest single contributor on both arms (left J3 0 → 0.215). Resetting any one parameter costs ≤ 1.6 mrad q, so the gain is spread over joints.
- Not identified: torque rate limit (right → 82 Nm/s, left → 35 kNm/s, i.e. off; resetting either to 300 changes taper2 q by ≤ 0.5 mrad) and several damping values (some driven to 0). Treat these as unconstrained by this data; a clean v2.1 would pin tau_rate at 300 and fit armature (+ damping) only.

**fit-osc-v2.1 (2026-12-16, done):** tau_rate pinned at 300 Nm/s, armature + damping per joint (14 params), warm-started from v2, 450 evaluations per arm (~3.2 h). Pass 3 held out, median p_mm / r_mrad / q_mrad:

| Arm | Set | fit-osc-v1 | v2 (free rate) | **v2.1** |
|---|---|---|---|---|
| right | taper2 (6) | 1.98 / 10.87 / 22.15 | 1.13 / 8.0 / 15.6 | **1.00 / 7.46 / 13.53** |
| right | slow train split (42) | 0.96 / 5.42 / 8.93 | — | 0.92 / 5.20 / 8.72 |
| right | slow test split (21) | 1.11 / 7.02 / 11.04 | — | 1.10 / 6.83 / 11.10 |
| left | taper2 (6) | 2.01 / 8.85 / 20.85 | 0.98 / 4.8 / 11.5 | **0.91 / 4.70 / 11.47** |
| left | slow train split (42) | 1.05 / 5.28 / 8.86 | — | 1.00 / 5.33 / 7.77 |
| left | slow test split (21) | 1.17 / 5.93 / 10.66 | — | 1.08 / 5.90 / 10.69 |

Pinning the rate cost nothing; v2.1 is slightly better than v2 on taper2 and unchanged on the slow suite. Biggest parameter shift vs v2: right J2 armature 0 → 0.235 kg·m². Friction, stick_vel and bias are unchanged from v1. Exported to `sysid/fr3_duo_osc_fit-osc-v2.1.yaml` (round trip ok). The fit used the CAD right-arm mount (scene changed to the calibrated mount afterwards); re-score pass 3 with the calibrated scene when the robot is idle.
- Remaining taper2 gap ≈ 1.6× (right) and 2× (left) the real pass-to-pass scatter.

## 3. MuJoCo baseline against real OSC data ✅ (done in §2, superseded by the fits in §5)

The no-refit baseline was run as part of §2. The joint-fit plant replayed open loop from each run's measured start state gave real-vs-sim about 0.8–1.1 mm / 4–10 mrad on the slow suite. Translation was near the noise floor; rotation had a wrist-friction gap, and taper2 was 2–2.6 mm / ~22 mrad q. The suspected culprits were checked and ruled out:
- controller mass matrix vs libfranka model: equal to 0.1 %
- payload: rejected
- one-level friction: replaced by stick-slip (stiction-v2)

The remaining gap was fitted on OSC data in MuJoCo (§5 fit-osc-v1, §5.2 fit-osc-v2 / v2.1) and checked on held-out passes against the real-vs-real floor (§5.1). The planned IK-path and MJCF-plant rows were not run; they add nothing now that the torque-level port is validated.

## 4. IsaacLab: port the law, then sim-to-sim (Isaac thread)

1. **Port** RCS's law into FrankaTwin's `control.py` as `control_mode="rcs_osc"`, a line-by-line port of `osc.py`:
   - separate translation/rotation Λ blocks with `PInverse` (eps 2.5e-4); controller M = mass matrix minus armature + residual mass
   - half-angle orientation error and both deadbands
   - nullspace with duo home and joint-limit avoidance
   - Coriolis feedforward
   - the pose ramp at 500 Hz with the same integer-ms timing; 20 Hz commands, not their 50 Hz zero-order hold
   - rate limit against the delayed reported torque; clamp 87/12
2. **Robot asset:** FR3 + Robotiq 2F-85 + D405 mount (their asset is a Franka Hand). Gravity off on the arm, as in FrankaTwin, which is equivalent to libfranka's gravity compensation with the Desk payload. The bias torque from the joint fit goes in as a constant effort. Base pose: the duo mount transform per arm. Dynamics don't depend on it with gravity off, but kinematics and observations do.
3. **Sim-to-sim acceptance, in this order:**
   - the `ideal` check from §1 (full Λ, frictionless) must match the analytic reference in Isaac too
   - identical nominal plant (MJCF frictionloss, damping and armature mapped to PhysX joint friction and armature) under `rcs_osc` in both simulators, on the OSC suite and the joint suite. Any difference is a port bug or a simulator difference (implicit vs. explicit drives, PhysX vs. MuJoCo friction, mass matrix with or without armature). Target: well below the real noise floor in free motion.
   - the same with the fitted MuJoCo plant, to see how far MuJoCo's parameters transfer before Isaac's own fit
4. **Joint-space consistency:** also replay the 216 real joint-space logs (jsc-20hz-v1) in Isaac with RCS's joint impedance law. That gives Isaac a second, independent check on the same plant at no extra robot time.

## 5. IsaacLab sysid on real RCS-OSC logs (Isaac thread)

- FrankaTwin's CMA-ES (`sysid_franka_osc.py`) with `control_mode="rcs_osc"`, on the **real** OSC training logs from §2 (plus the real joint logs, if their replay is wired in). Initial values from the MuJoCo fit.
- **Parameters:** per joint armature, static Coulomb, dynamic ratio and viscous, plus the motor delay (FrankaTwin's 29). Added: a per-joint bias torque (we measured up to 0.6 Nm), and optionally the effective torque rate limit. Payload mass and inertia stay fixed from Desk, and the controller parameters are known and not fitted.
- **Loss:** their q / q̇ / x weights. Add orientation, because RCS's rotational channel is weak and the main place the controller and friction interact.
- **Validation:** held-out real trajectories (3 cm steps, multiband, held-out joint trajectories) against the same metrics and noise floor as §3. Report Isaac and MuJoCo side by side against real, plus Isaac vs. MuJoCo (sim-to-sim).
- Isaac parameters are their own set: PhysX friction isn't MuJoCo's frictionloss, so values aren't expected to transfer.

## 6. Then sim2real (Isaac thread; MuJoCo side in osc_deploy_plan.md)

Train in IsaacLab with `rcs_osc` and the identified plant (domain randomization around the fit, scaled by the held-out residual; explicitly randomize the nullspace drift state from §1 unless the controller fix removes it). Deploy through RCS's OSC with the exact `OSCConfig` used in sysid; the config version is stored with the policy.

## 7. RCS sim backend for Isaac (Isaac thread, in progress)

Goal: the same RCS env API (`SimEnv`, `ControlMode.JOINTS` / `CARTESIAN_*`, robot and gripper configs, duo scene) backed by IsaacLab, so policies, recorders and the matching suite run unchanged on MuJoCo, Isaac and real.

- **Interface:** mirror `SimRobot` / `SimGripper` / `Sim` (step, reset, set_joints_hard, `register_cb`-style per-physics-step callbacks), with the controllers living in the backend's 1 kHz loop: RCS joint impedance (ramp, rate limit, clamp) and RCS OSC (this plan). One shared controller implementation per law would be ideal (C++ in RCS core, callable from both backends) instead of separate Python ports, so MuJoCo, Isaac and the reference can't drift apart.
- **Scene:** the duo mount with tilted bases, FR3 + Robotiq + D405 assets, gravcomp equivalent, the matched per-arm parameters (Isaac's own fitted set) as config, like `FR3_DUO_MATCHED_PARAMS`.
- **Acceptance:** an Isaac version of `rcs_native_check.py`, i.e. every real joint and OSC log replayed through the plain RCS env API on the Isaac backend, matching the harness within 0.1 mrad / 0.1 mm. Plus `test_sim_matching.py`-style regression tests per backend.
- Batched / vectorized envs for training are a separate concern from the matching API: keep the per-env controller math batched from the start (torch) so the same code serves both.

## 8. Open items

- **Robotiq TCP and the base-to-base (mount) transform:** calibrate before deploying with the TCP (§9.1). All identification uses the flange.
- **fit-osc-v2.1**: done and exported (§5.2). Still to do: re-score pass 3 with the calibrated mount, and add a regression test that pins the replay numbers. Decide on static < kinetic friction on right J4/J6/J7 (unphysical; clamp or accept).
- **rot_x barely tracks at kp_r 250** (sine gain ≈ 0.1, real and sim): a controller property, not a model gap. Decide whether the policy lives with it (it is in the sim) or the gains change (new config version, new sysid pass).
- **Warm-up / time of day:** pass 1 (morning) vs passes 2–3 (evening) differ about 2× more than 2 vs 3. Measure cold vs warm (§9.5) before setting randomization ranges.
- **Contact** is not identified (free-space only); see §9.5.
- **Communication reflexes** (3 so far, each with PC load): RT kernel or `rt_setup/` plus NIC tuning; gate for deployment (`osc_deploy_plan.md`).
- Done: the nullspace change is committed (`b42b2748`); the nullspace decision is `osc-20hz-v2`; the controller-mass-matrix assumption checked (libfranka = MJCF).

## 9. Rig-side prerequisites for deployment (MuJoCo / real thread, 2026-12-16)

Everything here is independent of the Isaac backend. Tools are written and tested offline (sim dry runs, synthetic self-tests); none has run on the robot yet. Order on the robot: §9.2 and §9.1 need no arm motion under control, so they can run first.

### 9.1 Calibration: TCP, base-to-base, table, cameras (`matching/calib.py`, `matching/calib_cam.py`)

- **What RCS assumes today:**
  - Robotiq TCP = 149.3 mm along the flange z (`rcs.GRIPPER_TCP_OFFSETS`).
  - Bases from `FR3_DUOMOUNT_*` (right: 50.2 mm along −y of the shared frame, rpy 51.2 / −10 / 26.6°; left mirrored).
  - No table.
  - Camera extrinsics from a 3D-printed marker around a single upright FR3's plate (`rcs_realsense.FR3BaseArucoCalibration`), which doesn't fit the duo mount.
- **The TCP depends on the opening.** The Robotiq driver's own geometry (`Robotiq2F85.tcp_Z_from_opening`) puts the fingertip centre 144.2 mm from the gripper base when closed and 130.3 mm when fully open: **14 mm along z**. A fixed TCP is only right for one opening. Policy, sim and adapter must use the same convention (proposed: the closed-finger tip, as calibrated below).
- **`calib.py`** (read-only, hand-guided, fingers closed):
  - **TCP = CAD closed fingertip ends** (`solve --tcp cad`, default): 173.3 mm from the flange on the axis, from the sim scene's pad geoms (pad centre 154.6 mm). A ruler check (flange face to closed fingertip ends, `--tip-mm`) confirms the mount; more than 3 mm off means an adapter plate the sim lacks. **Ruler check 2026-12-16 (right arm): matches CAD**, so the gripper is mounted as the sim models it and the TCP is 173.3 mm (pad centre 154.6 mm).
  - `record --mode pivot` (optional, `--tcp pivot`): six right-arm takes on 2026-12-16 failed (residual 4–10 mm) because a hand-held pointer in a parallel gripper, in a shallow dent, doesn't hold a fixed point. Needs a rigidly mounted sharp tip or ball in a conical seat. Floating under FCI itself worked.
  - **Base-to-base (2026-12-16):** 7 shared crosses (one raised 38 mm) touched with the closed fingertips by both arms. Residual 4.8 mm rms (max 8.9 mm), limited by centring the 20 mm fingertip edge. The real right base sits **18 mm / 1.4° off the CAD mount** relative to the left (world −17 / −3 / +6 mm; rpy 50.51 / −10.17 / 27.94° vs 51.2 / −10 / 26.6°). Independent check: with the calibrated pose the right arm's table points lie within 2 mm of the left arm's table plane (1.2 mm rms jointly), vs 8–12 mm off with CAD.
  - **Applied:** `duo_config.CALIBRATED_ROBOT_TO_SHARED_BASE` (left stays at CAD, right moves), used by `LabFrankaDuoEnv.config()` and `sim_env.make_sim_env` via `apply_calibrated_mount`. The Isaac scene needs the same right-arm pose. fit-osc-v2.1 started before this change; the right arm's gravity direction differs by 1.4°, a negligible change to the uncompensated residual mass.
  - **Table:** z ≈ 56 mm in the sim world, tilt ~1°, flat to 1 mm; in `reports/calib.json`, used by `backends.Checker`.
  - **Dual check with the calibrated mount:** same 9/11 pass; the dropped fwd taper2 runs come to 6.2 cm gripper-to-gripper (7.7 cm with CAD).
  - `record --mode touch`: the same labelled points with both arms, plus `table_*` points.
  - `solve`, which reports:
    - the TCP vs the RCS default
    - the right base in the left base frame (Kabsch fit), with residuals, vs the **MuJoCo duo scene** (the frame the policies train in)
    - the table plane in the sim world frame (height, tilt, flatness)

  Self-test on synthetic data: TCP to 0.11 mm, base transform to 0.17 mm.
- **`calib_cam.py`** (ChArUco 7×5, DICT_5X5_100; `board` prints it):
  - `wrist`: eye-in-hand over ≥ 12 hand-guided views. Tries all four OpenCV hand-eye methods and picks the one whose board poses in the base frame agree best across the views.
  - `scene`: eye-to-hand, chained through the board pose the wrist solution found (the board must not move in between).
  - `solve`: compares each camera with the sim scene's camera (`right_wrist`, `left_wrist`, `head`). With both wrists calibrated, the board seen from both arms gives an independent base-to-base check.
  - Self-test: hand-eye to 0.7 mm; the board renders and detects.
  - **Prerequisite:** `rcs_realsense` / `rcs_zed` and their SDKs are not installed in the `rcs` env.
- **Table in the safety checks:** once `calib.py solve` has a table plane, `backends.Checker` (used by every suite, hold and dual prediction) also keeps every arm geom ≥ `MIN_CLEARANCE_M` (5 cm) above it. Exact for mesh, sphere, capsule and box geoms; checked against a brute-force vertex scan.

### 9.2 Gripper timing (`matching/gripper_test.py`)

What a policy sees is RCS's `GripperWrapper`: binary `grasp()` at 50 N / 100 mm/s, or `open()`, and `get_normalized_width()`.
- The test runs the same command sequence on the real gripper and on RCS's `SimGripper`: open, grasp, open, width 0.5 / 0.25 / 0.75, open. It reports latency, 10–90 % time, settle time and final width; with `--object` also time to contact. The arm doesn't move.
- **Sim already (2026-12-16):**
  - the full stroke takes 0.22 s (10–90 %) and settles in about 0.42 s, while the real 2F-85 at 100 mm/s should need about 0.85 s for 85 mm
  - commanded widths land off: 0.5 → 0.59, 0.25 → 0.38, and an empty grasp stops at 0.18 instead of 0

  Both are to be confirmed on the real gripper, then fixed in the sim gripper (actuator speed and width mapping) or in the policy's action space.
- **Right gripper, real (2026-12-16, `logs/gripper_20261216-004650_real_right.json`, `reports/gripper_compare.json`; 3 empty reps + 3 object grasps):**
  - **Latency** (command to the first 1 % of motion): **72 ms** (56–86 ms). The status updates every ~16.5 ms, so ±8 ms. Sim: 2–6 ms.
  - **Speed:** real motion is speed-limited at the configured 100 mm/s (10–90 % of the full stroke 0.66 s → 103 mm/s), so time grows with distance: full close settles in 0.87 s, open in 0.90 s, a 0.25 step in 0.25 s. The sim behaves like a first-order lag: about 0.22 s for 10–90 % whatever the distance, settling in 0.3–0.42 s. It is **3× too fast on long moves and too slow on short ones.**
  - **Width:** real lands on the command (0.500 / 0.252 / 0.752; empty close 0.009, i.e. 0.8 mm). The sim misses (0.588 / 0.381 / 0.795; empty close 0.177).
  - **Grasp of a ~30–40 mm object:** contact 0.51–0.61 s after the command, final width 0.36–0.48. `obj_detected` is reliable.
  - **What this means:**
    - A binary close takes about **18 policy ticks** (0.9 s) and contacts a mid-size object after **~11 ticks**. Training must see that delay.
    - The sim gripper needs three fixes before training: a ~70 ms dead time, a 100 mm/s rate limit, and a correct width mapping (in RCS `SimGripper` / its MJCF actuator, or in the Isaac backend's gripper).
- **Sim gripper fix (`sim_gripper.py`, 2026-12-16), MuJoCo only:**
  - **Width:** RCS's duo config has `min_joint_width = 1.0`, but the pads touch at driver angle 0.824. `apply_gripper_width_map(cfg)` maps normalized width = pad gap / 85 mm at both ends (ctrl 5.7–255, driver 0.0213–0.824); in between the pad gap is linear in the driver angle to within 3 mm.
  - **Speed:** making the servo stiff with the force limit doing the limiting does not give a rate limit (the finger linkage has almost no inertia; it just got faster and erratic). Instead `GripperShaperWrapper` (outermost gym wrapper) delays each arm's gripper command by 1 policy tick and ramps the target at 105 mm/s. `apply_gripper_servo(env)` sets kp 1000 / kv 32 so the fingers track the ramp.
  - **Result** (`gripper_test.py sim --realistic` vs real, right arm): latency 56–58 ms (real 56–86), full close t10-90 0.64 s / settle 0.88 s (real 0.66 / 0.87), 0.5 → 0.25 0.17 / 0.27 s (real 0.15 / 0.25), final widths within 0.009.
  - **Left gripper, real (2026-12-16, `logs/gripper_20261216-021957_real_left.json`):** ~5 % slower than the right (full close t10-90 0.69 s, settle 0.94 s; right 0.66 / 0.87), latency 56–121 ms, widths on target (0.500 / 0.252 / 0.752), a ~40 mm object contacted at 0.55–0.58 s. The shaper now uses one speed for both arms, the configured 100 mm/s: full close settles in 0.91 s in sim, between the two arms. **Training should randomize** the speed (~95–110 mm/s) and the delay (1–2 ticks).
  - **Not done yet:** a sim object grasp (no objects in the matching scene: grip-force stability with kp 1000 and contact timing are unchecked); the Isaac gripper needs the same model. Observation semantics differ: RCS's real binary wrapper reports the last command as the gripper observation, while the continuous sim reports the measured width. Pick one for training and deployment.

### 9.3 Both arms under OSC at once (`matching/osc_dual.py`, `osc-dual-v1`)

Every sysid run moved one arm with the other idle. Two run types:
- **both:** the arms run the same trajectory (taper2 r1 / r0.5, multisine) at the same base at the same time. Each arm is compared with its own 3 single-arm passes (the scatter of single-arm runs) and with the fitted MuJoCo replay.
- **shake:** one arm runs taper2 r1, and the other holds its anchor under OSC (coupling through the mount and the shared PC/NIC).

How it runs:
- The arms run in separate threads with their own 20 Hz clocks, meet before every OSC start (holding on the joint controller while waiting), and restart from one shared tick.
- Each arm keeps its single-arm watchdog limits from `osc_suite.predict`.
- Arm-vs-arm clearance must be ≥ 10 cm on the tick-aligned predicted OSC segments and on every pair of transfer configurations.
- Check: 9 of 11 pass. **fwd taper2 is dropped (the grippers come within 7.8 cm).** About 6 min for all 9.
- Sim dry run of the threaded runner and the analysis: OK.

```
python osc_dual.py check                 # done 2026-12-16 (logs/dual_osc/check.json)
python osc_dual.py run --backend real    # both arms home first; ~6 min
python osc_dual.py analyze               # -> reports/osc_dual.json
```

### 9.4 Task-workspace bases (`matching/task_bases.py`)

fit-osc-v2.x is validated only near home / fwd / side, with the gripper about 45 cm up. To extend it:
- Record 2–3 task-like bases by hand-guiding, e.g. low over the work area with the wrist turned; `--mirror` stores the other arm's mirror image.
- `osc_suite.py --bases <name>` then plans, predicts and gates them like the built-in bases (sim-checked pose and path; table clearance once calibrated).
- Run the slow suite and taper2 there as a **held-out** pass: score fit-osc-v2.1 against it with `repeat_compare`-style replays. Don't train on it.
- This doubles as deployment stage 1's task-like replay.

**Status (2026-12-16):**
- **Bases:** `low_center` (fingertips ~8 cm above the table, pointing down) and `low_twist` (~11 cm, tilted 35°, twisted 67°), right recorded (floating), left mirrored. `task_bases.py lift` adds `*_hi` copies 20 cm higher (same orientation, IK near the original q): the fast ft_taper2 sweeps (±7–12 cm) don't fit at the low bases (all 32 dropped: table clearance 0–5 cm, dq ratio up to 0.83); at `*_hi` 20 / 19 of 32 pass (only the v0.75 variants dropped, for speed).
- **Slow pass done** under `osc-20hz-v3` (42 trajectories per arm; right resumed once after a communication reflex). `taskbase_compare.py`, median p mm / r mrad / q mrad:

  | Arm, split | v2.1 at home/fwd/side (pass 3) | fit-osc-v1, task bases | v2.1, task bases |
  |---|---|---|---|
  | right, train | 0.92 / 5.2 / 8.7 | 1.22 / 6.6 / 14.6 | 1.19 / 8.0 / 14.5 |
  | right, test (steps_l, multi) | 1.10 / 6.8 / 11.1 | 1.38 / 17.8 / 27.6 | 1.34 / 17.7 / 29.0 |
  | left, train | 1.00 / 5.3 / 7.8 | 1.72 / 8.3 / 11.7 | 1.68 / 8.3 / 11.0 |
  | left, test | 1.08 / 5.9 / 10.7 | 1.93 / 10.5 / 17.1 | 1.91 / 10.3 / 18.3 |

  Worse than at home, v1 ≈ v2.1. The errors start small and grow during each run: mostly J1/J3 in opposite directions (elbow self-motion, 30–45 mrad), plus right J5 (up to 36 mrad) and TCP rotation 20–40 mrad at the end of the worst runs (`low_twist_rot_z_steps_l`, `*_multi`, `*_rot_chirp`). Consistent with friction deciding where the posture settles (nullspace 10 Nm/rad vs ~1 Nm friction = ±0.1 rad band), but the real-vs-real floor at these bases is unknown.
- **Repeats + fast pass done (2026-12-16):** 18 repeats per arm, ft_taper2 at `*_hi` (20 right / 19 left), all clean.
  - **Real repeats very closely:** after removing the 1–5 mm / 3–19 mrad start offset (where the joint settle left the arm; the replay starts from the measured q, so the model doesn't pay it), real-vs-real is 0.45–0.62 mm / 2.0–3.7 / 3.1–5.3 mrad. v2.1 at the task bases: 1.2–2.3 mm / 9–27 / 14–51 mrad, i.e. a systematic model error, not noise.
  - **Cause: the constant bias torque from the joint fit.** In motion the sim elbow drifts 25–35 mrad (J1/J3 opposite) in the direction of the bias (right +0.16 / −0.41 Nm, left −0.17 / +0.18 Nm on J1 / J3); the real arm drifts less or the other way. Zeroing the J1/J3 bias (`matching/bias_ab.py` → `reports/bias_ab.json`), median joint RMSE mrad:

    | | task slow | task taper2 | home/fwd/side pass 3 slow | pass 3 taper2 |
    |---|---|---|---|---|
    | right v2.1 / J1J3 bias 0 | 21.0 / 10.1 | 41.4 / 13.8 | 10.0 / 21.2 | 13.5 / 35.0 |
    | left v2.1 / J1J3 bias 0 | 14.1 / 11.3 | 30.8 / 11.5 | 8.3 / 10.8 | 11.5 / 19.1 |

    The bias is right near home and wrong at the task bases: the real torque error depends on the pose.
  - **Candidate: gravity direction.** A 1.4° tilt of gravity (the calibrated right base is 1.4° off the CAD mount that Desk's gravity compensation uses) gives 0.2–0.8 Nm on J1–J4, the size of the fitted bias, and it changes strongly between home and the task bases (tilt about world x: J1 −0.09 Nm at home, −0.66 at `low_center`). The 2026-12-14 payload fit (§3) only tried payload mass/CoM on near-home static holds, not a mount tilt.
  - **fit-osc-v2.2 (`matching/fit_tilt.py`, 2026-12-16):** v2.1 + `SimMatchConfig.grav_tilt` (true gravity rotated about world x / y vs the compensated one, applied as the pose-dependent residual) + J1–J4 bias re-fit. Train: home taper2 passes 1–2, every 3rd pass-1 slow, task taper2 `_r1` at `*_hi`, every 2nd task slow train-split. 120 Nelder-Mead evals per arm (~25 s each, 14 workers). Held-out medians p mm / r mrad / q mrad, v2.1 → v2.2:

    | Held-out set | right | left |
    |---|---|---|
    | home/fwd/side pass 3, all (69) | 0.95/6.30/10.29 → 0.98/6.11/10.01 | 1.00/5.42/9.07 → 0.98/5.17/8.81 |
    | pass 3 taper2 (6) | 1.00/7.46/13.53 → 0.90/7.89/11.20 | 0.91/4.70/11.47 → 0.92/4.15/9.35 |
    | task taper2 `_r0.5` | 1.41/15.3/41.4 → 1.30/12.1/21.2 | 1.15/9.2/29.1 → 1.33/6.0/10.7 |
    | task slow test split (14) | 1.34/17.7/29.0 → 1.41/9.0/16.9 | 1.91/10.3/18.3 → 2.19/8.6/13.7 |
    | task slow, other train half (14) | 1.25/10.1/17.5 → 1.23/6.4/12.9 | 1.94/8.5/12.4 → 1.98/6.6/10.7 |

    Fitted: right tilt −1.20° (world x) / +0.20° (y), bias J1–J4 +0.31 / 0.00 / +0.05 / +0.43 Nm (was +0.16 / −0.34 / −0.41 / +0.63); left +1.03° / −0.10°, bias −0.26 / +0.67 / −0.22 / +0.05 Nm (was −0.17 / +0.37 / +0.18 / +0.36). The tilts mirror each other. Home is unchanged or slightly better; the task bases are roughly halved in joint / rotation error (left taper2 q ÷2.7), still 2–5× the real-vs-real floor. Left task position got slightly worse (+0.2–0.3 mm).
  - **Is it the Desk mount?** Only partly: the calibrated-vs-CAD right mount differs by 1.41°, but the gravity-relevant part is 0.70° (world x −0.53°, y −0.46°); the fit agrees in sign about x, is ~2× larger, and opposite about y. So the tilt also absorbs other pose-dependent torque errors (payload CoM, cables). Keep Desk unchanged; use the tilt as a model term (Isaac: a per-arm gravity-direction offset in the asset, or the equivalent pose-dependent bias).

### 9.5 Not covered yet (in `osc_deploy_plan.md` or later)

- **Contact:** a push test against a fixed surface, comparing real `tau_J` / `O_F_ext_hat_K` with sim at the same penetration.
- **Long episodes and warm-up:** multi-minute nullspace drift; a cold-vs-warm pass (pass 1 vs 2–3 differ about 2× more than 2 vs 3).
- **The start ramp:** the deploy start ramp (`blocking_move_on_start`) is not in the sysid runs; model it in the sim or exclude it from comparisons.
- **Training randomisation ranges:** from the residual above the floor, the left/right differences, cold/warm, and the initial elbow state.

### 9.6 No noslip: fit-osc-v2.3 for IsaacLab Newton (`matching/fit_noslip.py`, 2026-12-16)

mujoco_warp, which IsaacLab's Newton solver runs, has no noslip pass (`NotImplementedError("noslip solver not implemented")`). Per-step stick-slip friction writes also rebuild the Newton solver model, about 450 ms per env step. So v2.2 cannot run as fitted in Isaac.

- **Cost of dropping both on v2.2, held-out medians (p mm / r mrad / q mrad):**
  - Right task slow test: 1.41/9.0/16.9 → 1.74/16.0/20.2.
  - Right task slow, other train half: 1.23/6.4/12.9 → 1.73/18.7/19.9.
  - Home pass 3: 0.98/6.1/10.0 → 1.05/8.7/11.9.
  - Noslip is almost all of it. Dropping stick-slip alone (kinetic friction only) changes little.
  - Without noslip, the soft frictionloss constraint (MuJoCo default solref 0.02, solimp 0.9/0.95) lets the arm creep where the real arm sticks.
- **Fix: a stiffer frictionloss constraint on the arm dofs, everything else v2.2.**
  - Scanned on the right arm's held-out sets: timeconst 0.005 / 0.01 s × solimp 0.9/0.95, 0.99/0.999, 0.999/0.9999. Timeconst ≥ 0.005 s stays above MuJoCo's 2·dt floor at Newton's 2.5 ms step.
  - Picked solref [0.01, 1] with solimp [0.99, 0.999, 0.001, 0.5, 2]. The 0.999 variants score the same; 0.9/0.95 is worse on rotation.
  - Settings: noslip 0, one friction level (static = kinetic). The YAML carries `friction_solref`, `friction_solimp` and `noslip_iterations`.
  - Isaac writes them as `mujoco:solreffriction` / `solimpfriction`.

  | held-out set (p / r / q medians) | right v2.2 → v2.3 | left v2.2 → v2.3 |
  |---|---|---|
  | home pass 3 | 0.98/6.1/10.0 → 0.94/6.7/10.0 | 0.98/5.2/8.8 → 0.85/5.1/8.7 |
  | task taper | 1.30/12.1/21.2 → 1.29/12.0/21.1 | 1.33/6.0/10.7 → 1.36/6.0/10.9 |
  | task slow test | 1.41/9.0/16.9 → 1.46/8.8/16.1 | 2.19/8.6/13.7 → 1.99/8.1/14.5 |
  | task slow, other train half | 1.23/6.4/12.9 → 1.23/7.4/12.3 | 1.98/6.6/10.7 → 1.88/4.9/9.4 |

- **Checks:**
  - `franka_osc_check.py --model v2.3`: the package matches the twin within 0.015 mrad.
  - Closed-loop tracking of the 4 stage-1 rotate paths (right arm, fixed table): Isaac v2.3 (2.5 ms physics, 5 ms OSC) vs rcs v2.3 at the same rates differs by 0.05 mm / 0.1 mrad RMS. rcs v2.3 at 1 ms vs at 2.5/5 ms differs by 0.06 mm / 0.2 mrad.
  - Against the real track runs (RMS mm / mrad):

    | path | rcs v2.2 | rcs v2.3 | Isaac v2.3 |
    |---|---|---|---|
    | arc+90 | 2.06/26.0 | 2.07/26.4 | 2.10/26.4 |
    | arc+60 | 1.82/25.0 | 1.83/25.4 | 1.84/25.4 |
    | arc−90 | 2.22/18.6 | 2.19/18.5 | 2.22/18.5 |
    | arc−60 | 2.80/20.6 | 2.78/20.7 | 2.80/20.7 |
