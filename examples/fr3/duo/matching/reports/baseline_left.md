# Baseline: FR3 left arm, real vs. sim (config jsc-20hz-v1)

Generated 2026-12-11 18:53 by `metrics.py baseline`. Real data: 36 trajectories × 3–3 repetitions. Sims start from each repetition's measured start state (zero velocity) and replay the same targets open loop. Real vs. real compares every pair of repetitions. Values are medians over trajectories and repetitions; joint errors are counted only on joints the trajectory moves.

- **Default sim:** RCS `EmptyWorldFR3Duo` as is (MJCF actuators kp 4500/4500/3500/3500/2000/2000/2000, kv = kp/10).
- **Gains-only sim:** the same, with the actuators set to the real Kp/Kd (100/100/100/100/75/150/50, 20/20/20/20/7.5/15/5). Not fitted.
- **Gains + ramp sim:** gains-only plus the real controller's 50 ms linear target ramp (`interp`). Not fitted.
- **Fitted sim:** gains + ramp, plus per-joint frictionloss, damping, armature and bias torque fitted by `fit.py` on training trajectories only (see `fit_<arm>.json`).

## Tracking error, all trajectories

Per-joint RMSE of q [mrad] and flange position RMSE [mm].

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.26 | 0.26 | 0.29 | 0.53 | 0.67 | 0.23 | 0.31 | 0.310 |
| Default sim vs. real | 21.60 | 21.44 | 21.26 | 22.75 | 10.71 | 6.46 | 10.59 | 8.317 |
| Gains-only sim vs. real | 2.83 | 4.17 | 3.14 | 4.99 | 3.64 | 4.34 | 5.31 | 1.482 |
| Gains + ramp sim vs. real | 2.21 | 3.77 | 2.30 | 3.93 | 2.77 | 1.95 | 2.83 | 1.394 |
| **Fitted sim vs. real** | 1.53 | 1.08 | 0.85 | 1.50 | 1.42 | 0.43 | 0.96 | 1.095 |

Per-joint max error [mrad] and flange max error [mm]:

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.9 | 0.9 | 0.8 | 1.5 | 1.7 | 0.7 | 0.9 | 0.69 |
| Default sim vs. real | 53.7 | 54.7 | 54.5 | 58.0 | 21.1 | 15.6 | 21.1 | 16.82 |
| Gains-only sim vs. real | 8.7 | 10.3 | 9.5 | 12.1 | 10.3 | 11.7 | 12.0 | 3.32 |
| Gains + ramp sim vs. real | 4.5 | 6.5 | 4.7 | 8.0 | 5.9 | 3.2 | 5.2 | 2.53 |
| **Fitted sim vs. real** | 4.3 | 3.0 | 2.5 | 4.7 | 3.8 | 1.3 | 2.9 | 2.21 |

By family (RMSE, mrad):

| Comparison | step | chirp | ramp | multi |
|---|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.80 | 0.29 | 0.39 | 0.29 |
| Default sim vs. real | 11.33 | 22.80 | 13.97 | 16.05 |
| Gains-only sim vs. real | 5.02 | 4.48 | 2.54 | 4.05 |
| Gains + ramp sim vs. real | 2.68 | 2.52 | 2.70 | 2.75 |
| **Fitted sim vs. real** | 1.18 | 0.81 | 1.12 | 1.08 |

## Tracking error, held-out test trajectories only

Per-joint RMSE of q [mrad] and flange position RMSE [mm].

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.27 | 0.25 | 0.28 | 0.56 | 0.54 | 0.33 | 0.26 | 0.329 |
| Default sim vs. real | 22.40 | 22.49 | 23.23 | 25.72 | 10.98 | 6.59 | 11.08 | 12.161 |
| Gains-only sim vs. real | 2.97 | 4.42 | 3.29 | 5.13 | 3.94 | 4.35 | 5.96 | 2.394 |
| Gains + ramp sim vs. real | 2.01 | 3.85 | 2.32 | 3.90 | 2.97 | 1.84 | 3.09 | 1.719 |
| **Fitted sim vs. real** | 1.53 | 1.11 | 0.94 | 1.76 | 1.47 | 0.51 | 0.99 | 1.228 |

Per-joint max error [mrad] and flange max error [mm]:

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 1.0 | 0.9 | 0.8 | 1.6 | 1.5 | 0.9 | 0.7 | 0.68 |
| Default sim vs. real | 60.8 | 63.9 | 59.8 | 60.8 | 21.2 | 15.8 | 22.0 | 43.20 |
| Gains-only sim vs. real | 10.6 | 12.3 | 10.6 | 11.8 | 10.8 | 11.8 | 13.2 | 6.64 |
| Gains + ramp sim vs. real | 4.3 | 6.5 | 4.8 | 8.1 | 6.1 | 2.9 | 5.9 | 2.54 |
| **Fitted sim vs. real** | 4.3 | 3.0 | 2.8 | 5.0 | 4.1 | 1.3 | 3.0 | 2.78 |

By family (RMSE, mrad):

| Comparison | step | chirp | ramp | multi |
|---|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.60 | – | – | 0.29 |
| Default sim vs. real | 27.02 | – | – | 16.52 |
| Gains-only sim vs. real | 6.48 | – | – | 4.13 |
| Gains + ramp sim vs. real | 2.75 | – | – | 2.90 |
| **Fitted sim vs. real** | 1.56 | – | – | 1.15 |

## Step response

Moves away from center only (+a and −a levels). Rise: 10→90 % of the realised change. Settling: into max(5 % of the change, 2 mrad) around the final value. Shortfall: median of (final − target) along the direction of the move, negative = stopped short (friction). Bias: mean of the signed final − target over both directions (a constant offset, e.g. a torque bias).

**0.05 rad steps**

| Joint | Source | Rise [ms] | Overshoot [%] | Settling [ms] | Shortfall [mrad] | Bias [mrad] |
|---|---|---:|---:|---:|---:|---:|
| J1 | Real | 339 | 0.1 | 475 | -11.4 | -2.8 |
| J1 | Default sim | 219 | 0.1 | 300 | 0.0 | 0.0 |
| J1 | Gains-only sim | 344 | 0.1 | 450 | -11.3 | 0.1 |
| J1 | Gains + ramp sim | 347 | 0.1 | 450 | -11.3 | 0.1 |
| J1 | Fitted sim | 388 | 0.4 | 550 | -9.6 | -1.2 |
| J2 | Real | 321 | 0.1 | 450 | -10.6 | 3.1 |
| J2 | Default sim | 214 | 0.0 | 250 | -0.2 | -0.0 |
| J2 | Gains-only sim | 328 | 0.0 | 400 | -10.8 | -0.1 |
| J2 | Gains + ramp sim | 330 | 0.0 | 450 | -10.8 | -0.1 |
| J2 | Fitted sim | 325 | 0.0 | 450 | -11.0 | 3.7 |
| J3 | Real | 364 | 0.1 | 550 | -9.6 | 1.9 |
| J3 | Default sim | 214 | 0.0 | 250 | -0.3 | -0.0 |
| J3 | Gains-only sim | 333 | 0.0 | 450 | -11.3 | -0.0 |
| J3 | Gains + ramp sim | 335 | 0.0 | 450 | -11.3 | -0.0 |
| J3 | Fitted sim | 373 | 0.0 | 500 | -9.5 | 1.8 |
| J4 | Real | 296 | 0.0 | 400 | -14.8 | 4.0 |
| J4 | Default sim | 213 | 0.0 | 250 | -0.3 | -0.0 |
| J4 | Gains-only sim | 327 | 0.0 | 400 | -11.1 | -0.1 |
| J4 | Gains + ramp sim | 329 | 0.0 | 450 | -11.1 | -0.1 |
| J4 | Fitted sim | 329 | 0.1 | 450 | -14.0 | 3.6 |
| J5 | Real | 190 | 0.0 | 250 | -9.3 | -2.3 |
| J5 | Default sim | 219 | 0.0 | 250 | -0.4 | -0.0 |
| J5 | Gains-only sim | 202 | 0.0 | 250 | -10.2 | 0.0 |
| J5 | Gains + ramp sim | 205 | 0.0 | 300 | -10.2 | 0.0 |
| J5 | Fitted sim | 213 | 0.0 | 300 | -8.6 | -2.4 |
| J6 | Real | 225 | 0.0 | 300 | -3.1 | 1.7 |
| J6 | Default sim | 219 | 0.0 | 250 | -0.2 | 0.0 |
| J6 | Gains-only sim | 207 | 0.0 | 250 | -2.9 | -0.0 |
| J6 | Gains + ramp sim | 212 | 0.0 | 300 | -2.9 | -0.0 |
| J6 | Fitted sim | 228 | 0.0 | 300 | -2.7 | 2.0 |
| J7 | Real | 216 | 0.1 | 300 | -7.6 | 0.8 |
| J7 | Default sim | 215 | 0.0 | 250 | -0.1 | -0.0 |
| J7 | Gains-only sim | 204 | 0.0 | 250 | -5.0 | 0.0 |
| J7 | Gains + ramp sim | 206 | 0.0 | 300 | -5.0 | 0.0 |
| J7 | Fitted sim | 233 | 0.0 | 300 | -7.8 | 0.6 |

**0.2 rad steps**

| Joint | Source | Rise [ms] | Overshoot [%] | Settling [ms] | Shortfall [mrad] | Bias [mrad] |
|---|---|---:|---:|---:|---:|---:|
| J1 | Real | 362 | 0.0 | 500 | -12.4 | -1.6 |
| J1 | Default sim | 221 | 0.0 | 300 | -0.0 | 0.0 |
| J1 | Gains-only sim | 352 | 0.0 | 450 | -11.2 | 0.0 |
| J1 | Gains + ramp sim | 354 | 0.0 | 450 | -11.2 | 0.0 |
| J1 | Fitted sim | 378 | 0.1 | 500 | -9.9 | -1.6 |
| J2 | Real | 336 | 0.0 | 450 | -8.7 | 2.9 |
| J2 | Default sim | 222 | 0.0 | 275 | -0.3 | 0.0 |
| J2 | Gains-only sim | 337 | 0.0 | 450 | -8.6 | 0.1 |
| J2 | Gains + ramp sim | 341 | 0.0 | 450 | -8.6 | 0.1 |
| J2 | Fitted sim | 336 | 0.0 | 450 | -9.9 | 3.8 |
| J3 | Real | 359 | 0.0 | 500 | -10.3 | 1.9 |
| J3 | Default sim | 220 | 0.0 | 275 | -0.3 | -0.0 |
| J3 | Gains-only sim | 344 | 0.0 | 450 | -10.9 | -0.0 |
| J3 | Gains + ramp sim | 348 | 0.0 | 450 | -10.9 | -0.0 |
| J3 | Fitted sim | 378 | 0.0 | 500 | -9.5 | 1.8 |
| J4 | Real | 342 | 0.0 | 450 | -12.3 | 3.5 |
| J4 | Default sim | 220 | 0.0 | 275 | -0.3 | -0.0 |
| J4 | Gains-only sim | 337 | 0.0 | 450 | -9.6 | 0.1 |
| J4 | Gains + ramp sim | 340 | 0.0 | 450 | -9.7 | 0.1 |
| J4 | Fitted sim | 340 | 0.0 | 450 | -13.6 | 3.6 |
| J5 | Real | 201 | 0.0 | 275 | -9.9 | -3.2 |
| J5 | Default sim | 223 | 0.0 | 300 | -0.4 | -0.0 |
| J5 | Gains-only sim | 202 | 0.0 | 250 | -10.2 | 0.0 |
| J5 | Gains + ramp sim | 205 | 0.0 | 300 | -10.2 | 0.0 |
| J5 | Fitted sim | 213 | 0.0 | 300 | -8.6 | -2.4 |
| J6 | Real | 219 | 0.0 | 300 | -3.1 | 2.0 |
| J6 | Default sim | 225 | 0.0 | 300 | -0.2 | 0.0 |
| J6 | Gains-only sim | 210 | 0.0 | 250 | -2.9 | 0.0 |
| J6 | Gains + ramp sim | 214 | 0.0 | 300 | -2.9 | 0.0 |
| J6 | Fitted sim | 229 | 0.0 | 300 | -2.7 | 2.0 |
| J7 | Real | 210 | 0.0 | 300 | -8.4 | 0.7 |
| J7 | Default sim | 222 | 0.0 | 300 | -0.1 | -0.0 |
| J7 | Gains-only sim | 204 | 0.0 | 250 | -5.0 | 0.0 |
| J7 | Gains + ramp sim | 206 | 0.0 | 300 | -5.0 | 0.0 |
| J7 | Fitted sim | 233 | 0.0 | 300 | -7.8 | 0.6 |

## Chirp: gain [dB] / phase [deg] of q vs. q_target

| Joint | Source | 0.2 Hz | 0.5 Hz | 1.0 Hz | 1.5 Hz | 2.0 Hz | 2.5 Hz |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Real | -0.9 / -22 | -1.7 / -42 | -4.8 / -70 | -8.7 / -91 | -12.3 / -99 | -15.2 / -102 |
| J1 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -31 | -3.9 / -36 | -5.0 / -38 |
| J1 | Gains-only sim | -0.7 / -21 | -1.6 / -38 | -4.7 / -64 | -9.1 / -80 | -13.8 / -86 | -18.2 / -88 |
| J1 | Gains + ramp sim | -0.7 / -22 | -1.6 / -43 | -4.7 / -73 | -9.1 / -95 | -14.0 / -107 | -18.6 / -114 |
| J1 | Fitted sim | -0.7 / -22 | -1.7 / -42 | -4.9 / -70 | -9.0 / -91 | -13.3 / -102 | -17.3 / -111 |
| J2 | Real | -0.7 / -22 | -1.3 / -43 | -4.2 / -76 | -8.4 / -100 | -12.6 / -110 | -15.8 / -115 |
| J2 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -32 | -3.8 / -36 | -5.0 / -39 |
| J2 | Gains-only sim | -0.6 / -21 | -1.3 / -40 | -4.4 / -69 | -9.2 / -89 | -14.4 / -93 | -19.1 / -97 |
| J2 | Gains + ramp sim | -0.6 / -23 | -1.3 / -44 | -4.4 / -78 | -9.3 / -103 | -14.7 / -114 | -19.7 / -120 |
| J2 | Fitted sim | -0.6 / -22 | -1.4 / -43 | -4.4 / -76 | -9.1 / -100 | -14.3 / -112 | -19.1 / -118 |
| J3 | Real | -0.8 / -22 | -1.6 / -43 | -4.7 / -72 | -8.7 / -93 | -12.5 / -104 | -15.6 / -111 |
| J3 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -32 | -3.9 / -37 | -5.0 / -39 |
| J3 | Gains-only sim | -0.7 / -21 | -1.5 / -39 | -4.6 / -65 | -9.1 / -83 | -14.0 / -88 | -18.4 / -91 |
| J3 | Gains + ramp sim | -0.7 / -22 | -1.5 / -43 | -4.6 / -75 | -9.2 / -98 | -14.1 / -109 | -18.8 / -116 |
| J3 | Fitted sim | -0.7 / -22 | -1.6 / -43 | -4.8 / -72 | -8.9 / -93 | -13.1 / -104 | -17.0 / -112 |
| J4 | Real | -0.9 / -23 | -1.6 / -44 | -4.8 / -75 | -9.5 / -96 | -13.7 / -105 | -17.2 / -112 |
| J4 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -32 | -3.8 / -37 | -5.0 / -39 |
| J4 | Gains-only sim | -0.6 / -21 | -1.4 / -39 | -4.4 / -68 | -9.2 / -87 | -14.3 / -92 | -18.9 / -95 |
| J4 | Gains + ramp sim | -0.7 / -23 | -1.4 / -44 | -4.5 / -77 | -9.2 / -101 | -14.5 / -112 | -19.4 / -118 |
| J4 | Fitted sim | -0.9 / -24 | -1.7 / -45 | -5.0 / -77 | -10.2 / -100 | -16.1 / -110 | -22.0 / -116 |
| J5 | Real | -0.4 / -13 | -0.8 / -24 | -2.2 / -42 | -4.3 / -57 | -6.3 / -71 | -9.0 / -77 |
| J5 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.4 / -24 | -2.7 / -31 | -4.0 / -35 | -5.1 / -37 |
| J5 | Gains-only sim | -0.5 / -13 | -0.8 / -20 | -2.3 / -35 | -4.6 / -47 | -7.4 / -56 | -9.8 / -60 |
| J5 | Gains + ramp sim | -0.5 / -15 | -0.9 / -25 | -2.3 / -44 | -4.7 / -61 | -7.6 / -75 | -10.6 / -85 |
| J5 | Fitted sim | -0.4 / -13 | -0.8 / -24 | -2.2 / -41 | -4.4 / -58 | -6.9 / -70 | -9.5 / -79 |
| J6 | Real | -0.2 / -10 | -0.6 / -20 | -1.6 / -37 | -3.3 / -50 | -4.9 / -61 | -6.5 / -69 |
| J6 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -31 | -3.9 / -35 | -5.0 / -37 |
| J6 | Gains-only sim | -0.2 / -8 | -0.5 / -15 | -1.4 / -27 | -2.9 / -37 | -4.6 / -42 | -5.9 / -48 |
| J6 | Gains + ramp sim | -0.2 / -10 | -0.5 / -20 | -1.5 / -36 | -3.1 / -51 | -4.8 / -62 | -6.3 / -70 |
| J6 | Fitted sim | -0.2 / -10 | -0.5 / -20 | -1.6 / -37 | -3.3 / -51 | -5.0 / -61 | -6.6 / -69 |
| J7 | Real | -0.5 / -13 | -0.9 / -23 | -2.2 / -40 | -4.3 / -55 | -6.4 / -66 | -8.3 / -72 |
| J7 | Default sim | -0.1 / -5 | -0.4 / -11 | -1.4 / -22 | -2.7 / -29 | -4.1 / -32 | -4.7 / -35 |
| J7 | Gains-only sim | -0.2 / -9 | -0.6 / -17 | -1.6 / -30 | -3.3 / -41 | -5.3 / -48 | -6.7 / -56 |
| J7 | Gains + ramp sim | -0.2 / -11 | -0.6 / -22 | -1.7 / -40 | -3.4 / -55 | -5.4 / -68 | -7.3 / -77 |
| J7 | Fitted sim | -0.4 / -13 | -0.8 / -24 | -2.3 / -41 | -4.5 / -56 | -7.1 / -67 | -9.4 / -75 |

## Lag of q behind q_target (cross-correlation, chirps and multi-joint) [ms]

| Source | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real | 227 | 244 | 233 | 234 | 123 | 103 | 124 |
| Default sim | 70 | 65 | 71 | 66 | 67 | 64 | 59 |
| Gains-only sim | 210 | 227 | 214 | 209 | 105 | 77 | 89 |
| Gains + ramp sim | 236 | 253 | 240 | 235 | 131 | 103 | 115 |
| Fitted sim | 230 | 247 | 236 | 237 | 123 | 103 | 124 |
