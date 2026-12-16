# Baseline: FR3 right arm, real vs. sim (config jsc-20hz-v1)

Generated 2026-12-10 21:58 by `metrics.py baseline`. Real data: 36 trajectories × 3–3 repetitions. Sims start from each repetition's measured start state (zero velocity) and replay the same targets open loop. Real vs. real compares every pair of repetitions. Values are medians over trajectories and repetitions; joint errors are counted only on joints the trajectory moves.

- **Default sim:** RCS `EmptyWorldFR3Duo` as is (MJCF actuators kp 4500/4500/3500/3500/2000/2000/2000, kv = kp/10).
- **Gains-only sim:** the same, with the actuators set to the real Kp/Kd (100/100/100/100/75/150/50, 20/20/20/20/7.5/15/5). Not fitted.
- **Gains + ramp sim:** gains-only plus the real controller's 50 ms linear target ramp (`interp`). Not fitted.
- **Fitted sim:** gains + ramp, plus per-joint frictionloss, damping, armature and bias torque fitted by `fit.py` on training trajectories only (see `fit_<arm>.json`).

## Tracking error, all trajectories

Per-joint RMSE of q [mrad] and flange position RMSE [mm].

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.30 | 0.54 | 0.38 | 0.24 | 0.22 | 0.06 | 0.29 | 0.276 |
| Default sim vs. real | 21.24 | 20.08 | 20.02 | 20.29 | 13.09 | 6.01 | 11.88 | 8.860 |
| Gains-only sim vs. real | 3.15 | 4.03 | 4.80 | 7.16 | 5.62 | 3.82 | 6.75 | 2.094 |
| Gains + ramp sim vs. real | 2.61 | 3.89 | 4.93 | 7.35 | 4.30 | 0.96 | 4.43 | 1.976 |
| **Fitted sim vs. real** | 1.16 | 1.12 | 1.29 | 1.19 | 2.79 | 0.44 | 1.33 | 1.093 |

Per-joint max error [mrad] and flange max error [mm]:

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.9 | 1.4 | 1.0 | 0.8 | 0.7 | 0.2 | 0.8 | 0.56 |
| Default sim vs. real | 54.5 | 51.1 | 52.3 | 54.9 | 23.3 | 14.2 | 22.7 | 17.62 |
| Gains-only sim vs. real | 9.5 | 9.3 | 9.8 | 11.7 | 13.4 | 10.4 | 14.2 | 3.84 |
| Gains + ramp sim vs. real | 5.8 | 7.6 | 9.7 | 11.7 | 9.4 | 2.1 | 8.1 | 3.57 |
| **Fitted sim vs. real** | 3.3 | 3.4 | 3.3 | 3.5 | 7.5 | 1.3 | 3.9 | 2.18 |

By family (RMSE, mrad):

| Comparison | step | chirp | ramp | multi |
|---|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.40 | 0.26 | 0.45 | 0.23 |
| Default sim vs. real | 11.37 | 21.80 | 12.74 | 15.12 |
| Gains-only sim vs. real | 6.01 | 4.27 | 4.47 | 4.60 |
| Gains + ramp sim vs. real | 4.33 | 3.98 | 3.96 | 4.13 |
| **Fitted sim vs. real** | 1.24 | 0.97 | 1.24 | 1.23 |

## Tracking error, held-out test trajectories only

Per-joint RMSE of q [mrad] and flange position RMSE [mm].

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.24 | 0.58 | 0.39 | 0.24 | 0.20 | 0.05 | 0.24 | 0.290 |
| Default sim vs. real | 21.88 | 20.90 | 21.94 | 23.01 | 13.39 | 6.20 | 13.30 | 12.453 |
| Gains-only sim vs. real | 3.14 | 4.57 | 5.43 | 5.73 | 5.55 | 3.79 | 8.02 | 3.770 |
| Gains + ramp sim vs. real | 2.71 | 3.81 | 4.94 | 6.02 | 3.71 | 0.94 | 5.42 | 3.415 |
| **Fitted sim vs. real** | 1.42 | 1.20 | 1.34 | 1.26 | 2.88 | 0.47 | 1.74 | 1.218 |

Per-joint max error [mrad] and flange max error [mm]:

| Comparison | J1 | J2 | J3 | J4 | J5 | J6 | J7 | EE [mm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.7 | 1.6 | 1.0 | 0.7 | 0.7 | 0.1 | 0.7 | 0.61 |
| Default sim vs. real | 60.2 | 55.6 | 58.0 | 56.8 | 22.3 | 14.2 | 24.6 | 43.08 |
| Gains-only sim vs. real | 10.2 | 9.8 | 10.2 | 11.4 | 12.3 | 10.5 | 16.1 | 7.96 |
| Gains + ramp sim vs. real | 5.9 | 7.6 | 9.9 | 10.9 | 9.3 | 2.0 | 8.1 | 5.59 |
| **Fitted sim vs. real** | 3.8 | 3.5 | 3.4 | 3.9 | 7.7 | 1.4 | 3.7 | 2.36 |

By family (RMSE, mrad):

| Comparison | step | chirp | ramp | multi |
|---|---:|---:|---:|---:|
| Real vs. real (noise floor) | 0.34 | – | – | 0.23 |
| Default sim vs. real | 26.72 | – | – | 15.92 |
| Gains-only sim vs. real | 6.64 | – | – | 4.58 |
| Gains + ramp sim vs. real | 4.83 | – | – | 4.14 |
| **Fitted sim vs. real** | 1.35 | – | – | 1.28 |

## Step response

Moves away from center only (+a and −a levels). Rise: 10→90 % of the realised change. Settling: into max(5 % of the change, 2 mrad) around the final value. Shortfall: median of (final − target) along the direction of the move, negative = stopped short (friction). Bias: mean of the signed final − target over both directions (a constant offset, e.g. a torque bias).

**0.05 rad steps**

| Joint | Source | Rise [ms] | Overshoot [%] | Settling [ms] | Shortfall [mrad] | Bias [mrad] |
|---|---|---:|---:|---:|---:|---:|
| J1 | Real | 365 | 0.0 | 500 | -9.4 | 1.7 |
| J1 | Default sim | 219 | 0.1 | 300 | -0.0 | -0.0 |
| J1 | Gains-only sim | 344 | 0.1 | 450 | -11.3 | -0.0 |
| J1 | Gains + ramp sim | 347 | 0.0 | 500 | -11.3 | -0.0 |
| J1 | Fitted sim | 394 | 0.3 | 550 | -9.3 | 1.5 |
| J2 | Real | 377 | 0.0 | 550 | -8.3 | -3.7 |
| J2 | Default sim | 215 | 0.0 | 250 | -0.3 | -0.0 |
| J2 | Gains-only sim | 327 | 0.0 | 400 | -11.0 | -0.0 |
| J2 | Gains + ramp sim | 329 | 0.0 | 450 | -11.0 | -0.0 |
| J2 | Fitted sim | 359 | 0.0 | 500 | -8.4 | -3.4 |
| J3 | Real | 326 | 0.0 | 425 | -8.7 | -3.2 |
| J3 | Default sim | 214 | 0.0 | 250 | -0.3 | -0.0 |
| J3 | Gains-only sim | 337 | 0.0 | 450 | -11.4 | 0.0 |
| J3 | Gains + ramp sim | 339 | 0.0 | 450 | -11.4 | 0.0 |
| J3 | Fitted sim | 361 | 0.0 | 500 | -7.6 | -4.1 |
| J4 | Real | 352 | 0.1 | 500 | -6.4 | 6.9 |
| J4 | Default sim | 213 | 0.0 | 250 | -0.3 | -0.0 |
| J4 | Gains-only sim | 328 | 0.0 | 400 | -11.1 | -0.0 |
| J4 | Gains + ramp sim | 330 | 0.0 | 450 | -11.1 | -0.0 |
| J4 | Fitted sim | 350 | 0.0 | 500 | -7.1 | 6.3 |
| J5 | Real | 207 | 0.0 | 300 | -10.7 | -6.9 |
| J5 | Default sim | 220 | 0.0 | 250 | -0.4 | 0.0 |
| J5 | Gains-only sim | 202 | 0.0 | 250 | -10.2 | 0.0 |
| J5 | Gains + ramp sim | 205 | 0.0 | 300 | -10.2 | 0.0 |
| J5 | Fitted sim | 219 | 0.0 | 300 | -11.4 | -3.5 |
| J6 | Real | 222 | 0.0 | 300 | -2.7 | 1.2 |
| J6 | Default sim | 219 | 0.0 | 250 | -0.2 | 0.0 |
| J6 | Gains-only sim | 207 | 0.0 | 250 | -2.9 | 0.0 |
| J6 | Gains + ramp sim | 212 | 0.0 | 300 | -2.9 | 0.0 |
| J6 | Fitted sim | 226 | 0.0 | 300 | -2.4 | 1.0 |
| J7 | Real | 241 | 0.1 | 375 | -9.4 | -2.4 |
| J7 | Default sim | 215 | 0.0 | 250 | -0.1 | -0.0 |
| J7 | Gains-only sim | 204 | 0.0 | 250 | -5.0 | -0.0 |
| J7 | Gains + ramp sim | 206 | 0.0 | 300 | -5.0 | -0.0 |
| J7 | Fitted sim | 237 | 0.0 | 300 | -9.0 | -0.8 |

**0.2 rad steps**

| Joint | Source | Rise [ms] | Overshoot [%] | Settling [ms] | Shortfall [mrad] | Bias [mrad] |
|---|---|---:|---:|---:|---:|---:|
| J1 | Real | 392 | 0.0 | 550 | -7.1 | 1.5 |
| J1 | Default sim | 221 | 0.0 | 300 | -0.0 | -0.0 |
| J1 | Gains-only sim | 351 | 0.0 | 450 | -11.3 | -0.0 |
| J1 | Gains + ramp sim | 353 | 0.0 | 450 | -11.3 | -0.0 |
| J1 | Fitted sim | 386 | 0.1 | 500 | -9.4 | 1.6 |
| J2 | Real | 351 | 0.0 | 500 | -8.2 | -3.2 |
| J2 | Default sim | 222 | 0.0 | 275 | -0.3 | 0.0 |
| J2 | Gains-only sim | 336 | 0.0 | 450 | -9.2 | 0.1 |
| J2 | Gains + ramp sim | 339 | 0.0 | 450 | -9.3 | 0.1 |
| J2 | Fitted sim | 365 | 0.0 | 500 | -8.3 | -3.4 |
| J3 | Real | 371 | 0.0 | 525 | -7.1 | -5.2 |
| J3 | Default sim | 220 | 0.0 | 275 | -0.3 | 0.0 |
| J3 | Gains-only sim | 345 | 0.0 | 450 | -11.2 | -0.0 |
| J3 | Gains + ramp sim | 349 | 0.0 | 450 | -11.2 | -0.0 |
| J3 | Fitted sim | 366 | 0.0 | 500 | -7.6 | -4.1 |
| J4 | Real | 348 | 0.0 | 500 | -5.8 | 5.7 |
| J4 | Default sim | 220 | 0.0 | 275 | -0.3 | -0.0 |
| J4 | Gains-only sim | 335 | 0.0 | 450 | -9.9 | -0.1 |
| J4 | Gains + ramp sim | 339 | 0.0 | 450 | -9.9 | -0.1 |
| J4 | Fitted sim | 357 | 0.0 | 500 | -6.9 | 6.3 |
| J5 | Real | 200 | 0.0 | 275 | -15.9 | -0.7 |
| J5 | Default sim | 223 | 0.0 | 300 | -0.4 | 0.0 |
| J5 | Gains-only sim | 202 | 0.0 | 250 | -10.2 | 0.0 |
| J5 | Gains + ramp sim | 205 | 0.0 | 300 | -10.2 | 0.0 |
| J5 | Fitted sim | 220 | 0.0 | 300 | -11.4 | -3.5 |
| J6 | Real | 221 | 0.0 | 300 | -2.9 | 1.1 |
| J6 | Default sim | 225 | 0.0 | 300 | -0.2 | 0.0 |
| J6 | Gains-only sim | 210 | 0.0 | 250 | -2.9 | 0.0 |
| J6 | Gains + ramp sim | 215 | 0.0 | 300 | -2.9 | 0.0 |
| J6 | Fitted sim | 227 | 0.0 | 300 | -2.4 | 1.0 |
| J7 | Real | 211 | 0.0 | 300 | -11.1 | -0.2 |
| J7 | Default sim | 222 | 0.0 | 300 | -0.1 | -0.0 |
| J7 | Gains-only sim | 204 | 0.0 | 250 | -5.0 | -0.0 |
| J7 | Gains + ramp sim | 206 | 0.0 | 300 | -5.0 | -0.0 |
| J7 | Fitted sim | 237 | 0.0 | 300 | -9.0 | -0.8 |

## Chirp: gain [dB] / phase [deg] of q vs. q_target

| Joint | Source | 0.2 Hz | 0.5 Hz | 1.0 Hz | 1.5 Hz | 2.0 Hz | 2.5 Hz |
|---|---|---:|---:|---:|---:|---:|---:|
| J1 | Real | -0.7 / -22 | -1.8 / -42 | -4.9 / -71 | -8.8 / -90 | -12.4 / -102 | -15.6 / -108 |
| J1 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -31 | -3.9 / -36 | -5.0 / -38 |
| J1 | Gains-only sim | -0.7 / -21 | -1.6 / -38 | -4.7 / -63 | -9.1 / -80 | -13.8 / -86 | -18.1 / -88 |
| J1 | Gains + ramp sim | -0.7 / -22 | -1.6 / -43 | -4.7 / -73 | -9.1 / -95 | -13.9 / -107 | -18.5 / -114 |
| J1 | Fitted sim | -0.7 / -22 | -1.7 / -42 | -5.0 / -70 | -9.0 / -90 | -13.1 / -102 | -16.9 / -110 |
| J2 | Real | -0.7 / -21 | -1.5 / -43 | -4.3 / -74 | -8.2 / -96 | -11.7 / -108 | -14.7 / -118 |
| J2 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -32 | -3.8 / -36 | -5.0 / -39 |
| J2 | Gains-only sim | -0.6 / -21 | -1.3 / -39 | -4.4 / -68 | -9.2 / -88 | -14.3 / -92 | -19.0 / -95 |
| J2 | Gains + ramp sim | -0.6 / -23 | -1.3 / -44 | -4.4 / -78 | -9.2 / -102 | -14.6 / -113 | -19.5 / -119 |
| J2 | Fitted sim | -0.6 / -21 | -1.4 / -43 | -4.5 / -74 | -8.6 / -97 | -12.9 / -109 | -16.8 / -116 |
| J3 | Real | -0.6 / -20 | -1.5 / -41 | -4.2 / -69 | -7.6 / -90 | -11.4 / -103 | -14.4 / -108 |
| J3 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -32 | -3.9 / -36 | -5.0 / -39 |
| J3 | Gains-only sim | -0.7 / -21 | -1.5 / -38 | -4.7 / -64 | -9.1 / -81 | -13.9 / -87 | -18.3 / -89 |
| J3 | Gains + ramp sim | -0.7 / -22 | -1.5 / -43 | -4.7 / -74 | -9.1 / -96 | -14.0 / -108 | -18.7 / -115 |
| J3 | Fitted sim | -0.5 / -20 | -1.4 / -40 | -4.3 / -69 | -8.0 / -90 | -11.8 / -103 | -15.1 / -111 |
| J4 | Real | -0.5 / -20 | -1.3 / -41 | -3.9 / -73 | -7.8 / -96 | -11.9 / -112 | -14.8 / -118 |
| J4 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -32 | -3.8 / -37 | -5.0 / -39 |
| J4 | Gains-only sim | -0.6 / -21 | -1.4 / -39 | -4.4 / -68 | -9.2 / -87 | -14.2 / -92 | -18.9 / -95 |
| J4 | Gains + ramp sim | -0.7 / -23 | -1.4 / -44 | -4.5 / -77 | -9.2 / -101 | -14.5 / -112 | -19.4 / -118 |
| J4 | Fitted sim | -0.5 / -20 | -1.3 / -42 | -4.1 / -73 | -8.0 / -97 | -12.1 / -109 | -15.7 / -117 |
| J5 | Real | -0.9 / -15 | -1.2 / -25 | -2.5 / -43 | -4.5 / -60 | -7.1 / -74 | -9.7 / -80 |
| J5 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.4 / -24 | -2.7 / -31 | -4.0 / -35 | -5.1 / -37 |
| J5 | Gains-only sim | -0.5 / -13 | -0.8 / -20 | -2.3 / -35 | -4.6 / -47 | -7.4 / -56 | -9.8 / -60 |
| J5 | Gains + ramp sim | -0.5 / -15 | -0.9 / -25 | -2.3 / -44 | -4.7 / -61 | -7.6 / -75 | -10.6 / -85 |
| J5 | Fitted sim | -0.6 / -15 | -1.0 / -25 | -2.7 / -43 | -5.3 / -59 | -8.5 / -72 | -11.7 / -81 |
| J6 | Real | -0.2 / -9 | -0.5 / -20 | -1.6 / -36 | -3.1 / -50 | -4.7 / -61 | -6.2 / -69 |
| J6 | Default sim | -0.1 / -6 | -0.4 / -13 | -1.3 / -24 | -2.6 / -31 | -3.9 / -35 | -5.0 / -37 |
| J6 | Gains-only sim | -0.2 / -8 | -0.5 / -15 | -1.4 / -27 | -2.9 / -37 | -4.6 / -42 | -5.9 / -47 |
| J6 | Gains + ramp sim | -0.2 / -10 | -0.5 / -20 | -1.5 / -36 | -3.1 / -51 | -4.8 / -62 | -6.3 / -70 |
| J6 | Fitted sim | -0.2 / -9 | -0.5 / -20 | -1.6 / -36 | -3.2 / -50 | -4.9 / -60 | -6.4 / -68 |
| J7 | Real | -0.6 / -14 | -1.0 / -25 | -2.4 / -42 | -4.4 / -57 | -6.8 / -68 | -8.9 / -76 |
| J7 | Default sim | -0.1 / -5 | -0.4 / -11 | -1.4 / -22 | -2.7 / -29 | -4.1 / -32 | -4.7 / -35 |
| J7 | Gains-only sim | -0.2 / -9 | -0.6 / -17 | -1.6 / -30 | -3.3 / -41 | -5.3 / -48 | -6.7 / -56 |
| J7 | Gains + ramp sim | -0.2 / -11 | -0.6 / -22 | -1.7 / -40 | -3.4 / -55 | -5.4 / -68 | -7.3 / -77 |
| J7 | Fitted sim | -0.4 / -14 | -0.9 / -24 | -2.5 / -42 | -4.9 / -57 | -7.7 / -68 | -10.3 / -76 |

## Lag of q behind q_target (cross-correlation, chirps and multi-joint) [ms]

| Source | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real | 226 | 239 | 221 | 218 | 132 | 102 | 130 |
| Default sim | 70 | 65 | 71 | 66 | 68 | 64 | 59 |
| Gains-only sim | 209 | 224 | 212 | 208 | 106 | 77 | 89 |
| Gains + ramp sim | 235 | 251 | 238 | 234 | 131 | 102 | 115 |
| Fitted sim | 230 | 242 | 223 | 221 | 131 | 102 | 130 |
