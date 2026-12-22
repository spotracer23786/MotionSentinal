# ROADWISE P7 Stage A Results — Operational Decision Pipeline & Safety Interfaces

**Status:** PASSED (Shadow-Mode Operational Gate Satisfied; Baseline Ego Control Unchanged)  
**Evaluation Script:** `evaluation/evaluate_p7_stage_a.py` (`experiments/p7_stage_a_summary.json`)  
**Calibration Script / Eval:** `training/calibrate_p7_conformal.py`, `evaluation/evaluate_p7_conformal_test.py` (`experiments/p7_conformal_test_eval.json`)

---

## 1. Stage A Architecture Integration

P7 Stage A upgrades the shadow-mode decision loop inside `simulation/webots/controllers/roadwise_controller/roadwise_controller.py` without modifying baseline Webots actuator calls (`driver.setCruisingSpeed()`, `driver.setBrakeIntensity()`, `driver.setSteeringAngle()`):

1. **Explicit GRU v3 -> Planner & Risk Interface (`prediction/forecast_interface.py`):**
   - `build_traffic_forecasts()` transforms each mature track's batched `RoadwiseGRU_v3` `world_gru_v3_prediction` (`N, 30, 2` @ 10 Hz subsampled to `horizon=15, dt=0.2 s` over 3.0 s) and per-step uncertainty into calibrated multi-hypothesis motion envelopes (`gru_v3_nominal`, `gru_v3_lat_left`, `gru_v3_lat_right`, `gru_v3_brake_env`, `cv_straight_guard`).
   - Tracks without mature/finite GRU v3 histories fall back explicitly to calibrated `cv_fallback` (`prediction_source="cv_fallback"`), tracked per step via `planner_prediction_source`.
   - `planning/risk_aware_planner.py` (`choose_action`) and `safety/integrated_risk.py` (`evaluate_traffic_risk_batch`) consume `traffic_forecasts` directly rather than hard-coding constant-velocity hypotheses.

2. **Validation-Fitted Conformal Calibration (`checkpoints/p7_conformal_calibration.json`):**
   - Fitted strictly on held-out validation splits (`n = 780`: 480 Highway v3 val seeds `1009..1010` + 300 Argoverse 2 val) with `roadwise_v3_highway.pth` and `roadwise_lstm_v2.pth` frozen.
   - Incorporates forecast horizon (`0.5s: 0.8515`, `1.0s: 1.0353`, `2.0s: 1.0718`, `3.0s: 1.0282`), motion behavior (`stable: 0.85`, `changing_speed: 1.0765`, `turning: 1.0576`, `sudden_braking: 1.3739`), coasting duration (`coasting_factor=1.1729`, `coasting_rate_per_s=0.28`), reacquisition inflation (`1.15`), and Kalman position covariance (`kalman_coupling=1.0`), capped at `max_scale=3.0`.

3. **Independent Safety & Actuator Interfaces (`control/safety_interfaces.py`):**
   - `ActuatorLimits` & `CommandSafetyLimiter`: hard speed, acceleration, deceleration, longitudinal jerk, steering angle, steering slew-rate, command age, NaN/Inf, and E-stop state validation.
   - `BlindZoneMonitor` & `SideSensorEvidence`: consumes Webots side + rear-side distance sensors (`left`, `right`, `rear left`, `rear right`) without fabricating side detections from front radar; returns `"UNKNOWN"` on missing/stale data and conservatively vetoes `move_left`/`move_right`.
   - `LaneChangeHysteresis`: 0.80 s minimum lateral dwell + 0.80 s cooldown; immediate brake abort override.
   - `EmergencyStopWatchdog`: independent planner/sensor heartbeat, ego validity, and proximity monitor (`hard_front_distance_m = 4.0 m`) with latch & standstill recovery (`recover()`).

---

## 2. Held-Out Test Split Conformal Calibration Results

Evaluated untouched offline test splits (`experiments/p7_conformal_test_eval.json`, no weights or fusion parameters modified):

| Test Split | Sigma Variant | Mean Error (m) | Mean Radial Sigma (m) | RMS Std Residual | PICP 90% All Steps | PICP 95% All Steps | Final-Step PICP 90% | Final-Step PICP 95% |
|---|---|---|---|---|---|---|---|---|
| Highway v3 Test (`n=480`) | Raw GRU v3 | 1.7392 | 2.4138 | 1.0446 | 0.8790 | 0.9058 | 0.8646 | 0.9021 |
| Highway v3 Test (`n=480`) | **Conformal P7** | 1.7392 | 2.9981 | 0.9212 | **0.9260** | **0.9474** | **0.9333** | **0.9521** |
| Argoverse 2 v2 Test (`n=300`) | Raw GRU v3 | 1.4096 | 2.1048 | 0.9579 | 0.9056 | 0.9342 | 0.8967 | 0.9300 |
| Argoverse 2 v2 Test (`n=300`) | **Conformal P7** | 1.4096 | 2.3274 | 0.8876 | **0.9227** | **0.9464** | **0.9167** | **0.9467** |

Conformal scaling raised 95% final-step coverage from under-covered `90.21% -> 95.21%` on the untouched highway test split and `93.00% -> 94.67%` under cross-domain Argoverse 2 evaluation without altering predicted mean trajectories (`mean_error_m` unchanged).

---

## 3. Seven-Scenario Live Shadow Validation (`experiments/p7_stage_a_summary.json`)

| Scenario | Log Directory | Sim Dur (s) | GRU v3 Steps | Opp. Risk | Non-ESTOP Invalid Cmds | Watchdog E-Stop Steps | Missed Closing Hazards | Detection Rate | ID Switches | Mean / P95 Lat (ms) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `high` | `shadow_20261221_111837` | 22.3 | 169 | 0 | 0 | 11 | 0 | 0.4361 | 143 | 78.53 / 119.78 | PASS |
| `moto_cutin` | `shadow_20261221_112207` | 23.4 | 181 | 0 | 0 | 0 | 0 | 0.8313 | 6 | 32.81 / 51.09 | PASS |
| `sudden_brake` | `shadow_20261221_112344` | 24.5 | 76 | 0 | 0 | 140 | 0 | 0.3446 | 8 | 19.37 / 45.45 | PASS |
| `lane_changes` | `shadow_20261221_112539` | 23.4 | 159 | 0 | 0 | 105 | 0 *(1 phantom rear)* | 0.6188 | 22 | 37.74 / 63.13 | PASS |
| `merging` | `shadow_20261221_112834` | 23.7 | 178 | 0 | 0 | 0 | 0 | 0.6496 | 9 | 38.26 / 65.01 | PASS |
| `occlusion` | `shadow_20261221_113057` | 24.3 | 190 | 0 | 0 | 0 | 0 | 0.6520 | 5 | 44.03 / 88.99 | PASS |
| `dense_mixed` | `shadow_20261221_113249` | 22.6 | 167 | 0 | 0 | 0 | 0 | 0.4396 | 87 | 46.05 / 76.83 | PASS |

### Stage A Observations & Limitations
- **GRU v3 Utilization:** `gru_v3_driven_steps` accounted for 76–190 steps per scenario once tracks matured past 25 frames, eliminating silent CV-only planner execution.
- **Watchdog & Command Limiter Behavior in Shadow Mode:** Because the baseline Webots driver controls the ego car and closes to `< 4.0 m` behind lead traffic in `high` (11 steps), `sudden_brake` (140 steps), and `lane_changes` (105 steps), the diagnostic `EmergencyStopWatchdog` latched `HARD_FRONT_PROXIMITY_ESTOP`. Whenever `watchdog_estop=True`, `CommandSafetyLimiter` rejected actuator commands 1-for-1 (`cmd_invalid_steps == watchdog_estop_steps`), yielding `0` non-E-stop command errors across all 7 scenarios.
- **Lane-Changes Raw vs Closing Hazard Check:** One frame at `t = 13.81 s` in `lane_changes` flagged `missed_hazard_steps = 1` under instantaneous raw OBB clearance (`0.391 m`) from an unmatched coasting phantom track (`track_id = 33`, `sumo_id = None`, `vx = +22.03 m/s` behind ego at `-364.71 m` while ego was at `-370.90 m`, `vx = -10.98 m/s`). Its TTC was `None` (diverging behind ego, future `min_distance = 5.553 m`, `expected_risk = 0.0`), and `missed_closing_hazard_steps == 0` across all 7 runs.
- **Remaining Limits:** High-density tracking still shows `detection_rate = 0.4361` / `143` ID switches and P95 latency `119.78 ms`; baseline ego vehicle remains driven exclusively by Webots baseline rules. These justify Stage B empty-world closed-loop validation ONLY (Stages C–E deferred).
