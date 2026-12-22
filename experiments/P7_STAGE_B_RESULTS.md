# ROADWISE P7 Stage B Results — Controlled Empty-Highway Closed-Loop Validation

**Status:** PASSED (`stage_b_all_passed = true` across 5, 10, 10-repeat, and 15 km/h live runs)  
**Scope Constraint:** Empty straight highway world ONLY (`simulation/webots/worlds/roadwise_p7_closed_loop_empty.wbt`). Stages C–E (closed-loop moving traffic) are NOT implemented or claimed.  
**Evaluation Script:** `evaluation/evaluate_p7_stage_b.py` (`experiments/P7_FINAL_RESULTS.json`)

---

## 1. Closed-Loop Controller Architecture

`simulation/webots/controllers/roadwise_closed_loop_controller/roadwise_closed_loop_controller.py` wraps `control/closed_loop.py` (`ClosedLoopSafetyController`) without modifying `roadwise_controller.py` (which remains strictly shadow-only). Each 100 Hz Webots step (`basicTimeStep = 10 ms`) executes the explicit chain:

`Perception (GPS + Radar + Distance Sensors) -> WorldRadarTracker -> GRU v3 + Conformal Interface -> Risk Assessment -> Planner -> Safety Supervisor + BlindZoneMonitor -> CommandSafetyLimiter -> Independent EmergencyStopWatchdog -> Webots Driver Actuators`.

---

## 2. Live Webots Stage B Quantitative Results (24.3 s Each, 2,430 Steps)

Each scripted live run executes:
1. `0.00–1.50 s`: Startup rest hold (`0.0 km/h`)
2. `1.50–9.50 s`: Controlled acceleration + steady cruise (`5`, `10`, `15` km/h)
3. `9.50–13.00 s`: Controlled braking deceleration to standstill
4. `13.00–14.70 s`: Standstill fault injection (`NONFINITE_COMMAND`, `STALE_COMMAND`, `SENSOR_TIMEOUT`, `WATCHDOG_PLANNER_TIMEOUT`) + standstill `recover()`
5. `14.70–20.00 s`: Safe restart acceleration & second cruise (`5`, `10`, `15` km/h)
6. `20.00–24.30 s`: Live moving E-stop (`trigger_estop=True`) + latched standstill hold

| Target Run | Run Directory | Startup Max (km/h) | Cruise 1 Mean / MAE (km/h) | Decel End (km/h) | Cruise 2 Mean / MAE (km/h) | Y Bounds [Min, Max] (m) | Max `\|Steer\|` (rad) | E-Stop Stop Dist (m) / Time (s) | Mean / P95 Lat (ms) | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| **5 km/h** | `p7b_5kmh_20261221_115816` | 0.028 | 4.9945 / 0.0055 | 0.000 | 4.9662 / 0.0338 | [6.8590, 7.0799] | 0.0075 | 0.172 m / 0.28 s | 1.476 / 2.359 | **PASS** |
| **10 km/h** | `p7b_10kmh_20261221_120001` | 0.028 | 9.9871 / 0.0129 | 0.000 | 9.9300 / 0.0700 | [6.8604, 7.2951] | 0.0067 | 0.683 m / 0.53 s | 1.084 / 1.698 | **PASS** |
| **10 km/h (Repeat)** | `p7b_10kmh_repeat_20261221_120532` | 0.028 | 9.9871 / 0.0129 | 0.000 | 9.9360 / 0.0640 | [6.8608, 7.1677] | 0.0069 | 0.683 m / 0.53 s | 0.689 / 0.979 | **PASS** |
| **15 km/h** *(post-fix)* | `p7b_15kmh_20261221_120427` | 0.028 | 14.9506 / 0.0494 | 0.000 | 14.9081 / 0.0919 | [6.8750, 6.8750] | 0.0000 | 1.539 m / 0.78 s | 0.843 / 0.986 | **PASS** |

*Preserved diagnostic pre-fix run:* `p7b_15kmh_20261221_120141` (`FAIL` on Cruise 2 MAE = `3.2592 km/h` and `1.7058 m` lateral excursion before fixing the 100 Hz `EgoStateEstimator` initial-heading `yaw_rate` spike; see `experiments/P7_FAILURE_ANALYSIS.md`).

---

## 3. Reproducibility & Safety Verification

- **Road-Boundary Compliance:** 100% (`2,430 / 2,430` steps per run inside `[1.25, 12.5]` m; zero road departures, zero collisions).
- **Determinism / Repeatability:** `10kmh` vs `10kmh_repeat` reproduced identical `cruise1_mean_kmh = 9.9871`, identical `estop_stopping_distance_m = 0.683 m` (`0.53 s`), and identical safety-gate counts across all 2,430 steps (`1924 OK`, `431 EXPLICIT_ESTOP_REQUEST`, `25 STALE_SENSORS`, `20 WATCHDOG_PLANNER_TIMEOUT`, `10 NONFINITE_COMMAND`, `10 STALE_COMMAND`, `10 SENSOR_TIMEOUT`).
- **Actuator Latency:** `0.689–1.476 ms` mean (`0.979–2.359 ms` P95) at 100 Hz loop timing on an empty world (no multi-track GPU batch load).

Visual evidence is saved under `assets/p7/` (`02_stage_b_15kmh_bev.png`, `03_stage_b_estop_bev.png`, `04_speed_tracking_5_10_15.png`, `05_steering_and_lateral_stability.png`, `06_trajectory_actual_vs_target.png`, `07_watchdog_and_estop_timeline.png`).
