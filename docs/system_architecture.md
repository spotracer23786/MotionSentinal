# ROADWISE System Architecture

## 1. End-to-End Architecture Overview

ROADWISE decouples **experimental uncertainty-aware decision-making** from **baseline Webots actuation** (strictly shadow mode during research validation):

1. **Simulation Environment (`simulation/webots/`)**: Webots R2027a simulates ego Lincoln MKZ dynamics on a 5 km multi-lane highway coupled with SUMO 1.29.0 mixed traffic (`car`, `motorcycle`, `bus`, `truck`, `trailer`) across progressive density worlds (`roadwise_dense_low.wbt`, `roadwise_dense_medium.wbt`, `roadwise_dense_high.wbt`, `roadwise_dense_highway.wbt`) plus the preserved baseline (`roadwise_highway.wbt`).
2. **Radar & Evaluation Metadata Bridge (`radar_target_tracker.c`)**:
   - **Channel 0 (`1028 B` @ 100 Hz):** Distance-sorted 64-target radar detection packets `(distance, azimuth, radial_speed, received_power)`.
   - **Channel 1 (`RWM2` @ 10 Hz):** Strictly isolated simulation-evaluation-only SUMO ground-truth metadata (`x, y, length, width, class_id, sumo_id[16]`), never fed into radar detection or Kalman kinematics.
3. **Perception & World-Frame Tracking (`perception/`)**:
   - `EgoStateEstimator` (`ego_estimator.py`): Converts speed (`km/h -> m/s`), estimates heading, and removes the `5.03 m` GPS lever arm (`frames.py`).
   - `WorldRadarTracker` (`radar_tracker.py`): Filters ego self-reflections (`distance <= 1.5 m`), performs 1-to-1 Hungarian association (`d_pos + 0.35 * dv_rad`, `MAX_RADIAL_VEL_DIFF = 10.0 m/s`), updates a 4-state world Kalman filter `[x, y, vx, vy]`, enforces speed/acceleration guards (`<= 45.0 m/s`), coasts mature tracks through up to `1.20 s` occlusion with covariance inflation, resets history safely after `> 0.35 s` gaps, and exports `50 x 4` 10 Hz histories.
   - `SumoTrackEvaluator` (`eval_attribution.py`): Independently aligns radar tracks to ground-truth SUMO IDs within radar FOV (`1.5..100 m`, `±0.70 rad`) to quantify ID switches, fragmentation, continuity, occlusion reacquisitions, false tracks, and missed detections.
4. **Batched Prediction & Fusion (`prediction/`, `training/`)**:
   - `RoadwiseLSTM` (`training/model.py`, cached `checkpoints/roadwise_lstm_v2.pth`): 2-layer LSTM (`hidden=128`, `dropout=0.2`) mapping normalized `(50, 4)` histories to `(30, 2)` future displacements (`0.1–3.0 s`).
   - `predict_with_adaptive_model_batch()` (`adaptive_inference.py`): Executes one batched CUDA forward pass for up to 32 mature tracks (`6.31 ms` mean at `N=32`), combining LSTM output with Constant Velocity via frozen behavior weights (`stable: 0.2`, `changing_speed: 0.4`, `turning: 0.2`).
5. **Uncertainty, OBB Footprint Risk & Planning (`prediction/multi_hypothesis.py`, `safety/`, `planning/`)**:
   - `predict_multiple()` rolls out 5 body-frame kinematic hypotheses rotated by heading (`straight`, `accelerate`, `brake`, `turn_left`, `turn_right`); `calculate_uncertainty()` computes heuristic RMS spread (not calibrated probabilistic intervals).
   - `safety/geometry.py` provides exact 2D oriented bounding-box (`obb_distance`) surface-to-surface clearance (`O(1)` closed-form aligned path + 4-axis SAT/local-AABB exact projection) and `footprint_within_road_bounds(1.25, 12.5)` excluding the pedestrian lane (`Y > 12.5 m`).
   - `evaluate_traffic_risk()` integrates multi-hypothesis risk inflated by coasting covariance.
   - `choose_action()` scores 5 body-frame actions using heading-projected progress, Noisy-OR multi-vehicle risk aggregation, and road-boundary feasibility.
6. **Independent Safety Supervision (`safety/supervisor.py`)**:
   - `safety_check()` re-evaluates the planner's proposal against an independent constant-velocity traffic model and road bounds, overriding unsafe or invalid actions to `"brake"`.
7. **Shadow Logging & Real-Time Bird's-Eye Visualization (`roadwise_controller.py`, `visualization/`)**:
   - `ShadowModeLogger` records bounded `shadow_steps.csv`, `delayed_eval.csv` (realized CV, raw LSTM, and Adaptive ADE/FDE), and `shadow_frames.jsonl` (`roadwise.shadow_frame.v1` schema in `visualization/frame_schema.py`).
   - `visualization/app.py` (Tkinter + Pillow) streams live frames via NTFS `SEEK_END` tailing or replays runs with vehicle inspection and observed trajectory error comparison.

## 2. Phase 5 Scenario & Evaluation Architecture

Phase 5 extends the simulation and evaluation layers while keeping all prediction models, fusion weights, planners, supervisors, and baseline Webots actuators unchanged:

1. **Reproducible Scenario Generator (`simulation/webots/worlds/scenarios/generate_scenarios.py`):**
   - Preserves `roadwise_highway.wbt`, `roadwise_dense_low.wbt`, and `roadwise_dense_medium.wbt`, and generates deterministic seeded worlds, SUMO configs, optional SUMO native triggers (`sumo.add.xml` `<variableSpeedSign>` / `<rerouter><closingLaneReroute>`), and `scenario_manifest.json` files for all 7 P5 scenarios (`S1`–`S7`, seeds `42`–`48`), verified with `validate_world_sumo_spawns()`.
2. **Quantitative P5 Evaluator (`evaluation/evaluate_p5_scenarios.py`):**
   - Computes explicit `detection_rate = (total_in_fov_obs - missed_detections) / total_in_fov_obs` distinct from `track_continuity = matched_in_fov_obs / total_in_fov_obs`, handles 15-char C wire-ID truncation strictly in offline attribution, and measures key-actor occlusion gaps, coasting uncertainty growth, and reacquisition resets.
   - Computes 2D constant-velocity oriented-footprint TTC (`compute_footprint_ttc`) via bounding-circle pruning plus 0.05 s scan and 16-iteration bisection, distinguishing closing collisions from parallel non-colliding traffic (`math.inf`).
   - Evaluates horizon-stratified prediction accuracy (`0.5 s`, `1.0 s`, `2.0 s`, `3.0 s`) on matched mature tracks in `shadow_frames.jsonl`, pools `delayed_eval.csv` across vehicle classes/behaviors/track quality/coasting/reacquisition, measures `risk_detection_delay_s` and `brake_response_delay_s` (reporting early negative delays, positive delays, no-detection cases, and pre-trigger false alarms), and enforces explicit per-scenario acceptance gates.
3. **Observed Architectural Limitations Under P5 Stress Tests:**
   - **CPU OBB Decision Bottleneck vs Fast GPU Batching:** PyTorch CUDA batched LSTM inference runs in `6.37–14.49 ms` mean on an RTX 3050 4 GB GPU, whereas pure-Python OBB clearance evaluation across 15–64 tracks pushes dense-traffic P95 step latency to `186.82–227.19 ms` (`> 100 ms` budget).
   - **Unfiltered Opposite Carriageway Risk:** Oncoming traffic (`edge="1"`, `Y < 0`) across the median divider is not masked from risk scoring, contributing `3–9` pre-trigger false alarms and elevated baseline braking proposals.
   - **15-Char `sumo_id` Wire Buffer:** `RWM2` C struct reserves `char[16]`, truncating SUMO actor IDs longer than 15 characters in logged telemetry.

## 3. Phase 6 Architectural Upgrades

Phase 6 preserves all P5 baseline artifacts while resolving protocol, latency, geometry-filtering, and domain-shift bottlenecks:

1. **`RWM3` Evaluation Bridge & Lifecycle Tracker (`perception/`):**
   - `radar_target_tracker.c` + `perception/frames.py` now support `SUMO_METADATA_MAGIC_V3 = b"RWM3"` (`char[32]` `sumo_id`, `52 B/record`) with backward compatibility for `RWM1` and `RWM2`.
   - `WorldRadarTracker` adds explicit track lifecycle states (`tentative`, `confirmed`, `coasting`, `lost`, `mature`), 100 Hz step `dv_allowance` spike rejection, 3-stage cascading Hungarian assignment, duplicate cluster suppression, and a `3.5 s` dormant mature Re-ID gallery (with history reset so LSTM/GRU inference never consumes stale coasting states).
2. **Vectorized Geometry, Planning & Risk (`safety/`, `planning/`, `prediction/multi_hypothesis.py`):**
   - `obb_distance_batch()` (`safety/geometry.py`), `predict_multiple_batch()`, vectorized `_score_vectorized_actions()`, and `evaluate_traffic_risk_batch()` eliminate nested Python OBB loops (`7.7x` geometry speedup at 32 tracks; `S7_dense_mixed` P95 latency `227.19 ms -> 93.15 ms`).
3. **Divided-Carriageway Geometry (`safety/road_geometry.py`):**
   - `DividedCarriagewayGeometry` (`DEFAULT_HIGHWAY_GEOMETRY`: divider at `Y = 0.0 m`, drivable forward lane bounds `(1.25, 12.5)`) isolates opposite-direction carriageway vehicles from highway risk scoring while continuing to evaluate lateral barrier crossovers and self-lane cut-ins.
4. **`RoadwiseGRU_v3` & 2D Uncertainty Calibration (`training/model_v3.py`, `prediction/predictor_v3.py`, `prediction/uncertainty_calibration.py`):**
   - Residual GRU + heteroscedastic Gaussian variance (`[dx, dy, log_var_x, log_var_y]`) trained jointly on disjoint multi-class SUMO highway sequences (`datasets/processed/roadwise_highway_v3.npz`, seeds `1001..1008`) and Argoverse 2 training sequences with validation-fitted temperature scaling (`checkpoints/roadwise_v3_highway.pth`), alongside quantitative `PICP`, `ECE`, and `RMS_z` calibration checks.

## 4. Phase 6.6 Reliability, Async Logging & Readiness Architecture

1. **100 Hz Ghost Suppression & Extended Re-ID (`perception/radar_tracker.py`):**
   - Coasting TTL scales smoothly with observed track tenure (`0.35 + 1.5 * seen_duration`), short glints `< 0.40 s` are barred from the dormant gallery, initial lateral covariance std is tightened (`4.0 -> 2.4 m/s`), the premature `pred_vrad * meas_vrad < -4.0` rejection is replaced by a soft penalty above `12.0`, redundant coasting duplicates inside confirmed track footprints are pruned immediately, and dormant mature Re-ID extends to `4.50 s` (`lat <= 2.8 m`), cutting pooled live ID switches `472 -> 316` (`-33.1%`).
2. **Non-Blocking Async Frame Logger & GC-Reduced Risk Aggregation (`roadwise_controller.py`, `safety/integrated_risk.py`):**
   - `ShadowModeLogger.log_frame()` serializes `roadwise.shadow_frame.v1` JSONL off-thread via a bounded `queue.Queue` daemon writer (`close()` drains deterministically), while `evaluate_traffic_risk_batch()` computes batched NumPy uncertainty moments without nested tuple allocations (`S7 P95 = 40.68 ms`, `S1 P95 = 70.55 ms`).
3. **Closed-Loop Readiness Audit (`experiments/P66_SAFETY_READINESS.md`):**
   - Identifies the missing actuation safety boundaries (continuous target speed/jerk/steering rate limiter, side/rear blind-spot veto gate for lane changes, hysteresis dwell timer, and `150–200 ms` watchdog E-stop) and defines a 5-stage (Stage A–E) Phase 7 validation protocol.

## 5. Phase 7 Operational Conformal Uncertainty & Isolated Stage B Closed-Loop Control

Phase 7 maintains strict separation between multi-vehicle shadow evaluation and empty-highway closed-loop actuation:

1. **Operational Conformal Forecast Interface (`prediction/forecast_interface.py`, `checkpoints/p7_conformal_calibration.json`):**
   - Validation-fitted conformal uncertainty scaling (`horizon_factors`, `behavior_factors`, `coasting_factor/rate`, `reacquired_factor`, and Kalman position covariance) calibrates `RoadwiseGRU_v3` prediction dispersion into explicit 5-hypothesis planner & risk envelopes consumed by `choose_action()` and `evaluate_traffic_risk_batch()` (`cv_fallback` retained for immature tracks).
2. **Modular Safety & Watchdog Boundaries (`control/safety_interfaces.py`):**
   - Implements `CommandSafetyLimiter` (hard speed, accel, decel, jerk, steering angle, steering slew, staleness, NaN/Inf, E-stop check), `BlindZoneMonitor` (`CLEAR`/`OCCUPIED`/`UNKNOWN` from physical side/rear distance sensors without fabricating front-radar side targets), `LaneChangeHysteresis`, and independent `EmergencyStopWatchdog`.
3. **Shadow Stage A vs. Closed-Loop Stage B Separation:**
   - `roadwise_controller.py` executes Steps 1–7 in **shadow mode only** across all 7 live SUMO worlds (baseline actuators untouched).
   - `control/closed_loop.py` (`ClosedLoopSafetyController`) + `simulation/webots/controllers/roadwise_closed_loop_controller/roadwise_closed_loop_controller.py` executes the full 9-stage Perception -> Tracking -> Prediction -> Risk -> Planning -> Supervisor -> Validation -> Watchdog -> Webots Driver chain **exclusively** inside `simulation/webots/worlds/roadwise_p7_closed_loop_empty.wbt` (`5–15 km/h` Stage B validation only; Stages C–E deferred).
