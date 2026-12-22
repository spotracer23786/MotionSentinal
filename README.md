<div align="center">

# ROADWISE (MotionSentinal)

### Uncertainty-Aware Motion Prediction and Safety-Constrained Decision-Making for Autonomous Vehicles in Dense Mixed Traffic

[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)
[![Webots](https://img.shields.io/badge/Webots-R2027a-0066CC?style=flat-square)](simulation/webots/worlds/roadwise_highway.wbt)
[![SUMO](https://img.shields.io/badge/Eclipse%20SUMO-1.29.0-4D7C0F?style=flat-square)](THIRD_PARTY_LICENSES.md)
[![Tests](https://img.shields.io/badge/Pytest-138%20Passed%20(Local)-16A34A?style=flat-square)](tests/)
[![License](https://img.shields.io/badge/Code%20License-MIT-black?style=flat-square)](LICENSE)

*Built and benchmarked on Webots R2027a + SUMO 1.29.0 | Tested on NVIDIA RTX 3050 4 GB + Python 3.11.9*

<br>

![ROADWISE Bird's-Eye Visualization and Real-Time Monitoring Dashboard](assets/final_demo/06_bev_e1_mixed_dashboard.png)

*Live ROADWISE Bird's-Eye View during mixed-traffic closed-loop evaluation (`p7t_e1_mixed`): 100 Hz Lincoln MKZ ego state with +1.5 m safety clearance halo, raw radar cone, persistent world tracks (`car`, `truck`, `motorcycle`, `bus`), Constant Velocity vs. `RoadwiseGRU_v3` trajectories, delayed online error scoring, and safety supervisor verification.*

</div>

---

> [!IMPORTANT]
> **Research Prototype & Scope Disclosure:** ROADWISE is an academic autonomous-driving research platform evaluated on offline trajectory datasets (**Argoverse 2**, **Synthetic Highway v3**) and inside **Webots R2027a + Eclipse SUMO 1.29.0** simulations across three strictly isolated control modes:
> 1. **P5-P6.6 & P7 Stage A (Shadow Mode Only):** [roadwise_controller.py](simulation/webots/controllers/roadwise_controller/roadwise_controller.py) runs full perception, prediction, risk, and safety supervision passively while leaving baseline Webots steering/braking actuators untouched.
> 2. **P7 Stage B & Stages C-E (Closed-Loop Lane Keeping & Following):** Separate operational controllers (`roadwise_closed_loop_controller.py`, `roadwise_traffic_cl_controller.py`) actuate empty-highway maneuvers and radar-driven mixed-traffic vehicle following with overtaking disabled.
> 3. **P8 (Separate Surround-Radar Overtaking Research):** An isolated experimental controller (`roadwise_p8_overtake_controller.py`) paired with a 360-degree radar bridge (`p8_surround_radar_bridge.c`) executes safety-gated lane changes inside deterministic highway scenarios.
>
> All live metrics are **simulation-only evaluations** and do **not** constitute real-world vehicle validation, safety certification, or unrestricted open-traffic autonomous driving.

---

## Table of Contents

1. [Problem Statement, Solution & Contributions](#1-problem-statement-solution--contributions)
2. [System Architecture](#2-system-architecture)
3. [Research Progression (P5 -> P6 -> P6.6 -> P7 -> P8)](#3-research-progression-p5---p6---p66---p7---p8)
4. [Phase 8: Surround-Radar Overtaking & Demonstrations](#4-phase-8-surround-radar-overtaking--demonstrations)
5. [Experimental Results (Tests vs. Offline vs. Live Simulation)](#5-experimental-results-tests-vs-offline-vs-live-simulation)
6. [Technology Stack & Repository Structure](#6-technology-stack--repository-structure)
7. [Installation & Reproducibility Guide](#7-installation--reproducibility-guide)
8. [Known Limitations & Future Work](#8-known-limitations--future-work)
9. [Licensing & Governance](#9-licensing--governance)

---

## 1. Problem Statement, Solution & Contributions

### The Real-World Engineering Problem
Dense mixed traffic (cars, motorcycles, buses, trucks, and trailers) exposes three failure modes in naive learning-based autonomous-driving stacks:
- **Domain Shift & Fragile Learned Forecasts:** Sequence models trained on urban datasets (Argoverse 2) degrade severely on high-speed multi-lane highways unless calibrated against kinematic baselines and highway kinematics.
- **Unbounded Latency & Naive Point-Distance Risk:** Sequential collision checks against raw point distances fail both geometrically (ignoring vehicle lengths, widths, and headings) and computationally (missing a 100 ms decision budget as track counts rise).
- **Unsafe Lateral Decisions Without Independent Verification:** Switching lanes from a single front radar or heuristic neural prediction without rear/side blind-zone awareness, uncertainty margins, or an independent supervisor risks high-speed cut-in collisions.

### Proposed ROADWISE Architecture & Key Contributions
- **Research Question:** *Can behavior-adaptive motion prediction combined with uncertainty-aware, footprint-constrained trajectory planning and independent safety supervision improve risk awareness and verification in dense mixed traffic while exposing real-time perception and domain-shift failure modes?*
- **Unified World-Frame Multi-Radar Perception:** Compensates vehicle GPS offsets (`5.03 m`), tracks 64-target front radar (`P4.1+`) and 96-target 360-degree `RWP8` surround radar (`P8`), fuses 100 Hz Kalman filtering with 3-stage cascading Hungarian matching and dormant re-identification, and strictly isolates `RWM3` SUMO ground truth for offline attribution.
- **Adaptive Prediction & Conformal Uncertainty Calibration:** Combines batched CUDA `RoadwiseLSTM` (`P4.3`), multi-class highway `RoadwiseGRU_v3` (`P6`), Constant Velocity (`CV`), and validation-fitted heteroscedastic conformal uncertainty intervals (`P7`) across track quality, coasting duration, and forecast horizon.
- **Vectorized OBB Risk & Independent Safety Supervision:** Vectorizes exact 2D oriented bounding-box (`obb_distance_batch`) clearance and divided-carriageway filtering (`DividedCarriagewayGeometry`), backed by an independent CV+OBB safety supervisor, actuator rate/jerk limits, blind-zone vetoes, and emergency-stop watchdogs.
- **Reproducible Graduated Validation (`P0-P8`):** Benchmarks every milestone separately across **138 automated pytest checks**, **offline held-out test splits**, **live Webots + SUMO shadow runs**, and **closed-loop control/overtaking simulations** with full failure transparency.

---

## 2. System Architecture

![ROADWISE End-to-End Shadow Perception, Prediction and Visualization Architecture](assets/architecture_diagram.png)

*Shadow-mode architecture (`P0-P6.6`): C radar bridge (`100 Hz`) -> world-frame Kalman/Hungarian tracking -> batched CUDA prediction & vectorized OBB risk -> independent safety supervisor -> `roadwise.shadow_frame.v1` structured telemetry & Tkinter/Pillow BEV visualizer (while `roadwise_controller.py` keeps baseline actuators untouched).*

![ROADWISE P7 Operational Conformal Uncertainty and Safe Closed-Loop Control](assets/p7/01_architecture_diagram.png)

*Operational safety architecture (`P7`): explicit propagation of validation-fitted conformal uncertainty (`GRU_v3` + CV guard) through risk assessment, independent supervision, command/jerk/slew rate limiting, and E-stop watchdog before Webots actuator execution.*

| Subsystem | Key Modules | Responsibility |
|---|---|---|
| **Perception & Radar Bridges** | [perception/frames.py](perception/frames.py), [perception/ego_estimator.py](perception/ego_estimator.py), [perception/radar_tracker.py](perception/radar_tracker.py), [perception/surround_radar.py](perception/surround_radar.py), [radar_target_tracker.c](simulation/webots/controllers/radar_target_tracker/radar_target_tracker.c), [p8_surround_radar_bridge.c](simulation/webots/controllers/p8_surround_radar_bridge/p8_surround_radar_bridge.c) | Binary `64`/`96`-target Webots radar packets, chassis clutter suppression, world coordinate transforms, 100 Hz Kalman/Hungarian tracking, dormant Re-ID, lane blind-zone occupancy, isolated `RWM3` GT attribution. |
| **Motion Prediction & Uncertainty** | [prediction/adaptive_inference.py](prediction/adaptive_inference.py), [prediction/predictor_v3.py](prediction/predictor_v3.py), [prediction/forecast_interface.py](prediction/forecast_interface.py), [prediction/uncertainty_calibration.py](prediction/uncertainty_calibration.py), [training/calibrate_p7_conformal.py](training/calibrate_p7_conformal.py) | Frozen CV/LSTM adaptive fusion, multi-class `RoadwiseGRU_v3` batched CUDA inference, 5-hypothesis body-frame rollouts, validation-fitted 2D conformal uncertainty scaling. |
| **Geometry, Risk & Planning** | [safety/geometry.py](safety/geometry.py), [safety/road_geometry.py](safety/road_geometry.py), [safety/integrated_risk.py](safety/integrated_risk.py), [planning/risk_aware_planner.py](planning/risk_aware_planner.py), [planning/lane_change_fsm.py](planning/lane_change_fsm.py), [planning/overtake_planner.py](planning/overtake_planner.py) | Vectorized 2D SAT `obb_distance_batch`, opposite-carriageway barrier filtering, Noisy-OR multi-vehicle risk scoring, 12-state overtaking FSM, and jerk-bounded quintic trajectory generation. |
| **Supervision & Vehicle Control** | [safety/supervisor.py](safety/supervisor.py), [safety/overtake_supervisor.py](safety/overtake_supervisor.py), [control/safety_interfaces.py](control/safety_interfaces.py), [control/closed_loop.py](control/closed_loop.py), [control/traffic_closed_loop.py](control/traffic_closed_loop.py), [control/p8_overtake_controller.py](control/p8_overtake_controller.py) | Independent CV+OBB verification, dual-lane abort recovery, blind-zone veto monitoring, speed/accel/jerk/slew limiters, E-stop watchdog, and isolated Stage B / C-E / P8 closed-loop controllers. |
| **Simulation, Eval & Visualization** | [simulation/webots/worlds/](simulation/webots/worlds/), [evaluation/](evaluation/), [visualization/app.py](visualization/app.py), [visualization/frame_schema.py](visualization/frame_schema.py) | Deterministic Webots + SUMO worlds, offline/live evaluators, `roadwise.shadow_frame.v1` schema, live-tail/replay 1080p BEV monitor (~20-21 FPS), and automated MP4 rendering. |

For deeper architectural specifications, see [docs/system_architecture.md](docs/system_architecture.md) and [docs/problem_statement.md](docs/problem_statement.md).

---

## 3. Research Progression (P5 -> P6 -> P6.6 -> P7 -> P8)

ROADWISE was engineered iteratively so each phase measured bottlenecks honestly and isolated new capabilities without corrupting prior baselines:

| Phase | Control Mode | Key Engineering Milestone | Verified Headline Outcome & Findings | Detailed Reports |
|---|---|---|---|---|
| **P5** | Shadow Mode | 7 reproducible high-density & mixed-traffic Webots+SUMO scenarios (`S1`-`S7`, seeds `42`-`48`) | Passed `3/7` scenario gates (`S2`, `S5`, `S6`); exposed high-density CPU OBB latency ceiling (`227.19 ms` P95 on `S7`), `39.6%` dense detection under occlusion, and AV2-trained `LSTM_v2` highway domain shift (`2.503 m` ADE vs `CV` `1.774 m`). | [P5 Report](experiments/P5_FINAL_REPORT.md) / [Failure Analysis](experiments/p5_failure_analysis.md) |
| **P6** | Shadow Mode | Vectorized SAT OBB (`7.7x` speedup), `RWM3` 32-char metadata, `DividedCarriagewayGeometry`, & `RoadwiseGRU_v3` | Cut `S7_dense_mixed` P95 latency `2.44x` (`227.19 -> 93.15 ms`); eliminated `100%` opposite-carriageway false risks (`0` leaks); **`GRU_v3` (`1.774 m`) and `Adaptive_v3` (`1.787 m`) beat `CV` (`1.843 m`)** across `1,641` live 3.0 s forecasts (`62.5%` / `67.3%` wins). | [P6 Report](experiments/P6_FINAL_REPORT.md) / [Benchmark](experiments/P6_BENCHMARK_REPORT.md) |
| **P6.6** | Shadow Mode | Tenure-scaled coasting TTL, covariance tuning, duplicate track pruning, async JSONL writer | Cut pooled live ID switches **`33.1%`** (`472 -> 316`); drove all 7 live P95 latencies **`< 71 ms`** (`S7: 40.68 ms`, `S1: 70.55 ms`); achieved **`0` missed same-dir hazard steps across `746` hazard frames**; issued gated P7 readiness criteria. | [P6.6 Report](experiments/P66_FINAL_REPORT.md) / [Safety Readiness](experiments/P66_SAFETY_READINESS.md) |
| **P7** | Stage A Shadow + Stage B/C-E Closed-Loop | Validation-fitted conformal calibration + independent safety interfaces + empty & traffic following | Test-set 95% PICP improved (`90.21% -> 95.21%` HW v3, `93.00% -> 94.67%` AV2); Stage A `7/7` shadow gate passed; Stage B empty highway `MAE <= 0.0494 km/h` + fault/watchdog halts; **Stages C-E `11/11` live following/mixed runs with `0` collisions (`overtaking disabled`)**. | [P7 Report](experiments/P7_FINAL_REPORT.md) / [Traffic Demo Results](experiments/P7_TRAFFIC_DEMO_RESULTS.md) / [Audit](ROADWISE_FINAL_TECHNICAL_AUDIT.md) |
| **P8** | Closed-Loop Surround Overtaking | Separate `roadwise_p8_overtake_controller.py`, `p8_surround_radar_bridge.c` (`RWP8`), 12-state FSM & quintic planner | **`12/12` runs completed (`4 scenarios x 3 seeds`, `42`-`44`)**: `0` collisions, `0` road departures, `1.628-2.064 m` min GT footprint clearance, `0.938-4.264 ms` `p95` step latency, safe rejection of fast rear vehicles prior to passing. | [P8 Results Manifest](assets/p8_demo/webots_footage/p8_results_manifest.json) / [Multi-Seed Manifest](assets/p8_demo/webots_footage/p8_validation_pass_manifest.json) |

---

## 4. Phase 8: Surround-Radar Overtaking & Demonstrations

Whereas P7 Stages C-E intentionally kept lane changing disabled because single-front radar and short-range distance sensors leave side/rear blind zones `"UNKNOWN"`, **Phase 8** introduces a dedicated experimental overtaking stack isolated from P7 controllers.

### P8 Architecture Modules
1. **360-Degree Radar Bridge ([p8_surround_radar_bridge.c](simulation/webots/controllers/p8_surround_radar_bridge/p8_surround_radar_bridge.c)) & Perception ([perception/surround_radar.py](perception/surround_radar.py)):** Emits 96-target `RWP8` wire packets across `front_radar` (`100 m`), `rear_radar` (`95 m`), `left_bsm_radar` (`45 m`), and `right_bsm_radar` (`45 m`) with per-sensor health flags; filters chassis self-reflections (`[-1.35, +4.25] x [-1.22, +1.22] m`), guards door-proximity checks against fixed road-edge barriers, and scores per-lane front/side/rear occupancy (`assess_surround_zones()`).
2. **Surround-Extrinsic World Tracking ([perception/radar_tracker.py](perception/radar_tracker.py)):** Applies per-detection mounting offsets and yaw angles inside unified world-frame Kalman + Hungarian tracking (`RWM3` GT metadata reserved strictly for offline evaluation).
3. **12-State Lane-Change FSM ([planning/lane_change_fsm.py](planning/lane_change_fsm.py)):** Enforces dwell confirmation and gap verification across:
   `KEEP_LANE -> FOLLOW_LEAD -> PREPARE_OVERTAKE -> CHECK_ADJACENT_LANE -> CHECK_REAR_GAP -> REQUEST_LANE_CHANGE -> EXECUTE_LANE_CHANGE -> PASS_OBSTACLE -> CHECK_RETURN_GAP -> RETURN_TO_LANE -> COMPLETE` (with dual-lane `ABORT_AND_RECOVER` evaluation).
4. **Quintic Overtake Planner ([planning/overtake_planner.py](planning/overtake_planner.py)):** Generates candidate quintic lateral trajectories (`3.4-4.6 s`) respecting lateral acceleration (`<= 2.2 m/s^2`), lateral jerk (`<= 5.8 m/s^3`), road boundaries (`[1.25, 12.50] m`), and dynamic OBB obstacle clearance.
5. **Independent Overtake Safety Supervisor ([safety/overtake_supervisor.py](safety/overtake_supervisor.py)):** Independently verifies radar freshness, blind-zone readiness (`>= 5` BSM hits), rear gap (`>= 24.0 m` outgoing / `>= 15.0 m` return), closing TTC, road bounds, and independent CV+OBB trajectory clearance (`>= 1.65 m`), selecting the safer recovery lane if an active lane change aborts.
6. **Closed-Loop Controller ([control/p8_overtake_controller.py](control/p8_overtake_controller.py)) & Webots Runner ([roadwise_p8_overtake_controller.py](simulation/webots/controllers/roadwise_p8_overtake_controller/roadwise_p8_overtake_controller.py)):** Combines `GRU_v3`/CV predictions, FSM, quintic planning, safety supervision, curvature-feedforward + Stanley steering, ACC speed control, and actuator limiters/watchdogs (`9` unit & closed-loop kinematic tests in [tests/test_p8_overtaking.py](tests/test_p8_overtaking.py)).

### All Four P8 Scenarios & Multi-Seed Validation (`4 x 3 = 12 Webots+SUMO Runs`)

Generated by [generate_p8_worlds.py](simulation/webots/worlds/scenarios/generate_p8_worlds.py) and evaluated across deterministic seeds `42`, `43`, and `44` by [evaluation/run_p8_scenarios.py](evaluation/run_p8_scenarios.py) ([p8_validation_pass_manifest.json](assets/p8_demo/webots_footage/p8_validation_pass_manifest.json)):

| Scenario & Webots World | Duration | Behavior Demonstrated | Completed (`COMPLETE -> KEEP_LANE`) | Collisions / Road Dep. | Min GT Footprint Clearance (`m`) | Min GT Front / Rear Gap (`m`) | Supervisor Rejections (per run) | `p95` Step Latency (`ms`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **A. Slow Overtaking**<br>[roadwise_p8_slow_overtake.wbt](simulation/webots/worlds/roadwise_p8_slow_overtake.wbt) | `19.0 s` | Approaches `5.0 m/s` lead car, verifies left passing lane & rear gap, overtakes cleanly, waits for safe return margin, returns to center lane (`y = 6.875 m`). | **3 / 3** | **0 / 0** | `1.944` | `27.258 / 47.938` | `12-13` | `1.453-1.871` |
| **B. Stationary Avoidance**<br>[roadwise_p8_stationary_avoid.wbt](simulation/webots/worlds/roadwise_p8_stationary_avoid.wbt) | `20.0 s` | Detects stopped obstacle in ego lane (`0.0 m/s`), confirms adjacent/rear clearance, executes smooth quintic bypass (`lat_accel <= 1.817 m/s^2`), returns safely. | **3 / 3** | **0 / 0** | `2.064` | `20.909 / 58.381` | `8` | `0.938-1.132` |
| **D. Unsafe Rejection**<br>[roadwise_p8_unsafe_reject.wbt](simulation/webots/worlds/roadwise_p8_unsafe_reject.wbt) | `23.0 s` | Rejects fast-approaching passing-lane vehicle (`19.5 m/s` rear radar) across multiple checks while following safely, then completes deferred overtake & return once clear. | **3 / 3** | **0 / 0** | `1.628-1.640` | `6.477-6.622 / 46.182-46.775` | `12-13` | `2.348-3.656` |
| **C. Dense Traffic Overtake**<br>[roadwise_p8_dense_overtake.wbt](simulation/webots/worlds/roadwise_p8_dense_overtake.wbt) | `28.0 s` | Navigates mixed traffic (cars, truck, bus, motorcycle, fast blocker, oncoming car); rejects occupied/blocked gaps before executing `PASS_OBSTACLE -> RETURN_TO_LANE -> COMPLETE`. | **3 / 3** | **0 / 0** | `1.777-1.815` | `6.417-6.900 / 46.924-47.315` | `12` | `4.100-4.264` |
| **Pooled Summary (`n=12`)** | `19-28 s` | All 3 deterministic seeds per scenario (`42, 43, 44`) | **12 / 12** | **0 / 0** | **`1.628-2.064`** | **`6.417-27.258 / 46.182-58.381`** | **`8-13`** | **`0.938-4.264`** |

> [!NOTE]
> **Perception vs. Ground-Truth Gap Discrepancy:** In some runs (`slow_overtake` rear perception, `unsafe_reject`, `dense_overtake`), perception-logged `min_front_gap_m` or `min_rear_gap_m` showed `0.0 m` during adjacent-lane passing because BSM/radar lateral jitter briefly projected a neighbor's track inside the `lane_half_width_m + 0.55 m` lane-assignment band when longitudinal offset fell inside the conservative bumper margin. Independent SUMO ground-truth evaluation confirmed positive footprint clearance (`1.628-2.064 m`) and same-corridor bumper gaps (`>= 6.417 m` front, `>= 46.182 m` rear) across all 12 runs.

- **1080p @ 30.0 FPS Webots Recordings (Local / Release Artifacts, Metadata Indexed in Git):**
  - Slow Overtake (`18.9 s`, `567 frames`): `assets/p8_demo/webots_footage/01_p8_slow_overtake_1080p.mp4`
  - Stationary Avoidance (`19.93 s`, `598 frames`): `assets/p8_demo/webots_footage/02_p8_stationary_avoid_1080p.mp4`
  - Unsafe Rejection (`22.93 s`, `688 frames`): `assets/p8_demo/webots_footage/03_p8_unsafe_reject_1080p.mp4`
  - Dense Traffic Overtake (`27.9 s`, `837 frames`): `assets/p8_demo/webots_footage/04_p8_dense_overtake_1080p.mp4`
  - Verified Run Manifests: [p8_results_manifest.json](assets/p8_demo/webots_footage/p8_results_manifest.json) | [p8_validation_pass_manifest.json](assets/p8_demo/webots_footage/p8_validation_pass_manifest.json) | [assets/p8_demo/](assets/p8_demo/)

---

## 5. Experimental Results (Tests vs. Offline vs. Live Simulation)

> Offline dataset benchmarks verify model generalization; unit tests verify module logic and edge guards; live Webots + SUMO runs test end-to-end closed-loop and perception behavior under radar noise and occlusion. Each category must be interpreted independently.

### 5.1 Automated Unit & Integration Test Suite (`pytest`)
- **Latest Verified Local Execution (`.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`):** **`138 passed in 20.53 s`** (`0` failed, `0` skipped across `tests/`).
- **Coverage Includes:** Coordinate/heading frame transformations (`test_perception_frames.py`, `test_heading_aware_pipeline.py`), adaptive LSTM caching & behavior fusion (`test_adaptive_predictor.py`, `test_adaptive_inference.py`), vectorized OBB clearances & boundary constraints (`test_p42_dense_tracking_and_footprints.py`), batched inference & shadow logging (`test_p43_batch_and_logging.py`, `test_shadow_mode.py`), BEV visualization schema/loader (`test_p44_visualization.py`), divided-carriageway safety & `GRU_v3` disjointness (`test_p6_upgrades.py`, `test_p66_reliability.py`), Stage A/B conformal & watchdog gates (`test_p7_stage_a.py`, `test_p7_stage_b.py`), closed-loop traffic metrics (`test_p7_traffic_closed_loop.py`), and `RWP8`/FSM/supervisor overtaking logic (`test_p8_overtaking.py`).
- *(Portability note: 4 existing test modules require locally downloaded/generated `.npz`, `.pth`, or calibration artifacts; see [OPEN_SOURCE_RELEASE_AUDIT.md](OPEN_SOURCE_RELEASE_AUDIT.md).)*

### 5.2 Offline Test Benchmarks & Conformal Uncertainty Calibration

Measured on untouched test splits with trained weights frozen (`checkpoints/roadwise_lstm_v2.pth`, `checkpoints/roadwise_v3_highway.pth`) and calibration parameters fitted exclusively on `780` validation trajectories (`checkpoints/p7_conformal_calibration.json`):

| Benchmark Domain | Model / Method | Overall ADE (`m`) | Overall FDE (`m`) | Wins vs. CV (ADE) | Calibration / Notes | Source Script |
|---|---|---:|---:|---:|---|---|
| **Argoverse 2 Test** (`n=300`) | Constant Velocity (`CV`) | `1.4548` | `3.6377` | -- | Urban test scenarios | [evaluate_adaptive_test.py](evaluation/evaluate_adaptive_test.py) |
| **Argoverse 2 Test** (`n=300`) | Raw `RoadwiseLSTM` (`v2`) | `1.4964` | `3.5981` | `39.0%` (`117/300`) | -- | [adaptive_test_summary.json](evaluation/adaptive_test_summary.json) |
| **Argoverse 2 Test** (`n=300`) | **Adaptive Fusion (`CV + LSTM_v2`)** | **`1.4027`** | **`3.4993`** | **`55.0%` (`165/300`)** | Best on stable/turning/speed-change AV2 | [evaluate_adaptive_test.py](evaluation/evaluate_adaptive_test.py) |
| **Highway v3 Test** (`n=480`) | Constant Velocity (`CV`) | `1.7975` | `4.1117` | -- | Disjoint synthetic SUMO mixed highway | [evaluate_p6_prediction.py](evaluation/evaluate_p6_prediction.py) |
| **Highway v3 Test** (`n=480`) | Frozen `RoadwiseLSTM_v2` | `3.8638` | `7.5698` | -- | Urban-to-highway domain gap | [p6_offline_prediction_and_calibration.json](experiments/p6_offline_prediction_and_calibration.json) |
| **Highway v3 Test** (`n=480`) | **`RoadwiseGRU_v3`** | **`1.7392`** | **`3.9990`** | **`61.46%`** | `ECE = 0.0838`, `RMS_z = 1.0446`, Spearman `rho = 0.7155` | [evaluate_p6_prediction.py](evaluation/evaluate_p6_prediction.py) |
| **Conformal P7 Test** (`95%` Target) | Raw -> **Conformal `GRU_v3`** | -- | -- | -- | **HW v3 (`n=480`):** `90.21% -> 95.21%` PICP<br>**AV2 (`n=300`):** `93.00% -> 94.67%` PICP | [evaluate_p7_conformal_test.py](evaluation/evaluate_p7_conformal_test.py) |

<p align="center">
  <img src="assets/p6/10_prediction_comparison_all_models.png" width="49%" alt="Prediction Model Comparison Across Highway Test and Live Pooled Runs" />
  <img src="assets/p7/08_conformal_calibration_p7.png" width="49%" alt="P7 Conformal Uncertainty Calibration on Untouched Test Splits" />
</p>

### 5.3 Live Shadow-Mode Evolution (`P5 -> P6 -> P6.6` Across `S1-S7` & P4.3)

- **P4.3 Batched GPU Scaling ([benchmark_batch_inference.py](evaluation/benchmark_batch_inference.py), RTX 3050 4 GB):** At `32` simultaneous mature tracks, batched CUDA `RoadwiseLSTM` inference takes **`6.31 ms` mean / `8.00 ms` P95** (`74.15 ms` sequential; `28.88 MB` peak CUDA VRAM), while early CPU OBB risk brought total pipeline latency to `118.05 ms` mean / `172.84 ms` P95.
- **P5 -> P6 -> P6.6 7-Scenario Tracking, Latency & Prediction Progression:**

| Phase | `S1_high` P95 Latency (`ms`) | `S7_dense_mixed` P95 Latency (`ms`) | Pooled ID Switches (`S1-S7`) | Opposite-Carriageway Risk Leaks | Same-Dir Missed Hazards (`P6.6`) | Live 3.0 s Pooled Forecast Winner (`ADE / FDE`) |
|---|---:|---:|---:|---:|---:|---|
| **P5 Baseline** | `186.82` | `227.19` | `450` | Present (pre-filter) | -- | **CV** (`1.774 / 3.078 m`, `n=1,445`) vs `LSTM_v2` `2.503 m` |
| **P6 Vectorized + `GRU_v3`** | `213.41` | `93.15` | `472` | **`0`** | -- | **`GRU_v3`** (`1.774 / 3.005 m`, `n=1,641`, `62.5%` wins vs CV `1.843 m`) |
| **P6.6 Stabilized** | **`70.55`** | **`40.68`** | **`316` (`-33.1%`)** | **`0`** | **`0 / 746`** | **`GRU_v3`** (`1.817 / 3.097 m`, `n=1,743`, `63.8%` wins vs CV `1.916 m`) |

<p align="center">
  <img src="assets/p66/01_p5_p6_p66_tracking.png" width="49%" alt="Tracking Detection Rate and Continuity Evolution P5 vs P6 vs P6.6" />
  <img src="assets/p66/06_latency_distributions_p5_p6_p66.png" width="49%" alt="Real-Time Latency Distributions P5 vs P6 vs P6.6" />
</p>

- **P7 Stage A 7-Scenario Gate:** `stage_a_all_passed = true` (`0` invalid ego states, `0` opposite-carriageway false risks, `0` closing missed hazards; `S1_high` P95 `119.78 ms`, remaining 6 runs `<= 88.99 ms`).
- **Live Uncertainty Calibration Note:** Non-coasting continuous tracks reach `89.18%` empirical 90% PICP (`P6`, `n=490`), whereas heavy coasting during occlusion reduces coverage to `79.50%-81.09%`.

### 5.4 Live Closed-Loop Control (`P7 Stage B & Stages C-E`, Overtaking Disabled)

- **P7 Stage B Controlled Empty-Highway (`5 / 10 / 10-repeat / 15 km/h`, `24.3 s` each):** Speed tracking `MAE = 0.0055 / 0.0129 / 0.0129 / 0.0494 km/h`, `100%` lateral compliance inside `[1.25, 12.50] m`, `0` collisions/departures, and live watchdog/fault rejections (`NONFINITE_COMMAND`, `STALE_COMMAND`, `SENSOR_TIMEOUT`, `WATCHDOG_PLANNER_TIMEOUT`) halting in `0.172 / 0.683 / 1.539 m` ([P7 Stage B Results](experiments/P7_STAGE_B_RESULTS.md)).
- **P7 Stages C-E Moving-Traffic Following (`11/11` PASS, `0` Collisions, `0` Departures):**
  - **Stage C Lead Following (`4/4`):** Constant speed (`8.06 m/s`), gradual deceleration (`9.5 -> 3.8 m/s`), sudden braking to full stop (`0.000 m/s` at `12.33 m` GT / `13.08 m` radar gap), and stop-then-restart (`0.0065 -> 8.26 m/s`), `0` ID switches, `5.03-11.21 ms` P95 latency.
  - **Stage D Interactions (`5/5` incl. repeat):** Cut-in (`24.51 m` radar gap), sudden braking beside adjacent traffic (`9.08 m` GT clearance, `1.06 s` brake delay), cut-out downstream reacquisition (`14.77 m`), and merge (`19.85 m`), `0` ID switches.
  - **Stage E Mixed Traffic (`2/2` incl. repeat):** Safe tracking/following among car, truck, motorcycle, bus, and oncoming car (`100%` actor tracking, `15.25 m` min radar gap, `14.56 m` min GT clearance, `4.62 s` min TTC, `1.90-3.58 ms` mean step latency). Note: In Stage E run logs ([ROADWISE_GRU_VS_CV_ANALYSIS.md](ROADWISE_GRU_VS_CV_ANALYSIS.md)), **CV** outperformed `GRU_v3` on closed-loop ADE (`2.632 m` vs `3.396 m` on `p7t_e1_mixed_20261222_100153`), preserved transparently without weight tuning ([P7 Traffic Demo Results](experiments/P7_TRAFFIC_DEMO_RESULTS.md)).

![Stage C-E Closed-Loop Prediction Error and Step Latency](assets/final_demo/07_prediction_and_latency_summary.png)

---

## 6. Technology Stack & Repository Structure

- **Languages & ML:** Python `3.11.9`, C (Webots radar emitter bridges), PyTorch (`CUDA` + CPU fallback), NumPy, SciPy (`linear_sum_assignment`), Pandas, scikit-learn.
- **Simulators & Rendering:** Webots `R2027a`, Eclipse SUMO `1.29.0` (`TraCI`), Tkinter + Pillow (`~20-21 FPS` BEV UI), Matplotlib, external `FFmpeg` (CLI on `PATH` for MP4 rendering).

```text
ROADWISE_M1/
|-- perception/       # Coordinate frames, GPS ego estimator, RWP8 surround radar, Kalman/Hungarian tracker, SUMO eval
|-- prediction/       # RoadwiseLSTM inference, GRU_v3 predictor, CV fusion, 5-hypothesis rollout, conformal interface
|-- planning/         # Heading-aware risk planner, 12-state lane-change FSM, quintic overtake planner
|-- safety/           # Vectorized SAT OBB geometry, divided carriageway filter, CV supervisors, watchdog & limiters
|-- control/          # Vehicle kinematic actuation, Stage B closed-loop, Stage C-E following, P8 overtake controller
|-- training/         # Argoverse 2 preprocessing, synthetic SUMO v3 generator, LSTM/GRU_v3 training, conformal fitting
|-- evaluation/       # Offline test benchmarks, P5-P8 live evaluators, runtime profilers, 1080p render/capture tools
|-- visualization/    # roadwise.shadow_frame.v1 schema, NTFS live/replay loader, BEV Tkinter+Pillow dashboard
|-- simulation/       # Webots R2027a .wbt worlds, SUMO *_net configs, C radar bridges, Python controllers
|-- experiments/      # Curated P5-P7 phase reports, CSV comparisons, JSON summaries (raw .jsonl/.csv run dirs ignored)
|-- assets/           # Architecture diagrams, BEV dashboards, P5-P7 figures, P8 result manifests
|-- docs/             # Architecture, problem scope, demo runbook, recording guides
`-- tests/            # 138 automated pytest checks across all subsystems
```

---

## 7. Installation & Reproducibility Guide

### 7.1 Prerequisites
1. **Python `3.11.x`** (tested on `3.11.9`), PyTorch (CPU or CUDA), and `requirements.txt`.
2. **Webots `R2027a`** and **Eclipse SUMO `1.29.0`** (`SUMO_HOME` configured) for live 3D physics simulations.
3. **FFmpeg** on system `PATH` (only required for MP4 encoding scripts; set `FFMPEG_EXE` to override).
4. **C Compiler / Webots MinGW `make`** (only if modifying and recompiling `p8_surround_radar_bridge.c` or `radar_target_tracker.c`).

### 7.2 Environment Setup (Fresh Clone)
> [!NOTE]
> Large binary weights (`checkpoints/*.pth`, `~2.3 MB`), processed Argoverse 2 archives (`datasets/processed/*.npz`), and demo `.mp4` videos are kept out of raw Git commits (see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [OPEN_SOURCE_RELEASE_AUDIT.md](OPEN_SOURCE_RELEASE_AUDIT.md)). Model weights and raw Argoverse 2 data must be obtained separately, or synthetic Highway v3 data can be generated directly with SUMO.

```powershell
# 1. Create and activate Python 3.11 virtual environment
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies (use PyTorch CUDA index URL if GPU acceleration is desired)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

All five Webots `runtime.ini` files use `COMMAND = python`. Either activate your Python 3.11 environment before starting Webots from the terminal, set Webots Python preferences to your interpreter, or launch worlds through the repository evaluation scripts (which prepend the active Python directory to `PATH`).

### 7.3 Reproduction Commands

```powershell
# 1. Run automated pytest verification (no Webots GUI required; uses local checkpoints/datasets if present)
..\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider

# 2. Offline model & conformal calibration evaluation (requires checkpoints/ + datasets/processed/*.npz)
..\.venv\Scripts\python.exe evaluation/evaluate_adaptive_test.py
..\.venv\Scripts\python.exe evaluation/evaluate_p6_prediction.py
..\.venv\Scripts\python.exe evaluation/evaluate_p7_conformal_test.py

# 3. Regenerate synthetic SUMO Highway v3 dataset & train RoadwiseGRU_v3 (requires SUMO)
..\.venv\Scripts\python.exe training/generate_highway_dataset.py
..\.venv\Scripts\python.exe training/train_v3.py
..\.venv\Scripts\python.exe training/calibrate_p7_conformal.py

# 4. Launch live Webots + SUMO dense shadow mode alongside concurrent BEV visualizer
& "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe" --mode=fast --batch simulation\webots\worlds\roadwise_dense_highway.wbt
..\.venv\Scripts\python.exe -m visualization.app --live

# 5. Replay a recorded log or export a headless 1080p BEV screenshot
..\.venv\Scripts\python.exe -m visualization.app --log-dir experiments\p7t_e1_mixed_20261222_104247 --resolution 1080p --headless-screenshot assets\final_demo\keyframes\latest_e1.png

# 6. Run P8 surround-radar overtaking multi-seed validation in Webots (seeds 42, 43, 44)
..\.venv\Scripts\python.exe evaluation/run_p8_scenarios.py --scene all --seeds 42,43,44 --no-video --manifest p8_validation_pass_manifest.json

# 7. Regenerate P8 worlds or record 1080p @ 30 FPS Webots P8 demos (requires FFmpeg on PATH)
..\.venv\Scripts\python.exe simulation/webots/worlds/scenarios/generate_p8_worlds.py
..\.venv\Scripts\python.exe evaluation/run_p8_scenarios.py --scene slow_overtake
```

Step-by-step live capture workflows and demo checklists: [docs/DEMO_RUNBOOK.md](docs/DEMO_RUNBOOK.md) | [docs/P7_DEMO_RECORDING_GUIDE.md](docs/P7_DEMO_RECORDING_GUIDE.md) | [docs/ROADWISE_FINAL_DEMO_GUIDE.md](docs/ROADWISE_FINAL_DEMO_GUIDE.md).

---

## 8. Known Limitations & Future Work

1. **Simulation-Only Validation:** All closed-loop and overtaking results are measured inside Webots R2027a + SUMO 1.29.0; real-world sensor multipath, weather degradation, calibration drift, and physical vehicle certification are unverified.
2. **Coasting Uncertainty Calibration Drop:** Validation-fitted 90% prediction intervals calibrate well on continuous tracks (`89.2%-90.6%` PICP), yet degrade during prolonged radar coasting (`79.5%-81.1%`) when lateral velocity uncertainty grows faster than horizon scaling.
3. **Dense Heavy-Vehicle Occlusion & Track Fragility:** Single-front-radar dense scenarios (`S1`, `S7`) remain physically capped near `40.9%-43.3%` all-FOV detection (`58.0%` same-direction) behind trucks/buses and median barriers; multi-radar (`RWP8`) lateral jitter can also momentarily report `0.0 m` perception gaps during adjacent-lane passing.
4. **Domain Shift & Mixed-Traffic Forecast Variance:** Frozen AV2 `RoadwiseLSTM_v2` degrades sharply on highways; while `RoadwiseGRU_v3` wins pooled `P6`/`P6.6` forecasts (`1.774-1.817 m`), `CV` remains stronger on sharp `S3` sudden-braking tails (`4.340 m`) and the `p7t_e1_mixed` closed-loop run (`2.632 m` vs `3.396 m`).
5. **P8 Scenario Constraints:** P8 scenarios use deterministic fixed-seed SUMO traffic with strategic lane-changing disabled (`lcStrategic=0.0`) on surrounding vehicles on a straight highway rather than adversarial mid-manoeuvre cut-ins or curved urban intersections.

**Planned Future Work:**
- Multi-agent interactive highway training (`GRU_v3` fine-tuning with braking-regime weighting and coasting-aware conformal quantiles).
- Interactive lane-changing traffic agents (`lcStrategic > 0`) and adversarial cut-in stress suites for P8 overtaking aborts.
- GitHub Actions CI portability (`.github/workflows/ci.yml` with graceful skips for absent local datasets/checkpoints) and external Release distribution of model weights and `.mp4` reels (tracked in [OPEN_SOURCE_RELEASE_AUDIT.md](OPEN_SOURCE_RELEASE_AUDIT.md)).

---

## 9. Licensing & Governance

- **Source Code ([LICENSE](LICENSE)):** Original ROADWISE Python/C modules, planning/safety algorithms, tests, and scripts are released under the **MIT License**.
- **Third-Party Code, Datasets & Models ([THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)):** Cyberbotics Webots baseline controllers, `generate_route.py` scripts, and `R2027a` PROTO assets are **Apache License 2.0**; Eclipse SUMO (`1.29.0`) is **EPL-2.0**; Argoverse 2 raw data and derived model weights are subject to **Argoverse Terms of Use** and remain outside the MIT Git source tree.
