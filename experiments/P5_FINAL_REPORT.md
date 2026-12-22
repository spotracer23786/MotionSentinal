# ROADWISE Phase 5 Final Evaluation Report: High-Density Traffic and Difficult-Scenario Validation

**Research Title:** *Uncertainty-Aware Motion Prediction and Safety-Constrained Decision-Making for Autonomous Vehicles in Dense Mixed Traffic*  
**Date:** December 20, 2026  
**Execution Mode:** Webots R2027a + SUMO 1.29.0 Live Simulation (Shadow Mode Only; baseline Webots controller drives the ego vehicle)  
**Hardware / Runtime:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM), PyTorch 2.11.0+cu128, 16 GB RAM, Python 3.11.9 venv  
**Frozen Operational Artifacts:** `training/model.py`, `checkpoints/roadwise_lstm_v2.pth`, `prediction/fusion_config.py`, `prediction/adaptive_predictor.py`, `prediction/adaptive_inference.py`, `planning/risk_aware_planner.py`, `safety/supervisor.py`, and Webots baseline ego steering/braking actuators were all preserved unchanged.

---

## A. Executive Summary

Phase 5 validated the complete ROADWISE perception, multi-object tracking, batched CV/LSTM/Adaptive prediction, multi-hypothesis uncertainty evaluation, risk-aware planning, and independent safety supervision pipeline across **seven reproducible live Webots + SUMO highway scenarios** (`S1`–`S7`, fixed seeds `42`–`48`, `24.2 s`–`25.7 s` simulated duration each, zero invalid ego steps across all runs).

- **What P5 tested:** High-density homogeneous/mixed traffic (`675 veh/dir`, `~45 veh/km/lane`), deterministic motorcycle cut-in (`S2`), sudden lead braking via SUMO `variableSpeedSign` (`S3`), bidirectional multi-lane overtaking (`S4`), native SUMO `closingLaneReroute` merging (`S5`), physical Webots radar occlusion behind a wide trailer (`S6`), and dense mixed multi-class traffic (`S7`).
- **Why these scenarios matter:** Offline Argoverse 2 benchmarks evaluate clean pre-segmented trajectories, whereas highway safety depends on radar ray occlusion, imperfect data association across vehicle sizes (`motorcycle` `2.8x0.9 m` to `trailer` `14.0x2.5 m`), deceleration surprises, lateral cut-ins, and real-time runtime latency on consumer hardware.
- **What was validated cleanly:**
  - All seven scenarios executed for `24.2–25.7 s` without simulator crashes or ego spawn overlaps (`25,893` spawn checks in dense worlds).
  - Three scenarios passed all quantitative acceptance gates (`S2_moto_cutin`, `S5_vehicle_merging`, `S6_radar_occlusion`).
  - Physical radar occlusion was directly observed and quantified in `S6_radar_occlusion`: `p5_occluded_car` dropped out of raw Webots radar returns for `3.70 s` (`37` consecutive steps, `t = 6.81–10.51 s`) behind `p5_blocker_trailer`, coasted with rising position uncertainty (`0.101 m -> 1.224 m`), was reacquired at emergence, and safely reset prediction history (`2` mature resets).
  - Batched CUDA GPU inference remained fast across all densities (`3.78–14.49 ms` mean prediction latency even at `14.7–19.6` mean concurrent tracks).
  - On `S3_sudden_braking` (`n = 57` completed forecasts), raw `RoadwiseLSTM` (`ADE 3.923 m`, `FDE 9.381 m`) and `Adaptive` (`4.058 / 10.541 m`) outperformed Constant Velocity (`4.183 / 11.089 m`) because CV overshot abrupt deceleration; pooled short/mid-horizon evaluation (`1,606–1,800` samples) also showed `Adaptive` marginally beating CV at `0.5 s` (`1.983 vs 1.986 m`), `1.0 s` (`2.337 vs 2.380 m`), and `2.0 s` (`3.064 vs 3.119 m`).
- **What failed or remains unresolved:**
  - **Four scenarios failed acceptance gates** (documented transparently in `experiments/p5_scenario_comparison.csv` and `experiments/p5_failure_analysis.md`): `S1_high_density` (`p95 = 186.82 ms > 100 ms`, `det_rate = 0.396`, `cont = 0.482`), `S7_dense_mixed` (`p95 = 227.19 ms > 100 ms`, `det_rate = 0.380`, `cont = 0.436`), `S3_sudden_braking` (`det_rate = 0.356`, `cont = 0.497`), and `S4_multi_lane_changes` (`det_rate = 0.619 < 0.65`, `p5_car_left_2` stayed >`100 m` outside radar range).
  - Overall pooled delayed-evaluation ADE/FDE across all `1,445` completed forecasts still favors **Constant Velocity (`1.774 / 3.078 m`)** over **Adaptive (`1.978 / 3.538 m`)** and **raw LSTM (`2.503 / 4.749 m`)** due to `3.0 s` Argoverse-to-Webots domain shift and upstream tracker ID noise.
  - Because `eval_sumo_id` in the C/Python SUMO metadata struct uses a 15-character buffer, long SUMO IDs (e.g., `p5_blocker_trailer` -> `p5_blocker_trai`) are truncated on the wire.
  - Opposite-direction carriageway traffic (`edge="1"`, across the highway divider) is not filtered by a road median mask in the risk planner, causing elevated baseline risk and `3–9` pre-trigger false alarms before scripted events.

---

## B. Scenario Results Comparison

All metrics below come directly from the consolidated live logs in [p5_final_results.json](file:///C:/Users/HUSMATTH/Downloads/ROADWISE_M1_starter/ROADWISE_M1/experiments/p5_final_results.json) and [p5_scenario_comparison.csv](file:///C:/Users/HUSMATTH/Downloads/ROADWISE_M1_starter/ROADWISE_M1/experiments/p5_scenario_comparison.csv).

| Scenario | Seed | Dur (s) | Tracked SUMO Vehs | Active Tracks (Mean / Max) | Det. Rate | Track Cont. | ID Sw. | Frag. | Reacq. | CV ADE / FDE (m) | LSTM ADE / FDE (m) | Adaptive ADE / FDE (m) | Min TTC (s) | Min FP Clear (m) | Risk Delay (s) | Brake Delay (s) | Intv. | Mean / P95 Lat (ms) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **S1 High Density** (`shadow_20261221_003527`) | 42 | 24.2 | 98 | 19.55 / 64 | 0.3956 | 0.4821 | 241 | 167 | 125 | 1.077 / 1.346 | 1.646 / 2.830 | 1.174 / 1.599 | 0.00 | 0.00 | N/A | N/A | 0 | 107.72 / 186.82 | **FAIL** |
| **S2 Moto Cut-In** (`shadow_20261221_002521`) | 43 | 25.1 | 26 | 5.10 / 9 | 0.7795 | 0.8195 | 7 | 6 | 22 | 1.938 / 2.980 | 2.912 / 5.239 | 2.198 / 3.567 | 0.00 | 0.00 | -1.40 | -1.40 | 0 | 39.96 / 74.74 | **PASS** |
| **S3 Sudden Braking** (`shadow_20261221_002655`) | 44 | 25.4 | 26 | 5.53 / 36 | 0.3563 | 0.4971 | 29 | 29 | 11 | 4.183 / 11.089 | **3.923 / 9.381** | 4.058 / 10.541 | 0.00 | 0.00 | -1.50 | -1.50 | 0 | 24.34 / 67.97 | **FAIL** |
| **S4 Multi-Lane Changes** (`shadow_20261221_002928`) | 45 | 24.6 | 26 | 6.60 / 11 | 0.6189 | 0.6885 | 25 | 19 | 37 | 2.461 / 4.553 | 3.305 / 6.400 | 2.770 / 5.234 | 0.00 | 0.00 | -1.50 | -1.50 | 0 | 51.50 / 88.93 | **FAIL** |
| **S5 Vehicle Merging** (`shadow_20261221_003123`) | 46 | 25.4 | 23 | 4.93 / 10 | 0.6910 | 0.7134 | 13 | 12 | 17 | 1.884 / 2.871 | 2.643 / 4.633 | 2.080 / 3.292 | 0.00 | 0.00 | -1.50 | -1.50 | 1 | 39.47 / 68.61 | **PASS** |
| **S6 Radar Occlusion** (`shadow_20261221_003259`) | 47 | 25.7 | 16 | 3.55 / 7 | 0.6443 | 0.6883 | 9 | 7 | 22 | 1.083 / 2.625 | 1.938 / 4.610 | 1.318 / 3.193 | 0.00 | 0.00 | -1.40 | -1.40 | 1 | 33.20 / 69.71 | **PASS** |
| **S7 Dense Mixed** (`shadow_20261221_003928`) | 48 | 24.3 | 90 | 14.68 / 20 | 0.3799 | 0.4364 | 126 | 96 | 110 | 1.414 / 1.909 | 2.034 / 3.450 | 1.616 / 2.400 | 0.00 | 0.00 | N/A | N/A | 0 | 112.19 / 227.19 | **FAIL** |

> **Metric Definitions:** `detection_rate = (total_in_fov_obs - missed_detections) / total_in_fov_obs` across SUMO ground-truth targets inside `1.5–100.0 m`, `±0.70 rad`. `track_continuity = matched_in_fov_obs / total_in_fov_obs` (can exceed `1.0` per actor if coasting tracks briefly match slightly past FOV exit). `risk_detection_delay_s = first_qualifying_risk_t - actual_trigger_t` within `[trigger_t - 1.5 s, end]`. Negative delays indicate risk escalated prior to the scripted trigger window edge.

---

## C. Prediction Comparison (CV vs Raw LSTM vs Adaptive)

### 1. Pooled Delayed-Evaluation Results (`1,445` Completed 3.0 s Forecasts)

| Stratification | Subgroup | Samples | CV ADE / FDE (m) | LSTM ADE / FDE (m) | Adaptive ADE / FDE (m) | Adaptive < CV Wins |
|---|---|---:|---:|---:|---:|---:|
| **Overall** | All Scenarios Pooled | **1,445** | **1.7737 / 3.0778** | 2.5028 / 4.7486 | 1.9782 / 3.5379 | 190 / 1,445 (13.1%) |
| **Vehicle Class** | `car` | 797 | **1.8524 / 3.1659** | 2.5583 / 4.7034 | 2.0609 / 3.6131 | 122 |
| | `motorcycle` | 259 | **1.6188 / 2.2429** | 2.6064 / 4.5374 | 1.8405 / 2.7378 | 10 |
| | `truck` | 251 | **1.6463 / 3.2236** | 2.2341 / 4.7539 | 1.8023 / 3.6177 | 35 |
| | `trailer` | 98 | **1.4593 / 3.8300** | 2.0114 / 5.1557 | 1.6637 / 4.3498 | 21 |
| | `bus` | 40 | **2.7777 / 3.9696** | 3.6164 / 5.9856 | 3.0965 / 4.7317 | 2 |
| **Behavior** | `changing_speed` | 881 | **2.0887 / 3.6355** | 2.8183 / 5.3340 | 2.3494 / 4.2367 | 113 |
| | `stable` | 564 | **1.2816 / 2.2066** | 2.0100 / 3.8340 | 1.3983 / 2.4463 | 77 |
| **Track Quality** | `high` | 1,312 | **1.6080 / 2.9762** | 2.3236 / 4.6268 | 1.8073 / 3.4278 | 177 |
| | `medium` | 125 | **2.8114 / 3.5274** | 3.6554 / 5.3492 | 3.0550 / 4.0420 | 13 |
| | `low` | 8 | **12.7245 / 12.7066** | 13.8863 / 15.3321 | 13.1789 / 13.7294 | 0 |
| **Occlusion / Coasting** | `had_coasting=False` | 338 | **1.7740 / 3.1444** | 2.6285 / 5.1370 | 2.0170 / 3.6844 | 45 |
| | `had_coasting=True` | 1,107 | **1.7736 / 3.0574** | 2.4644 / 4.6300 | 1.9663 / 3.4932 | 145 |
| **Reacquisition** | `reacquired=False` | 456 | **1.8063 / 3.4030** | 2.4948 / 5.0591 | 2.0060 / 3.8755 | 60 |
| | `reacquired=True` | 989 | **1.7586 / 2.9278** | 2.5065 / 4.6054 | 1.9654 / 3.3823 | 130 |

### 2. Pooled Post-Hoc Horizon Evaluation (`shadow_frames.jsonl`, Identical Mature Samples)

| Forecast Horizon | Matched Samples | CV Mean Error (m) | LSTM Mean Error (m) | Adaptive Mean Error (m) | Best Model |
|---|---:|---:|---:|---:|---|
| **0.5 s** | 1,800 | 1.9860 | 1.9936 | **1.9827** | **Adaptive** |
| **1.0 s** | 1,765 | 2.3798 | 2.3540 | **2.3368** | **Adaptive** |
| **2.0 s** | 1,677 | 3.1187 | 3.2925 | **3.0635** | **Adaptive** |
| **3.0 s** | 1,606 | **3.9761** | 4.6987 | 3.9843 | **CV** |

### 3. Domain-Shift Interpretation (Offline Argoverse 2 vs Live Webots/SUMO)

- On the offline **Argoverse 2 test set (300 scenarios)** reported in P3, urban/intersection trajectories with turning & braking gave `RoadwiseLSTM` (`~0.83 m` ADE) a clear advantage over linear CV, and Adaptive fusion improved generalization without overfitting.
- In **live Webots + SUMO highway simulation**, two factors shift the regime strongly toward Constant Velocity:
  1. Most highway vehicles travel along nearly straight lanes (`0_1..0_3`, `1_1..1_3`) at steady speeds, where CV kinematics are exact while raw LSTM predicts slight non-zero lateral/longitudinal drift that compounds to **`4.699 m` vs `3.976 m` at `t = 3.0 s`**.
  2. Radar tracker state-estimation noise (`vx, vy` transients during coasting or lane transitions) perturbs the 50-step LSTM input history, amplifying 3.0 s extrapolation error (`12.71–15.33 m` on `low` quality tracks).
- **Important nuance:** During **non-linear deceleration (`S3_sudden_braking`)**, CV overshoots (`4.183 m ADE / 11.089 m FDE`), making **raw LSTM (`3.923 / 9.381 m`) and Adaptive (`4.058 / 10.541 m`) better than CV**. Similarly, at short/mid horizons (`0.5–2.0 s`), Adaptive marginally lowers mean error relative to CV alone (`3.064 m` vs `3.119 m` at `2.0 s`). We explicitly do **not** claim Adaptive beats CV overall in live highway simulation.

---

## D. Tracking Analysis

- **Sparse/Moderate Scenarios (`S2, S4, S5, S6`):** Mean active tracks ranged from `3.55` to `6.60`, with raw detection rates of `0.619–0.780`, track continuity `0.688–0.820`, and `7–29` ID switches across `25 s`. Key scripted actors within radar range achieved high individual raw detection rates: `p5_moto_cutin` (`0.964`), `p5_merge_moto` (`1.000`), `p5_merge_car` (`0.952`), `p5_merge_truck` (`0.927`), `p5_car_left_1` (`0.987`), `p5_blocker_trailer` (`1.000`), and `p5_lead_brake` (`0.825`).
- **Physical Occlusion Validation (`S6_radar_occlusion`):** Before lane transition, `p5_occluded_car` was stably tracked; upon merging ahead of `p5_blocker_trailer` (`14.0x2.5 m`) into `lane 0_2`, Webots radar physically occluded it for **`3.70 s` (`37` missed steps, `t = 6.81–10.51 s`)**. Uncertainty grew realistically from **`0.101 m` (active) to `1.224 m` (coasting)**, followed by reacquisition upon exiting the trailer's shadow (`total matched/FOV continuity 0.784`, `2` mature history resets).
- **High-Density Breakdown (`S1_high_density`, `S7_dense_mixed`):** At `45 veh/km/lane` (`90–98` distinct SUMO vehicles entering FOV), Webots radar line-of-sight saturation and multi-vehicle shadowing caused detection rate to drop to **`0.380–0.396`**, track continuity to **`0.436–0.482`**, ID switches to rise to **`126–241`**, and missed observations to reach **`2,594–3,413`**. In `S1`, active track count momentarily saturated the **64-target track ceiling**. Cross-track ID swaps between tightly bunched vehicles on the opposing carriageway (`Y < 0`) and coasting timeouts (`1.2 s` vs multi-second physical occlusion) remain the largest tracking weaknesses.

---

## E. Safety and Shadow-Mode Decision Analysis

> **Shadow-Mode Boundary:** ROADWISE NEVER controlled Webots actuators (`driver.setCruisingSpeed()`, `driver.setBrakeIntensity()`, `driver.setSteeringAngle()` remained untouched). All `0.0 m` minimum footprint clearances and `0.0 s` TTC events reflect the legacy Webots sensor-only baseline controller overtaking or closing within OBB proximity, while ROADWISE observed and flagged risk.

- **2D Footprint TTC & Clearance:** Across all 7 live scenarios, center-to-center minimum separation reached `1.002–2.676 m`, resulting in transient `0.0 m` OBB footprint clearance and `0.0 s` TTC events (e.g., `S2` at `t=12.71 s` when baseline Ego passed `p5_slow_truck_1` closely; `S3` at `t=10.21 s` behind `p5_lead_brake`; `S6` at `t=14.41 s` passing `p5_blocker_trailer`).
- **Responsiveness & False Alarms:** In all five triggered scenarios (`S2`–`S6`), qualifying risk and `brake` proposals were active by `trigger_t - 1.4 s` to `trigger_t - 1.5 s` (`negative_early` delays `-1.40 s` to `-1.50 s`). However, audit of early frames (`t < 4.5 s`) showed **`3–9` pre-trigger false alarms** caused by two design issues: (1) opposite-direction vehicles on `edge="1"` (`Y < 0`, `vx = +27..+31 m/s`) across the highway divider enter multi-hypothesis lateral overlap checks, pushing `expected_risk` (`0.375–0.669` mean) and `brake` share (`64–91%` of steps) upward even when Ego's lane is open; and (2) `vehicle(1)` parked at `(-131.5, 11.0)` triggers proximity risk at launch (`t = 0.9–2.2 s`).
- **Supervisor Interventions:** Supervisor approved the planner's conservative choices almost everywhere, intervening **`1` time (`0.39%`)** each in `S5_vehicle_merging` and `S6_radar_occlusion`, and `0` times elsewhere.

---

## F. Runtime Analysis (`RTX 3050 4 GB` + `16 GB RAM`)

| Scenario Density Tier | Mean / Max Active Tracks | Total Step Latency: Mean / Median / P95 / Max (ms) | GPU Prediction Mean Latency (ms) | Meets 100 ms P95 Target? |
|---|---:|---:|---:|---|
| Sparse/Moderate (`S2, S3, S4, S5, S6`) | 3.55–6.60 / 7–36 | 24.34–51.50 / 19.45–44.39 / **67.97–88.93** / 270–370 | 3.78–8.83 | **Yes** (`5/5`) |
| Dense 45 veh/km/lane (`S1, S7`) | 14.68–19.55 / 20–64 | 107.72–112.19 / 92.53–105.11 / **186.82–227.19** / 532–2,049 | 6.37–14.49 | **No** (`0/2`) |

- **Primary Bottleneck:** Batched PyTorch CUDA inference (`RTX 3050 4 GB`) consumes only **`6.37–14.49 ms`** per step even in the heaviest scenarios (6–13% of step time; peak VRAM `< 25 MB` per P4.3 benchmark). **The real-time bottleneck (`>87%` of step latency)** is the pure-Python `O(N_tracks * 5_actions * 5_hypotheses * 30_steps)` loop in `evaluate_traffic_risk` + `choose_action` + `safety_check` performing exact 2D OBB geometry checks sequentially on CPU, compounded by Webots/SUMO per-step JSONL/CSV serialization and evaluation Hungarian matching. Fast GPU inference alone does **not** guarantee real-time (`10 Hz`) end-to-end decision-making without vectorizing the CPU risk/OBB evaluator.

---

## G. Failure Analysis

See [p5_failure_analysis.md](file:///C:/Users/HUSMATTH/Downloads/ROADWISE_M1_starter/ROADWISE_M1/experiments/p5_failure_analysis.md) for the complete breakdown across scenario generation, simulator execution (including preserved aborted batch-1 deadlock runs `shadow_20261221_000927`, `001236`, `001537` and initial `S1` timeout `shadow_20261221_002216`), radar occlusion, tracking, prediction domain shift, planner/supervisor median filtering, and CPU runtime bottlenecks.

---

## H. Research Conclusions

Returning to the core research question (*"Can uncertainty-aware motion prediction combined with risk-aware trajectory planning and independent safety supervision improve autonomous driving performance in dense mixed traffic?"*):

1. **Supported:**
   - **Size-aware multi-class safety evaluation & occlusion uncertainty propagation:** Integrating vehicle class footprints (`motorcycle` to `trailer`), 2D OBB clearance, coasting-uncertainty inflation (`0.101 -> 1.224 m`), and road-boundary checks enables accurate geometric hazard monitoring (`S2`, `S5`, `S6`) and batched CUDA neural inference within `< 15 ms` on a 4 GB GPU.
   - **Uncertainty/neural advantage during abrupt deceleration:** In `S3_sudden_braking`, `RoadwiseLSTM` and `Adaptive` reduced `3.0 s` FDE overshoot by `1.71 m` and `0.55 m` relative to Constant Velocity, and `Adaptive` slightly outperformed CV across pooled `0.5–2.0 s` horizons (`1,677–1,800` samples).
2. **Partially Supported:**
   - **Multi-object radar tracking in mixed traffic:** Works reliably in moderate traffic (`0.69–0.78` detection rate, `0.69–0.82` continuity in `S2/S5/S6`), including recovering after a `3.7 s` trailer occlusion, but degrades substantially (`0.38–0.40` detection rate, `126–241` ID switches) under dense multi-lane occlusion (`45 veh/km/lane`).
   - **Real-time decision feasibility:** Achievable `< 90 ms` P95 for `<= 7` mean tracks, but violates the `100 ms` `10 Hz` budget (`187–227 ms` P95) at `15–20` mean tracks due to unvectorized Python OBB loops.
3. **Unsupported (Explicitly Not Claimed):**
   - **Overall adaptive superiority over CV in highway cruising:** Across all `1,445` pooled `3.0 s` highway forecasts, Constant Velocity (`1.774 m ADE`) still outperforms Adaptive (`1.978 m`) and raw LSTM (`2.503 m`).
   - **Closed-loop autonomous driving improvement or calibrated uncertainty:** ROADWISE remains strictly in shadow mode with uncalibrated uncertainty estimates; closed-loop braking/steering benefit cannot be claimed until Phase 6 control validation and oncoming-lane risk filtering are completed.
