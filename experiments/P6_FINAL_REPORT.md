# ROADWISE Phase 6 Final Engineering & Validation Report

**Research Title:** *Uncertainty-Aware Motion Prediction and Safety-Constrained Decision-Making for Autonomous Vehicles in Dense Mixed Traffic*

**Project Phase:** Phase 6 — Robust Perception, Real-Time Risk Computation, and Generalizable Motion Prediction  
**Control Mode:** **Shadow Mode Only** (Webots baseline distance sensors + GPS PID retain exclusive actuator control)

---

## 1. Executive Summary

Phase 6 systematically targeted every architectural weakness exposed during the immutable Phase 5 baseline (`experiments/p5_final_results.json`) while strictly preserving all P0–P5 assets (`roadwise_lstm_v2.pth`, `roadwise_dataset_v2.npz`, `roadwise_highway.wbt`, `experiments/p5_*`, `assets/p5/`):

1. **Perception & Protocol (P6.1):** Expanded the C/Python SUMO metadata protocol from `RWM2` (`char[16]`, 15-char truncation) to `RWM3` (`char[32]`, 52-byte records); tightened 100 Hz step velocity-spike rejection (`dv_allowance` scaled by `gap_since_seen`); added duplicate cluster suppression, explicit track lifecycle states (`tentative`, `confirmed`, `coasting`, `lost`, `mature`), 3-stage cascading Hungarian matching, and a `3.5 s` dormant mature Re-ID gallery (resetting prediction history on reacquisition).
2. **Real-Time Vectorization (P6.2):** Replaced sequential OBB loops with `obb_distance_batch()` (`7.7x` speedup at 32 tracks), vectorized multi-hypothesis rollouts (`predict_multiple_batch`), vectorized planner scoring, vectorized batch integrated risk (`evaluate_traffic_risk_batch`), and vectorized `frame_schema.py` serialization. Dense mixed traffic (`S7`) P95 latency dropped from **`227.19 ms` -> `93.15 ms`** (`mean 112.19 -> 28.67 ms`, `3.91x` faster).
3. **Divided-Carriageway Safety Geometry (P6.3):** Added `DividedCarriagewayGeometry` (`DEFAULT_HIGHWAY_GEOMETRY`) to exclude opposite-carriageway vehicles safely separated across the median barrier from risk scoring, achieving **`0` opposite-carriageway nonzero-risk observations** across all 7 live runs (`4,300+` filtered opposite-carriageway track-frames).
4. **Generalizable Prediction & Quantitative Calibration (P6.4):** Diagnosed the Argoverse 2 (`5.99 m/s` mean) to highway (`11–30 m/s`) domain shift; generated 2,880 disjoint synthetic SUMO highway sequences (`seeds 1001..1012`, never touching P5 test seeds `42..48`); trained **`RoadwiseGRU_v3`** (`checkpoints/roadwise_v3_highway.pth`, CV-residual + heteroscedastic Gaussian uncertainty); and quantified 2D `PICP`, `ECE`, `RMS_z`, and error-uncertainty correlation offline and live. **Across `1,641` completed 3.0 s live forecasts, `RoadwiseGRU_v3` (`1.7740 m` ADE) and `Adaptive_v3` (`1.7873 m` ADE, `2.9808 m` FDE) outperformed Constant Velocity (`1.8427 / 3.0412 m`), `Adaptive_v2` (`2.0243 m`), and `RoadwiseLSTM_v2` (`2.5102 m`).**

---

## 2. Phase 6 Acceptance Targets Scorecard (Measured Honestly)

| P6 Research Target | Measured Result | Status |
|---|---|---|
| Dense traffic detection rate `>= 65%` | `S1=39.19%` (`49.84%` same-dir), `S7=41.19%` (`46.68%` same-dir); `S2=79.44%`, `S5=61.59%` (`89.40%` same-dir) | **Not Met in Dense (`S1`, `S7`)** — physical line-of-sight occlusion behind heavy vehicles & median barrier blocks 60% of 100 m FOV ground-truth vehicles |
| Dense traffic track continuity `>= 70%` | `S1=50.47%` (`60.18%` same-dir), `S7=46.90%` (`46.92%` same-dir); `S2=84.63%`, `S4=66.55%` (`86.74%` same-dir) | **Not Met in Dense (`S1`, `S7`)** |
| Dense traffic P95 latency `< 100 ms` | **`S7_dense_mixed = 93.15 ms` (Pass)**; **`S1_high_density = 213.41 ms` (Miss)** due to 58-track clusters + dual v2/v3 + synchronous JSONL | **Partial Pass (`S7` Met, `S1` Missed)** |
| Active track support (`20–32` practical tracks) | `S1 max=58`, `S7 max=23`, `S3 max=25`, microbench verified 1..64 tracks | **Met** |
| Opposite-carriageway false risk `= 0` | **`0` nonzero-risk observations** across all 7 scenarios | **Met** |
| ID switches lower than P5 | Pooled `472` (P6) vs `450` (P5); improved on `S3 (29->19)`, `S4 (25->20)`, `S6 (9->5)` but higher in `S1 (241->273)` & `S7 (126->132)` | **Mixed (3/7 down, Pooled Missed)** |
| Track fragmentation lower than P5 | Pooled `354` (P6) vs `336` (P5); improved on `S3 (29->18)`, `S4 (19->15)`, `S5 (12->10)`, `S6 (7->3)` but higher in `S1 (167->204)` | **Mixed (4/7 down, Pooled Missed)** |
| Prediction improved vs P5 on held-out & live | Held-out highway test: **`GRU_v3` `1.7392 m` vs `LSTM_v2` `3.8638 m` vs `CV` `1.7975 m`**; Live (`n=1,641`): **`GRU_v3` `1.7740 m` vs `LSTM_v2` `2.5102 m` vs `CV` `1.8427 m`** | **Met** |
| Uncertainty calibration quantitatively evaluated | Highway Test `ECE=0.0838` (`RMS_z=1.045`, `rho=0.716`); Live (`n=1,641`): `ECE=0.0882` (`PICP90=89.2%` non-coasting, `79.5%` coasting, `rho=-0.028`) | **Met (Empirical Calibration Profiled)** |
| Full regression suite passing | **`107 passed in 37.89s`** (`pytest -v -p no:cacheprovider`) | **Met** |

---

## 3. P5 vs. P6 Live Scenario Comparison (`S1`–`S7`)

All seven scenarios ran to `>= 24.0 s` simulated time (`24.2–25.3 s`) with zero invalid ego states and validated spawn exclusions (`experiments/P6_SCENARIO_COMPARISON.csv`):

| Scenario | Run (`P6`) | Dur (s) | Max Trk (`P5->P6`) | Det Rate All (`P5->P6`) | Same-Dir Det (`P6`) | Cont All (`P5->P6`) | ID Sw (`P5->P6`) | Frag (`P5->P6`) | Re-ID (`P6`) | CV ADE (m) | `GRU_v3` ADE / FDE (m) | P5->P6 P95 Lat (ms) | Opp Risk Leak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1_high_density` | `shadow_20261221_100351` | 24.3 | 64->58 | 39.6%->39.2% | 49.8% | 48.2%->50.5% | 241->273 | 167->204 | 8 | 1.438 | **1.314 / 1.904** | 186.82->213.41 | 0 |
| `S2_moto_cutin` | `shadow_20261221_100802` | 24.6 | 9->10 | 78.0%->79.4% | **94.4%** | 82.0%->84.6% | 7->10 | 6->7 | 0 | 1.527 | **1.471 / 2.294** | 74.74->116.02 | 0 |
| `S3_sudden_braking` | `shadow_20261221_101032` | 25.2 | 36->25 | 35.6%->42.7% | **63.5%** | 49.7%->47.9% | **29->19** | **29->18** | 0 | **4.149** | 4.313 / 11.215 | 67.97->**33.14** | 0 |
| `S4_multi_lane_changes` | `shadow_20261221_101202` | 24.8 | 11->11 | 61.9%->60.8% | **78.1%** | 68.9%->66.6% | **25->20** | **19->15** | 2 | 2.384 | **2.337 / 4.174** | 88.93->**70.93** | 0 |
| `S5_vehicle_merging` | `shadow_20261221_101449` | 25.1 | 10->10 | 69.1%->61.6% | **89.4%** | 71.3%->66.2% | 13->13 | **12->10** | 1 | 1.915 | **1.824 / 2.786** | 68.61->**51.51** | 0 |
| `S6_radar_occlusion` | `shadow_20261221_101623` | 25.3 | 7->6 | 64.4%->61.2% | **75.6%** | 68.8%->65.2% | **9->5** | **7->3** | 1 | 1.397 | **1.256 / 2.557** | 69.71->**61.98** | 0 |
| `S7_dense_mixed` | `shadow_20261221_101736` | 24.2 | 20->23 | 38.0%->**41.2%** | 46.7% | 43.6%->**46.9%** | 126->132 | 96->97 | **12** | 1.886 | **1.849 / 2.793** | 227.19->**93.15** | 0 |

Notable `RWM3` verification: Wire SUMO IDs up to **20 characters** (`p5_occluding_trailer` in `S6`, `p5_moto_cutin_fast` 18 chars in `S2`, `p5_car_right_1` 15 chars in `S4`) were transmitted untruncated via the `52 B` `RWM3` packet (`p6_max_wire_sumo_id_len = 20`).

---

## 4. Prediction Model & Uncertainty Calibration Analysis

### 4.1 Dataset Provenance & Training
- **New Synthetic Highway Dataset (`training/generate_highway_dataset.py`):** 2,880 multi-class 8.0 s trajectories (5.0 s history + 3.0 s future at 10 Hz) generated across SUMO seeds `1001..1012` with realistic radar observation noise and synthetic missing-step dropouts (`coasting=1011`):
  - **Split:** `1,920` train (`seeds 1001..1008`) / `480` val (`seeds 1009..1010`) / `480` held-out test (`seeds 1011..1012`). Disjoint from evaluation seeds `42..48`.
  - **Class Balance:** `car` (`1,875`), `motorcycle` (`424`), `bus` (`242`), `truck` (`183`), `trailer` (`156`).
- **Model (`training/model_v3.py`, `training/train_v3.py`):** `RoadwiseGRU_v3` predicts CV-residual delta plus heteroscedastic log-variance `(log_var_x, log_var_y)` (`266,244` params), trained jointly on the 1,920 highway train + 1,400 Argoverse 2 train sequences on CUDA in `15.05 s`, with post-hoc temperature scaling fitted **only** on highway validation (`sigma_scale = 1.0215`, `best_epoch = 33`, `val_ade = 1.5438 m`). Original `roadwise_lstm_v2.pth` remained frozen and untouched.

### 4.2 Offline Held-Out Evaluation (`experiments/p6_offline_prediction_and_calibration.json`)

| Dataset | `CV` ADE / FDE | `LSTM_v2` ADE / FDE | `Adaptive_v2` ADE / FDE | **`GRU_v3` ADE / FDE** | **`Adaptive_v3` ADE / FDE** | `GRU_v3` / `Adapt_v3` Wins vs CV |
|---|---:|---:|---:|---:|---:|---:|
| **Highway Held-Out (`n=480`)** | 1.7975 / 4.1117 | 3.8638 / 7.5698 | 2.3470 / 4.9469 | **1.7392 / 3.9990** | 1.7578 / 4.0372 | `61.46%` / **`62.50%`** |
| **Argoverse 2 Test (`n=300`)** | 1.4548 / 3.6377 | 1.4964 / 3.5981 | **1.4027 / 3.4993** | 1.4096 / 3.5184 | 1.4044 / 3.5170 | `50.00%` / `53.67%` |

### 4.3 Live Webots + SUMO Pooled Evaluation (`n=1,641` Completed 3.0 s Delayed Forecasts)

| Stratification (`n`) | `CV` ADE / FDE | `LSTM_v2` ADE / FDE | `Adaptive_v2` ADE / FDE | `GRU_v3` ADE / FDE | `Adaptive_v3` ADE / FDE | `GRU_v3` Wins vs CV |
|---|---:|---:|---:|---:|---:|---:|
| **All Pooled (`1,641`)** | 1.8427 / 3.0412 | 2.5102 / 4.5842 | 2.0243 / 3.4533 | **1.7740 / 3.0052** | 1.7873 / **2.9808** | **`1,026 (62.5%)`** |
| Bus (`47`) | 2.0992 / 3.0011 | 2.4396 / 3.9185 | 2.2078 / 3.2979 | **1.8635 / 2.5346** | 1.9652 / 2.7453 | `44/47 (93.6%)` |
| Car (`859`) | 2.0346 / 3.2686 | 2.6679 / 4.6796 | 2.2218 / 3.6837 | 1.9865 / 3.3128 | **1.9852 / 3.2454** | `493/859 (57.4%)` |
| Motorcycle (`302`) | 1.7284 / 2.4344 | 2.7393 / 4.7604 | 1.9499 / 2.9192 | **1.5841 / 2.2922** | 1.6568 / 2.3423 | `230/302 (76.2%)` |
| Trailer (`98`) | 2.0463 / 4.2623 | 2.7311 / 5.7701 | 2.3105 / 4.8789 | **1.8136 / 3.9050** | 1.8793 / 3.9859 | `81/98 (82.7%)` |
| Truck (`335`) | 1.3581 / 2.6533 | 1.8449 / 3.9274 | 1.4752 / 2.9487 | 1.3763 / 2.6619 | **1.3459 / 2.6171** | `178/335 (53.1%)` |
| Changing Speed (`1,069`) | 2.0643 / 3.4341 | 2.6935 / 4.9208 | 2.2811 / 3.9391 | **1.9962 / 3.3847** | 2.0038 / **3.3698** | `657/1069 (61.5%)` |
| Stable (`572`) | 1.4285 / 2.3067 | 2.1677 / 3.9552 | 1.5442 / 2.5454 | **1.3589 / 2.2959** | 1.3828 / 2.3016 | `369/572 (64.5%)` |
| Had Coasting = False (`490`) | 1.5671 / 2.8477 | 2.2864 / 4.5296 | 1.7604 / 3.2936 | 1.5354 / 2.8786 | **1.5238 / 2.8057** | `277/490 (56.5%)` |
| Had Coasting = True (`1,151`) | 1.9600 / 3.1235 | 2.6055 / 4.6074 | 2.1366 / 3.5212 | **1.8756 / 3.0591** | 1.8996 / **3.0554** | `749/1151 (65.1%)` |

*(Nuance logged in `P6_FINAL_RESULTS.json`: when evaluating raw frame-matched errors directly against SUMO ground-truth centers at `0.5–3.0 s`, all radar-anchored models absorb an initial `~2.1 m` radar-surface-to-centroid offset plus short-track jitter, whereas `delayed_eval.csv` isolates pure trajectory propagation on consistent tracks.)*

### 4.4 Empirical 2D Uncertainty Calibration Results

| Evaluation Split | Points (`n`) | `ECE` | `RMS_z` | `PICP 50%` | `PICP 80%` | `PICP 90%` | `PICP 95%` | Pearson `r` / Spearman `rho` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Highway Held-Out (`30-step`) | 14,400 | 0.0838 | 1.0446 | 0.7279 | 0.8419 | 0.8790 | 0.9058 | `0.5532` / **`0.7155`** |
| Highway Held-Out (`t=3.0s`) | 480 | — | — | 0.6542 | 0.8146 | 0.8646 | 0.9021 | — |
| AV2 Held-Out (`30-step`) | 9,000 | 0.0786 | 0.9579 | 0.7264 | 0.8667 | **0.9056** | **0.9342** | `0.5241` / `0.6621` |
| **Live Webots All (`t=3.0s`)** | 1,641 | **0.0882** | 1.4534 | 0.6612 | 0.7824 | 0.8239 | 0.8519 | `-0.0131` / `-0.0281` |
| Live Non-Coasting (`t=3.0s`) | 490 | — | 0.8341 | — | — | **0.8918** | **0.9102** | — |
| Live Coasting (`t=3.0s`) | 1,151 | — | 1.6479 | — | — | 0.7950 | 0.8271 | — |

**Calibration Interpretation (Honest Limitations):** Offline (`Highway` & `AV2`) heteroscedastic `sigma` achieves strong monotonic correlation (`rho = 0.66–0.72`) and well-centered `RMS_z` (`0.96–1.04`). Live Webots maintains `89.18%` empirical 90%-interval coverage on continuous non-coasting tracks (`RMS_z = 0.834`), but drops to `79.50%` when radar tracks coast and degrades in rank correlation (`rho = -0.028`) because coasting-induced Kalman drift isn't encoded in the 50-step `(x,y,vx,vy)` tensor. Conformal / online Kalman-covariance coupling is recommended for Phase 7.

---

## 5. Research Conclusion

Does uncertainty-aware motion prediction + risk-aware planning + independent safety supervision improve performance in dense mixed traffic?

- **Supported by Measured Evidence:**
  1. Domain-aligned residual sequence modeling (`RoadwiseGRU_v3` & `Adaptive_v3`) **beats Constant Velocity in both offline tests and 1,641 live dense mixed-traffic forecasts across all five vehicle classes**.
  2. Vectorized 2D OBB geometry yields a **`7.7x` microbenchmark speedup** and slashes live dense mixed-traffic (`S7`) P95 latency from `227.19 ms` down to **`93.15 ms`**.
  3. Carriageway-aware filtering eliminates opposite-direction highway false risk (`0` leaks across `4,300+` filtered observations) while cutting `S3_sudden_braking` pre-trigger false alarms from `9 -> 5`.
- **Partially Supported / Open Problems:**
  1. Track continuity on single-sensor front radar plateaus near `47–50%` all-FOV (`47–60%` same-direction) in dense multi-lane bumper-to-bumper traffic with heavy vehicles due to physical ray occlusion.
  2. `2D` Gaussian variance tracks non-coasting live uncertainty well (`89.2%` @ 90% nominal) but is **under-dispersed under long coasting** (`79.5%`) and does not yet track live coasting-induced FDE spikes.
  3. Autonomous collision avoidance itself remains undemonstrated until Phase 7 shadow-to-closed-loop actuation handoff is tested because the untouched Webots baseline controller still collides physically in `S1`, `S2`, `S4`, `S5`, and `S7`.

---

## 6. Generated Artifacts & Visuals

- Quantitative results: [experiments/P6_FINAL_RESULTS.json](P6_FINAL_RESULTS.json) · [experiments/P6_SCENARIO_COMPARISON.csv](P6_SCENARIO_COMPARISON.csv)
- Offline prediction & calibration: [experiments/p6_offline_prediction_and_calibration.json](p6_offline_prediction_and_calibration.json)
- Benchmarks & failures: [experiments/P6_BENCHMARK_REPORT.md](P6_BENCHMARK_REPORT.md) · [experiments/P6_FAILURE_ANALYSIS.md](P6_FAILURE_ANALYSIS.md)
- Visual evidence (12 figures): [assets/p6/](../assets/p6/)
