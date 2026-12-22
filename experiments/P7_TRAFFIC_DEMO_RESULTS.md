# ROADWISE P7 Traffic Closed-Loop Demonstration Results (Stages C, D & E)

**Status:** PASSED (`stage_c_passed = true`, `stage_d_passed = true`, `stage_e_passed = true`)  
**Machine-Readable Telemetry:** `experiments/P7_TRAFFIC_DEMO_RESULTS.json`  
**Preserved Prior Work:** All P0–P7 Stage A/B code, frozen checkpoints (`roadwise_lstm_v2.pth`, `roadwise_v3_highway.pth`), baseline `roadwise_controller.py` (shadow-only), and Stage B empty-highway runs remain intact.

---

## 1. Operational Boundary & Capability Matrix

| System / World Tier | Controller | Operational Capabilities Verified | Ground Truth Separation |
|---|---|---|---|
| **Baseline & P4–P7A Dense Traffic** (`roadwise_dense_*.wbt`) | `roadwise_controller` | **Shadow-mode only** (baseline Webots actuators retain 100% control) | `RWM3` evaluation only |
| **P7 Stage B Empty Highway** (`roadwise_p7_closed_loop_empty.wbt`) | `roadwise_closed_loop_controller` | Closed-loop `5 / 10 / 15 km/h` speed, steering, fault rejection, E-stop (`Stage B`) | Offline CSV logging |
| **P7 Stage C–E Traffic** (`roadwise_p7_stage_c/d/e_*.wbt`) | `roadwise_traffic_cl_controller` | **Closed-loop** radar tracking, `GRU_v3` prediction, adaptive following, braking, full stop/restart, cut-in/merge response, lane keeping | Radar Channel `0` ONLY controls ego; `RWM3` Channel `1` logged strictly offline |
| **Untested Capabilities** | N/A | **Unrestricted autonomous overtaking / multi-lane highway changing** (deferred — `10 m` rear distance sensors cannot clear highway-speed blind zones) | Conservative `UNKNOWN` veto |

---

## 2. Stage C — Autonomous Lead-Vehicle Following (`roadwise_p7_stage_c_following.wbt`)

| Test Case | Run Directory | Collisions / Departures | Min GT Clr (m) | Min Radar Gap (m) | Min TTC (s) | Ego Mean / Max (m/s) | Lead Mean (m/s) | Continuity / Det Rate / ID Sw | Completed (`GRU_v3` ADE / CV ADE) | Mean / P95 Lat (ms) |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| **C1: Constant Lead** | `p7t_c1_constant_20261221_214431` | 0 / 0 | 25.737 | 26.931 | 23.017 | 8.406 / 9.718 | 8.064 | 1.000 / 1.000 / 0 | 211 (1.610 / 1.576 m) | 2.208 / 11.209 |
| **C2: Gradual Decel** | `p7t_c2_gradual_decel_20261221_214539` | 0 / 0 | 12.543 | 13.817 | 6.454 | 7.200 / 10.154 | 6.304 | 1.000 / 1.000 / 0 | 211 (3.363 / 2.930 m) | 1.217 / 5.030 |
| **C3: Sudden Stop** | `p7t_c3_sudden_stop_20261221_214642` | 0 / 0 | 12.328 | 13.084 | 3.560 | 4.522 / 10.228 | 3.546 | 1.000 / 1.000 / 0 | 211 (4.239 / 3.685 m) | 2.336 / 10.770 |
| **C4: Stop & Restart** | `p7t_c4_restart_20261221_214752` | 0 / 0 | 11.916 | 13.208 | 3.596 | 6.006 / 9.864 | 5.581 | 1.000 / 1.000 / 0 | 211 (5.417 / 4.892 m) | 1.580 / 7.059 |

- **Key Stage C Verification:** In `C3`, ego braked cleanly from `10.228 m/s` down to `0.000 m/s` standstill at `13.169 m` gap (`12.328 m` GT clearance). In `C4`, ego halted completely (`0.0065 m/s` at `t=14.01 s`), waited behind the stationary lead, then smoothly accelerated back to `8.261 m/s` once the lead departed (`26.1 m` equilibrium gap).

---

## 3. Stage D — Controlled Traffic Interactions

| Scenario | World / Run Directory | Collisions / Departures | Min GT Clr (m) | Min Radar Gap (m) | Min TTC (s) | Brake Onset Delay (s) | Continuity / Det Rate / ID Sw | Completed (`GRU_v3` ADE / CV ADE) | Mean / P95 Lat (ms) |
|---|---|---|---:|---:|---:|---:|---|---|---:|
| **D1: Cut-In** | `p7t_d1_cutin_20261221_215310` | 0 / 0 | 1.865 | 24.505 | 6.403 | 1.79 | 0.9841 / 0.9532 / 0 | 377 (3.083 / 2.937 m) | 2.298 / 11.116 |
| **D1: Cut-In (Repeat)** | `p7t_d1_cutin_repeat_20261221_215708` | 0 / 0 | 1.865 | 24.626 | 6.371 | 1.79 | 0.9474 / 0.9165 / 0 | 362 (4.124 / 3.216 m) | 1.973 / 8.783 |
| **D2: Sudden Brake** | `p7t_d2_sudden_brake_20261221_214948` | 0 / 0 | 9.076 | 9.968 | 3.873 | 1.06 | 0.8635 / 0.8244 / 0 | 505 (3.340 / 2.586 m) | 3.009 / 13.863 |
| **D3: Lane Away** | `p7t_d3_lane_away_20261221_215357` | 0 / 0 | 14.765 | 15.470 | 7.472 | N/A *(gentle match)* | 0.8715 / 0.8715 / 0 | 360 (1.980 / 1.755 m) | 2.431 / 12.044 |
| **D4: Merging** | `p7t_d4_merging_20261221_215444` | 0 / 0 | 19.846 | 20.752 | 7.211 | 1.81 | 1.0000 / 1.0000 / 0 | 211 (2.043 / 1.875 m) | 1.325 / 5.492 |

*(Note: `D1` `min_gt_footprint_clearance_m = 1.865 m` occurs cleanly as ego passes beside `d1_slow_truck` travelling straight in adjacent lane `Y = 10.87 m` while ego safely tracks `d1_cutin_car` ahead at `>= 24.5 m` inside `Y = 6.875 m`.)*

---

## 4. Stage E — Limited Mixed-Traffic Demonstration (`roadwise_p7_stage_e_mixed.wbt`)

| Run | Run Directory | Collisions / Departures | Min GT Clr (m) | Min Radar Gap (m) | Min TTC (s) | Brake Onset Delay (s) | Continuity / Det Rate / ID Sw | Completed (`GRU_v3` / CV ADE) | Mean / P95 Lat (ms) |
|---|---|---|---:|---:|---:|---:|---|---|---:|
| **E1 Mixed** | `p7t_e1_mixed_20261221_215547` | 0 / 0 | 14.558 | 15.254 | 4.624 | 1.17 | 0.9844 / 0.9493 / 1 | 918 (3.016 / 2.708 m) | 3.577 / 13.911 |
| **E1 Repeat** | `p7t_e1_mixed_repeat_20261221_215757` | 0 / 0 | 14.552 | 15.272 | 4.649 | 1.15 | 0.9658 / 0.9097 / 1 | 901 (3.074 / 2.837 m) | 1.904 / 8.712 |

- All 6 mixed-traffic SUMO actors (`e_lead_car`, `e_truck_left`, `e_moto_right`, `e_bus_left_ahead`, `e_car_right_ahead`, `e_opp_car`) across `{car, truck, motorcycle, bus}` were detected, tracked, and logged cleanly with `0` collisions, `0` road departures, and `0` unsafe lane changes.

Visual evidence is saved under `assets/final_demo/` (`01`–`07` PNGs).
