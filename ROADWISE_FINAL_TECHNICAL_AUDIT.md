# ROADWISE — Final Technical Audit

**Project:** ROADWISE — Uncertainty-Aware Motion Prediction and Safety-Constrained Decision-Making for Autonomous Vehicles in Dense Mixed Traffic  
**Environment:** Windows 11 · Python `3.11.9` (`.venv`) · Webots `R2027a` · SUMO `1.29.0` · NVIDIA RTX 3050 Laptop GPU (`4 GB` VRAM) · `16 GB` RAM  
**Git Remote Status:** No remote pushed/created; checkpoints (`checkpoints/roadwise_lstm_v2.pth`, `checkpoints/roadwise_v3_highway.pth`) and historical P0–P7 artifacts preserved untouched.

---

## 1. Executive Audit Summary

All core subsystems (radar frame transforms, Kalman/Hungarian tracking, batched CUDA `RoadwiseLSTM` / `RoadwiseGRU_v3` inference, conformal uncertainty, oriented bounding-box risk evaluation, risk-aware planning, independent CV safety supervision, blind-zone veto gating, command validation/jerk-slew limiting, watchdog E-stop, and Webots + SUMO shadow & controlled closed-loop execution) are functional, reproducibly tested (**129/129 pytest tests passing**), and instrumented with an isolated `RWM3` ground-truth attribution channel.

Before accepting Stage E telemetry as portfolio evidence, a deep audit of `experiments/p7t_e1_mixed_20261222_100153` uncovered **three telemetry & evaluation defects** (and verified zero defects in collision checks, road boundaries, E-stop/sensor-timeout validation, or actuator safety limiting). All three defects were isolated, backed up to `experiments/backups_pre_phase2/`, repaired one subsystem at a time, covered by regression unit tests, and re-verified in fresh live Webots + SUMO runs (`p7t_e1_mixed_20261222_104247`, `p7t_d2_sudden_brake_20261222_104431`).

---

## 2. Critical Investigations & Confirmed Defect Resolutions

### Defect 1 — `min_separation_m = 2.907 m` Was Predicted Future Clearance & Contaminated by Opposite Carriageway
- **Symptom (`p7t_e1_mixed_20261222_100153`):** `traffic_cl_steps.csv` reported `min_separation_m = 2.907 m` at `t = 15.01 s`, suggesting near-bumper contact, while `min_radar_following_dist_m = 15.072 m` and offline SUMO GT clearance `min_gt_footprint_clearance_m = 14.558 m`.
- **Root Cause (`safety/integrated_risk.py` + `control/traffic_closed_loop.py`):**
  1. `evaluate_traffic_risk_batch()` sets `risk["minimum_distance"]` to `min_{t in 0.2..3.0s} obb_distance(...)` across all 5 predicted rollout hypotheses (future 3.0 s worst-case horizon clearance), **not** instantaneous physical separation at `t = 0`. Inspecting `shadow_frames.jsonl` at `t = 15.01 s` confirmed Track 3 (`e_lead_car` at `(-253.13, 7.05)`) had physical radar bumper clearance `18.249 m` (SUMO GT `23.32 m`), while closing velocity over the 3.0 s horizon dropped projected separation to `2.907 m`.
  2. In `control/traffic_closed_loop.py`, `min_s = min(min_s, float(rr["risk"]["minimum_distance"]))` ran **outside** `if not rr["risk"].get("excluded_opposite_carriageway", False):`, allowing opposite-carriageway vehicles (`y < 0`) to contaminate `min_separation_m`.
  3. Zero `NaN` or negative values occurred (`min=2.907`, `p1=3.035`, `p5=4.543`, `median=17.975`).
- **Fix Applied:**
  - `control/traffic_closed_loop.py`: Moved `min_s` inside the same-carriageway (`not excluded_opposite_carriageway`) guard with finite/`max(0.0, ...)` clamping and exposed it separately as `min_pred_horizon_clearance_m`. Added `_compute_instant_same_dir_clearance()` using instantaneous `obb_distance` over finite same-carriageway tracks (`hits >= 2`) for `min_separation_m`.
  - `roadwise_traffic_cl_controller.py`: Logged both `min_separation_m` (instantaneous) and `min_pred_horizon_clearance_m` (`0.2–3.0 s`) to `traffic_cl_steps.csv` and `shadow_frames.jsonl`.
- **Re-Run Verification (`p7t_e1_mixed_20261222_104247`):**
  - `min_radar_instant_separation_m = 15.264 m` (consistent with `min_radar_following_dist_m = 15.072 m` and GT `14.223 m`)
  - `min_pred_horizon_clearance_m = 2.907 m` (explicitly distinguished)

### Defect 2 — `delayed_eval.csv` Logged 3.0 s FDE as ADE and Pooled Unpaired Tracks
- **Symptom (`p7t_e1_mixed_20261222_100153`):** Reported `Mean CV ADE = 2.632 m` vs `Mean GRU v3 ADE = 3.396 m` from `901` rows in `delayed_eval.csv`.
- **Root Cause (`roadwise_traffic_cl_controller.py` + `evaluation/evaluate_p7_traffic_demo.py`):**
  1. The delayed evaluator computed Euclidean displacement at the single `t + 3.0 s` endpoint (`pt[-1]`) and wrote that FDE value into **both** `*_ade_m` and `*_fde_m`.
  2. `CV ADE = 2.6318 m` averaged all `901` completed rows (`407` immature `< 5 s` `cv` rows + `494` mature rows), while `GRU v3 ADE = 3.3957 m` averaged only the `494` mature rows (strictly paired CV 3.0 s FDE on those same `494` rows = `2.7508 m`). True 15-step (`0.2..3.0 s`) paired ADE reconstructed from `shadow_frames.jsonl` on those exact `494` samples was **CV `1.8789 m`** vs **GRU v3 `2.2460 m`**.
- **Fix Applied:**
  - Upgraded `roadwise_traffic_cl_controller.py` delayed evaluation buffer to store the full 15-step trajectory `(t_0 + 0.2..3.0 s)` against time-aligned GT history (`cv_ade_m`, `cv_fde_m`, `gru_v3_ade_m`, `gru_v3_fde_m`, `0.6 s`, `1.0 s`, `2.0 s`).
  - Updated `evaluation/evaluate_p7_traffic_demo.py` to separate `cv_all_ade_m` from strictly **paired** mature `cv_ade_m`/`cv_fde_m` vs `gru_v3_ade_m`/`gru_v3_fde_m`, plus per-class and per-horizon metrics.
- **Re-Run Verification (`p7t_e1_mixed_20261222_104247`):** `455` paired mature multi-step forecasts: `CV ADE/FDE = 1.682 / 2.209 m` vs `GRU_v3 ADE/FDE = 2.159 / 2.950 m` (`cv_all_ade_m = 1.908 m`).

### Defect 3 — Visualization Overlay Occlusion & Paired Delayed Metrics
- **Fix Applied (`visualization/renderer.py`, `visualization/data_loader.py`, `visualization/app.py`):**
  - Clarified HUD banners: `"SHADOW MODE — OBSERVATION AND EVALUATION ONLY"` on shadow-mode runs vs `"CLOSED-LOOP"` on actuated runs.
  - Replaced filled uncertainty discs with crisp hollow conformal/prediction-uncertainty rings and added `1920x1080` (`--resolution 1080p`) export support.
  - Extended `ShadowExperimentLoader.get_delayed_eval_metrics()` so Stage D/E `gru_v3_ade_m` displays alongside paired CV metrics in the side monitor panel.

---

## 3. Safety Validation & Operational Boundary Matrix

Zero safety gates were weakened; model weights (`checkpoints/roadwise_lstm_v2.pth`, `checkpoints/roadwise_v3_highway.pth`) remain untouched.

| Subsystem / World | Controller | Actuated Control? | Key Verified Guarantees & Limits |
|---|---|---|---|
| **Dense Shadow (`roadwise_dense_*.wbt`)** | `roadwise_controller` | **No (Shadow Only)** | Baseline controller drives ego; ROADWISE logs radar, Hungarian/KF tracking, predictions, uncertainty, planner, supervisor (`S1–S7`, Stage A). |
| **Stage B Empty Highway** | `roadwise_closed_loop_controller` | Yes (`5–15 km/h`) | `CommandSafetyLimiter` (speed/accel/decel/jerk/steer-slew), `STALE_COMMAND` (`10/10`), `NONFINITE_COMMAND` (`10/10`), `SENSOR_TIMEOUT` (`35/35`), `WATCHDOG_PLANNER_TIMEOUT` (`20/20`), moving E-stop (`0.172–1.539 m`), road bounds `100%`. |
| **Stage C–E Controlled Traffic** | `roadwise_traffic_cl_controller` | Yes (Lane-Keeping + Following) | Same safety validator & E-stop watchdog; longitudinal cruise (`<= 39.6 km/h`), following, sudden braking (`0` collisions, `0` departures), `UNKNOWN` blind-zone conservative veto blocking unverified lateral maneuvers, opposite carriageway (`y < 0`) excluded from threat risk. |
| **Autonomous Overtaking / Multi-Lane Highway Change** | N/A | **Not Validated / Disabled** | Ego mounts short-range `4 m` side & `10 m` rear distance sensors (insufficient for highway overtaking blind zones); lateral lane changes remain blocked conservatively (`allow_lane_changes=False`). |

---

## 4. Regression Testing & File Inventory

- **Automated Test Suite:** `python -m pytest -v -p no:cacheprovider` -> **`129 passed in 84.76s` (`0 failed`, `0 skipped`)**. (Includes 3 new regression tests in `tests/test_p7_traffic_closed_loop.py` verifying opposite-carriageway exclusion, instantaneous vs predicted-horizon separation with `NaN`/glint rejection, and paired multi-step `evaluate_traffic_run()` evaluation.)
- **Pre-Fix Backups Preserved:** `experiments/backups_pre_phase2/` (`traffic_closed_loop.py.bak`, `roadwise_traffic_cl_controller.py.bak`, `evaluate_p7_traffic_demo.py.bak`, `renderer.py.bak`, `app.py.bak`, `data_loader.py.bak`).
- **Modified Code Files:** `control/traffic_closed_loop.py`, `simulation/webots/controllers/roadwise_traffic_cl_controller/roadwise_traffic_cl_controller.py`, `evaluation/evaluate_p7_traffic_demo.py`, `visualization/renderer.py`, `visualization/data_loader.py`, `visualization/app.py`, `tests/test_p7_traffic_closed_loop.py`.
- **Added Evaluation & Demo Tooling:** `evaluation/analyze_gru_vs_cv_p7.py`, `evaluation/render_final_demo_clips.py`, `scripts/launch_demo_scene.ps1`.
