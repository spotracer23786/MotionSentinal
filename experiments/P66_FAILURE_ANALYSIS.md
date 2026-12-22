# ROADWISE P6.6 Failure & Anomaly Analysis

This report records every failed acceptance gate, unresolved sensor/prediction limitation, and anomaly observed in P6.6 runs (`shadow_20261221_103841` through `104714`).

---

## 1. Acceptance Gate Outcome Summary

- **PASSED (`4`):**
  1. Reduce pooled ID switches (`472 -> 316`, `-33.1%`) and fragmentation (`354 -> 236`, `-33.3%`) vs P6 (`P6.6` also beats `P5` `450` / `336`).
  2. Latency targets (`S7 dense_mixed P95 = 40.68 ms < 100 ms`; `S1 high P95 = 70.55 ms < 150 ms`; all 7 scenarios `< 71 ms` P95).
  3. Zero opposite-carriageway false risk (`0` nonzero-risk oncoming observations).
  4. `RoadwiseGRU_v3` (`1.817 m`) & `Adaptive_v3` (`1.846 m`) beat `CV` (`1.916 m`) & frozen `LSTM_v2` (`2.599 m`) across `1,743` live forecasts.
- **PARTIALLY PASSED (`1`):**
  1. Dense detection rate `>= 50%`: `S1 same_dir = 58.00%` (`S3 = 85.07%`, `S5 = 90.19%`, `S2 = 95.06%`), **but `S1 all-FOV = 43.28%`, `S7 all-FOV = 40.90%`, `S7 same_dir = 46.61%`**.
- **FAILED (`1`):**
  1. Dense track continuity `>= 60%`: `S1 all-FOV = 49.03%` (`same_dir = 59.87%` — 0.13 pts shy of 60%), `S7 all-FOV = 43.64%` (`same_dir = 45.74%`).
- **NOT MEASURABLE (`1`):**
  1. Closed-loop collision avoidance (ROADWISE intentionally remains in shadow mode).

---

## 2. Detailed Failures & Root Causes

| Category | Specific Failure / Regression | Measured Evidence | Cause & Engineering Fix |
|---|---|---|---|
| **Perception / Sensor Physics** | Dense occlusion detection ceiling (`41–43%` all-FOV) & `S7` continuity (`43.6%`) | `S1 all-FOV = 0.4328`, `S7 all-FOV = 0.4090`, `same_dir = 0.4661` | Single front radar (`occlusion TRUE`) cannot penetrate 10–14 m heavy vehicles or the solid highway divider. Requires elevated multi-radar / LiDAR fusion in P7. |
| **Perception / Scenario Design** | `p5_car_left_2` in `S4_lane_changes` never detected (`0.0%`) | `actor p5_car_left_2`: `0` detected steps across 25.4 s | Scenario script places `p5_car_left_2` `> 100 m` ahead/behind outside the radar `maxRange = 100 m` cone throughout the episode. |
| **Tracking Subtlety** | `S2` (`10->11`), `S4` (`20->23`), `S6` (`5->7`) had +1..+3 minor ID switch fluctuations | `S2: 10->11`, `S4: 20->23`, `S6: 5->7` while total pooled plunged `472->316` | Tighter young-track tenure decay expired brief 100 ms occluded returns slightly faster during side-by-side overtaking in low-count runs, whereas `S1` (`273->166`), `S3` (`19->12`), `S5` (`13->8`), `S7` (`132->89`) improved dramatically. |
| **`S3_sudden_braking` Accuracy & Calibration** | `GRU_v3` did NOT beat `CV` or `LSTM_v2` in `S3` (`n=60`), and `PICP 90% = 38.33%` | `S3`: `CV = 4.209 m`, `LSTM_v2 = 4.153 m`, `GRU_v3 = 4.340 m`, `RMS_z = 1.936` | Webots' untouched baseline Ego collides / spins around the lead braking car; post-spin coordinate jitter & abrupt stop trajectories outrun `GRU_v3`'s smooth deceleration prior and covariance bounds. |
| **Live Uncertainty Calibration Gap** | Live rank correlation `rho = -0.0154` vs offline `rho = 0.7155`; coasting under-coverage (`81.09%`) | Non-coasting `PICP_90 = 85.08%` (`S1=90.57%`), Coasting `81.09%`, `S3=38.33%` | `GRU_v3` sees only fixed 50-step interpolated history and receives no real-time coasting-duration or Kalman covariance feature, causing live error spikes from occluded coasting drift to decouple from predicted `sigma`. |
| **Baseline Collisions in Shadow Mode** | Physical Ego crashes (`min_clr = 0.0 m`) still occurred in `S1, S4, S6, S7` | `S1, S4, S6, S7` logged `min_clearance = 0.0 m`, `max step latency = 443 ms` | Baseline distance-sensor Ego driver crashed physically around `t ~ 16–20 s` in un-actuated shadow runs (`ROADWISE` logged `"brake"` 0 ms after risk escalation, but actuators are intentionally disconnected). |
| **Synthetic 32-Track Stress Tail** | 32-track all-mature synthetic benchmark P95 = `169.41 ms` (`mean = 76.41 ms`) | `profile_p66_pipeline.py` (`risk median = 7.77 ms` vs `max = 112.4 ms`) | Under 100%-mature dual-model saturation (`v2 + v3`), periodic Python Gen-2 GC pauses inside `evaluate_traffic_risk_batch` inflate `P95` above `100 ms`. Removing redundant `v2` inference in Stage A+ closed-loop immediately halves neural compute + overhead. |
