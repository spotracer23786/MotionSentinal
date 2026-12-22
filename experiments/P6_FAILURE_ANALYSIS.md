# ROADWISE Phase 6 Failure Analysis & Remaining Limitations

This document catalogs every unresolved failure, missed acceptance gate, and anomaly observed during Phase 6 live execution (`S1`–`S7`), microbenchmarking, and offline/live calibration. No failures or regressions are hidden.

---

## 1. Scenario & Simulation Failures (Baseline Ego Controller)

| Symptom | Affected Scenarios | Root Cause | Impact on Evaluation |
|---|---|---|---|
| **Baseline physical collision / spinout** (`min_clearance = 0.0 m`, `min_ttc = 0.0 s`) | `S1`, `S2`, `S3`, `S4`, `S5`, `S7` | By design constraint, ROADWISE remains in **shadow mode**; Webots' untouched distance-sensor baseline drives Ego and cannot perceive fast highway cut-ins or tight multi-lane closures in time. | Once Ego spins sideways (`e.g., t ~ 17 s` in `S1`, `t ~ 12 s` in `S3`), ahead traffic rotates rapidly across/out of the narrow forward radar FOV, inflating post-crash coasting and sudden-braking FDE (`CV 4.149 m`, `GRU_v3 4.313 m` in `S3`). |
| **`S3_sudden_braking` `GRU_v3` slightly behind `LSTM_v2`** | `S3` (`n=58`) | Only 58 completed 3s forecasts completed in `S3` before/during baseline spinout; abrupt stop + ego spinout pushed `CV=4.149`, `LSTM_v2=3.942`, `Adaptive_v2=4.042`, `Adaptive_v3=4.230`, `GRU_v3=4.313 m`. | Demonstrates that sudden non-linear emergency braking on un-actuated spinning platforms remains sensitive to small-sample shock events. |
| **Untriggered pre-trigger risk alerts** (`3–5` steps) | `S2 (3)`, `S3 (5)`, `S4 (3)`, `S5 (4)`, `S6 (3)` | Nearby adjacent-lane slow trucks (`> 6 m` away before trigger time) enter Ego's conservative `safe_distance` risk envelope when Ego approaches at `22–25 m/s`. Note: `S3` dropped `9 -> 5` after carriageway filtering, proving `4/9` false alarms in P5 came from oncoming vehicles. | Risk metric treats lateral-clearance closures cautiously; true trajectory-corridor lane-association filtering could separate adjacent-lane steady trucks from ego-lane hazards. |

---

## 2. Tracking & Perception Failures

| Failure Mode | Measured Evidence | Cause & Mechanism |
|---|---|---|
| **Dense FOV Detection Ceiling (`~39–41%`)** | `S1 det=0.3919` (`same_dir=0.4984`), `S7 det=0.4119` (`same_dir=0.4668`) | Single front-bumper radar (`fov=1.4 rad`, `maxRange=100 m`, `occlusion TRUE`) cannot see through solid `16.5 m` trailers, `12 m` buses, or the concrete highway median barrier, yet `total_in_fov_obs` includes every geometrically unobstructed/occluded SUMO vehicle within `100 m` FOV. |
| **Pooled ID Switches Not Reduced (`450 -> 472`)** | `S1 (241->273)`, `S7 (126->132)`, `S2 (7->10)` vs improvements in `S3 (29->19)`, `S4 (25->20)`, `S6 (9->5)` | Enabling dormant mature Re-ID (`3.5 s`) recovered **24** real tracks (`high=8, dense_mixed=12, lane_changes=2, merging=1, occlusion=1`), but also allowed tentative tracks created during temporary cluster splits (`hits >= 2`) to pick up adjacent detections in bumper-to-bumper `S1`/`S7` packs before dying. |
| **Zero Duplicate Suppression Triggered (`duplicates_suppressed = 0`)** | `0` across all 7 scenarios | Webots radar point targets currently return at most one point per bounding box centroid facing the sensor, except when adjacent vehicles overlap within `0.8 m` along identical range/azimuth; tighter clustering radius (`2.2 m` / `1.0 m/s`) never fired cleanly or differed in lateral offset on trailers. |
| **`S6` Occluded Car Still Lost ID Across 3.7 s Gap (`[6, 9, 13, 16]`)** | `p5_occluded_car`: `longest_raw_radar_gap = 3.70 s` (`37 missed steps`), `4` unique track IDs (`id_switches = 6`) | Although coasting was preserved for `1.20 s` + dormant Re-ID held to `3.50 s`, the `3.70 s` trailer-shadow occlusion slightly exceeded the `3.5 s` dormant TTL (`+200 ms`), forcing new track creation upon emergence. Increasing dormant gallery TTL for long trailers (`>= 5.0 s`) with range-rate prediction would close that gap. |

---

## 3. Runtime & Computational Tail Failures

| Issue | Measured Metric | Root Cause |
|---|---|---|
| **`S1_high_density` & `S2_moto_cutin` Missed `< 100 ms` P95 Target** | `S1 P95 = 213.41 ms` (`mean = 81.84 ms`); `S2 P95 = 116.02 ms` (`mean = 68.15 ms`, `max = 1020.42 ms`) | During `S1` peak 58-track congestion, dual `v2 + v3` CUDA inference + Python `format_track_viz_entry` + synchronous `shadow_frames.jsonl` `json.dumps` exceeds 100 ms. In `S2`, one initial/GC step took `1020.42 ms` which shifted the P95 of `247` steps just past `100 ms` despite `S7` achieving `93.15 ms` P95 (`3.91x` faster than P5). |
| **Synthetic 32-Track Stress Benchmark P95 = `326.8 ms`** | `evaluation/benchmark_p6_runtime.py` (`mean = 208.1 ms`, `p95 = 326.8 ms` at `N=32`) | Stress harness runs 32 **simultaneous mature forward-carriageway** tracks with **both** v2 & v3 models, `cProfile`-verified disk I/O JSONL every step (`~36 ms`), and non-cached Python allocations (`~98 ms` planner+risk+viz). Single-model async-logged execution fits comfortably below 100 ms. |

---

## 4. Uncertainty Calibration Limitations

1. **Zero Global Correlation on Live Mixed Runs (`Pearson r = -0.0131`, `Spearman rho = -0.0281` vs Offline `rho = 0.7155`):**
   On clean non-coasting live tracks (`n=490`), `GRU_v3` achieved `PICP_90 = 89.18%` (`RMS_z = 0.834`), closely matching nominal coverage. When radar coasting occurred (`n=1,151`), actual FDE spread inflated unpredictably while `RoadwiseGRU_v3`—which only sees the resampled `(50, 4)` radar history—still emitted smooth covariance estimates (`PICP_90` dropped to `79.50%`, `RMS_z = 1.648`).
2. **Actionable Fix for Phase 7:** Fuse real-time Kalman position-uncertainty (`track.position_uncertainty`) and coasting-duration inflation into the predicted 2D covariance ellipsoid via split conformal calibration on held-out calibration runs.
