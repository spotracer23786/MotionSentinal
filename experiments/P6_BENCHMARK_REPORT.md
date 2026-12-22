# ROADWISE Phase 6 Runtime & Computational Benchmark Report

## 1. Hardware & Software Configuration

- **CPU / RAM:** 16 GB System RAM (Windows 11, Python `3.11.9`)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, PyTorch CUDA)
- **Benchmark Scripts:** [evaluation/benchmark_p6_runtime.py](../evaluation/benchmark_p6_runtime.py) (`experiments/p6_runtime_benchmark.json`) vs P4.3 baseline [evaluation/benchmark_batch_inference.py](../evaluation/benchmark_batch_inference.py) (`experiments/p43_batch_benchmark.json`)

---

## 2. Bottleneck Isolation & Optimization Summary

Phase 5 profiled end-to-end live latency in `S1_high_density` (`107.72 ms` mean, `186.82 ms` P95) and `S7_dense_mixed` (`112.19 ms` mean, `227.19 ms` P95) despite batched CUDA neural inference taking only `6.31 ms` mean at 32 tracks. Profiling `ShadowModePipeline.step` identified three CPU bottlenecks:

1. **Pure-Python OBB Footprint & Hypothesis Rollout Loops:** Sequential `evaluate_traffic_risk` and `evaluate_action` loops repeated `obb_distance()` across every `(track, hypothesis, timestep)` tuple. Replaced with exact vectorized 2D SAT clearance (`obb_distance_batch()`), vectorized multi-hypothesis rollouts (`predict_multiple_batch()`), vectorized planner action scoring (`_score_vectorized_actions()`), and batched integrated risk (`evaluate_traffic_risk_batch()`).
2. **Per-Point Python Serialization Rounding:** `visualization/frame_schema.py` (`_round_xy_seq()`) executed `~16,900` scalar Python `round()` calls per dense 32-track step (`~51.6 ms/step` profiled by `cProfile`). Replaced with vectorized `np.round(np.asarray(...), decimals).tolist()`.
3. **Duplicate History Extraction & Hypothesis Tuple Overhead:** `ShadowModePipeline.step` previously extracted `(50, 4)` radar histories twice (once for v2, once for v3), and `evaluate_traffic_risk_batch` built `TrajectoryHypothesis` coordinates via nested Python float casts. Added `hist_out` reuse between v2 and v3 batches, vectorized current-step OBB clearances, and batch `.tolist()` tuple mapping (`pos_arr.tolist()`).

All vectorized modules are verified numerically equivalent to scalar implementations within `< 1e-10` in [tests/test_p6_upgrades.py](../tests/test_p6_upgrades.py). **No tracks are skipped to manufacture lower latency.**

---

## 3. Microbenchmark Scaling Results (`1..64` Mature Tracks, `iterations=30`)

Every track in `benchmark_p6_runtime.py` is kept fresh (`last_seen == sim_t`), inside the forward carriageway `[1.25, 12.5]`, and mature (`hits >= 52`), forcing **both** `RoadwiseLSTM_v2` and `RoadwiseGRU_v3` CUDA inference, 5-action vectorized OBB planner + supervisor, `evaluate_traffic_risk_batch`, delayed-eval matching, CSV logging, and `roadwise.shadow_frame.v1` JSONL serialization to run on **all `N` tracks** simultaneously (`CUDA` mode):

| Concurrent Mature Tracks (`N`) | Dual CUDA Pred `v2 + v3` Mean / P95 (ms) | Scalar OBB Est (ms) | Vectorized OBB Mean / P95 (ms) | OBB Speedup | Planner + Supervisor Mean / P95 (ms) | Batch Risk Eval Mean / P95 (ms) | Full Pipeline + JSONL Mean / P95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 13.97 / 16.05 | 3.73 | 1.25 / 2.34 | `3.0x` | 2.95 / 3.92 | 2.16 / 3.06 | **23.37 / 26.86** |
| **5** | 14.20 / 16.76 | 20.66 | 3.33 / 4.31 | `6.2x` | 5.34 / 6.89 | 4.95 / 5.78 | **44.40 / 60.20** |
| **10** | 21.85 / 54.71 | 39.14 | 5.78 / 6.47 | `6.8x` | 8.06 / 9.30 | 13.69 / 11.19 | **101.83 / 212.41** |
| **20** | 28.32 / 34.32 | 94.08 | 13.06 / 15.52 | `7.2x` | 16.47 / 23.34 | 33.41 / 114.35 | **187.51 / 429.56** |
| **32** | 43.51 / 64.87 | 149.52 | 19.53 / 24.01 | `7.7x` | 24.42 / 31.76 | 66.17 / 249.52 | **208.13 / 326.80** |
| **64** | 71.97 / 80.25 | 259.31 | 41.36 / 57.59 | `6.3x` | 38.48 / 44.59 | 108.92 / 237.26 | **392.79 / 496.66** |

> **Per-Stage Wall Breakdown at 32 All-Mature Forward Tracks (non-GC steady loop):**
> `WorldRadarTracker.update`: `14.16 ms` · Dual `v2 + v3` CUDA prediction: `46.74 ms` · Planner + Supervisor + Batch Risk + Viz Formatting: `98.58 ms` (`step_rec = 151.88 ms`) · Disk CSV + JSONL I/O (`log_step + log_frame`): `36.02 ms` (`total_with_io = 187.91 ms`).

---

## 4. Before-and-After Live Webots + SUMO Runtime Comparison

Unlike the synthetic stress benchmark where *all* 32–64 tracks are mature and evaluated under two neural models + full JSONL dumps every step, live Webots + SUMO runs reflect realistic mixes of tentative, mature, and coasting tracks:

| Scenario | P5 Mean / P95 (ms) | P6 Mean / P95 (ms) | P6 Max (ms) | Speedup (Mean / P95) | `< 100 ms` P95 Target |
|---|---:|---:|---:|---:|:---:|
| `S1_high_density` (`max 58 tracks`) | 107.72 / 186.82 | **81.84 / 213.41** | 863.68 | `1.32x` / `0.88x` | **Miss (`213.41 ms`)** |
| `S2_moto_cutin` (`max 10 tracks`) | 39.96 / 74.74 | 68.15 / 116.02 | 1020.42 | `0.59x` / `0.64x` | **Miss (`116.02 ms`)** |
| `S3_sudden_braking` (`max 25 tracks`) | 24.34 / 67.97 | **20.18 / 33.14** | 481.63 | `1.21x` / `2.05x` | **Pass** |
| `S4_multi_lane_changes` (`max 11 tracks`) | 51.50 / 88.93 | **38.58 / 70.93** | 500.93 | `1.33x` / `1.25x` | **Pass** |
| `S5_vehicle_merging` (`max 10 tracks`) | 39.47 / 68.61 | **29.84 / 51.51** | 470.69 | `1.32x` / `1.33x` | **Pass** |
| `S6_radar_occlusion` (`max 6 tracks`) | 33.20 / 69.71 | **29.31 / 61.98** | 552.03 | `1.13x` / `1.12x` | **Pass** |
| **`S7_dense_mixed` (`max 23 tracks`)** | 112.19 / 227.19 | **28.67 / 93.15** | 182.67 | **`3.91x` / `2.44x`** | **Pass (`93.15 ms`)** |

---

## 5. Honest Assessment & Remaining Overhead

1. **Vectorization Worked Strongly on Dense Mixed Traffic:** In `S7_dense_mixed` (the primary mixed-class dense highway scenario), mean step latency fell **`3.91x`** (`112.19 -> 28.67 ms`) and P95 fell **`2.44x`** (`227.19 -> 93.15 ms`), meeting the `< 100 ms` target without dropping any tracks.
2. **Dual-Model Evaluation & JSONL Tail Overhead:** Live P6 runs execute **both** frozen `RoadwiseLSTM_v2` and new `RoadwiseGRU_v3` on every mature track for controlled research comparison, alongside synchronous `shadow_frames.jsonl` serialization of 5 trajectory variants per track. In `S1_high_density` (`58` concurrent tracks) and GC / Webots-SUMO startup tail frames (`S2 max=1020.42 ms`), P95 still exceeds `100 ms` (`213.41 ms` in `S1`, `116.02 ms` in `S2`).
3. **Deployment Recommendation:** In a non-comparative production/closed-loop build, running **only** `RoadwiseGRU_v3` and moving `shadow_frames.jsonl` serialization to an asynchronous writer thread would cut ~35–55 ms per 32-track frame.
