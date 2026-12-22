# ROADWISE Demonstration & Reproduction Runbook

This runbook provides exact, verified commands to set up, test, launch simulations, stream live bird's-eye visualization, replay experiments, and record a 5–7 minute technical demonstration of ROADWISE.

> **Scope Note:** All Webots + SUMO executions keep ROADWISE in **shadow mode** (`roadwise_controller.py`). Baseline distance sensors and GPS PID retain exclusive actuator control (`setCruisingSpeed()`, `setBrakeIntensity()`, `setSteeringAngle()`).

---

## 1. Hardware & Software Prerequisites

| Component | Verified Version / Hardware |
|---|---|
| Operating System | Windows 11 (`win32`) |
| GPU / RAM | NVIDIA RTX 3050 Laptop GPU (4 GB VRAM), 16 GB RAM |
| Python Virtual Environment | Python `3.11.9` (`../.venv/Scripts/python.exe`) |
| Robotics Simulator | Webots `R2027a` (`C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe`) |
| Traffic Simulator | SUMO `1.29.0` (`C:\Program Files\SUMO`) |

---

## 2. Python Virtual Environment Activation

From the repository root (`ROADWISE_M1`):

```powershell
# PowerShell activation (recommended)
..\.venv\Scripts\Activate.ps1

# Verify Python 3.11.9 and CUDA availability
..\.venv\Scripts\python.exe -c "import sys, torch; print(sys.version); print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

---

## 3. Dependency Installation

If setting up a fresh Python 3.11 virtual environment:

```powershell
python -m venv ..\.venv
..\.venv\Scripts\python.exe -m pip install --upgrade pip
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
# For NVIDIA CUDA 12.8 PyTorch support (matching verified setup):
# ..\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

---

## 4. Dataset & Checkpoint Requirements

- **Model Checkpoints (Required for ML inference & tests):** `checkpoints/roadwise_lstm_v2.pth` (`0.80 MB`, frozen P2–P5 baseline) and `checkpoints/roadwise_v3_highway.pth` (`RoadwiseGRU_v3` + `checkpoints/roadwise_v3_meta.json`, P6).
- **Processed Datasets:** `datasets/processed/roadwise_dataset_v2.npz` (`1.74 MB`; 1,400 train / 300 val / 300 test Argoverse 2) and `datasets/processed/roadwise_highway_v3.npz` (2,880 disjoint synthetic SUMO highway sequences across seeds `1001..1012`).
- **Raw Argoverse 2 (~47 GB):** Kept outside Git (`datasets/raw/`) and **only** required if re-running `training/preprocess.py`. Not needed for Webots simulation, replay, or inference tests.

---

## 5. SUMO & Webots Setup (Plus C Radar Bridge Build)

1. Ensure SUMO is installed and `SUMO_HOME` points to `C:\Program Files\SUMO`.
2. Ensure Webots `R2027a` points to your Python 3.11.9 venv in `simulation/webots/controllers/roadwise_controller/runtime.ini` (update `COMMAND = <path-to-your-.venv>/Scripts/python.exe` on a fresh clone).
3. Rebuild the C 64-target radar + `RWM2` metadata emitter bridge (`radar_target_tracker.exe`) if `radar_target_tracker.c` is modified:

```powershell
$env:WEBOTS_HOME = 'C:\Program Files\Webots'
$env:PATH = 'C:\Program Files\Webots\msys64\ucrt64\bin;C:\Program Files\Webots\msys64\usr\bin;' + $env:PATH
& 'C:\Program Files\Webots\msys64\usr\bin\make.exe' -C simulation/webots/controllers/radar_target_tracker release
```

4. Pre-launch SUMO route spawn validation (ensures zero overlap with ego spawn `X=-120, Y=6.875`):

```powershell
..\.venv\Scripts\python.exe -c "from pathlib import Path; from simulation.webots.worlds.scenarios.generate_scenarios import validate_world_sumo_spawns; print(validate_world_sumo_spawns(Path('simulation/webots/worlds/roadwise_dense_low.wbt'))); print(validate_world_sumo_spawns(Path('simulation/webots/worlds/roadwise_dense_medium.wbt')))"
```

---

## 6. Low-Density Simulation Launch

```powershell
& "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe" --mode=fast --batch simulation\webots\worlds\roadwise_dense_low.wbt
```

*Note:* Keep GUI rendering enabled (omit `--no-rendering`) because Webots' `SumoSupervisor` queries the camera `Viewpoint.position` to stream vehicles around Ego.

---

## 7. Medium-Density Simulation Launch

```powershell
& "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe" --mode=fast --batch simulation\webots\worlds\roadwise_dense_medium.wbt
```

Logs are written automatically under a new timestamped folder `experiments/shadow_YYYYMMDD_HHMMSS/` (`shadow_steps.csv`, `delayed_eval.csv`, `shadow_frames.jsonl`). Let the simulation run for at least `15–25 s` simulated time so mature `5.0 s` track histories and `+3.0 s` delayed forecast evaluations complete.

---

## 8. Live Visualization Launch (Concurrent with Webots + SUMO)

1. Start Terminal 1 with Webots + SUMO (Section 6 or 7).
2. Start Terminal 2 with Live-Tail Visualization:

```powershell
..\.venv\Scripts\python.exe -m visualization.app --live
```

The visualizer automatically switches to the newest `experiments/shadow_*` directory once `shadow_frames.jsonl` is created and updates in real time (~21 FPS max render rate, polling every 40 ms).

---

## 9. Experiment Replay & Post-Run Analysis

```powershell
# Replay the latest recorded experiment under experiments/ (recommended after running Webots)
..\.venv\Scripts\python.exe -m visualization.app --speed 1.0

# Or target a specific shadow_* run directory, e.g.:
..\.venv\Scripts\python.exe -m visualization.app --log-dir experiments/shadow_20261220_135458 --speed 1.0

# Compute offline summary statistics & stratified CV/LSTM/Adaptive ADE/FDE (defaults to latest run)
..\.venv\Scripts\python.exe evaluation/analyze_shadow_logs.py

# Run 1-to-32 track batched GPU inference benchmark
..\.venv\Scripts\python.exe evaluation/benchmark_batch_inference.py --iterations 30
```

---

## 10. Screenshot Export & 5–7 Minute Demonstration Recording Checklist

### Headless PNG Capture Command

```powershell
# Captures latest recorded experiment under experiments/ (or pass --log-dir experiments/shadow_YYYYMMDD_HHMMSS)
..\.venv\Scripts\python.exe -m visualization.app --step -1 --headless-screenshot assets/demo_capture.png
```

### 5–7 Minute Live Recording Checklist

- **[0:00 – 0:45] Problem & Architecture Overview:** Walk through [assets/architecture_diagram.png](../assets/architecture_diagram.png); highlight shadow-mode safety isolation (baseline controller vs experimental planner/supervisor).
- **[0:45 – 2:00] Automated Verification & Offline Benchmarks:** Run `..\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` (94 passed) and show `evaluation/adaptive_test_summary.json` (Adaptive `1.4027 m` vs CV `1.4548 m` on 300 Argoverse 2 test scenarios) plus `evaluation/benchmark_batch_inference.py` (`6.31 ms` batched CUDA for 32 tracks).
- **[2:00 – 3:45] Replay Inspection (Medium-Density Run):** Open `visualization.app` on the latest medium-density run; point out multi-class footprints (`car`, `motorcycle`, `bus`), radar FOV wedge, risk halos, separate `SUMO:<id>` attribution, and click a mature track to show CV vs Raw LSTM vs Adaptive vs green subsequent observed path (`Obs vs CV` vs `LSTM` vs `Adaptive`).
- **[3:45 – 5:45] Live Concurrent Webots + SUMO + Visualizer:** Start `roadwise_dense_medium.wbt` alongside `visualization.app --live`; verify automatic run pickup, real-time tracks/coasting tags, latency telemetry (`< 100 ms`), and supervisor status banner.
- **[5:45 – 6:30] Scientific Honesty & Limitations:** Show [assets/prediction_comparison.png](../assets/prediction_comparison.png); clearly state the live domain-shift result (`CV` outperforming the frozen Argoverse-2-trained LSTM on straight Webots highways), heuristic uncertainty disclaimer, and next research steps.

---

## 11. Phase 5: High-Density & Difficult-Scenario Reproduction

### Scenario Worlds & Deterministic Seeds

| ID | Scenario | Seed | Webots World | Scripted / Traffic Mechanism | Verified P5 Log |
|---|---|---:|---|---|---|
| `S1` | High-Density Traffic | 42 | `simulation/webots/worlds/roadwise_dense_high.wbt` | 675 veh/dir (~45 veh/km/lane) | `experiments/shadow_20261221_003527` |
| `S2` | Motorcycle Cut-In | 43 | `simulation/webots/worlds/roadwise_p5_moto_cutin.wbt` | Motorcycle overtaking slow truck `0_1 -> 0_2` | `experiments/shadow_20261221_002521` |
| `S3` | Sudden Braking | 44 | `simulation/webots/worlds/roadwise_p5_sudden_brake.wbt` | `variableSpeedSign` `17.0 -> 3.5 m/s` at `t=7.5 s` | `experiments/shadow_20261221_002655` |
| `S4` | Multi-Lane Changes | 45 | `simulation/webots/worlds/roadwise_p5_lane_changes.wbt` | Bidirectional overtaking around buses/trucks | `experiments/shadow_20261221_002928` |
| `S5` | Vehicle Merging | 46 | `simulation/webots/worlds/roadwise_p5_merging.wbt` | `closingLaneReroute` on `0_3` at `t=6.0 s` | `experiments/shadow_20261221_003123` |
| `S6` | Temporary Radar Occlusion | 47 | `simulation/webots/worlds/roadwise_p5_occlusion.wbt` | Car behind trailer `[5.5, 10.0]` (`3.7 s` radar drop) | `experiments/shadow_20261221_003259` |
| `S7` | Dense Mixed Traffic | 48 | `simulation/webots/worlds/roadwise_dense_highway.wbt` | 675 veh/dir (`car/moto/bus/truck/trailer`) | `experiments/shadow_20261221_003928` |

### Regenerate Worlds, Run Individual Scenarios, and Execute P5 Evaluator

```powershell
# Regenerate & validate all 7 P5 scenarios (preserves low/medium/baseline worlds)
..\.venv\Scripts\python.exe simulation/webots/worlds/scenarios/generate_scenarios.py

# Launch any P5 world live in Webots (example: S6 Temporary Radar Occlusion; run >= 24 s sim time)
& "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe" --mode=fast --batch simulation\webots\worlds\roadwise_p5_occlusion.wbt

# Evaluate a single run against its manifest
..\.venv\Scripts\python.exe evaluation/evaluate_p5_scenarios.py --log-dir experiments/shadow_20261221_003259 --manifest simulation/webots/worlds/scenarios/occlusion/scenario_manifest.json

# Evaluate all 7 verified P5 runs and regenerate consolidated JSON/CSV artifacts
..\.venv\Scripts\python.exe evaluation/evaluate_p5_scenarios.py --all

# Regenerate Phase 5 screenshots and comparison charts under assets/p5/
..\.venv\Scripts\python.exe evaluation/generate_p5_visuals.py
```

### Metric Interpretation & Hardware Notes

- **`detection_rate` vs `track_continuity`:** `detection_rate` measures `(total_in_fov_obs - missed_detections) / total_in_fov_obs` (raw radar visibility inside `1.5–100 m`, `±0.70 rad`); `track_continuity` measures `matched_in_fov_obs / total_in_fov_obs` (including Kalman coasting). In dense 45 veh/km/lane runs (`S1`, `S7`), physical ray occlusion drops detection rate to `0.38–0.40`.
- **2D Footprint `min_ttc_s`:** Propagates ego and tracked OBBs under 2D constant velocity (`horizon=10 s`); parallel non-intersecting lanes return `inf`, whereas actual baseline ego close passes (`< 2.7 m` center spacing) yield `0.0 s`.
- **Risk Detection Delay:** `first_qualifying_risk_t - actual_trigger_t` within `[trigger_t - 1.5 s, end]`. Negative delays (`-1.4..-1.5 s`) indicate risk was active prior to the trigger window edge; check `false_alarms_before_trigger` alongside it because unfiltered opposite-carriageway (`edge="1"`) vehicles frequently elevate risk pre-trigger.
- **Hardware Scaling (`RTX 3050 4 GB` / `16 GB RAM`):** Dense worlds (`675 veh/dir`, up to 200 dynamic Webots Solids) execute at ~`8–11x` slower than real time in Webots (`~215–276 s` wall clock per `24 s` simulated time), while shadow step P95 latency rises from `68–89 ms` (`<= 7` mean tracks) to `187–227 ms` (`15–20` mean tracks) due to CPU OBB risk loops (GPU inference itself remains `6.37–14.49 ms`).

---

## 12. Phase 6: Robust Tracking, Vectorization, `RoadwiseGRU_v3`, and Calibration

| Scenario | Verified P6 Log | Det Rate (All / Same-Dir) | P6 P95 Latency (ms) |
|---|---|---:|---:|
| `S1_high_density` | `experiments/shadow_20261221_100351` | `0.3919` / `0.4984` | `213.41` |
| `S2_moto_cutin` | `experiments/shadow_20261221_100802` | `0.7944` / `0.9444` | `116.02` |
| `S3_sudden_braking` | `experiments/shadow_20261221_101032` | `0.4270` / `0.6354` | `33.14` |
| `S4_multi_lane_changes` | `experiments/shadow_20261221_101202` | `0.6077` / `0.7809` | `70.93` |
| `S5_vehicle_merging` | `experiments/shadow_20261221_101449` | `0.6159` / `0.8940` | `51.51` |
| `S6_radar_occlusion` | `experiments/shadow_20261221_101623` | `0.6120` / `0.7560` | `61.98` |
| `S7_dense_mixed` | `experiments/shadow_20261221_101736` | `0.4119` / `0.4668` | **`93.15`** |

### Reproducing Phase 6 Dataset Generation, Training, Benchmarking & Evaluation

```powershell
# 1. Generate disjoint synthetic multi-class highway dataset (seeds 1001..1012)
..\.venv\Scripts\python.exe training/generate_highway_dataset.py

# 2. Train RoadwiseGRU_v3 & fit validation temperature scaling (saves checkpoints/roadwise_v3_highway.pth)
..\.venv\Scripts\python.exe training/train_v3.py

# 3. Evaluate CV / LSTM_v2 / Adaptive_v2 / GRU_v3 / Adaptive_v3 + 2D calibration offline
..\.venv\Scripts\python.exe evaluation/evaluate_p6_prediction.py

# 4. Run 1..64 track vectorized runtime benchmark (saves experiments/p6_runtime_benchmark.json)
..\.venv\Scripts\python.exe evaluation/benchmark_p6_runtime.py

# 5. Evaluate all 7 P6 live runs against immutable P5 baseline (saves experiments/P6_FINAL_RESULTS.json & CSV)
..\.venv\Scripts\python.exe evaluation/evaluate_p6_live.py

# 6. Regenerate all 12 Phase 6 BEV screenshots and comparison charts under assets/p6/
..\.venv\Scripts\python.exe evaluation/generate_p6_visuals.py
```

---

## 13. Phase 6.6: Reliability, Tracking Stability, Latency Reconciliation & P7 Readiness

| Scenario | Verified P6.6 Log | Det Rate (All / Same-Dir) | ID Sw / Frag (`P6->P6.6`) | P6.6 P95 Latency (ms) |
|---|---|---:|---:|---:|
| `S1_high_density` | `experiments/shadow_20261221_103841` | `0.4328` / `0.5800` | `273->166` / `204->119` | **`70.55`** |
| `S2_moto_cutin` | `experiments/shadow_20261221_104120` | `0.7635` / `0.9506` | `10->11` / `7->5` | **`29.88`** |
| `S3_sudden_braking` | `experiments/shadow_20261221_104223` | `0.5227` / `0.8507` | `19->12` / `18->11` | **`16.63`** |
| `S4_multi_lane_changes` | `experiments/shadow_20261221_104335` | `0.6228` / `0.7534` | `20->23` / `15->17` | **`26.26`** |
| `S5_vehicle_merging` | `experiments/shadow_20261221_104505` | `0.6394` / `0.9019` | `13->8` / `10->8` | **`31.50`** |
| `S6_radar_occlusion` | `experiments/shadow_20261221_104613` | `0.5906` / `0.7581` | `5->7` / `3->5` | **`22.24`** |
| `S7_dense_mixed` | `experiments/shadow_20261221_104714` | `0.4090` / `0.4661` | `132->89` / `97->71` | **`40.68`** |

```powershell
# 1. Profile all 13 stages across 1..64 fresh mature tracks (experiments/p66_stage_profile.json)
..\.venv\Scripts\python.exe evaluation/profile_p66_pipeline.py

# 2. Run offline GRU_v3 leakage, normalization, sudden-braking, and horizon calibration audit
..\.venv\Scripts\python.exe evaluation/evaluate_p66_offline.py

# 3. Evaluate all 7 P6.6 live runs vs P5 & P6 baselines (experiments/P66_FINAL_RESULTS.json & CSV)
..\.venv\Scripts\python.exe evaluation/evaluate_p66_live.py

# 4. Generate all 13 P6.6 visual assets under assets/p66/
..\.venv\Scripts\python.exe evaluation/generate_p66_visuals.py
```

---

## 14. Phase 7: Operational Conformal Uncertainty & Empty-Highway Closed-Loop (Stage B)

> **Actuator Boundary Notice:** Only `roadwise_p7_closed_loop_empty.wbt` (`roadwise_closed_loop_controller`) drives Webots ego actuators via ROADWISE (`5–15 km/h` empty highway). All moving-traffic SUMO scenarios remain **shadow mode only** (`roadwise_controller.py`).

```powershell
# 1. Fit & evaluate P7 conformal calibration on untouched Highway + AV2 test splits
..\.venv\Scripts\python.exe training/calibrate_p7_conformal.py
..\.venv\Scripts\python.exe evaluation/evaluate_p7_conformal_test.py

# 2. Evaluate Stage B closed-loop runs & generate 8 P7 charts under assets/p7/
..\.venv\Scripts\python.exe evaluation/evaluate_p7_stage_b.py
..\.venv\Scripts\python.exe evaluation/generate_p7_visuals.py

# 3. Launch live Stage B closed-loop simulation at 15 km/h (see docs/P7_DEMO_RECORDING_GUIDE.md)
$env:ROADWISE_P7B_TARGET_KMH="15.0"
& "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe" simulation\webots\worlds\roadwise_p7_closed_loop_empty.wbt
```

---

## 15. Phase 7 Stages C–E: Traffic Following & Mixed-Traffic Closed-Loop Demo

> **Scope Separation:** Closed-loop following & lane-keeping runs strictly in `roadwise_p7_stage_c/d/e_*.wbt` via `roadwise_traffic_cl_controller`. Unrestricted overtaking remains disabled (rear blind zones remain `UNKNOWN`), and dense `675 veh/dir` worlds continue in shadow mode (`roadwise_controller.py`). Full guide: [docs/ROADWISE_FINAL_DEMO_GUIDE.md](ROADWISE_FINAL_DEMO_GUIDE.md).

```powershell
# 1. Regenerate Stage C-E results (experiments/P7_TRAFFIC_DEMO_RESULTS.json) & visuals (assets/final_demo/)
..\.venv\Scripts\python.exe evaluation/generate_final_demo_artifacts.py

# 2. Launch Stage C4 (Stop/Restart) or Stage E (Mixed Traffic) closed-loop simulation
& "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe" simulation\webots\worlds\roadwise_p7_stage_e_mixed.wbt

# 3. Replay Stage E mixed-traffic run in Bird's-Eye Visualizer
..\.venv\Scripts\python.exe -m visualization.app --log-dir experiments\p7t_e1_mixed_20261221_215547 --replay
```
