# ROADWISE Phase 5 Failure & Limitation Analysis

This document records every execution, scenario, perception, tracking, prediction, planning, and runtime failure observed during Phase 5 (`P5.1`–`P5.3`). Preserved failed/partial runs were never deleted.

---

## 1. Simulation & Infrastructure Execution Failures

1. **OS Pipe Buffer Deadlock at `t = 4.01 s` (Preserved Runs: `shadow_20261221_000927`, `shadow_20261221_001236`, `shadow_20261221_001537`):**
   - **Symptom:** The first execution batch (`high`, `moto_cutin`, `sudden_brake`) launched `webots.exe --stdout --stderr` with Python `stdout=subprocess.PIPE` without draining stdout, hitting a hard deadlock right at `sim_time_s = 3.91–4.01 s` (~`13 s` wall time) until the `180 s` watchdog timed out.
   - **Root Cause:** Accumulated Webots + `SumoSupervisor` + controller stdout output filled the Windows OS pipe buffer (~64 KB), blocking process writes.
   - **Fix & Re-execution:** Redirected Webots stdout/stderr directly to log files (`webots_<name>.log`) in `run_p5_batch.py` and reran all scenarios cleanly to `24.2–25.7 s`.
2. **Initial Wall-Clock Timeout on Dense Traffic (`shadow_20261221_002216`):**
   - **Symptom:** `S1_high_density` reached `17.21 s` simulated time at the initial `180 s` wall-clock cap (`~10.5x` slower than real time due to 200 dynamic Webots vehicle nodes + rendering + physics), failing the `>= 20.0 s` duration gate.
   - **Fix & Re-execution:** Increased dense-world timeout cap to `300 s` without altering simulation parameters (`675 veh/dir` preserved); rerun `shadow_20261221_003527` reached `24.2 s` (`215.4 s` wall).

---

## 2. Scenario-Generation & Telemetry Protocol Failures

1. **SUMO `lcKeepRight="1.0"` Default Lane Escape (Caught Pre-Webots via SUMO CLI Trace):**
   - During initial SUMO trace validation, `p5_lead_brake` (`S3`) exited Ego's lane `0_2` to `0_1` at `t = 5.5 s` before `variableSpeedSign` fired at `t = 7.5 s`, and `p5_slow_truck_1` (`S2`) drifted lanes due to SUMO's default `lcKeepRight`. Resolved in `generate_scenarios.py` by explicitly setting `lcKeepRight="0.0" lcSpeedGain="0.0"` on lane-holding actors.
2. **SUMO Invalid Insertion Headway (`S5` Early Draft & `S6` Conflicting Rerouter):**
   - In early `S5_vehicle_merging`, spacing `18–24 m` at `14.5 m/s` failed SUMO insertion headway checks (fixed cleanly by spacing `166, 196, 228 m`). In early `S6_radar_occlusion`, closing `0_3` at `t=0` rejected background spawns on `0_3` (fixed by closing `0_1, 0_3` only in `[5.5, 10.0]` after spawn).
3. **15-Character `sumo_id` Wire Truncation (`S2`, `S6`):**
   - **Symptom:** `eval_sumo_id` in `shadow_frames.jsonl` showed `p5_blocker_trai`, `p5_occ_trigger_`, and `p5_slow_truck_l` instead of full 18–20 character SUMO IDs, initially reporting `missing_key_actors` in the evaluator.
   - **Root Cause:** The C/Python SUMO metadata packet struct allocates a 16-byte fixed `char[16]` string (`15` characters + NUL).
   - **Mitigation:** `evaluation/evaluate_p5_scenarios.py` now matches `wire_sids = {sid, sid[:15]}` for attribution without touching frozen C bridge headers; future SUMO actor IDs should stay `<= 15` chars.
4. **`S4_multi_lane_changes` Missing Key Actor (`p5_car_left_2`):**
   - **Failed Gate:** `missing_key_actors=['p5_car_left_2']` (`in_fov_steps = 0`).
   - **Root Cause:** `p5_car_left_2` spawned at `departPos=275.0 m` (`X = -272.6 m`) cruising at `20.5 m/s` ahead of `p5_slow_bus_2`; while Ego accelerated from standstill (`0 -> 22.2 m/s`), the car stayed slightly outside Webots' `100 m` forward radar range. All 5 other key actors (`p5_slow_bus_1`, `p5_car_left_1`, `p5_slow_truck_1`, `p5_car_right_1`, `p5_slow_bus_2`) entered FOV and were detected (`0.50–0.987`).

---

## 3. Sensor Limitations

- **Physical Ray-Casting Occlusion vs Detection Rate (`S1, S3, S7` Failed Gates):**
  - Webots `Radar` ray-casts against 3D vehicle bounding geometry within `1.5–100 m`, `±0.70 rad`.
  - In `S1_high_density` (`det_rate = 0.3956 < 0.60`), `S7_dense_mixed` (`det_rate = 0.3799 < 0.60`), and `S3_sudden_braking` (`det_rate = 0.3563 < 0.65`), near vehicles (`p5_lead_brake` in `S3`, multi-lane platoons/trucks/trailers in `S1`/`S7`) physically cast radar shadows over further vehicles on both `edge="0"` and opposite carriageway `edge="1"`, suppressing overall FOV detection rate even when lead targets are detected cleanly (`0.825–1.000`).
- **False Missed Detections in Dense Platoons (`S1`: `2,594`, `S7`: `3,413`):** The evaluator denominator counts every SUMO vehicle inside the 100 m geometric FOV regardless of geometric line-of-sight occlusion behind closer vehicles.

---

## 4. Tracking Failures

- **ID Switching & Fragmentation (`S1`: `241` switches / `167` fragments; `S7`: `126` switches / `96` fragments):**
  - Fast oncoming traffic (`~44 m/s` relative speed on `edge="1"`) combined with transient occlusion gaps exceeding the `1.2 s` coasting window causes expired tracks to spawn fresh IDs on reappearance (e.g., in `S6`, `p5_occluded_car` underwent a `3.7 s` occlusion > `1.2 s` coasting TTL, producing `7` ID switches across reacquisition).
- **Duplicate / Transient Track Spikes:** Brief coasting divergence (`p5_lead_brake` in `S3` showed transient `vx = +4.8 m/s` ghost fragment at `t = 4.91 s`; `S1` reached the `64`-track limit and logged `183` false track IDs).

---

## 5. Prediction Failures

- **Argoverse 2-to-Webots Domain Shift:**
  - Pooled over `1,445` completed 3.0 s forecasts, raw `RoadwiseLSTM` (`ADE 2.503 m / FDE 4.749 m`) and `Adaptive` (`1.978 / 3.538 m`) underperformed `CV` (`1.774 / 3.078 m`).
  - Cause: Argoverse 2 training samples include urban turns/stops with clean ground-truth tracking, whereas Webots highway cruising is piecewise linear (`564` `stable` samples: `CV 1.282 m` vs `LSTM 2.010 m`) plus radar velocity jitter into the 50-step LSTM buffer (`3.0 s` pooled horizon error rises to `4.699 m` vs CV `3.976 m`).
  - Conversely, when deceleration breaks linear assumptions (`S3_sudden_braking`), raw LSTM (`3.923 / 9.381 m`) and Adaptive (`4.058 / 10.541 m`) outperform CV (`4.183 / 11.089 m`).

---

## 6. Planning & Supervision Failures

- **Unfiltered Oncoming Carriageway Risk & Pre-Trigger False Alarms (`3–9` steps/scenario):**
  - Notice `Y < 0` on `edge="1"` carries oncoming `25–30 m/s` traffic separated by a highway median. Because `multi_hypothesis` + `risk_aware_planner` evaluate lateral maneuvers (`turn_left`/`turn_right`) without filtering vehicles across a physical median barrier (`Y < 1.25 m` or opposite carriageway direction), oncoming vehicles saturate `expected_risk` (`0.375–0.669` mean) and trigger `brake` proposals on `64–91%` of steps—even before scripted triggers fire (`risk_detection_delay_s = -1.4..-1.5 s`, `false_alarms_before_trigger = 3..9`).
- **Baseline Near-Misses (`min_ttc_s = 0.0 s`):** Because the legacy Webots driver remains in control in shadow mode, it repeatedly closed to `< 2.7 m` center separation (`0.0 m` OBB clearance) during cut-ins, merges, and sudden braking.

---

## 7. Runtime Limitations (`RTX 3050 4 GB` + `16 GB RAM`)

- **P95 Latency Gate Failures (`S1`: `186.82 ms`, `S7`: `227.19 ms > 100 ms`):**
  - Although PyTorch GPU batched inference stays fast (`6.37–14.49 ms` mean; `< 25 MB` peak VRAM), the unvectorized Python OBB collision-clearance & risk-evaluation loop scales linearly/superlinearly with concurrent track count (`14.7–19.6` mean active tracks, peak `64`), driving total step latency above `100 ms` (`max = 2,049.03 ms` in `S7` on first CUDA JIT frame). Vectorizing OBB/risk evaluation onto NumPy/PyTorch is required before dense-traffic closed-loop control at `>= 10 Hz`.
