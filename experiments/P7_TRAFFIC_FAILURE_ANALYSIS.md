# ROADWISE P7 Traffic Closed-Loop Failure & Root-Cause Analysis

All failed or suboptimal intermediate runs observed while building Stages C–E were preserved for transparent root-cause documentation rather than hidden.

---

## 1. Preserved `WorldRadarTracker` Zero-Birth Velocity Lock (`p7t_c1_constant_20261221_214143`)

### Observed Symptom
During the second live run of `C1` (`c1_constant` after wiring `prediction.predictor_v3`), Webots logged:
- `track_continuity = 1.0`, `detection_rate = 1.0`, and radar `world_x` progressed steadily from `-163.06 m` (`t = 0.5 s`) to `-199.48 m` (`t = 5.0 s`, true `-8.09 m/s`).
- Yet reported track `vx` remained frozen at **`-0.041 m/s`** (`lead_speed_mean_mps = 0.041`), inflating 3.0 s `CV ADE` and `GRU_v3 ADE` to **`23.45 m` / `23.79 m`** (`8.0 m/s * 3.0 s`).

### Measured Root Cause
Because `SumoInterface` updates vehicle kinematics every `100 ms` (`10 Hz`) while `WorldRadarTracker` runs at `100 Hz` (`10 ms`), a vehicle spawned on a non-stepped frame initially reports `radial_speed = 0.0`. On step `t = 0.10 s` (`hits = 10 >= 5`), `radial_speed` jumps `0.0 -> 8.0 m/s`, exceeding `max_dv = 1.8 + 18.0 * 0.01 = 1.98 m/s`. Step 4 of `RadarTrack.update()` classified this jump as an implausible spike and discarded Kalman velocity updates indefinitely because `velocity_rejected = True` still incremented `hits`.

### Fix & Verification
Added sustained multi-frame displacement confirmation (`perception/radar_tracker.py`): single-frame velocity/position glitches continue to be rejected immediately (preserving `test_implausible_velocity_spike_is_rejected`), while `>= 5` consecutive rejections spanning `dt >= 0.25 s` where average displacement velocity agrees with Doppler `z_vrad` (`<= 3.5 m/s`) cleanly re-initializes `[vx, vy]`. Re-running `C1` (`p7t_c1_constant_20261221_214431`) recovered true lead speed (`8.064 m/s`) and slashed delayed ADE from `23.79 m -> 1.61 m`.

---

## 2. Preserved Early Stage D Distance & Trigger Timing Defects

- **`p7t_d1_cutin_20261221_214900` (`d1_cutin_early_far`):** With cut-in car speed `11.0 m/s` matching ego's initial `11.0 m/s` cruise limit, the cut-in completed `~60 m` ahead (`min_radar_following_dist_m = 57.67 m`), testing weak response rather than close cut-in interaction. Slowing the cut-in car (`7.8 m/s`) + raising ego cruise (`43.2 km/h = 12.0 m/s`) brought the cut-in into `24.5 m` headway with measured `1.79 s` braking response delay (`p7t_d1_cutin_20261221_215310` & repeat `215708`).
- **`p7t_d3_lane_away_20261221_215049` (`d3_lane_away_early_pre_switch`):** SUMO's aggressive `lcKeepRight="50.0"` evacuated `d3_away_car` out of ego's lane before `t = 5.0 s`, preventing pre-departure following. Adding a slower downstream lead car with speed-gain overtaking triggered in-lane departure cleanly between `t = 5..10 s` (`p7t_d3_lane_away_20261221_215357`).

---

## 3. Initial Missing `predictor_v3` Import & `.wbt` Regex Bug

- **Silent `predictor_v3` Import Fallback (`p7t_c1_constant_20261221_213954`):** `roadwise_traffic_cl_controller.py` initially imported `load_v3_model` from `prediction.adaptive_inference` instead of `prediction.predictor_v3`, causing `gru_v3_count = 0` (`cv_fallback` only). Fixed to `from prediction.predictor_v3` before re-running all final C1–E1 runs (`gru_v3_count = 162–506` per run).
- **WBT String Anchor Truncation (`p7t_c1_constant_20261221_213749`):** `_remove_top_level_block(..., "TrafficCone")` matched line 10 `EXTERNPROTO "...TrafficCone.proto"` instead of top-level nodes `\nTrafficCone {`, stripping `WorldInfo` and `SumoInterface`. Anchoring block deletion to `\n<header> {` restored full `10 ms` physics and SUMO spawning.

---

## 4. Open Technical Limitations

1. **GRU v3 vs CV on Transient Braking & Restart (`C2–C4`, `D2`, `E1`):** On `C1` (`1.610 vs 1.576 m`) and `D4` (`2.043 vs 1.875 m`), 3.0 s `GRU_v3` ADE tracks closely behind CV, while on step-function `C4_restart` (`5.417 vs 4.892 m`) both models incur 3.0 s horizon overshoot across sudden stop/restart transitions without knowledge of upstream traffic-signal / VSS transitions.
2. **Supervisor Interventions During Nominal Runs:** Because `ClosedLoopTrafficController` pre-passes `UNKNOWN` blind-zone status into `choose_action` and uses IDM headway control (`>= 11.9 m` clearance), `supervisor_interventions = 0` during nominal C–E runs; hard supervisor overrides and blind-zone vetoes are triggered and verified in adversarial fault-injection unit tests (`tests/test_p7_traffic_closed_loop.py`) and Stage B (`tests/test_p7_stage_b.py` + live fault runs).
3. **No Unrestricted Autonomous Overtaking:** Short-range `4 m` side and `10 m` rear-side distance sensors remain insufficient to safely clear highway-speed adjacent traffic, restricting Stage C–E control strictly to lane keeping + adaptive following.
4. **Controlled vs Dense Mixed Traffic:** Stage E verified 6 explicit mixed-class actors cleanly (`0` collisions, `1` ID switch); autonomous closed-loop actuation in `675 veh/dir` jammed highway congestion (`S1`/`S7` where `high` P95 reached `119.78 ms` and heavy trucks caused `56%` all-FOV radar occlusion) remains untested and explicitly outside current safety claims.
