# ROADWISE P7 Failure & Limitation Analysis

This document records actual encountered failures, diagnostic defects uncovered and preserved during Phase 7 testing, and unresolved research limitations without omitting negative findings.

---

## 1. Preserved Stage B Diagnostic Failure (`p7b_15kmh_20261221_120141`)

During the initial `15.0 km/h` empty-highway Stage B run (`experiments/p7b_15kmh_20261221_120141`), the vehicle completed `0–13.0 s` cleanly (`cruise1_mean_kmh = 14.950 km/h`), passed standstill fault injections, and then suffered an uncommanded lateral swerve during `safe_restart_cruise_2` (`14.93–17.50 s`, `y` excursion `[5.1710, 8.5808]` m, max steering `0.2363 rad`, `cruise2_mean_kmh = 11.741 km/h`, `MAE = 3.259 km/h`).

### Measured Root Cause
1. **100 Hz GPS Lever-Arm `yaw_rate` Derivative Spike in `EgoStateEstimator` (`perception/ego_estimator.py`):**  
   When the vehicle launched from standstill at `t = 14.92–14.93 s`, chassis un-pitching over the `5.03 m` front-bumper GPS offset shifted measured heading from initial `3.14159 rad` to `3.11522 rad` (`-0.0264 rad`) inside a single `0.01 s` physics step (`dt = 0.01`). Computing `yaw_rate = (self._heading - prev_heading) / dt` produced `-2.64 rad/s`, injecting `rot_vy_b = -13.26 m/s` artificial rotational velocity compensation and spiking reported `ego_speed_kmh` from `1.20` to `23.73 km/h` (`+6.6 m/s` lateral `vy` error).
2. **Spurious Lateral Planner Selection (`move_right` -> `move_left`):**  
   Driven by the corrupted `+6.6 m/s` `vy` estimate, `choose_action()` predicted straight actions would exit `[1.25, 12.5]` road bounds and selected `move_right`, which `LaneChangeHysteresis` held for `0.80 s` while `ClosedLoopSafetyController` shifted target lane Y even though `traffic_states` was completely empty.

### Fix & Verification
- Zeroed `yaw_rate` on `initial -> gps` heading initialization snaps and bounded physical `yaw_rate` in `[-1.5, 1.5] rad/s` (`perception/ego_estimator.py`).
- Guarded empty-traffic Stage B lane-keeping (`if traffic_states:` before offsetting `target_lane_y` in `control/closed_loop.py`).
- **Post-fix `15.0 km/h` re-run (`p7b_15kmh_20261221_120427`):** `cruise1 = 14.9506 km/h`, `cruise2 = 14.9081 km/h` (`MAE = 0.0919 km/h`), `y = 6.8750 m` dead-center across all 2,430 steps (`all_in_road_bounds = True`).

---

## 2. Restart Launch Transient in `04_speed_tracking_5_10_15.png`

Even after fixing `EgoStateEstimator`'s `initial` snap, `p7b_5kmh_20261221_115816`, `p7b_10kmh_20261221_120001`, `p7b_10kmh_repeat_20261221_120532`, and `p7b_15kmh_20261221_120427` show a brief `1–2 step` reported `ego_speed_kmh` spike right at brake release (`t ~ 14.95 s`, visible on the speed plot) from suspension bounce / `0.04 s` GPS window finite-difference noise when Webots transitions from full `1.0` brake release to acceleration. Steady cruise settled cleanly within `< 0.10 km/h` (`MAE <= 0.092 km/h`).

---

## 3. Unresolved Stage A Multi-Vehicle Shadow Limitations

1. **High-Density P95 Latency (`high`):**  
   In Stage A `high` (`shadow_20261221_111837`), adding conformal hypothesis construction + `GRU_v3` across dense tracks pushed `mean_latency_ms = 78.53 ms`, `p95_latency_ms = 119.78 ms` (exceeding the `100 ms` soft real-time budget), whereas the remaining 6 scenarios stayed below `90 ms` P95 (`45.45–88.99 ms`).
2. **Dense Radar Occlusion & ID Switches (`high`, `dense_mixed`):**  
   Single front-radar geometry behind large trucks/buses limits all-FOV detection rate to `43.61%` (`143` ID switches) in `high` and `43.96%` (`87` ID switches) in `dense_mixed`.
3. **One Phantom Diverging Ghost Track (`lane_changes` at `t = 13.81 s`):**  
   `missed_hazard_steps = 1` fired from an unmatched coasting phantom (`track_id = 33`, `sumo_id = None`, `(-364.71, 6.64)` behind ego `-370.90`, `vx = +22.03 m/s` diverging away, `ttc = None`, `min_future_dist = 5.55 m`); zero real closing threats (`missed_closing_hazard_steps = 0`) occurred across all 7 runs.
4. **No Multi-Vehicle Closed-Loop Validation (Stages C–E Deferred):**  
   All moving-traffic scenarios remain shadow-mode only. Transitioning to moving-traffic closed-loop requires rear/side long-range sensors (not just 4–10 m Webots distance sensors) and keeping high-density P95 latency strictly `< 100 ms`.
