# ROADWISE P6.6 Closed-Loop Safety Readiness Audit & P7 Entry Plan

**Audit Status:** **SHADOW MODE ONLY** (`roadwise_controller.py` retains Webots baseline distance sensors + GPS PID on all actuators).  
**P7 Recommendation:** **CONDITIONALLY READY FOR CONTROLLED STAGE A–B ONLY**; **NOT YET READY** for dense open-traffic Stage E autonomous actuation until the four actuator/perception safety gates listed in Section 3 are implemented.

---

## 1. Subsystem Safety Readiness Matrix (Audited Directly in Source & P6.6 Logs)

| Subsystem | Readiness | Evidence Observed | Gaps Blocking Full Closed-Loop Autonomy |
|---|---|---|---|
| **Ego-State Estimation** (`perception/ego_estimator.py`) | **Ready** | 0 invalid ego steps across all 21 P5/P6/P6.6 live runs; exact `km/h -> m/s`, `5.03 m` GPS lever-arm & angular-rate compensation; rejects `NaN`/non-monotonic timestamps. | Currently derives heading from 50 ms GPS velocity when moving; direct Webots IMU yaw (`imu_yaw`) should be wired to handle rapid skids/low-speed steering cleanly. |
| **Vehicle Tracking** (`perception/radar_tracker.py`) | **Conditioned** | P6.6 cut ID switches `472 -> 316` (`-33.1%`), fragments `354 -> 236` (`-33.3%`), suppressed 93 duplicate ghosts, no velocity corruption (`952` spikes rejected), bridged `3.7 s` occlusion better (`2` IDs vs `4`). | Single front radar misses ~42–53% of same-dir traffic under heavy-vehicle occlusion and has **zero lateral/rear blind-spot coverage** for lane-change safety. |
| **Motion Prediction** (`prediction/predictor_v3.py`) | **Conditioned** | `GRU_v3` & `Adaptive_v3` beat CV & `LSTM_v2` on `1,743` live forecasts (`1.817 m` vs `1.916 m` CV) across all 5 classes (`0` NaNs, `0` non-positive covariances). | Operational planner & supervisor currently use 5-hyp constant accel / CV only (`GRU_v3` trajectories & `sigma` are not yet consumed in safety horizon); `S3` braking needs more training shock diversity. |
| **Uncertainty Estimation** (`prediction/uncertainty_calibration.py`) | **Partial** | Empirical `PICP 90% = 90.57%` (`S1`) and `89.86%` (`S7`), `ECE = 0.0838`. | Under-covers in `S3_sudden_braking` (`38.3%`), coasting (`81.1%`), and zero live rank correlation (`rho = -0.015`); requires Kalman-covariance conformal inflation before safety gating. |
| **Collision Risk & Carriageway Filter** (`safety/integrated_risk.py`, `safety/road_geometry.py`) | **Ready (Shadow)** | `0` opposite-carriageway risk leaks across all 7 P6.6 runs; **`0` missed same-direction hazard steps** across `746` hazard frames (`TTC <= 2.5 s` or `clr <= 2.0 m`). | Conservative `3–6` pre-trigger alerts occur when Ego rapidly closes on steady adjacent-lane trucks (`safe_distance` without lateral lane-corridor weighting). |
| **Trajectory Planner** (`planning/risk_aware_planner.py`) | **Partial** | Vectorized 5-action OBB evaluation + road-bound checks (`1.25–12.5 m`) prevent off-road/pedestrian recommendations; always falls back to `"brake"` on invalid inputs or zero safe actions. | Emits discrete action tokens (`accelerate`, `maintain`, `brake`, `move_left`, `move_right`) only—lacks continuous speed target (`m/s`), jerk limits, hysteresis, and aborted-lane-change recovery. |
| **Independent Safety Supervisor** (`safety/supervisor.py`) | **Ready (Gate)** | Independent CV + OBB + boundary validator; rejects invalid action tokens, negative horizons, or `NaN` states to `"brake"`. | In P6.6 runs, `intervention_count = 0` because vectorized planner already used consistent OBB + geometry rules; independent supervisor diversity relies on conservative CV vs planner's OBB + Noisy-OR risk. |
| **Runtime Determinism** (`P66_LATENCY_ANALYSIS.md`) | **Ready (Live)** | All 7 live scenarios achieved `16.63–70.55 ms` P95 (`< 100 ms` 10 Hz cycle budget), including `S1` (`70.55 ms`) and `S7` (`40.68 ms`). | Under synthetic 32-track 100%-mature dual-model load, rare GC tails reached `169.41 ms`; requires hard deadline watchdog (`<= 150 ms` stale-command failsafe). |
| **Command Validation / E-Stop / Actuator Boundary** | **Missing (Expected for P6.6)** | Baseline Webots controller (`setCruisingSpeed`, `setBrakeIntensity`, `setSteeringAngle`) remains strictly isolated in P6.6 (`shadow_mode` only). | Must build a dedicated **Actuator Arbitration & Emergency-Stop Shim** before any live vehicle motion in Stage B. |
| **Logging & Replay** (`ShadowModeLogger`, `visualization/app.py`) | **Ready** | Non-blocking async JSONL frame log + CSV step/eval logs (`roadwise.shadow_frame.v1`), `250+` frames per scenario, deterministic replay UI cleanly verified. | — |

---

## 2. Live Safety & Responsiveness Results Across Scenarios (`P6.6`)

- **Opposite-Carriageway False Risk:** **`0`** across all 7 scenarios (`4,300+` filtered oncoming observations).
- **Same-Direction Missed Hazards (`min_same_ttc <= 2.5 s` or `min_same_clr <= 2.0 m` with non-braking/low-risk decision):** **`0`** missed hazards across **`746` hazard frames** (`S1: 188`, `S2: 69`, `S3: 117`, `S4: 91`, `S5: 63`, `S6: 64`, `S7: 154`).
- **Pre-Trigger False Alarms (`trigger_t - 1.5 s` guard):** `S1=0`, `S2=3`, `S3=6`, `S4=2`, `S5=3`, `S6=3`, `S7=0`.
- **Detection / Brake Proposal Delays (`risk_detection_delay_s` / `brake_response_delay_s`):** `S2: -1.3 s`, `S3: -1.5 s`, `S4: -1.5 s`, `S5: -0.6 s`, `S6: -1.4 s` (negative values reflect early closing approach on lead heavy vehicles inside `1.5 s` anticipation window).
- **Important Caution:** P6.6 operates in **shadow mode** — physical collisions still occur in `S1, S4, S6, S7` (`min_clearance = 0.0 m`) and close passes in `S2 (1.591 m)`, `S3 (0.599 m)`, `S5 (1.579 m)` because Webots' legacy distance-sensor baseline controls the Lincoln MKZ. Proposed `"brake"` cannot prevent collisions until Stage B+ actuation is connected safely.

---

## 3. Mandatory Safety Mechanisms Required Before Phase 7 Closed-Loop Control

1. **Continuous Actuator Wrapper & Rate/Jerk Limiter:** Map discrete `approved_action` + continuous longitudinal headway to bounded velocity targets, brake ramp rate (`<= 8 m/s^3`), and steering angle rate limit (`<= 0.25 rad/s`).
2. **Rear & Lateral Blind-Zone Veto Gate:** Require Webots side/rear distance sensors (or multi-radar sensors) to clear `> 8 m` side / `> 15 m` rear closing clearance before allowing `move_left` or `move_right` execution.
3. **Action Hysteresis & Lane-Change State Machine:** Prevent `10 Hz` oscillation (`move_left <-> maintain`) using minimum hold/cooldown dwell (`>= 0.8 s`) and safe abort-back-to-origin-lane logic.
4. **Control Watchdog & Automatic E-Stop:** If perception/planner heartbeat stales (`> 200 ms`), `ego_state is None`, `status in {INVALID_EGO, PLANNER_ERROR}`, or `min_ttc < 1.2 s`, engage smooth full braking (`brake = 1.0`) until stopped and disable lane changes.

---

## 4. Staged Phase 7 Closed-Loop Simulation Plan

| Stage | Scope | Entry Criteria | Abort Conditions | Measurable Success Criteria |
|---|---|---|---|---|
| **A. Shadow Decision Parity & Uncertainty Coupling** | Integrate `GRU_v3` + coasting-conformal covariance into operational risk evaluator + blind-zone veto; run alongside baseline in shadow mode. | All P6.6 regression tests passing (`107/107`); Stage A unit tests green. | Any non-finite trajectory, `P95 > 100 ms`, or `missed_hazard > 0`. | Live conformal `PICP 90% >= 88%` even with coasting; `0` missed hazards; zero single-model `P95 > 80 ms`. |
| **B. Empty Controlled Low-Speed World** | Ego only (`<= 10 m/s`), actuator wrapper + watchdog active (`no traffic`). | Stage A complete; steering/accel/E-stop hardware-in-loop unit tests passing. | Off-lane excursion (`y` outside `[1.25, 12.5]`), oscillation `> 0.15 m` RMS, watchdog fault. | `100%` lane-keeping within `±0.15 m`, clean E-stop deceleration from `10 m/s -> 0` inside expected stopping curve. |
| **C. Single Scripted Lead Vehicle** | 1–2 controlled cars (`20 -> 10 m/s` deceleration, steady following). | Stage B zero excursions across 3 deterministic runs. | `min_ttc < 1.5 s` without full brake active, `min_clearance < 2.0 m`. | Zero collisions over 60 s; steady headway maintained without phantom braking (`0` false E-stops). |
| **D. Controlled Cut-In & Sudden Braking** | Re-run closed-loop `S2_moto_cutin`, `S3_sudden_brake`, `S6_occlusion` **with ego actuators enabled**. | Stage C zero collisions & smooth headway. | Any collision (`min_clearance <= 0.1 m`), lateral spin (`|yaw_rate| > 0.5 rad/s`), or lane departure. | **`0` physical collisions** (eliminating P6/P6.6 baseline crashes in `S3`/`S6`); smooth safe braking / evasive clearance `>= 1.5 m`. |
| **E. Dense Mixed Traffic + Safety Override** | Re-run `S4`, `S5`, `S7_dense_mixed`, `S1_high_density` closed-loop with rear/side blind-spot sensors enabled. | Stage D `100%` collision-free across `S2, S3, S6`. | Any collision, unsafe lane cut-in override failure, or pipeline deadline miss `> 150 ms`. | Collision-free runs across 30 s dense mixed highway traffic with supervisor logs documenting safe interventions & `P95 < 100 ms`. |
