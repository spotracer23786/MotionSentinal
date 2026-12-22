# ROADWISE P7 Final Engineering Report
## Operational Decision Integration, Conformal Uncertainty & Stage A–B Closed-Loop Validation

**Research Title:** Uncertainty-Aware Motion Prediction and Safety-Constrained Decision-Making for Autonomous Vehicles in Dense Mixed Traffic  
**Milestone Scope:** Phase 7 **Stage A** (7-Scenario Shadow Operational Pipeline) and **Stage B** (Controlled Empty-Highway Closed-Loop Vehicle Control). **Stages C–E (closed-loop traffic actuation) were intentionally NOT executed**, as their rear/side perception and dense-latency prerequisites remain open.  
**Historical Preservation:** All P0–P6.6 source artifacts, frozen checkpoints (`roadwise_lstm_v2.pth`, `roadwise_v3_highway.pth`), datasets (`roadwise_dataset_v2.npz`, `roadwise_highway_v3.npz`), scenario worlds, and prior logs remain preserved untouched.

---

## 1. Executive Summary

| Gate | Scope | Execution & Outcome | Key Quantitative Summary |
|---|---|---|---|
| **Offline Conformal Calibration** | Untouched Highway v3 (`n=480`) & AV2 (`n=300`) Test Splits | **PASS** (`evaluation/evaluate_p7_conformal_test.py`) | Final-step 95% PICP lifted `90.21% -> 95.21%` (Highway) & `93.00% -> 94.67%` (AV2) via validation-fitted params (`n=780`) |
| **P7 Stage A (Shadow Mode)** | All 7 Live Webots + SUMO Scenarios (`roadwise_controller.py`, **baseline control unchanged**) | **PASS** (`stage_a_all_passed = true`) | `76–190` `GRU_v3`-driven steps/run; `0` invalid ego; `0` opp-carriageway risk; `0` non-E-stop invalid cmds; `0` closing missed hazards |
| **P7 Stage B (Closed-Loop Empty Highway)** | Separate `roadwise_closed_loop_controller` on `roadwise_p7_closed_loop_empty.wbt` | **PASS** (`stage_b_all_passed = true`) | `5, 10, 10-repeat, 15 km/h` (24.3 s each): `cruise1 MAE <= 0.049 km/h`, `100%` in bounds `[1.25, 12.5] m`, all 5 fault/E-stop/recovery gates verified |
| **Automated Test Suite** | Python 3.11.9 (`python -m pytest -v -p no:cacheprovider`) | **PASS** | All existing P0–P6.6 tests + new P7 Stage A & Stage B safety/control tests passing |
| **GitHub Release Prep** | License, third-party notices, secret/path/binary scan | **READY (Not Pushed)** | MIT `LICENSE`, `THIRD_PARTY_LICENSES.md`, updated `.gitignore`, cleaned docs/paths, zero secrets |

---

## 2. Explicit Shadow-Mode vs. Closed-Loop Boundary

To uphold strict scientific honesty:
- **Shadow Mode Only (`simulation/webots/controllers/roadwise_controller/roadwise_controller.py`):** Drives all multi-vehicle SUMO scenarios (`low`, `medium`, `high`, `moto_cutin`, `sudden_brake`, `lane_changes`, `merging`, `occlusion`, `dense_mixed`). Baseline Webots distance sensors + GPS PID retain exclusive control of `driver.setCruisingSpeed()`, `driver.setBrakeIntensity()`, and `driver.setSteeringAngle()`.
- **Closed-Loop Actuation (`simulation/webots/controllers/roadwise_closed_loop_controller/roadwise_closed_loop_controller.py` + `control/closed_loop.py`):** Operates **exclusively** inside `roadwise_p7_closed_loop_empty.wbt` (empty straight highway). We explicitly make **no** claim of collision-free autonomous driving in moving mixed traffic.

---

## 3. Detailed Results & Cross-References

- **Stage A Operational Pipeline & Calibration:** [experiments/P7_STAGE_A_RESULTS.md](experiments/P7_STAGE_A_RESULTS.md) · [experiments/p7_conformal_test_eval.json](experiments/p7_conformal_test_eval.json) · [experiments/p7_stage_a_summary.json](experiments/p7_stage_a_summary.json)
- **Stage B Empty-Highway Closed-Loop Progression & Reproducibility:** [experiments/P7_STAGE_B_RESULTS.md](experiments/P7_STAGE_B_RESULTS.md) · [experiments/P7_FINAL_RESULTS.json](experiments/P7_FINAL_RESULTS.json)
- **Safety Gate & Watchdog Matrix:** [experiments/P7_SAFETY_VALIDATION.md](experiments/P7_SAFETY_VALIDATION.md)
- **Encountered Bugs & Open Limitations:** [experiments/P7_FAILURE_ANALYSIS.md](experiments/P7_FAILURE_ANALYSIS.md)
- **Demo Video Recording & Replay Workflow:** [docs/P7_DEMO_RECORDING_GUIDE.md](docs/P7_DEMO_RECORDING_GUIDE.md)
- **Visual Assets (`assets/p7/`):** 8 figures covering Stage A/B architecture (`01`), 15 km/h BEV & E-stop (`02–03`), 5/10/10-repeat/15 km/h tracking (`04–06`), watchdog fault/recovery timeline (`07`), and conformal PICP (`08`).

---

## 4. Remaining Limitations Prior to Future Stages C–E

1. Dense-traffic `high` Stage A P95 latency (`119.78 ms`) slightly exceeds `100 ms` when generating conformal `GRU_v3` multi-hypotheses over dense scenes.
2. Front-radar-only side/rear perception limits safe high-speed lane changes (`distance sensor left/right = 4 m`, `rear = 10 m`), requiring conservative blind-zone vetoes until long-range side/rear sensors are modeled.
3. Dense tracking detection rate (`43.6–44.0%` all-FOV) and ID switches (`87–143`) behind heavy vehicles remain open multi-sensor fusion problems.
4. Brief startup GPS window finite-difference transients at brake-release launch indicate that blending wheel-odometry / IMU yaw-rate into `EgoStateEstimator` would eliminate standstill-breakaway speed spikes.
