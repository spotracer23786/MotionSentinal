# ROADWISE P7 Live Closed-Loop Demonstration Recording Guide

This guide explains how to record a reproducible 1080p60 technical demonstration of ROADWISE P7 **Stage B** controlled closed-loop execution in Webots R2027a alongside the Stage A shadow-mode multi-vehicle visualizations.

---

## 1. Exact World & Controller Configuration

- **World File (Stage B Empty-Highway Closed Loop):**  
  `simulation/webots/worlds/roadwise_p7_closed_loop_empty.wbt`
- **Vehicle Controller (Pre-assigned to `DEF WEBOTS_VEHICLE0 LincolnMKZ`):**  
  `roadwise_closed_loop_controller` (`simulation/webots/controllers/roadwise_closed_loop_controller/roadwise_closed_loop_controller.py`)
- **Python Environment (`runtime.ini`):**  
  Python 3.11.9 virtual environment (`.venv/Scripts/python.exe`)
- **Important Scope Note:**  
  `roadwise_p7_closed_loop_empty.wbt` is the ONLY world where ROADWISE drives `driver.setCruisingSpeed()`, `driver.setBrakeIntensity()`, and `driver.setSteeringAngle()`. Existing highway traffic worlds (`roadwise_highway.wbt`, `roadwise_dense_highway.wbt`, `roadwise_dense_high.wbt`, `roadwise_p5_*.wbt`) continue using `roadwise_controller` in **shadow mode only**.

---

## 2. Recommended Webots & Recording Settings

- **Webots Mode:** Real-time (`--mode=realtime`, or Webots GUI Play button at `1.0x`) for smooth live video capture.
- **Viewpoint (Pre-configured in `roadwise_p7_closed_loop_empty.wbt`):**
  - `position: -108.5 10.2 5.4` (elevated chase angle behind spawn `X = -120, Y = 6.875`)
  - `follow: "vehicle"`, `followSmoothness: 0.08`
- **Target Video Resolution & Frame Rate:** `1920 x 1080` at `60 fps` (or `30 fps` MP4 via Webots built-in *File -> Make Movie* or OBS Studio).
- **Environment Variable for Speed Progression:**
  - `ROADWISE_P7B_TARGET_KMH=15.0` (or `5.0` / `10.0`)
  - `ROADWISE_P7B_TAG=15kmh`
  - `ROADWISE_P7B_DURATION_S=24.2`

---

## 3. Launch Commands (Windows PowerShell)

```powershell
# Activate project Python 3.11.9 venv from ROADWISE_M1 repository root
..\.venv\Scripts\Activate.ps1

# Optional: set closed-loop demo speed (5.0, 10.0, or 15.0 km/h)
$env:ROADWISE_P7B_TARGET_KMH = "15.0"
$env:ROADWISE_P7B_TAG = "15kmh_demo"
$env:ROADWISE_P7B_DURATION_S = "24.2"

# Launch Webots GUI in real-time mode for screen recording or File -> Make Movie
& "C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe" simulation/webots/worlds/roadwise_p7_closed_loop_empty.wbt
```

To replay any recorded `.jsonl` experiment in the ROADWISE BEV GUI after running:

```powershell
python -m visualization.app --log-dir experiments/<run_dir> --replay
```

---

## 4. Recommended Demonstration Sequence (24 s Live + Overlays)

1. **System Overview (0:00–0:40):** Show `assets/p7/01_architecture_diagram.png`, highlighting Stage A shadow mode vs Stage B empty-highway actuator isolation.
2. **Webots Highway Environment (0:40–1:10):** Show `roadwise_p7_closed_loop_empty.wbt` paused at spawn (`X = -120.0, Y = 6.875, heading = pi`).
3. **Ego Vehicle Startup (`0.0–1.5 s`):** Press Play in Webots; show stationary hold (`0.028 km/h` max).
4. **Controlled Acceleration (`1.5–5.5 s`):** Vehicle smoothly ramps speed under `CommandSafetyLimiter` accel & jerk bounds.
5. **Constant-Speed Operation (`5.5–9.5 s`):** Show steady cruise at `15 km/h` (`14.95 km/h` actual) dead-center at `Y = 6.875 m`.
6. **Trajectory & Uncertainty Evidence:** Overlay or transition to `assets/p7/08_conformal_calibration_p7.png` and replay a Stage A multi-vehicle shadow scenario (`python -m visualization.app --log-dir experiments/shadow_20261221_113249 --replay`).
7. **Controlled Deceleration (`9.5–13.0 s`):** Target returns to `0.0 km/h`; smooth controlled braking to complete standstill.
8. **Safety Faults, Watchdog & Emergency-Stop (`13.0–24.2 s`):** Narrate live rejections (`NONFINITE_COMMAND`, `STALE_COMMAND`, `SENSOR_TIMEOUT`, `WATCHDOG_PLANNER_TIMEOUT`), safe restart (`14.7–20.0 s`), and live moving E-stop latch (`20.0–24.2 s`) using `assets/p7/07_watchdog_and_estop_timeline.png`.
9. **Final Performance Metrics:** Display `assets/p7/04_speed_tracking_5_10_15.png` and summarize offline + Stage A + Stage B tables.

---

## 5. Exporting Video cleanly in Webots

- In Webots toolbar: **File -> Make Movie...** -> set Resolution `1920x1080`, Quality `100%`, Acceleration `1x` -> save as `roadwise_p7_stage_b_15kmh.mp4`.
- Alternatively, run headless logging first and replay the recorded `closed_loop_steps.csv` / `shadow_frames.jsonl` alongside matplotlib plots from `evaluation/generate_p7_visuals.py` without editing or falsifying logged trajectories.
