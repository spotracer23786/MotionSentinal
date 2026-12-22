# ROADWISE Final Demonstration & Recording Guide

This guide covers exact commands to launch live Webots + SUMO demonstrations, launch the Bird's-Eye Visualizer, and reproduce the `1920 x 1080 @ 30 FPS` H.264 portfolio video clips and keyframes.

> **Important Scope Distinction:** Scene A (`roadwise_dense_high.wbt`) is strictly **SHADOW MODE — OBSERVATION AND EVALUATION ONLY** (baseline Webots controller drives actuators). Scenes B & C (`roadwise_p7_stage_d_brake.wbt`, `roadwise_p7_stage_e_mixed.wbt`) run verified **CLOSED-LOOP** lane-keeping and adaptive lead-following control (`roadwise_traffic_cl_controller.py`), with overtaking disabled (`allow_lane_changes=False`).

---

## 1. Exact Worlds, Controllers & Telemetry Logs

| Demo Scene | Webots World | Controller | Operational Mode | Verified Reference Log |
|---|---|---|---|---|
| **A. High-Density Shadow** | `simulation/webots/worlds/roadwise_dense_high.wbt` | `roadwise_controller` | **Shadow-Mode Only** | `experiments/shadow_20261221_111837` |
| **B. Sudden Braking** | `simulation/webots/worlds/roadwise_p7_stage_d_brake.wbt` | `roadwise_traffic_cl_controller` | **Closed-Loop** ACC Braking | `experiments/p7t_d2_sudden_brake_20261222_104431` |
| **C. Mixed Traffic** | `simulation/webots/worlds/roadwise_p7_stage_e_mixed.wbt` | `roadwise_traffic_cl_controller` | **Closed-Loop** Following (Car/Truck/Moto/Bus) | `experiments/p7t_e1_mixed_20261222_104247` |
| **D. Prediction & Safety Viz** | Uses `visualization/app.py` | Visualizer (`1920x1080`) | Live-tail or deterministic replay | `--resolution 1080p` |

---

## 2. One-Command Scene Launch (Live Webots + Visualizer or Clean Replay)

Activate or invoke using the project `.venv` Python `3.11.9`:

```powershell
# Replay Scene A (High-Density Shadow), Scene B (Sudden Braking), or Scene C (Mixed Closed-Loop)
.\scripts\launch_demo_scene.ps1 -Scene shadow_high -Mode replay
.\scripts\launch_demo_scene.ps1 -Scene sudden_brake -Mode replay
.\scripts\launch_demo_scene.ps1 -Scene mixed_cl -Mode replay

# Launch Live Webots GUI + concurrent Live-Tail Visualizer (close Scene Tree / Console for clean capture)
.\scripts\launch_demo_scene.ps1 -Scene shadow_high -Mode live
.\scripts\launch_demo_scene.ps1 -Scene sudden_brake -Mode live
.\scripts\launch_demo_scene.ps1 -Scene mixed_cl -Mode live
```

Manual `1920x1080` single-frame snapshot export:

```powershell
..\.venv\Scripts\python.exe -m visualization.app --log-dir experiments\p7t_e1_mixed_20261222_104247 --step 94 --resolution 1080p --headless-screenshot assets\final_demo\keyframes\custom_e1.png
```

---

## 3. Reproducible 1920x1080 @ 30 FPS Clip & Keyframe Generation

To re-render all four synchronized `1920 x 1080 @ 30 FPS` H.264 `.mp4` clips and PNG keyframes under `assets/final_demo/clips/` and `assets/final_demo/keyframes/` directly from recorded simulation telemetry:

```powershell
..\.venv\Scripts\python.exe evaluation/render_final_demo_clips.py
```

Generated artifacts (`assets/final_demo/demo_clips_manifest.json`):
- `assets/final_demo/clips/clip_a_high_density_shadow_1080p.mp4` (`10.0 s`, `t=8.0..18.0 s`)
- `assets/final_demo/clips/clip_d_prediction_uncertainty_1080p.mp4` (`10.0 s`, `t=11.0..21.0 s`, zoomed prediction & uncertainty focus)
- `assets/final_demo/clips/clip_b_sudden_braking_1080p.mp4` (`13.0 s`, `t=7.0..20.0 s`)
- `assets/final_demo/clips/clip_c_mixed_closed_loop_1080p.mp4` (`14.0 s`, `t=6.0..20.0 s`)

---

## 4. OBS Studio Recording Checklist (Live Capture)

- **Canvas & Output Resolution:** `1920 x 1080`, `30 FPS` (matched to visualizer `--resolution 1080p` / render output).
- **Encoder:** `Hardware (NVENC) H.264`, `CQP 18` or `CBR 12000 kbps`, `.mp4` output.
- **UI Hygiene:** Minimize terminals (`Window Capture` or clean screen region only); hide Webots Scene Tree (`Ctrl+1`) and Console (`Ctrl+3`); verify exact simulation timestamp `t=` advances monotonically without frozen replay frames; ensure `"SHADOW MODE — OBSERVATION AND EVALUATION ONLY"` banner stays visible on Scene A.

---

## 5. Actual 3D Webots Simulation Footage (`assets/final_demo/webots_footage/`)

Dedicated non-destructive 3D demo worlds combine validated `roadwise_traffic_cl_controller` actuation with [roadwise_demo_director.py](../simulation/webots/controllers/roadwise_demo_director/roadwise_demo_director.py) (`Viewpoint` tracking in Webots R2027a FLU frame + native `movieStartRecording`) while keeping all original P0–P7 `.wbt` worlds untouched.

| 3D Recording World | Camera Preset | Recorded 1080p @ 30 FPS File | Verified Ego Motion & Behavior |
|---|---|---|---|
| `roadwise_demo_mixed_3d.wbt` | Third-person `chase` (`+12.5, +1.8, +3.6`) | `01_webots_mixed_traffic_1080p.mp4` (`17.03 s`) | MKZ (`-120 -> -273.35 m`, `0 -> 10.25 m/s`) behind car, truck, motorcycle, bus; `0` collisions (`14.06 m` min GT clr) |
| `roadwise_demo_following_3d.wbt` | Third-person `chase` | `02_webots_adaptive_following_1080p.mp4` (`22.77 s`) | MKZ (`-120 -> -287.47 m`) closes up, matches lead, halts to `0.0 m/s` behind stopped lead, restarts (`12.49 m` min GT clr) |
| `roadwise_demo_braking_3d.wbt` | Elevated `rear_side` (`+14.0, +7.6, +5.8`) | `03_webots_sudden_braking_1080p.mp4` (`19.13 s`) | Elevated rear-left view showing sudden braking lead + adjacent lane cars (`0` collisions, `9.48 m` min GT clr) |
| `roadwise_demo_wide_3d.wbt` | Wide `wide` (`+21.5, +13.5, +10.5`) | `04_webots_wide_traffic_1080p.mp4` (`17.40 s`) | Wide 4+4-lane highway view with 12 mixed forward & oncoming SUMO vehicles (`0` collisions, `2.12 m` passing clr) |

Reproduce all four `1920 x 1080 @ 30 FPS` Webots 3D recordings cleanly or launch fullscreen in Webots GUI for OBS capture:

```powershell
# Re-generate demo worlds & batch-record all 4 Webots 3D MP4 clips + verification frames
..\.venv\Scripts\python.exe simulation/webots/worlds/scenarios/generate_demo_worlds.py
..\.venv\Scripts\python.exe evaluation/record_webots_3d_demos.py --scene all

# Or launch any 3D Webots world fullscreen at real-time speed for manual OBS recording
.\scripts\launch_demo_scene.ps1 -Scene mixed_3d -Mode webots3d
.\scripts\launch_demo_scene.ps1 -Scene following_3d -Mode webots3d
.\scripts\launch_demo_scene.ps1 -Scene braking_3d -Mode webots3d
.\scripts\launch_demo_scene.ps1 -Scene wide_3d -Mode webots3d
```

### Non-Claimed Capabilities: Autonomous Overtaking Assessment
Autonomous overtaking and multi-lane passing remain **disabled** (`allow_lane_changes=False`) and are **not** simulated or claimed in any clip. Enabling validated closed-loop overtaking would require adding:
1. Long-range rear-quarter & side sensors (`> 50–80 m` rear closing detection rather than current `4 m` side / `10 m` rear short-range distance sensors).
2. Persistent multi-lane object tracking behind Ego's B-pillar (`BlindZoneMonitor` upgrade from `"UNKNOWN"` fallback to verified `CLEAR/OCCUPIED`).
3. Time-to-gap acceptance & target-lane longitudinal/lateral trajectory planning.
4. Independent safety-supervisor lateral veto gating + closed-loop cut-out/abort hysteresis verification across Stage D-class regression scenarios in Webots.

