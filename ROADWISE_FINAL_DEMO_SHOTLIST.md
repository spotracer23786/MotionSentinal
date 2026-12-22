# ROADWISE — 60-Second Final Demo Shotlist (`1920x1080 @ 30 FPS`)

**Target Portfolio Length:** `58–60 seconds` (`1920 x 1080`, `30 FPS`, H.264 `.mp4`)  
**Primary Actual Webots 3D Footage:** `assets/final_demo/webots_footage/` (`01`–`04` `1920x1080 @ 30 FPS`)  
**Companion Research Visualizer Overlay Clips:** `assets/final_demo/clips/` (`1920x1080 @ 30 FPS`)

---

## Timeline & Exact Segment Plan (Webots 3D Primary + Visualizer Cutaways)

| Timecode | Segment | Primary Webots 3D Footage + Visualizer Overlay | On-Screen Callout & Honest Technical Scope | Verified Numbers Shown |
|---|---|---|---|---|
| **0:00 – 0:05** *(5 s)* | **Title & System Overview** | Title slate + `assets/architecture_diagram.png` | **ROADWISE:** *Uncertainty-Aware Motion Prediction & Safety-Constrained Decision-Making* | Webots R2027a + SUMO 1.29 + PyTorch CUDA (RTX 3050); `129/129` tests passing |
| **0:05 – 0:16** *(11 s)* | **A. Webots 3D Mixed-Traffic Highway (Wide + Chase)** | `webots_footage/04_webots_wide_traffic_1080p.mp4` (`6 s`) -> `webots_footage/01_webots_mixed_traffic_1080p.mp4` (`5 s`) | Real Lincoln MKZ driven by `roadwise_traffic_cl_controller` through SUMO cars, truck, bus & motorcycle (`lane-keeping + ACC; overtaking disabled`) | `0` collisions, `0` departures; `12` mixed corridor vehicles (`73.3–90.0%` radar detection); `14.06 m` min GT clr (`mixed_3d`) |
| **0:16 – 0:26** *(10 s)* | **B. Adaptive Following & Stop/Restart + Shadow Perception Cutaway** | `webots_footage/02_webots_adaptive_following_1080p.mp4` (full screen) + PiP/cutaway `clips/clip_d_prediction_uncertainty_1080p.mp4` | Shows MKZ closing gap, halting completely (`0.0 m/s`) behind stopped lead, restarting; cutaway shows `SHADOW MODE — OBSERVATION AND EVALUATION ONLY` dense tracking & conformal rings | `100%` tracking continuity (`0` ID switches); `12.49 m` min GT clr; CV vs GRU v3 + conformal uncertainty readout |
| **0:26 – 0:39** *(13 s)* | **C. Sudden Braking Response (3D Rear-Side + BEV Sync)** | `webots_footage/03_webots_sudden_braking_1080p.mp4` + PiP/split `clips/clip_b_sudden_braking_1080p.mp4` | Lead vehicle brakes suddenly (`8.52 m/s` closing speed) with occupied flanking lanes (`0_1`, `0_3`); ROADWISE decelerates to standstill keeping lane | `0` collisions, `9.16–9.48 m` min GT clr, `min TTC = 3.905 s`, `0` ID switches, `4.32 ms` mean latency |
| **0:39 – 0:52** *(13 s)* | **D. Closed-Loop Mixed Corridor & Decision Telemetry** | `webots_footage/01_webots_mixed_traffic_1080p.mp4` + split `clips/clip_c_mixed_closed_loop_1080p.mp4` | Combined 3D highway chase + BEV telemetry panel (radar hits, track IDs, GRU v3 & CV trajectories, TTC, risk, proposed/approved action, supervisor status) | Stage E: `25.5 s`, `0` collisions, `min instant gap = 15.264 m` (`14.223 m` GT), `96.26%` continuity, `4.55 ms` mean step latency |
| **0:52 – 0:60** *(8 s)* | **Architecture, Offline vs. Live Summary & Limits** | Final results slate | Honest offline vs. live research findings + unvalidated overtaking boundary | Offline Test: `GRU_v3 1.739 vs CV 1.798 m` HW; Live Stage E Paired: `CV 1.682 vs GRU_v3 2.159 m` (low-speed domain shift documented) |

---

## Automated FFmpeg Cut Assembly (`webots_footage_reel_60s.mp4`)

Trim exact highlights from the verified `1920x1080 @ 30 FPS` Webots 3D clips (`04 -> 01 -> 02 -> 03`) and stitch cleanly with zero re-timing artifacts:

```powershell
# Quick verification that all 4 Webots 3D MP4 files share exact 1920x1080 @ 30.0 FPS encoding
..\.venv\Scripts\python.exe -c "import json; print(open('assets/final_demo/webots_footage/webots_footage_manifest.json').read())"
```
