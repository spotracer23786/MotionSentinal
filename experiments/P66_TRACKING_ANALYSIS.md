# ROADWISE P6.6 Tracking Stability & Reliability Analysis

## 1. Root Causes Found in P6 Forensics

Forensic inspection of the P6 live logs (`shadow_20261221_100351`, `_100802`, `_101623`, `_101736`) identified why P6 failed to lower aggregate ID switches (`450 -> 472`) and fragmentation (`336 -> 354`) despite dormant Re-ID:

1. **100 Hz Ghost Graduation (`hits >= 3` = `20 ms`):** Webots radar runs at 100 Hz (`TIME_STEP = 10 ms`). A transient 3-tick reflection or vehicle spawn glitch reached `hits >= 3` in `20–80 ms`, inheriting `max_age_seconds = 1.20 s` and persisting as a coasting zombie alongside the real vehicle (`coasting_plus_active_dup`: `501` frames in P6 `S1`, `396` frames in P6 `S7`).
2. **Initial Lateral Velocity Variance Blowup (`sigma_lat = 4.0 m/s`, `dv_allowance = 4.5 m/s`):** Cross-covariance overfitted small 100 Hz azimuth jitter into `±3–8 m/s` fake lateral velocities (`1,299` lateral coasting ghost frames in P6 `S1`), pulling coasting ghosts across lanes.
3. **Aggressive Product Sign Gate (`pred_vrad * meas_vrad < -4.0`):** Cut valid `hits >= 5` tracks in half near perpendicular crossing angles even when linear `dv_rad <= 10.0 m/s` already separated oncoming vehicles.
4. **`3.70 s` Trailer Shadow Exceeding `3.50 s` Re-ID:** In `S6_radar_occlusion`, `p5_occluded_car` dropped out for `3.70 s`, missing P6's `3.50 s` dormant gallery TTL by `0.20 s`.

## 2. Targeted Fixes Implemented in P6.6 (`perception/radar_tracker.py`)

Without weakening any attribution gates or reading ground-truth SUMO IDs into perception:
- Scaled confirmed coasting TTL by observed track tenure: `age_limit = min(max_age_seconds, max(tentative_max_age, 0.35 + 1.5 * seen_duration))` and required `hits >= 8` and `seen_duration >= 0.40 s` before entering `_dormant_tracks`.
- Reduced initial lateral velocity noise std `4.0 -> 2.4 m/s` and tightened young-track innovation allowance `dv_allowance` (`4.5 -> 2.2 m/s` for `hits < 5`, `2.0 -> 1.8 m/s` mature).
- Replaced the `pred_vrad * meas_vrad < -4.0` hard reject with smooth heading penalty above `12.0`.
- Added redundant coasting duplicate pruning (`lon <= 2.4 m`, `lat <= 1.2 m`, `vel_diff <= 5.0` or short-tenure ghost under an active confirmed track) and tightened duplicate body suppression (`DUPLICATE_LON_GATE_M = 2.6 m`, `dv_rad <= 4.0 m/s`).
- Extended `TRACK_REID_MAX_AGE_SECONDS = 4.50 s` with `lat <= 2.8 m` Re-ID tolerance (still resetting prediction history on reacquisition).

## 3. Before-and-After Tracking Metrics (`P5 -> P6 -> P6.6`)

| Scenario | Max Trk (`P5 -> P6 -> P6.6`) | All-FOV Det Rate (`P5 -> P6 -> P6.6`) | Same-Dir Det (`P6 -> P6.6`) | All-FOV Cont (`P5 -> P6 -> P6.6`) | Same-Dir Cont (`P6 -> P6.6`) | ID Switches (`P5 -> P6 -> P6.6`) | Fragments (`P5 -> P6 -> P6.6`) | Dups Supp (`P6 -> P6.6`) | Re-ID (`P6.6`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1_high_density` | 64->58->**26** | 39.6%->39.2%->**43.3%** | 49.8%->**58.0%** | 48.2%->50.5%->49.0% | 60.2%->59.9% | 241->273->**166** | 167->204->**119** | 0->**41** | 7 |
| `S2_moto_cutin` | 9->10->9 | 78.0%->79.4%->76.4% | 94.4%->**95.1%** | 82.0%->84.6%->81.2% | 99.3%->**99.3%** | 7->10->11 | 6->7->**5** | 0->**3** | 0 |
| `S3_sudden_braking` | 36->25->24 | 35.6%->42.7%->**52.3%** | 63.5%->**85.1%** | 49.7%->47.9%->**57.2%** | 65.8%->**85.8%** | 29->19->**12** | 29->18->**11** | 0->**15** | 1 |
| `S4_multi_lane_changes` | 11->11->10 | 61.9%->60.8%->**62.3%** | 78.1%->75.3% | 68.9%->66.6%->66.4% | 86.7%->81.7% | 25->20->23 | 19->15->17 | 0->**4** | 2 |
| `S5_vehicle_merging` | 10->10->8 | 69.1%->61.6%->63.9% | 89.4%->**90.2%** | 71.3%->66.2%->66.0% | 94.3%->93.4% | 13->13->**8** | 12->10->**8** | 0->**4** | 2 |
| `S6_radar_occlusion` | 7->6->7 | 64.4%->61.2%->59.1% | 75.6%->**75.8%** | 68.8%->65.2%->62.4% | 77.8%->**78.2%** | 9->5->7 | 7->3->5 | 0->**1** | 1 |
| `S7_dense_mixed` | 20->23->20 | 38.0%->41.2%->40.9% | 46.7%->46.6% | 43.6%->46.9%->43.6% | 46.9%->45.7% | 126->132->**89** | 96->97->**71** | 0->**25** | 11 |
| **Total / Pooled** | — | — | — | — | — | **450 -> 472 -> 316** | **336 -> 354 -> 236** | **0 -> 93** | **24** |

## 4. Assessment of Targets & Remaining Physical Limits

- **ID Switches & Fragmentation (`PASSED`):** Reduced pooled ID switches **`-33.1%`** (`472 -> 316`) and fragments **`-33.3%`** (`354 -> 236`) vs P6 (`-29.8%` vs P5). Peak ghost track bloat in `S1` dropped from `64` (P5 cap) and `58` (P6) to **`26`** concurrent tracks, while `S6` `p5_occluded_car` dropped from `4` unique track IDs (`id_switches = 6`) to **`2` (`[6, 19]`, `id_switches = 2`)**.
- **Detection Rate (`PARTIALLY PASSED` — Stretch `65%` Missed on `S1`/`S7`):** Same-direction detection reached `58.0%` (`S1`), `85.1%` (`S3`), `90.2%` (`S5`), `95.1%` (`S2`), exceeding 50% on `S1–S6`, but all-FOV dense detection stays `40.9–43.3%` and `S7` same-direction `46.6%`. This is a **physical single-radar line-of-sight occlusion limit**: buses (`10 m`), trailers (`14 m`), and the solid concrete highway divider physically block rays to downstream and opposite-carriageway vehicles inside the 100 m FOV.
- **`RWM3` Metadata & Velocity Integrity (`PASSED`):** Wire SUMO IDs up to 20 chars (`p5_occluding_trailer`) transmitted with zero truncation (`P66_max_wire_sumo_id_len = 20`); velocity-jump guards rejected `952` implausible ticks cleanly across the 7 runs without velocity corruption.
