# ROADWISE — Stage E & Sudden-Braking Validation Report

**Primary Verified Mixed-Traffic Run:** `experiments/p7t_e1_mixed_20261222_104247` (`roadwise_p7_stage_e_mixed.wbt`)  
**Historical Pre-Fix Baseline Run (Preserved):** `experiments/p7t_e1_mixed_20261222_100153`  
**Post-Fix Sudden-Braking Run:** `experiments/p7t_d2_sudden_brake_20261222_104431` (`roadwise_p7_stage_d_brake.wbt`)  
**Stage A High-Density Shadow Baseline:** `experiments/shadow_20261221_111837` (`roadwise_dense_high.wbt`)

---

## 1. Stage E Pre-Fix vs. Post-Fix Comparison (`roadwise_p7_stage_e_mixed.wbt`)

Ego operates under `roadwise_traffic_cl_controller.py` at `39.6 km/h` cruise cap (`lane-keeping + adaptive following` only; SUMO actors: `e_lead_car`, `e_truck_left`, `e_moto_right`, `e_bus_left_ahead`, `e_car_right_ahead`, `e_opp_car`).

| Metric | Pre-Fix `p7t_e1_mixed_20261222_100153` | Post-Fix `p7t_e1_mixed_20261222_104247` | Audit Resolution |
|---|---:|---:|---|
| Simulation duration / steps | `25.5 s` / `2,550` steps | `25.49 s` / `2,549` CSV rows (`2,550` total) | Complete run >= 25 s |
| Ground-truth collisions / road departures | `0` / `0` | `0` / `0` | Zero contacts, 100% in `[1.25, 12.5]` m bounds |
| `min_gt_footprint_clearance_m` (SUMO GT) | `14.558 m` *(historical ref)* | **`14.223 m`** | True same-dir OBB clearance |
| `min_radar_instant_separation_m` (logged `min_separation_m`) | `2.907 m` *(was 3.0s pred + opp carriageway)* | **`15.264 m`** | Now true instantaneous radar OBB clearance |
| `min_pred_horizon_clearance_m` (0.2–3.0 s horizon) | Conflated with `min_separation_m` | **`2.907 m`** | Logged separately as predicted future clearance |
| `min_radar_following_dist_m` | `15.072 m` *(pre-audit)* | `15.072 m` | Consistent with GT (`14.223 m`) & instant OBB (`15.264 m`) |
| `min_radar_ttc_s` | `4.893 s` | `4.649 s` | Conservative safety margin |
| Tracked SUMO vehicles / continuity / detection rate | `6` / `96.79%` / `92.10%` | `6` / **`96.26%`** / **`91.27%`** (same-dir) | All-FOV: `91.32%` det, `96.43%` cont |
| ID switches / fragments / reacquisitions | `3` / `3` / — | `3` / `3` / `77` | `843` missed obs, `126` false track obs (`3` IDs) |
| Supervisor interventions / blind-zone vetoes / E-stop / rej | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | Nominal lane-keeping ACC path |
| Mean / P95 step latency | `3.829 / 14.423 ms` | **`4.550 / 16.801 ms`** (`16.683 ms` decision mean) | Well below `100 ms` real-time target |
| Prediction evaluation | Unpaired 3.0s FDE (`901`: `CV 2.632` vs `GRU 3.396`) | **Paired 15-step (`n=455`):** `CV 1.682/2.209` vs `GRU 2.159/2.950 m` (`CV all = 1.908 m`) | True multi-step paired ADE & FDE |

---

## 2. Fresh Post-Fix Stage D2 Sudden Braking (`p7t_d2_sudden_brake_20261222_104431`)

- **Scenario:** Lead car ahead (`d2_lead_car`) brakes sharply with occupied adjacent lanes (`d2_adj_left`, `d2_adj_right`), producing `max_closing_rel_speed_mps = 8.518 m/s`.
- **Safety & Actuation Response:** Ego decelerates from `10.175 m/s` down to `0.000 m/s` cleanly (`0` collisions, `0` road departures, `min_gt_footprint_clearance_m = 9.164 m`, `min_radar_instant_separation_m = 10.189 m`, `min_pred_horizon_clearance_m = 2.437 m`, `min_radar_ttc_s = 3.905 s`).
- **Tracking (`SumoTrackEvaluator`):** `3 / 3` SUMO vehicles tracked across `2,459` evaluated steps (`82.82%` detection rate, `86.70%` continuity, **`0` ID switches**, `0` fragments).
- **Paired Multi-Step Prediction (`n=361`):** Overall `CV 1.614 / 2.767 m` vs `GRU_v3 1.806 / 3.232 m` (`cv_all_ade_m = 1.572 m`), while at short **`0.6 s` horizon `GRU_v3` outperforms CV (`0.947 m vs 1.063 m`)** during braking transitions.
- **Latency:** `4.320 ms` mean step latency, `18.993 ms` P95 (`19.923 ms` mean decision latency).

---

## 3. Stage A High-Density Shadow Mode (`shadow_20261221_111837`, Shadow Only)

- **World & Controller:** `simulation/webots/worlds/roadwise_dense_high.wbt` (`roadwise_controller.py`, **baseline Webots controller drives actuators; ROADWISE is strictly shadow-mode**).
- **Verified Runtime Metrics (`experiments/p7_stage_a_summary.json`):** `22.3 s` simulation duration, `0` invalid ego states, `169` `gru_v3_calibrated` planning steps (`54` CV fallback), `0` opposite-carriageway risk leaks, `0` missed closing hazards, `334` completed forecasts, `43.61%` detection rate, `143` ID switches, `78.53 ms` mean / `119.78 ms` P95 latency.

---

## 4. Explicit Limitations

1. **Zero Supervisor Interventions Is Not Zero-Collision Proof:** In nominal following (`E1`, `D2`), the primary `ClosedLoopTrafficController` planner itself already commands safe `brake` / `maintain` actions matching the safety supervisor (`0` overrides needed). This confirms consistency rather than proving fail-safety across adversarial traffic distributions.
2. **Closed-Loop Scope:** Only lane-keeping + adaptive following (`<= 39.6 km/h`) and empty-highway Stage B fault injection are verified closed-loop; dense `675 veh/dir` highway driving (`S1`, `S7`) and multi-lane overtaking remain shadow-mode or disabled.
3. **Prediction Benchmark Outcome:** Constant Velocity outperforms `GRU_v3` in aggregate live Stage E (`1.682 vs 2.159 m` paired ADE). See `ROADWISE_GRU_VS_CV_ANALYSIS.md`.
