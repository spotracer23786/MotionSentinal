# ROADWISE — GRU v3 vs. Constant Velocity Deep Analysis

**Analysis Script:** `evaluation/analyze_gru_vs_cv_p7.py`  
**Saved Output:** `experiments/p7_gru_vs_cv_analysis.json`  
**Post-Fix Multi-Horizon Live Runs:** `experiments/p7t_e1_mixed_20261222_104247` & `experiments/p7t_d2_sudden_brake_20261222_104431`

> **Bottom Line:** `RoadwiseGRU_v3` does **not** beat Constant Velocity (CV) on aggregate Stage E low-speed mixed traffic (`1.682 vs 2.159 m` post-fix paired ADE). Offline and kinematic diagnostics isolate three verified mechanisms: (1) an earlier logging bug that reported 3.0 s FDE as ADE and compared unpaired track populations, (2) a real training-to-deployment speed domain shift where `RoadwiseGRU_v3` injects a `-0.92 m` backward & `-0.31 m` lateral drift even on noiseless `11.5 m/s` straight trajectories, and (3) low-speed Kalman/radar velocity transients. Conversely, `GRU_v3` genuinely outperforms CV on held-out offline test splits and on dynamic/short-horizon live maneuvers (`c1`, `d1`, `d4`, `d2@0.6s`, `e1 trucks`).

---

## 1. Historical Logging Discrepancy (Resolved)

In the pre-audit Stage E run (`p7t_e1_mixed_20261222_100153`), `delayed_eval.csv` reported `CV = 2.632 m` (`n=901`) vs `GRU v3 = 3.396 m` (`n=494`). Forensics on `shadow_frames.jsonl` revealed:
1. Both `*_ade_m` and `*_fde_m` stored only the **3.0 s endpoint error (FDE)**, inflating numbers relative to 15-step ADE.
2. `CV` pooled `407` immature `< 5 s` tracks with `494` mature tracks (`2.6318 m` all vs **`2.7508 m` paired FDE** on the exact `494` GRU samples).
3. True 15-step paired ADE across those `494` samples was **`1.8789 m` (CV)** vs **`2.2460 m` (GRU_v3)**.

Post-fix `p7t_e1_mixed_20261222_104247` (`n=455` paired 15-step evaluations) records:
- **CV (All `n=914`):** `1.908 m` ADE
- **CV (Paired `n=455`):** **`1.682 m` ADE / `2.209 m` FDE**
- **GRU v3 (Paired `n=455`):** **`2.159 m` ADE / `2.950 m` FDE**

---

## 2. Offline Verification (Pipeline & Generalization Sanity)

Model weights (`checkpoints/roadwise_v3_highway.pth`) and normalization statistics were confirmed leakage-free and consistent across untouched test splits:

| Offline Held-Out Test Split | Sample Mean Speed | CV ADE / FDE (m) | GRU v3 ADE / FDE (m) | Adaptive v3 ADE / FDE (m) |
|---|---:|---:|---:|---:|
| **`highway_v3_test` (`n=480`)** | `21.559 m/s` (`<12.5`: `n=38`) | `1.7975 / 4.1117` | **`1.7392 / 3.9990`** | `1.7578 / 4.0372` |
| `highway_v3_test` (`>= 12.5 m/s`, `n=442`) | high-speed subset | `1.7255 / 3.9293` | **`1.6780 / 3.8367`** | `1.6929 / 3.8674` |
| **`av2_v2_test` (`n=300`)** | `6.027 m/s` | `1.4548 / 3.6377` | `1.4096 / 3.5184` | **`1.4044 / 3.5170`** |

Thus, coordinates, horizon indexing (`0.2..3.0 s`), and normalization are **not** inverted or broken.

---

## 3. Root-Cause Diagnosis of Live Low-Speed Deficit

### A. Noiseless Straight-Line Speed Probe (Training Domain Shift)
Feeding zero-noise `50 x 4` constant-velocity straight tracks into `predict_with_v3_model_batch()` shows systematic residual bias `\Delta\mu = \mu_{GRU} - \mu_{CV}` peaking at Stage E cruise speeds (`8.2–11.5 m/s`) while vanishing near the `~21.6 m/s` synthetic highway training mean:

| Input Speed `vx` (m/s) | Endpoint `dx` vs CV (m) | Endpoint `dy` vs CV (m) | Intrinsic ADE Error vs CV (m) | Intrinsic FDE Error vs CV (m) |
|---:|---:|---:|---:|---:|
| `-5.0` | `-0.4998` | `-0.1643` | `0.3103` | `0.5261` |
| `-8.5` | `-0.8436` | `-0.2871` | `0.5177` | `0.8911` |
| **`-11.5`** *(Stage E speed)* | **`-0.9210`** | **`-0.3061`** | **`0.5517`** | **`0.9706`** |
| `-15.0` | `-0.6795` | `-0.2729` | `0.3938` | `0.7323` |
| `-20.0` | `-0.2143` | `-0.2029` | `0.1230` | `0.2951` |
| `-25.0` | `+0.0845` | `-0.1143` | `0.1095` | `0.1422` |

Because `RoadwiseGRU_v3` outputs world-offset residuals trained predominantly on `15–30 m/s` highway sequences (where faster vehicles frequently accelerate slightly or follow curved geometry, and z-score statistics center near highway kinematics), slow straight Stage E actors (`8–12 m/s`) incur ~`0.55 m` ADE / ~`0.97 m` FDE model bias even before radar noise.

### B. Live Multi-Step Paired Breakdown Across Scenarios & Vehicle Classes

| Scenario / Subset | Paired `n` | CV ADE / FDE (m) | GRU v3 ADE / FDE (m) | `0.6 s` CV vs GRU | `1.0 s` CV vs GRU | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`c1_constant`** (straight car) | `162` | `1.4261 / 1.4313` | **`1.2774` / `1.6099`** | `1.423 vs 0.907` | `1.424 vs 1.098` | GRU wins ADE (dampens radar step-jitter) |
| **`d1_cutin`** (car + truck) | `230` | `2.4832 / 3.2047` | **`2.1000 / 3.0823`** | `1.961 vs 1.302` | `2.157 vs 1.641` | **GRU beats CV** on both ADE & FDE (`truck: 4.306 vs 5.367 m`) |
| **`d4_merging`** (car) | `162` | `1.4215 / 1.7140` | **`1.3912` / `2.0430`** | `1.202 vs 0.801` | `1.282 vs 1.070` | **GRU wins ADE** & short horizons |
| **`d2_sudden_brake` (post-fix)** | `361` | **`1.614 / 2.767`** | `1.806 / 3.232` | `1.063 vs 0.947` | `1.118 vs 1.182` | GRU wins `0.6 s`, trails at `2–3 s` |
| **`e1_mixed` (post-fix all)** | `455` | **`1.682 / 2.209`** | `2.159 / 2.950` | `1.431 vs 1.616` | `1.443 vs 1.785` | CV wins overall |
| ↳ `e1_mixed` (`car`) | `157` | **`1.296 / 2.281`** | `1.839 / 2.994` | — | — | Low-speed following biases GRU |
| ↳ `e1_mixed` (`motorcycle`) | `92` | **`0.606 / 0.796`** | `1.419 / 1.875` | — | — | Straight moto (`~11.5 m/s`) highlights `-0.97 m` FDE bias |
| ↳ `e1_mixed` (`truck`) | `122` | `2.280 / 2.499` | **`2.256` / `2.816`** | — | — | GRU slightly beats CV ADE on adjacent truck |
| ↳ `e1_mixed` (`bus`) | `84` | **`2.712 / 3.199`** | `3.427 / 4.239` | — | — | High-noise multi-point radar jitter on large body |

---

## 4. Conformal Calibration Integrity (`experiments/p7_conformal_test_eval.json`)

- Calibrated strictly on held-out validation data (`val_samples_used = 780`), **not** test data.
- On `highway_v3_test (n=480, 14,400 horizon points)`: raw sigma ECE = `0.0838`, `Pearson r = 0.5532`, `Spearman rho = 0.7155`, `80% PICP = 0.8419`, `90% PICP = 0.8790`. After `p7.conformal.v1`: `RMS std residual = 0.9212`, `Spearman rho = 0.7291`.

---

## 5. Recommended Next Model Experiment (Without Modifying Frozen Weights Here)

1. **Heading-Normalized Ego-Relative Input Frame + Residual-to-CV Zero-Bias Anchor:** Train `GRU_v4` predicting acceleration/curvature corrections `delta_a(t)` relative to analytical CV inside heading-aligned coordinates `(s, d)` rather than global uncentered speed-correlated displacement offsets, with balanced `0–15 m/s` low-speed Webots radar-noise augmentation.
2. **Horizon-Weighted Adaptive Blend:** Blend `GRU` more strongly at `0.4–1.0 s` (`d1/d4/d2@0.6s`) while retaining calibrated CV anchors at `2.0–3.0 s` for low-speed straight trajectories.
