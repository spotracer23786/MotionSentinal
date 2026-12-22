# ROADWISE P6.6 Prediction & Uncertainty Calibration Analysis (`RoadwiseGRU_v3`)

## 1. Provenance, Split Integrity & Zero-Leakage Audit

Verified programmatically in [evaluation/evaluate_p66_offline.py](../evaluation/evaluate_p66_offline.py) (`experiments/p66_offline_audit.json`):
- **Frozen P5 Baseline Preserved:** `checkpoints/roadwise_lstm_v2.pth` SHA-256 `1c5a56670e7a...` identical to `P6_BASELINE.json`.
- **New Disjoint Highway Dataset (`datasets/processed/roadwise_highway_v3.npz`):** `2,880` sequences (`5.0 s` history + `3.0 s` future @ `10 Hz`) generated across SUMO seeds `1001..1012` (`mean speed = 21.97 m/s` vs Argoverse 2 `6.22 m/s`, quantifying the P5 domain shift):
  - **Train (`1,920`):** seeds `1001..1008` (+ `1,400` Argoverse 2 train split = `3,320` total)
  - **Validation (`480`):** seeds `1009..1010` (+ `300` AV2 val = `780` total); post-hoc temperature `sigma_scale = 1.021507` fitted strictly on val (`best_epoch = 33`, `best_val_ade = 1.5438 m`, `seed = 2026`).
  - **Held-Out Test (`480`):** seeds `1011..1012`; **0 overlap** across train/val/test indices or seeds, and **0 overlap** with P5/P6/P6.6 live scenario seeds `42..48`.
- **Coordinate & Normalization Checks:** `max_abs(inputs[:, -1, :2]) == 0.0` (last step anchored), `max_abs(ckpt_mean - train_mean) == 0.0`, `max_abs(ckpt_std - train_std) == 0.0`, `sigma_min = 0.05086 m`, `sigma_max = 9.4643 m`, zero non-positive or non-finite values.

---

## 2. Offline Untouched Test Evaluation (`n=480` Highway + `n=300` Argoverse 2)

| Dataset | Predictor | ADE (m) | FDE (m) | 0.5 s (m) | 1.0 s (m) | 2.0 s (m) | 3.0 s (m) | Sudden Decel ADE / FDE (`n=113`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Highway (`n=480`)** | `CV` | 1.7975 | 4.1117 | 0.4201 | 0.9451 | 2.2834 | 4.1117 | 2.9215 / 6.7968 |
| | `LSTM_v2` | 3.8638 | 7.5698 | 1.2796 | 2.3899 | 5.0850 | 7.5698 | 3.4967 / 7.8565 |
| | `Adaptive_v2` | 2.3470 | 4.9469 | 0.6730 | 1.3512 | 3.0340 | 4.9469 | 3.0141 / 6.9679 |
| | **`GRU_v3`** | **1.7392** | **3.9990** | **0.4151** | **0.9185** | **2.1970** | **3.9990** | **2.8340 / 6.6251** |
| | `Adaptive_v3` | 1.7578 | 4.0372 | 0.4160 | 0.9256 | 2.2249 | 4.0372 | 2.8640 / 6.6868 |
| **AV2 (`n=300`)** | `CV` | 1.4548 | 3.6377 | 0.2780 | 0.6569 | 1.8415 | 3.6377 | — |
| | **`Adaptive_v2`** | **1.4027** | **3.4993** | 0.2730 | 0.6423 | **1.7640** | **3.4993** | — |
| | `GRU_v3` | 1.4096 | 3.5184 | 0.2717 | 0.6397 | 1.7856 | 3.5184 | — |
| | `Adaptive_v3` | 1.4044 | 3.5170 | **0.2705** | **0.6354** | 1.7744 | 3.5170 | — |

---

## 3. Live Webots + SUMO P6.6 Pooled Forecasts (`n=1,743` Completed 3.0 s Tracks)

| Stratification (`n`) | `CV` ADE / FDE | `LSTM_v2` ADE / FDE | `Adaptive_v2` ADE / FDE | **`GRU_v3` ADE / FDE** | **`Adaptive_v3` ADE / FDE** | `GRU_v3` / `Adpt_v3` Wins vs CV |
|---|---:|---:|---:|---:|---:|---:|
| **Pooled All (`1,743`)** | 1.9156 / 3.1849 | 2.5994 / 4.7687 | 2.1022 / 3.6023 | **1.8173 / 3.0970** | 1.8463 / 3.1042 | `63.8%` / **`70.7%`** |
| Bus (`74`) | 2.5922 / 4.0691 | 2.9662 / 5.0441 | 2.6887 / 4.3288 | **2.3490 / 3.5844** | 2.4936 / 3.8609 | `87.8%` / `87.8%` |
| Car (`965`) | 1.9837 / 3.2909 | 2.6481 / 4.7575 | 2.1817 / 3.7109 | **1.9164** / 3.2948 | 1.9262 / **3.2549** | `58.1%` / `65.0%` |
| Motorcycle (`336`) | 1.7023 / 2.3083 | 2.6178 / 4.4824 | 1.8982 / 2.7639 | **1.5420 / 2.1242** | 1.6147 / 2.1851 | `73.8%` / `80.1%` |
| Trailer (`98`) | 1.6235 / 3.8870 | 2.2879 / 5.3527 | 1.8661 / 4.4458 | **1.4590 / 3.6367** | 1.4927 / 3.6810 | `70.4%` / `75.5%` |
| Truck (`270`) | 1.8583 / 3.3995 | 2.4150 / 4.8774 | 1.9968 / 3.7521 | **1.7903 / 3.2715** | 1.7996 / 3.2922 | `62.6%` / `73.0%` |
| Changing Speed (`1,093`) | 1.9468 / 3.3640 | 2.5902 / 4.8479 | 2.1727 / 3.8722 | **1.8554** / 3.2839 | 1.8706 / **3.2802** | `64.4%` / `68.8%` |
| Stable (`648`) | 1.8612 / 2.8655 | 2.6061 / 4.5953 | 1.9805 / 3.1259 | **1.7517 / 2.7667** | 1.8037 / 2.7911 | `62.7%` / `73.8%` |
| Coasting = False (`516`) | 1.6512 / 2.7387 | 2.4457 / 4.4943 | 1.8757 / 3.2031 | **1.5891** / 2.7768 | 1.5951 / **2.7141** | `59.9%` / `66.5%` |
| Coasting = True (`1,227`) | 2.0268 / 3.3725 | 2.6640 / 4.8841 | 2.1975 / 3.7701 | **1.9133 / 3.2317** | 1.9519 / 3.2682 | `65.4%` / `72.5%` |

**Sudden Braking Exception (`S3`, `n=60`):** Because `S3` includes ego post-collision spinout distortion around a hard-stopped lead vehicle, **`GRU_v3` (`4.340 / 11.703 m`) did NOT outperform `LSTM_v2` (`4.153 / 10.282 m`) or `CV` (`4.209 / 11.380 m`)**, though `GRU_v3` won cleanly in the other 6 scenarios (`S1, S2, S4, S5, S6, S7`).

---

## 4. Quantitative 2D Uncertainty Calibration Results

- **Offline Horizon Stability (Highway Test `n=480`):** `PICP 90%` by horizon: `0.5 s = 92.29%`, `1.0 s = 87.29%`, `2.0 s = 85.83%`, `3.0 s = 86.46%` (`ECE = 0.0838`, `RMS_z = 1.0446`, Spearman `rho = 0.7155`); `AV2 Test`: `0.5 s = 92.00%`, `1.0 s = 91.33%`, `2.0 s = 90.67%`, `3.0 s = 89.67%` (`ECE = 0.0786`, `RMS_z = 0.9579`, `rho = 0.6621`).
- **Live Webots (`n=1,743`):** Overall `ECE = 0.0838`, `RMS_z = 1.3921`, `PICP 50/80/90/95% = 63.68% / 76.42% / 82.27% / 86.46%`.
  - Well-calibrated in steady dense traffic: **`S1` `PICP_90 = 90.57%` (`RMS_z = 1.007`)**, **`S7` `PICP_90 = 89.86%` (`RMS_z = 0.893`)**, `reacquired=True` (`87.04%`), `stable` (`86.88%`).
  - **Under-dispersed under shock & heavy coasting:** `S3_sudden_braking` `PICP_90 = 38.33%` (`RMS_z = 1.936`), `bus = 71.62%`, `truck = 74.81%`, `coasting=True = 81.09%`, leading to negligible live rank correlation (`r = -0.0388`, `rho = -0.0154`) because live track-coasting drift is unobserved inside the model's fixed 50-step tensor.
