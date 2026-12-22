"""Fit P7 split-conformal uncertainty calibration parameters strictly on VALIDATION splits.

Never inspects or tunes on held-out test splits (highway seeds 1011..1012, AV2 test)
or live Webots + SUMO scenarios (seeds 42..48). Keeps calibration artifact separate from weights.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prediction.adaptive_predictor import calculate_behavior, predict_constant_velocity
from prediction.forecast_interface import CALIBRATION_PATH, ConformalCalibrationParams
from prediction.predictor_v3 import load_v3_model, predict_with_v3_model_batch

HW_DATA = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3.npz"
AV2_DATA = PROJECT_ROOT / "datasets" / "processed" / "roadwise_dataset_v2.npz"


def _fit_quantile_factor(z2_arr: np.ndarray, nominal_p: float = 0.90) -> float:
    if len(z2_arr) < 10:
        return 1.0
    q_emp = float(np.quantile(z2_arr, nominal_p))
    q_nom = -2.0 * math.log(1.0 - nominal_p)
    return round(float(max(0.85, min(2.2, math.sqrt(q_emp / q_nom)))), 4)


def fit_conformal_calibration(out_path: Path = CALIBRATION_PATH) -> dict:
    load_v3_model(use_cache=True)
    hw = np.load(HW_DATA)
    av2 = np.load(AV2_DATA)

    hw_va = hw["val_indices"]
    av_va = av2["val_indices"]

    x_hw = hw["inputs"][hw_va]
    y_hw = hw["targets"][hw_va]
    beh_hw = [str(b) for b in hw["behaviors"][hw_va]]
    occ_hw = [bool(o) for o in hw["had_coasting"][hw_va]]

    x_av = av2["inputs"][av_va]
    y_av = av2["targets"][av_va]
    beh_av = [calculate_behavior(h) for h in x_av]
    occ_av = [False] * len(x_av)

    x_val = np.concatenate([x_hw, x_av], axis=0)
    y_val = np.concatenate([y_hw, y_av], axis=0)
    beh_val = beh_hw + beh_av
    occ_val = occ_hw + occ_av

    outs = predict_with_v3_model_batch(list(x_val))
    mu = np.stack([r["v3_prediction"] for r in outs], axis=0)
    sig = np.maximum(1e-3, np.stack([r["sigma"] for r in outs], axis=0))
    z2 = np.sum(((y_val - mu) / sig) ** 2, axis=-1)  # (N, 30)

    cv = np.stack([predict_constant_velocity(h, horizon=30, dt=0.1) for h in x_val], axis=0)
    disp_ratio = np.linalg.norm(y_val[:, -1, :], axis=-1) / np.maximum(1.0, np.linalg.norm(cv[:, -1, :], axis=-1))
    sudden_mask = np.array([r < 0.80 for r in disp_ratio], dtype=bool)
    beh_arr = np.array(beh_val)
    occ_arr = np.array(occ_val, dtype=bool)

    base_scale = _fit_quantile_factor(z2.reshape(-1), 0.90)
    z2_normed = z2 / (base_scale ** 2)

    horizon_factors = {
        "0.5s": _fit_quantile_factor(z2_normed[:, 4], 0.90),
        "1.0s": _fit_quantile_factor(z2_normed[:, 9], 0.90),
        "2.0s": _fit_quantile_factor(z2_normed[:, 19], 0.90),
        "3.0s": _fit_quantile_factor(z2_normed[:, 29], 0.90),
    }

    beh_factors = {
        "stable": _fit_quantile_factor(z2_normed[beh_arr == "stable"].reshape(-1), 0.90),
        "changing_speed": _fit_quantile_factor(z2_normed[beh_arr == "changing_speed"].reshape(-1), 0.90),
        "turning": _fit_quantile_factor(z2_normed[beh_arr == "turning"].reshape(-1), 0.90),
        "sudden_braking": _fit_quantile_factor(z2_normed[sudden_mask].reshape(-1), 0.90),
    }

    coast_ratio = _fit_quantile_factor(z2_normed[occ_arr].reshape(-1), 0.90)
    non_coast_ratio = _fit_quantile_factor(z2_normed[~occ_arr].reshape(-1), 0.90)
    coasting_factor = round(float(max(1.05, min(1.6, coast_ratio / max(0.5, non_coast_ratio) * 1.10))), 4)

    params = ConformalCalibrationParams(
        base_scale=base_scale,
        horizon_factors=horizon_factors,
        quality_factors={"high": 1.00, "medium": 1.15, "low": 1.32},
        behavior_factors=beh_factors,
        coasting_factor=coasting_factor,
        coasting_rate_per_s=0.28,
        reacquired_factor=1.15,
        kalman_coupling=1.00,
        max_scale=3.00,
        val_samples_used=int(len(x_val)),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(params.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(params.to_dict(), indent=2))
    return params.to_dict()


if __name__ == "__main__":
    fit_conformal_calibration()
