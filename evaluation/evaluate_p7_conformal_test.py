"""Verify P7 conformal uncertainty calibration strictly on untouched test splits (never used for fit)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prediction.adaptive_predictor import calculate_behavior, predict_constant_velocity
from prediction.forecast_interface import (
    CALIBRATION_PATH,
    calibrate_sigma_trajectory,
    load_conformal_calibration,
)
from prediction.predictor_v3 import load_v3_model, predict_with_v3_model_batch
from prediction.uncertainty_calibration import evaluate_2d_uncertainty_calibration

HW_DATA = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3.npz"
AV2_DATA = PROJECT_ROOT / "datasets" / "processed" / "roadwise_dataset_v2.npz"
OUT_JSON = PROJECT_ROOT / "experiments" / "p7_conformal_test_eval.json"


def _eval_conformal(name: str, x: np.ndarray, y: np.ndarray, coast: list[bool], behs: list[str]) -> dict:
    load_v3_model(use_cache=True)
    cal = load_conformal_calibration(CALIBRATION_PATH)
    outs = predict_with_v3_model_batch(list(x))
    mu = np.stack([r["v3_prediction"] for r in outs], axis=0)
    raw_sig = np.stack([r["sigma"] for r in outs], axis=0)
    cv = np.stack([predict_constant_velocity(h, horizon=30, dt=0.1) for h in x], axis=0)

    cal_sig = np.zeros_like(raw_sig)
    for i in range(len(x)):
        disp_ratio = np.linalg.norm(mu[i, -1]) / max(1.0, np.linalg.norm(cv[i, -1]))
        sudden = disp_ratio < 0.78
        cal_sig[i] = calibrate_sigma_trajectory(
            raw_sig[i],
            params=cal,
            kalman_unc_m=0.12 if coast[i] else 0.05,
            track_quality="medium" if coast[i] else "high",
            coasting=bool(coast[i]),
            coasting_duration_s=0.5 if coast[i] else 0.0,
            behavior=behs[i],
            sudden_braking=sudden,
            dt=0.1,
        )
    return {
        "split": name,
        "count": int(len(x)),
        "raw_sigma_calibration": evaluate_2d_uncertainty_calibration(mu, raw_sig, y),
        "conformal_calibration": evaluate_2d_uncertainty_calibration(mu, cal_sig, y),
    }


def main() -> int:
    hw = np.load(HW_DATA)
    av2 = np.load(AV2_DATA)
    hw_te = hw["test_indices"]
    av_te = av2["test_indices"]

    res = {
        "calibration_params": load_conformal_calibration(CALIBRATION_PATH).to_dict(),
        "highway_test": _eval_conformal(
            "highway_v3_test (n=480)",
            hw["inputs"][hw_te],
            hw["targets"][hw_te],
            [bool(c) for c in hw["had_coasting"][hw_te]],
            [str(b) for b in hw["behaviors"][hw_te]],
        ),
        "av2_test": _eval_conformal(
            "argoverse2_v2_test (n=300)",
            av2["inputs"][av_te],
            av2["targets"][av_te],
            [False] * len(av_te),
            [calculate_behavior(h) for h in av2["inputs"][av_te]],
        ),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["highway_test"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
