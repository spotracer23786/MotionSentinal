"""Compare CV, LSTM v2, Adaptive v2, GRU v3, and Adaptive v3 on untouched test splits + calibration."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prediction.adaptive_inference import (
    CHECKPOINT_PATH as CKPT_V2,
    load_adaptive_model,
    predict_with_adaptive_model_batch,
)
from prediction.adaptive_predictor import calculate_behavior, predict_constant_velocity
from prediction.predictor_v3 import (
    CHECKPOINT_V3_PATH as CKPT_V3,
    load_v3_model,
    predict_with_v3_model_batch,
)
from prediction.uncertainty_calibration import (
    evaluate_2d_uncertainty_calibration,
    evaluate_stratified_calibration,
)

HW_DATA = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3.npz"
AV2_DATA = PROJECT_ROOT / "datasets" / "processed" / "roadwise_dataset_v2.npz"
OUT_JSON = PROJECT_ROOT / "experiments" / "p6_offline_prediction_and_calibration.json"


def _ade_fde(preds: np.ndarray, targets: np.ndarray) -> tuple[float, float, np.ndarray]:
    errs = np.linalg.norm(preds - targets, axis=-1)
    ade_per_sample = errs.mean(axis=1)
    return float(ade_per_sample.mean()), float(errs[:, -1].mean()), errs


def _horizon_means(errs: np.ndarray) -> dict[str, float]:
    return {
        "0.5s": round(float(errs[:, 4].mean()), 4),
        "1.0s": round(float(errs[:, 9].mean()), 4),
        "2.0s": round(float(errs[:, 19].mean()), 4),
        "3.0s": round(float(errs[:, 29].mean()), 4),
    }


def _evaluate_split(
    name: str,
    x_test: np.ndarray,
    y_test: np.ndarray,
    behaviors: list[str],
    classes: Optional[list[str]] = None,
    coasting: Optional[list[str]] = None,
) -> dict:
    load_adaptive_model(CKPT_V2, use_cache=True)
    load_v3_model(CKPT_V3, use_cache=True)

    cv_preds = np.stack([predict_constant_velocity(h, horizon=30, dt=0.1) for h in x_test], axis=0)

    t0 = time.perf_counter()
    v2_res = predict_with_adaptive_model_batch(list(x_test))
    v2_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    v3_res = predict_with_v3_model_batch(list(x_test))
    v3_ms = (time.perf_counter() - t1) * 1000.0

    lstm_v2 = np.stack([r["lstm_prediction"] for r in v2_res], axis=0)
    adapt_v2 = np.stack([r["prediction"] for r in v2_res], axis=0)
    gru_v3 = np.stack([r["v3_prediction"] for r in v3_res], axis=0)
    adapt_v3 = np.stack([r["prediction"] for r in v3_res], axis=0)
    sig_v3 = np.stack([r["sigma"] for r in v3_res], axis=0)

    models = {
        "cv": cv_preds,
        "lstm_v2": lstm_v2,
        "adaptive_v2": adapt_v2,
        "gru_v3": gru_v3,
        "adaptive_v3": adapt_v3,
    }
    metrics = {}
    errs_map = {}
    for m_name, preds in models.items():
        ade, fde, errs = _ade_fde(preds, y_test)
        errs_map[m_name] = errs
        metrics[m_name] = {
            "ade_m": round(ade, 4),
            "fde_m": round(fde, 4),
            "by_horizon_m": _horizon_means(errs),
        }

    # Win rates vs CV
    cv_samp_ade = errs_map["cv"].mean(axis=1)
    for m_name in ("lstm_v2", "adaptive_v2", "gru_v3", "adaptive_v3"):
        m_ade = errs_map[m_name].mean(axis=1)
        metrics[m_name]["wins_vs_cv_ade"] = int(np.sum(m_ade < cv_samp_ade))
        metrics[m_name]["win_rate_vs_cv_pct"] = round(100.0 * float(np.mean(m_ade < cv_samp_ade)), 2)

    # Behavior breakdown
    by_behavior = {}
    beh_arr = np.array(behaviors)
    for b in sorted(set(behaviors)):
        mask = beh_arr == b
        by_behavior[b] = {"count": int(mask.sum())}
        for m_name in models:
            by_behavior[b][m_name] = {
                "ade_m": round(float(errs_map[m_name][mask].mean()), 4),
                "fde_m": round(float(errs_map[m_name][mask, -1].mean()), 4),
            }

    # Calibration on untouched split for gru_v3
    cal_overall = evaluate_2d_uncertainty_calibration(gru_v3, sig_v3, y_test)
    strata = {"behavior": behaviors}
    if classes is not None:
        strata["vehicle_class"] = classes
    if coasting is not None:
        strata["had_coasting"] = coasting
    cal_strata = evaluate_stratified_calibration(gru_v3, sig_v3, y_test, strata)

    return {
        "split": name,
        "count": int(len(x_test)),
        "batch_time_ms": {"v2": round(v2_ms, 2), "v3": round(v3_ms, 2)},
        "models": metrics,
        "by_behavior": by_behavior,
        "calibration_v3": cal_overall,
        "calibration_v3_stratified": cal_strata,
    }


def main() -> dict:
    hw = np.load(HW_DATA)
    av2 = np.load(AV2_DATA)

    hw_te = hw["test_indices"]
    x_hw = hw["inputs"][hw_te]
    y_hw = hw["targets"][hw_te]
    beh_hw = [str(b) for b in hw["behaviors"][hw_te]]
    cls_hw = [str(c) for c in hw["vehicle_classes"][hw_te]]
    occ_hw = [str(bool(o)) for o in hw["had_coasting"][hw_te]]

    av_te = av2["test_indices"]
    x_av = av2["inputs"][av_te]
    y_av = av2["targets"][av_te]
    beh_av = [calculate_behavior(h) for h in x_av]

    report = {
        "highway_heldout_test": _evaluate_split(
            "highway_v3_test (SUMO seeds 1011..1012)", x_hw, y_hw, beh_hw, classes=cls_hw, coasting=occ_hw
        ),
        "argoverse2_heldout_test": _evaluate_split(
            "argoverse2_v2_test (n=300)", x_av, y_av, beh_av
        ),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
