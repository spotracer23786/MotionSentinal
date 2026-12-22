"""Evaluate CV, raw RoadwiseLSTM, and Adaptive Prediction on the reserved test split.

Fusion weights are loaded strictly from ``prediction.fusion_config.FUSION_WEIGHTS``
(tuned on the validation split only; never tuned on test data).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prediction.adaptive_inference import (
    CHECKPOINT_PATH,
    DEVICE,
    load_adaptive_model,
    predict_with_adaptive_model,
)
from prediction.adaptive_predictor import predict_constant_velocity
from prediction.fusion_config import FUSION_WEIGHTS


DATA_PATH = PROJECT_ROOT / "datasets" / "processed" / "roadwise_dataset_v2.npz"
RESULTS_CSV = PROJECT_ROOT / "evaluation" / "adaptive_test_results.csv"
SUMMARY_JSON = PROJECT_ROOT / "evaluation" / "adaptive_test_summary.json"


def _displacement_metrics(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    errors = np.linalg.norm(prediction - target, axis=-1)
    return float(errors.mean()), float(errors[-1])


def main() -> dict:
    data = np.load(DATA_PATH)
    inputs = data["inputs"]
    targets = data["targets"]
    scenario_ids = data["scenario_ids"]
    test_indices = data["test_indices"]

    x_test = inputs[test_indices]
    y_test = targets[test_indices]
    test_ids = scenario_ids[test_indices]

    # Warm-load cached model before timing per-scenario inference.
    load_adaptive_model(CHECKPOINT_PATH, use_cache=True)
    _ = predict_with_adaptive_model(x_test[0])

    rows = []
    latencies_ms = []

    for idx in range(len(x_test)):
        history = x_test[idx]
        target = y_test[idx]

        t0 = time.perf_counter()
        result = predict_with_adaptive_model(history)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        cv_pred = predict_constant_velocity(history, horizon=30, dt=0.1)
        lstm_pred = result["lstm_prediction"]
        adaptive_pred = result["prediction"]

        cv_ade, cv_fde = _displacement_metrics(cv_pred, target)
        lstm_ade, lstm_fde = _displacement_metrics(lstm_pred, target)
        adapt_ade, adapt_fde = _displacement_metrics(adaptive_pred, target)

        rows.append(
            {
                "scenario_id": str(test_ids[idx]),
                "behavior": result["behavior"],
                "lstm_weight": float(result["lstm_weight"]),
                "baseline_weight": float(result["baseline_weight"]),
                "cv_ADE": cv_ade,
                "cv_FDE": cv_fde,
                "lstm_ADE": lstm_ade,
                "lstm_FDE": lstm_fde,
                "adaptive_ADE": adapt_ade,
                "adaptive_FDE": adapt_fde,
                "latency_ms": latency_ms,
            }
        )

    df = pd.DataFrame(rows)
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_CSV, index=False)

    n = len(df)
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)

    cv_ade_mean = float(df["cv_ADE"].mean())
    cv_fde_mean = float(df["cv_FDE"].mean())
    lstm_ade_mean = float(df["lstm_ADE"].mean())
    lstm_fde_mean = float(df["lstm_FDE"].mean())
    adapt_ade_mean = float(df["adaptive_ADE"].mean())
    adapt_fde_mean = float(df["adaptive_FDE"].mean())

    adapt_vs_cv_ade_wins = int((df["adaptive_ADE"] < df["cv_ADE"]).sum())
    adapt_vs_cv_fde_wins = int((df["adaptive_FDE"] < df["cv_FDE"]).sum())
    adapt_vs_lstm_ade_wins = int((df["adaptive_ADE"] < df["lstm_ADE"]).sum())
    adapt_vs_lstm_fde_wins = int((df["adaptive_FDE"] < df["lstm_FDE"]).sum())
    lstm_vs_cv_ade_wins = int((df["lstm_ADE"] < df["cv_ADE"]).sum())
    lstm_vs_cv_fde_wins = int((df["lstm_FDE"] < df["cv_FDE"]).sum())

    behavior_summary = {}
    for behavior in ["stable", "changing_speed", "turning"]:
        group = df[df["behavior"] == behavior]
        if len(group) == 0:
            continue
        behavior_summary[behavior] = {
            "count": int(len(group)),
            "fusion_lstm_weight": float(FUSION_WEIGHTS[behavior]),
            "cv_ADE": float(group["cv_ADE"].mean()),
            "cv_FDE": float(group["cv_FDE"].mean()),
            "lstm_ADE": float(group["lstm_ADE"].mean()),
            "lstm_FDE": float(group["lstm_FDE"].mean()),
            "adaptive_ADE": float(group["adaptive_ADE"].mean()),
            "adaptive_FDE": float(group["adaptive_FDE"].mean()),
            "adaptive_beats_cv_ADE_wins": int(
                (group["adaptive_ADE"] < group["cv_ADE"]).sum()
            ),
            "adaptive_beats_cv_FDE_wins": int(
                (group["adaptive_FDE"] < group["cv_FDE"]).sum()
            ),
        }

    summary = {
        "dataset": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "device": str(DEVICE),
        "test_scenarios": int(n),
        "fusion_weights_fixed": dict(FUSION_WEIGHTS),
        "metrics": {
            "cv": {"ADE_m": cv_ade_mean, "FDE_m": cv_fde_mean},
            "lstm": {"ADE_m": lstm_ade_mean, "FDE_m": lstm_fde_mean},
            "adaptive": {"ADE_m": adapt_ade_mean, "FDE_m": adapt_fde_mean},
        },
        "wins": {
            "adaptive_vs_cv_ADE": adapt_vs_cv_ade_wins,
            "adaptive_vs_cv_FDE": adapt_vs_cv_fde_wins,
            "adaptive_vs_lstm_ADE": adapt_vs_lstm_ade_wins,
            "adaptive_vs_lstm_FDE": adapt_vs_lstm_fde_wins,
            "lstm_vs_cv_ADE": lstm_vs_cv_ade_wins,
            "lstm_vs_cv_FDE": lstm_vs_cv_fde_wins,
        },
        "latency_ms": {
            "mean": float(lat_arr.mean()),
            "median": float(np.median(lat_arr)),
            "p95": float(np.percentile(lat_arr, 95)),
            "max": float(lat_arr.max()),
        },
        "behavior_stratified": behavior_summary,
    }

    with SUMMARY_JSON.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n========== ROADWISE ADAPTIVE TEST-SET EVALUATION ==========")
    print(f"Test scenarios: {n} | Device: {DEVICE}")
    print(f"Fixed fusion weights (val-selected): {FUSION_WEIGHTS}")
    print("\n--- Overall Metrics (metres) ---")
    print(f"Constant Velocity : ADE = {cv_ade_mean:.4f} m | FDE = {cv_fde_mean:.4f} m")
    print(f"Raw RoadwiseLSTM  : ADE = {lstm_ade_mean:.4f} m | FDE = {lstm_fde_mean:.4f} m")
    print(f"Adaptive Fusion   : ADE = {adapt_ade_mean:.4f} m | FDE = {adapt_fde_mean:.4f} m")
    print("\n--- Scenario-Level Wins ---")
    print(f"Adaptive < CV   : ADE {adapt_vs_cv_ade_wins}/{n} ({100*adapt_vs_cv_ade_wins/n:.2f}%) | FDE {adapt_vs_cv_fde_wins}/{n} ({100*adapt_vs_cv_fde_wins/n:.2f}%)")
    print(f"Adaptive < LSTM : ADE {adapt_vs_lstm_ade_wins}/{n} ({100*adapt_vs_lstm_ade_wins/n:.2f}%) | FDE {adapt_vs_lstm_fde_wins}/{n} ({100*adapt_vs_lstm_fde_wins/n:.2f}%)")
    print(f"LSTM < CV       : ADE {lstm_vs_cv_ade_wins}/{n} ({100*lstm_vs_cv_ade_wins/n:.2f}%) | FDE {lstm_vs_cv_fde_wins}/{n} ({100*lstm_vs_cv_fde_wins/n:.2f}%)")
    print("\n--- Behavior-Stratified Results ---")
    for beh, stats in behavior_summary.items():
        print(
            f"{beh:14s} (n={stats['count']:3d}, w={stats['fusion_lstm_weight']:.1f}) | "
            f"CV ADE={stats['cv_ADE']:.4f}, LSTM ADE={stats['lstm_ADE']:.4f}, "
            f"Adaptive ADE={stats['adaptive_ADE']:.4f} | "
            f"CV FDE={stats['cv_FDE']:.4f}, LSTM FDE={stats['lstm_FDE']:.4f}, "
            f"Adaptive FDE={stats['adaptive_FDE']:.4f} | "
            f"Adapt<CV ADE wins={stats['adaptive_beats_cv_ADE_wins']}/{stats['count']}"
        )
    print("\n--- Single-Sample Cached Inference Latency ---")
    print(
        f"Mean: {summary['latency_ms']['mean']:.3f} ms | "
        f"Median: {summary['latency_ms']['median']:.3f} ms | "
        f"P95: {summary['latency_ms']['p95']:.3f} ms"
    )
    print(f"\nSaved: {RESULTS_CSV.relative_to(PROJECT_ROOT)}")
    print(f"Saved: {SUMMARY_JSON.relative_to(PROJECT_ROOT)}")
    return summary


if __name__ == "__main__":
    main()
