import csv
import math
from pathlib import Path

import numpy as np
import pytest

from evaluation.analyze_shadow_logs import analyze_shadow_logs
from evaluation.evaluate_adaptive_test import _displacement_metrics


def test_displacement_metrics():
    pred = np.array([[1.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    target = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    ade, fde = _displacement_metrics(pred, target)
    assert math.isclose(ade, 3.0, abs_tol=1e-6)
    assert math.isclose(fde, 5.0, abs_tol=1e-6)


def test_analyze_shadow_logs_summary(tmp_path):
    step_path = tmp_path / "shadow_steps.csv"
    eval_path = tmp_path / "delayed_eval.csv"

    with step_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sim_time_s", "status", "ego_x", "ego_y", "ego_vx", "ego_vy",
            "ego_speed_mps", "ego_heading_rad", "num_detections",
            "num_active_tracks", "num_valid_traffic", "targets_json",
            "pred_behavior", "pred_lstm_weight", "pred_cv_weight",
            "mean_uncertainty", "max_uncertainty", "expected_risk",
            "worst_case_risk", "min_separation_m", "planner_min_distance_m",
            "proposed_action", "approved_action", "intervention", "latency_ms",
        ])
        writer.writerow([
            0.1, "NORMAL", -120.0, 6.875, -15.0, 0.0, 15.0, math.pi,
            0, 0, 0, "[]", "unavailable", 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, "", "", "accelerate", "accelerate", False, 0.5,
        ])
        writer.writerow([
            0.2, "INTERVENTION", -121.5, 6.875, -15.0, 0.0, 15.0, math.pi,
            2, 2, 2, "[]", "stable", 0.2, 0.8, 1.5, 2.0,
            0.6, 0.9, 3.5, 3.8, "maintain", "brake", True, 5.5,
        ])
        writer.writerow([
            0.3, "INVALID_EGO", "", "", "", "", "", "",
            0, 0, 0, "[]", "none", 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, "", "", "none", "none", False, 0.1,
        ])

    with eval_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "track_id", "t_pred_s", "t_eval_s", "behavior", "lstm_weight",
            "matched_steps", "final_horizon_s", "ade_m", "fde_m",
            "cv_ade_m", "cv_fde_m",
        ])
        writer.writerow([1, 5.0, 8.0, "stable", 0.2, 30, 3.0, 1.2, 2.0, 1.5, 2.5])
        writer.writerow([2, 5.1, 8.1, "changing_speed", 0.4, 30, 3.0, 1.8, 2.4, 1.6, 2.2])

    summary = analyze_shadow_logs(tmp_path)
    assert summary["steps"]["total"] == 3
    assert summary["steps"]["valid_ego"] == 2
    assert summary["steps"]["invalid_ego"] == 1
    assert summary["planner_and_supervisor"]["intervention_count"] == 1
    assert math.isclose(summary["planner_and_supervisor"]["intervention_rate"], 0.5)
    assert summary["risk_and_separation"]["min_separation_m_min"] == 3.5
    assert summary["risk_and_separation"]["steps_below_4m_separation"] == 1
    assert summary["data_quality"]["missing_separation_steps"] == 2
    assert summary["delayed_prediction_eval"]["completed_forecasts"] == 2
    assert summary["delayed_prediction_eval"]["adaptive_beats_cv_ade_wins"] == 1
    assert math.isclose(summary["delayed_prediction_eval"]["ade_m_mean"], 1.5)


def test_analyze_shadow_logs_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_shadow_logs(tmp_path)
