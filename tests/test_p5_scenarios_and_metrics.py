"""Unit tests for Phase 5 scenario manifests, metrics, TTC, and acceptance gates."""

import csv
import json
import math
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_p5_scenarios import (
    compute_footprint_ttc,
    compute_horizon_prediction_errors,
    evaluate_key_actors_and_occlusion,
    evaluate_p5_run,
    evaluate_safety_and_responsiveness,
)
from perception.eval_attribution import SumoTrackEvaluator
from simulation.webots.worlds.scenarios.generate_scenarios import (
    SCENARIOS,
    _build_highway_net_xml,
    _build_routes_xml,
    validate_world_sumo_spawns,
)


P5_SCENARIO_SEEDS = {
    "high": 42,
    "moto_cutin": 43,
    "sudden_brake": 44,
    "lane_changes": 45,
    "merging": 46,
    "occlusion": 47,
    "dense_mixed": 48,
}


def test_p5_manifests_worlds_and_spawns_valid():
    worlds_dir = PROJECT_ROOT / "simulation" / "webots" / "worlds"
    scenarios_dir = worlds_dir / "scenarios"

    for name, expected_seed in P5_SCENARIO_SEEDS.items():
        spec = SCENARIOS[name]
        wbt_path = worlds_dir / f"{spec['world_name']}.wbt"
        manifest_path = scenarios_dir / name / "scenario_manifest.json"
        assert wbt_path.is_file()
        assert manifest_path.is_file()

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["seed"] == expected_seed
        assert math.isclose(manifest["ego_spawn"]["x"], -120.0)
        assert math.isclose(manifest["ego_spawn"]["y"], 6.875)
        assert Path(manifest["world_path"]).name == wbt_path.name

        stats = validate_world_sumo_spawns(wbt_path)
        assert stats["checked_spawns"] > 0


def test_p5_route_generation_deterministic_seed():
    net_xml = _build_highway_net_xml()
    r1 = _build_routes_xml(SCENARIOS["moto_cutin"], net_xml, seed=43)
    r2 = _build_routes_xml(SCENARIOS["moto_cutin"], net_xml, seed=43)
    assert r1 == r2
    assert 'id="p5_moto_cutin"' in r1


def test_sumo_track_evaluator_exposes_explicit_detection_rate():
    ev = SumoTrackEvaluator()
    ev.total_in_fov_obs = 100
    ev.matched_in_fov_obs = 80
    ev.missed_detections = 15
    summary = ev.summary()
    assert summary["detection_rate_denominator"] == "total_in_fov_obs"
    assert math.isclose(summary["detection_rate"], 0.85, abs_tol=1e-4)
    assert math.isclose(summary["track_continuity"], 0.80, abs_tol=1e-4)


def test_compute_footprint_ttc_cases():
    # 1. Head-on / rear-end longitudinal closure accounting for vehicle lengths
    # Ego center at 0 (L=5 -> front=+2.5), vx=20. Target center at 52.5 (L=5 -> rear=50), vx=10.
    # Gap = 47.5 m, closing speed = 10 m/s -> exact TTC = 4.75 s.
    ttc = compute_footprint_ttc(
        0.0, 0.0, 20.0, 0.0, 0.0, 5.0, 2.0,
        52.5, 0.0, 10.0, 0.0, 0.0, 5.0, 2.0,
    )
    assert math.isclose(ttc, 4.75, abs_tol=1e-3)

    # 2. Parallel lane vehicle moving slower ahead (lateral clearance > width sum) -> non-colliding inf
    ttc_parallel = compute_footprint_ttc(
        0.0, 0.0, 22.0, 0.0, 0.0, 4.9, 1.9,
        25.0, 3.8, 12.0, 0.0, 0.0, 8.0, 2.4,
    )
    assert math.isinf(ttc_parallel)

    # 3. Diverging / faster lead car -> inf
    ttc_div = compute_footprint_ttc(
        0.0, 0.0, 15.0, 0.0, 0.0, 4.9, 1.9,
        20.0, 0.0, 25.0, 0.0, 0.0, 4.8, 1.9,
    )
    assert math.isinf(ttc_div)

    # 4. Initial OBB overlap -> 0.0
    ttc_zero = compute_footprint_ttc(
        0.0, 0.0, 10.0, 0.0, 0.0, 4.9, 1.9,
        3.0, 0.0, 10.0, 0.0, 0.0, 4.8, 1.9,
    )
    assert ttc_zero == 0.0

    # 5. Non-finite input -> inf
    assert math.isinf(
        compute_footprint_ttc(
            float("nan"), 0.0, 10.0, 0.0, 0.0, 4.9, 1.9,
            20.0, 0.0, 10.0, 0.0, 0.0, 4.8, 1.9,
        )
    )


def _make_frame(t_s: float, risk: float, proposed: str, tx: float, tvx: float = -15.0) -> dict:
    return {
        "sim_time_s": t_s,
        "sim_step": int(round(t_s * 10)) + 1,
        "ego": {
            "x": -150.0,
            "y": 6.875,
            "vx": -22.0,
            "vy": 0.0,
            "heading_rad": math.pi,
            "length": 4.93,
            "width": 1.86,
        },
        "radar_detections": [{"x_world": tx, "y_world": 6.875}],
        "sumo_eval_ground_truth": [
            {"sumo_id": "p5_lead_brake", "x": tx, "y": 6.875, "length": 4.8, "width": 1.9, "vehicle_class": "car"}
        ],
        "tracks": [
            {
                "track_id": 1,
                "eval_sumo_id": "p5_lead_brake",
                "vehicle_class": "car",
                "length": 4.8,
                "width": 1.9,
                "x": tx,
                "y": 6.875,
                "vx": tvx,
                "vy": 0.0,
                "coasting": False,
                "mature": True,
                "position_uncertainty_m": 0.25,
                "trajectories": {
                    "cv": [[tx - 15.0 * (k + 1) * 0.1, 6.875] for k in range(30)],
                    "lstm": [[tx - 10.0 * (k + 1) * 0.1, 6.875] for k in range(30)],
                    "adaptive": [[tx - 12.5 * (k + 1) * 0.1, 6.875] for k in range(30)],
                },
                "risk": {"expected_risk": risk, "worst_case_risk": min(1.0, risk * 2.0)},
            }
        ],
        "planner": {"proposed_action": proposed, "action_scores": {}},
        "supervisor": {"approved_action": proposed, "intervention": False, "status": "NORMAL"},
    }


def test_detection_delay_modes_and_false_alarms():
    # Positive delay + false alarm before trigger
    frames_pos = [
        _make_frame(1.0, 0.25, "maintain", tx=-230.0, tvx=-22.0),  # pre-trigger false alarm (ttc=inf, clear>6m)
        _make_frame(7.5, 0.05, "maintain", tx=-210.0, tvx=-16.0),
        _make_frame(8.1, 0.32, "brake", tx=-175.0, tvx=-5.0),
    ]
    res_pos = evaluate_safety_and_responsiveness(frames_pos, trigger_time_s=7.5)
    assert math.isclose(res_pos["risk_detection_delay_s"], 0.6, abs_tol=1e-3)
    assert res_pos["risk_detection_status"] == "positive"
    assert res_pos["false_alarms_before_trigger"] == 1
    assert math.isclose(res_pos["brake_response_delay_s"], 0.6, abs_tol=1e-3)

    # Negative (early) delay & no brake response
    frames_neg = [
        _make_frame(7.0, 0.28, "maintain", tx=-185.0, tvx=-14.0),
        _make_frame(7.5, 0.35, "maintain", tx=-180.0, tvx=-14.0),
    ]
    res_neg = evaluate_safety_and_responsiveness(frames_neg, trigger_time_s=7.5)
    assert math.isclose(res_neg["risk_detection_delay_s"], -0.5, abs_tol=1e-3)
    assert res_neg["risk_detection_status"] == "negative_early"
    assert res_neg["brake_response_delay_s"] is None
    assert res_neg["brake_response_status"] == "no_brake_response"

    # No detection at all
    frames_none = [_make_frame(7.5, 0.02, "maintain", tx=-240.0, tvx=-25.0)]
    res_none = evaluate_safety_and_responsiveness(frames_none, trigger_time_s=7.5)
    assert res_none["risk_detection_status"] == "no_detection"


def test_horizon_prediction_errors_and_end_to_end_p5_eval(tmp_path: Path):
    log_dir = tmp_path / "shadow_test"
    log_dir.mkdir()

    # Build synthetic 3.2s log where target moves -15 m/s so CV matches exact movement
    frames = []
    fieldnames = [
        "sim_time_s", "sim_step", "status", "ego_x", "ego_y", "ego_vx", "ego_vy",
        "ego_speed_mps", "ego_heading_rad", "num_detections", "num_active_tracks",
        "num_valid_traffic", "predicted_tracks", "immature_tracks", "invalid_tracks",
        "prediction_rejected_tracks", "targets_json", "pred_behavior",
        "pred_lstm_weight", "pred_cv_weight", "mean_uncertainty", "max_uncertainty",
        "expected_risk", "worst_case_risk", "min_separation_m",
        "min_footprint_clearance_m", "planner_min_distance_m", "coasting_tracks",
        "implausible_velocity_rejections", "tracks_created", "tracks_expired",
        "in_fov_sumo_count", "matched_sumo_count", "sumo_id_switches",
        "sumo_reacquisitions", "sumo_missed_detections", "sumo_false_track_ids",
        "sumo_eval_json", "proposed_action", "approved_action", "intervention",
        "prediction_latency_ms", "latency_ms",
    ]

    with (log_dir / "shadow_steps.csv").open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for k in range(32):
            t_s = round(k * 0.1, 2)
            tx = -170.0 - 1.5 * k
            fr = _make_frame(
                t_s,
                0.30 if t_s >= 1.5 else 0.05,
                "brake" if t_s >= 1.5 else "maintain",
                tx=tx,
                tvx=-15.0 if t_s >= 1.5 else -22.0,
            )
            frames.append(fr)
            writer.writerow(
                {
                    "sim_time_s": t_s,
                    "sim_step": k + 1,
                    "status": "NORMAL",
                    "ego_x": -150.0,
                    "ego_y": 6.875,
                    "ego_vx": -22.0,
                    "ego_vy": 0.0,
                    "ego_speed_mps": 22.0,
                    "ego_heading_rad": math.pi,
                    "num_detections": 1,
                    "num_active_tracks": 1,
                    "num_valid_traffic": 1,
                    "predicted_tracks": 1,
                    "immature_tracks": 0,
                    "invalid_tracks": 0,
                    "prediction_rejected_tracks": 0,
                    "targets_json": "[]",
                    "pred_behavior": "straight",
                    "pred_lstm_weight": 0.5,
                    "pred_cv_weight": 0.5,
                    "mean_uncertainty": 0.3,
                    "max_uncertainty": 0.5,
                    "expected_risk": 0.30 if t_s >= 1.5 else 0.05,
                    "worst_case_risk": 0.60 if t_s >= 1.5 else 0.10,
                    "min_separation_m": 20.0,
                    "min_footprint_clearance_m": 15.0,
                    "planner_min_distance_m": 15.0,
                    "coasting_tracks": 0,
                    "implausible_velocity_rejections": 0,
                    "tracks_created": 1,
                    "tracks_expired": 0,
                    "in_fov_sumo_count": 1,
                    "matched_sumo_count": 1,
                    "sumo_id_switches": 0,
                    "sumo_reacquisitions": 0,
                    "sumo_missed_detections": 0,
                    "sumo_false_track_ids": 0,
                    "sumo_eval_json": json.dumps(
                        {"steps_evaluated": k + 1, "total_in_fov_obs": k + 1, "matched_in_fov_obs": k + 1, "detection_rate": 1.0, "track_continuity": 1.0, "id_switches": 0, "track_fragments": 0, "reacquisitions": 0, "missed_detections": 0}
                    ),
                    "proposed_action": "brake" if t_s >= 1.5 else "maintain",
                    "approved_action": "brake" if t_s >= 1.5 else "maintain",
                    "intervention": False,
                    "prediction_latency_ms": 2.0,
                    "latency_ms": 12.0,
                }
            )

    with (log_dir / "shadow_frames.jsonl").open("w", encoding="utf-8") as jf:
        for fr in frames:
            jf.write(json.dumps(fr) + "\n")
    (log_dir / "delayed_eval.csv").write_text("", encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "scenario_id": "S_SYNTH",
                "scenario_name": "synth",
                "seed": 44,
                "expected_trigger_time_s": 1.5,
                "key_actors": [{"sumo_id": "p5_lead_brake", "role": "lead", "vehicle_class": "car"}],
                "acceptance_criteria": {
                    "min_sim_duration_s": 2.5,
                    "min_detection_rate": 0.9,
                    "min_track_continuity": 0.9,
                    "max_p95_latency_ms": 50.0,
                    "require_key_actors_detected": True,
                    "require_risk_detection": True,
                },
            }
        ),
        encoding="utf-8",
    )

    h_err = compute_horizon_prediction_errors(frames)
    assert h_err["0.5s"]["count"] > 0
    assert math.isclose(h_err["1.0s"]["cv_error_m"], 0.0, abs_tol=1e-4)
    assert h_err["1.0s"]["lstm_error_m"] > h_err["1.0s"]["cv_error_m"]

    report = evaluate_p5_run(log_dir, manifest_path)
    assert report["acceptance_gates"]["passed"] is True
    assert math.isclose(report["safety_and_responsiveness"]["risk_detection_delay_s"], 0.0, abs_tol=1e-3)
