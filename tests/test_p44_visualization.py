"""Tests for P4.4 Bird's-Eye Visualization, incremental live tailing, replay, and UI."""

import json
import math
from pathlib import Path
import time

import pytest

from visualization.app import RoadwiseVisualizerApp, export_headless_screenshot
from visualization.data_loader import ShadowExperimentLoader, discover_experiments
from visualization.frame_schema import SHADOW_FRAME_SCHEMA_VERSION
from visualization.renderer import BirdseyeRenderer, RenderConfig, ViewportTransform, render_dashboard_snapshot


def _sample_frame(step: int, t_s: float, tx: float, intervention: bool = False) -> dict:
    return {
        "schema_version": SHADOW_FRAME_SCHEMA_VERSION,
        "sim_time_s": t_s,
        "sim_step": step,
        "ego": {
            "x": -120.0 - 18.0 * t_s,
            "y": 6.875,
            "vx": -18.0,
            "vy": 0.0,
            "speed_mps": 18.0,
            "heading_rad": math.pi,
            "length": 4.93,
            "width": 1.86,
            "road_bounds": [1.25, 12.5],
        },
        "radar_detections": [
            {"x_world": tx, "y_world": 6.875, "distance": 20.0, "azimuth": 0.0, "radial_speed": 0.0, "received_power": -45.0}
        ],
        "sumo_eval_ground_truth": [
            {"sumo_id": "car_99", "x": tx, "y": 6.875, "length": 4.8, "width": 1.9, "vehicle_class": "car"}
        ],
        "tracks": [
            {
                "track_id": 7,
                "id": "R7",
                "eval_sumo_id": "car_99",
                "vehicle_class": "car",
                "length": 4.8,
                "width": 1.9,
                "x": tx,
                "y": 6.875,
                "vx": -18.0,
                "vy": 0.0,
                "heading_rad": math.pi,
                "confidence": 0.92,
                "coasting": False,
                "hits": 55,
                "age_s": 5.5,
                "position_uncertainty_m": 0.21,
                "mature": True,
                "trajectories": {
                    "behavior": "stable",
                    "lstm_weight": 0.2,
                    "baseline_weight": 0.8,
                    "cv": [[tx - 1.8 * k, 6.875] for k in range(1, 31)],
                    "lstm": [[tx - 1.5 * k, 6.875] for k in range(1, 31)],
                    "adaptive": [[tx - 1.74 * k, 6.875] for k in range(1, 31)],
                },
                "multi_hypotheses": [
                    {"name": "straight", "probability": 0.4, "positions": [[tx - 1.8 * k, 6.875] for k in range(1, 16)]}
                ],
                "risk": {
                    "expected_risk": 0.15,
                    "worst_case_risk": 0.35 if intervention else 0.15,
                    "minimum_distance_m": 15.0,
                    "min_footprint_clearance_m": 10.2,
                    "mean_uncertainty": 0.8,
                    "max_uncertainty": 1.6,
                },
            }
        ],
        "planner": {"proposed_action": "accelerate" if intervention else "maintain", "action_scores": {}, "road_bounds": [1.25, 12.5]},
        "supervisor": {"approved_action": "brake" if intervention else "maintain", "intervention": intervention, "status": "INTERVENTION" if intervention else "NORMAL"},
        "pipeline_counts": {"detections": 1, "active_tracks": 1, "valid_traffic": 1, "predicted_tracks": 1, "immature_tracks": 0, "invalid_tracks": 0, "rejected_tracks": 0},
        "latency_ms": {"total": 22.0, "prediction": 4.5, "risk_and_planning": 17.5},
    }


def test_incremental_live_tail_loader_and_replay_comparison(tmp_path):
    exp_dir = tmp_path / "shadow_20261220_999999"
    exp_dir.mkdir()
    frames_p = exp_dir / "shadow_frames.jsonl"

    # Write 5 complete frames + 1 truncated partial line to simulate active Webots flush
    line6 = json.dumps(_sample_frame(6, 0.5, -149.0, intervention=True))
    split_pos = len(line6) // 2
    loader = ShadowExperimentLoader(exp_dir)
    # Keep writer handle open across multiple polls to ensure Windows NTFS live tailing works
    with frames_p.open("wb") as wf:
        for k in range(5):
            wf.write((json.dumps(_sample_frame(k + 1, k * 0.1, -140.0 - 1.8 * k)) + "\n").encode("utf-8"))
        wf.write(line6[:split_pos].encode("utf-8"))
        wf.flush()

        added1 = loader.poll_new_data()
        assert added1 == 5
        assert len(loader.frames) == 5

        wf.write((line6[split_pos:] + "\n").encode("utf-8"))
        wf.flush()

        added2 = loader.poll_new_data()
        assert added2 == 1
        assert len(loader.frames) == 6
        assert loader.total_interventions == 1

    trails = loader.get_trails_at_frame(5)
    assert len(trails[7]) == 6

    rep_err = loader.compute_track_replay_errors(0, 7)
    assert rep_err["status"] == "evaluated"
    assert rep_err["matched_steps"] == 5
    assert rep_err["cv"]["ade_m"] == 0.0
    assert rep_err["lstm"]["ade_m"] > 0.0
    assert loader.get_delayed_eval_metrics()["available"] is False


def test_renderer_on_recorded_low_and_medium_experiments(tmp_path):
    exps = {e.name: e for e in discover_experiments() if e.has_frames}
    assert len(exps) >= 1

    renderer = BirdseyeRenderer()
    cfg = RenderConfig(width=1020, height=620)
    vp = ViewportTransform(1020, 620, -200.0, 2.0, 140.0)
    px, py = vp.world_to_px(-185.0, 6.875)
    wx, wy = vp.px_to_world(px, py)
    assert math.isclose(wx, -185.0, abs_tol=1e-6)
    assert math.isclose(wy, 6.875, abs_tol=1e-6)

    for exp_info in list(exps.values())[:2]:
        loader = ShadowExperimentLoader(exp_info.path)
        loader.poll_new_data()
        assert len(loader.frames) > 0

        # Pick a step with active tracks / mature tracks if present
        target_idx = next(
            (i for i, fr in enumerate(loader.frames) if (fr.get("pipeline_counts") or {}).get("predicted_tracks", 0) > 0),
            len(loader.frames) - 1,
        )
        t0 = time.perf_counter()
        img = render_dashboard_snapshot(loader, target_idx, cfg)
        render_ms = (time.perf_counter() - t0) * 1000.0
        assert img.size == (1020 + 380, 620)
        assert render_ms < 250.0  # crisp lightweight rendering

        out_png = tmp_path / f"{exp_info.name}.png"
        exported = export_headless_screenshot(exp_info.path, out_png, step_idx=target_idx)
        assert exported.is_file() and exported.stat().st_size > 10000


def test_tkinter_app_replay_and_live_mode_smoke(tmp_path):
    exp_dir = tmp_path / "shadow_20261220_888888"
    exp_dir.mkdir()
    frames_p = exp_dir / "shadow_frames.jsonl"
    with frames_p.open("w", encoding="utf-8") as f:
        for k in range(4):
            f.write(json.dumps(_sample_frame(k + 1, k * 0.1, -140.0 - 1.8 * k, intervention=(k == 2))) + "\n")

    app = RoadwiseVisualizerApp(log_dir=exp_dir, experiments_dir=tmp_path, live_mode=False)
    try:
        app.root.update_idletasks()
        app.root.update()
        assert len(app.loader.frames) == 4
        if app.playing:
            app._toggle_play()
        before_idx = app.current_idx
        app._step_delta(2)
        app.root.update()
        assert app.current_idx == min(3, before_idx + 2)

        # Switch to live mode, append a new frame, and verify polling picks it up
        app.live_var.set(True)
        app._on_toggle_live()
        with frames_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_sample_frame(5, 0.4, -147.2)) + "\n")
        added = app.loader.poll_new_data()
        assert added == 1
        app.current_idx = len(app.loader.frames) - 1
        app._render_current()
        assert app.current_idx == 4
    finally:
        app.root.destroy()
