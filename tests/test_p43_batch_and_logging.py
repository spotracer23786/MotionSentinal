"""Unit and integration tests for P4.3 batched inference, logging, and evaluation."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.analyze_shadow_logs import analyze_shadow_logs
from perception.radar_tracker import WorldRadarTracker
from prediction.adaptive_inference import (
    predict_with_adaptive_model,
    predict_with_adaptive_model_batch,
)
from simulation.webots.controllers.roadwise_controller.roadwise_controller import (
    ShadowModeLogger,
    ShadowModePipeline,
    load_roadwise_lstm,
)
from vehicle.state import VehicleState
from visualization.frame_schema import SHADOW_FRAME_SCHEMA_VERSION


def _make_hist(vx: float = -18.0, vy: float = 0.0, accel: float = 0.0) -> np.ndarray:
    t = np.arange(50, dtype=np.float32) * 0.1
    v_x = vx + accel * t
    x = v_x * t - (v_x[-1] * t[-1])
    y = vy * t - (vy * t[-1])
    return np.stack([x, y, v_x, np.full_like(t, vy)], axis=1).astype(np.float32)


def test_predict_with_adaptive_model_batch_equivalence_and_invalid_slots():
    h0 = _make_hist(vx=-18.0, vy=0.0)
    h2 = _make_hist(vx=-22.0, vy=0.6, accel=0.8)
    nan_hist = np.full((50, 4), np.nan, dtype=np.float32)
    short_hist = np.zeros((12, 4), dtype=np.float32)

    s0 = predict_with_adaptive_model(h0)
    s2 = predict_with_adaptive_model(h2)
    batch = predict_with_adaptive_model_batch([h0, nan_hist, h2, None, short_hist])

    assert len(batch) == 5
    assert batch[1] is None and batch[3] is None and batch[4] is None
    assert batch[0]["behavior"] == s0["behavior"]
    assert batch[2]["behavior"] == s2["behavior"]
    assert np.allclose(batch[0]["prediction"], s0["prediction"], atol=1e-5)
    assert np.allclose(batch[2]["lstm_prediction"], s2["lstm_prediction"], atol=1e-5)


def test_shadow_pipeline_32_tracks_counts_and_rich_viz_schema(tmp_path):
    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -18.0, 0.0, heading=math.pi, length=4.93, width=1.86, vehicle_class="ego")

    # Build 33 mature radar tracks (> 32 mature prediction limit) + 2 immature tracks + 1 invalid mock
    mature_dets = []
    radar_wx0 = ego.x - 4.11
    for i in range(33):
        tx = -125.0 - (i // 3) * 9.0
        ty = [3.2, 6.875, 10.6][i % 3]
        dx, dy = tx - radar_wx0, ty - ego.y
        mature_dets.append(
            {
                "distance": math.hypot(dx, dy),
                "azimuth": -math.atan2(-dy, -dx),
                "radial_speed": 0.0,
                "received_power": -50.0,
            }
        )

    for k in range(52):
        t = (k + 1) * 0.1
        ego = VehicleState("EGO", -100.0 - 18.0 * t, 6.875, -18.0, 0.0, math.pi, 4.93, 1.86, "ego")
        tracks = tracker.update(mature_dets, ego, t)

    # Add 2 well-separated immature detections (hits=1)
    immature_dets = mature_dets + [
        {"distance": 132.0, "azimuth": 0.45, "radial_speed": 2.0, "received_power": -55.0},
        {"distance": 138.0, "azimuth": -0.45, "radial_speed": 2.0, "received_power": -55.0},
    ]
    ego = VehicleState("EGO", ego.x - 1.8, 6.875, -18.0, 0.0, math.pi, 4.93, 1.86, "ego")
    tracks = tracker.update(immature_dets, ego, 5.3)

    # Inject one corrupted track with NaN coordinate
    class _BadTrack:
        track_id = 999
        last_seen = 5.3
        hits = 5
        coasting = False

        def to_vehicle_state(self):
            return VehicleState("R999", float("nan"), 6.875, 0.0, 0.0, math.pi)

    ml_bundle = load_roadwise_lstm()
    logger = ShadowModeLogger(log_dir=tmp_path, flush_every=1)
    pipeline = ShadowModePipeline(
        ml_bundle=ml_bundle,
        logger=logger,
        road_bounds=(1.25, 12.5),
    )

    sumo_meta = [{"sumo_id": "car_1", "x": ego.x - 20.0, "y": 6.875, "length": 4.8, "width": 1.9, "vehicle_class": "car"}]
    rec = pipeline.step(
        timestamp=5.3,
        ego_state=ego,
        active_tracks=list(tracks) + [_BadTrack()],
        num_detections=len(immature_dets),
        tracker=tracker,
        sumo_metadata=sumo_meta,
        detections=immature_dets,
    )
    logger.close()

    assert rec["predicted_tracks"] == 32
    assert rec["immature_tracks"] >= 3  # 2 immature + 1 mature beyond top-32 cap
    assert rec["invalid_tracks"] == 1
    assert rec["num_valid_traffic"] == 35  # All valid tracks retained for planning/risk
    assert rec["prediction_latency_ms"] >= 0.0

    # Verify shadow_frames.jsonl schema
    frames_lines = (tmp_path / "shadow_frames.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(frames_lines) == 1
    frame = json.loads(frames_lines[0])
    assert frame["schema_version"] == SHADOW_FRAME_SCHEMA_VERSION
    assert frame["sim_step"] == 1
    assert len(frame["tracks"]) == 35
    assert len(frame["radar_detections"]) == len(immature_dets)
    assert frame["sumo_eval_ground_truth"][0]["sumo_id"] == "car_1"
    mature_entries = [t for t in frame["tracks"] if t["mature"]]
    assert len(mature_entries) == 32
    assert len(mature_entries[0]["trajectories"]["cv"]) == 30
    assert len(mature_entries[0]["trajectories"]["lstm"]) == 30
    assert len(mature_entries[0]["trajectories"]["adaptive"]) == 30
    assert len(mature_entries[0]["multi_hypotheses"]) == 5


def test_delayed_evaluator_tracks_cv_lstm_adaptive_and_stratification(tmp_path):
    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -18.0, 0.0, heading=math.pi)
    logger = ShadowModeLogger(log_dir=tmp_path, flush_every=1)
    pipeline = ShadowModePipeline(
        ml_bundle=load_roadwise_lstm(),
        logger=logger,
        road_bounds=(1.25, 12.5),
    )

    tx, ty, tvx = -135.0, 6.875, -18.0
    for step in range(95):
        t = (step + 1) * 0.1
        ego = VehicleState("EGO", ego.x - 1.8, 6.875, -18.0, 0.0, heading=math.pi)
        tx += tvx * 0.1
        # Simulate brief 2-step radar occlusion around step 60..61
        if step in (60, 61):
            dets = []
        else:
            radar_wx = ego.x - 4.11
            dx, dy = tx - radar_wx, ty - ego.y
            dets = [{"distance": math.hypot(dx, dy), "azimuth": -math.atan2(-dy, -dx), "radial_speed": 0.0, "received_power": -48.0}]
        tracks = tracker.update(dets, ego, t)
        tracker.attach_sumo_metadata(
            [{"sumo_id": "bus_1", "x": tx, "y": ty, "length": 10.0, "width": 2.5, "vehicle_class": "bus"}]
        )
        pipeline.step(t, ego, tracks, num_detections=len(dets), tracker=tracker, detections=dets)

    logger.close()

    eval_df = pd.read_csv(tmp_path / "delayed_eval.csv")
    assert len(eval_df) >= 5
    assert {"ade_m", "cv_ade_m", "lstm_ade_m", "vehicle_class", "track_quality", "had_coasting", "reacquired"}.issubset(eval_df.columns)
    assert eval_df["lstm_ade_m"].notna().all()

    summary = analyze_shadow_logs(tmp_path)
    de = summary["delayed_prediction_eval"]
    assert de["completed_forecasts"] == len(eval_df)
    assert de["lstm_ade_m_mean"] is not None
    assert "bus" in de["by_vehicle_class"]
    assert len(de["by_track_quality"]) >= 1
    assert len(de["by_occlusion"]) >= 1
    assert summary["prediction_pipeline"]["viz_frames_logged"] == 95
