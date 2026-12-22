import csv
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from perception.ego_estimator import EgoStateEstimator
from perception.frames import DEFAULT_EXTRINSICS, body_to_world_point
from perception.radar_tracker import WorldRadarTracker
from vehicle.state import VehicleState


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTROLLER_PATH = (
    PROJECT_ROOT
    / "simulation"
    / "webots"
    / "controllers"
    / "roadwise_controller"
    / "roadwise_controller.py"
)


def _load_controller_module():
    spec = importlib.util.spec_from_file_location(
        "roadwise_webots_controller", CONTROLLER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rc = _load_controller_module()


def test_shadow_pipeline_end_to_end_with_delayed_eval_and_logging(tmp_path):
    ego_est = EgoStateEstimator(initial_heading=math.pi)
    tracker = WorldRadarTracker()
    ml_bundle = rc.load_roadwise_lstm()
    assert ml_bundle is not None

    logger = rc.ShadowModeLogger(log_dir=tmp_path, flush_every=1)
    pipeline = rc.ShadowModePipeline(ml_bundle=ml_bundle, logger=logger)

    ego_x, ego_y, ego_vx = -120.0, 6.875, -20.0
    lead_x, lead_y, lead_vx = -164.11, 6.875, -18.0  # Closing at 2 m/s
    records = []

    try:
        # Run 8.6 seconds at 100 Hz; trigger shadow pipeline every 0.1 s (10 Hz).
        for step in range(1, 861):
            t = step * 0.01
            ego_x += ego_vx * 0.01
            lead_x += lead_vx * 0.01
            gps_x, gps_y = body_to_world_point(
                DEFAULT_EXTRINSICS.gps_offset_x, 0.0, ego_x, ego_y, math.pi
            )
            ego_state = ego_est.update(
                [gps_x, gps_y, 0.3], timestamp=t, speed_kmh=abs(ego_vx) * 3.6
            )

            radar_x = ego_x - DEFAULT_EXTRINSICS.radar_offset_x
            dist = abs(lead_x - radar_x)
            det = {
                "distance": dist,
                "azimuth": 0.0,
                "radial_speed": (lead_vx - ego_vx) * (-1.0),
                "received_power": -40.0,
            }
            active_tracks = tracker.update([det], ego_state, t)

            if step % 10 == 0:
                rec = pipeline.step(
                    timestamp=t,
                    ego_state=ego_state,
                    active_tracks=active_tracks,
                    num_detections=1,
                )
                records.append(rec)
    finally:
        logger.close()

    assert len(records) == 86
    # After 5s warmup, adaptive LSTM runs and sets valid behavior + weights.
    mature_records = [r for r in records if r["pred_behavior"] != "unavailable"]
    assert len(mature_records) >= 30
    last = records[-1]
    assert last["pred_behavior"] in {"stable", "changing_speed", "turning"}
    assert math.isclose(
        last["pred_lstm_weight"] + last["pred_cv_weight"], 1.0, abs_tol=1e-3
    )
    assert last["num_valid_traffic"] == 1
    assert last["proposed_action"] in rc.ACTIONS
    assert last["approved_action"] in rc.ACTIONS
    assert isinstance(last["latency_ms"], float) and last["latency_ms"] >= 0.0

    # Verify structured step CSV & target snapshot JSON
    with logger.step_path.open("r", encoding="utf-8") as f:
        step_rows = list(csv.DictReader(f))
    assert len(step_rows) == 86
    targets = json.loads(step_rows[-1]["targets_json"])
    assert len(targets) == 1
    assert targets[0]["id"].startswith("R")

    # Verify delayed ground-truth evaluation fired after 3.0s horizon elapsed
    with logger.eval_path.open("r", encoding="utf-8") as f:
        eval_rows = list(csv.DictReader(f))
    assert len(eval_rows) >= 1
    ev0 = eval_rows[0]
    assert int(ev0["matched_steps"]) >= 5
    assert math.isfinite(float(ev0["ade_m"])) and float(ev0["ade_m"]) >= 0.0
    assert math.isfinite(float(ev0["fde_m"])) and float(ev0["fde_m"]) >= 0.0


def test_shadow_pipeline_empty_radar_detections(tmp_path):
    logger = rc.ShadowModeLogger(log_dir=tmp_path)
    pipeline = rc.ShadowModePipeline(logger=logger)
    ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)

    rec = pipeline.step(timestamp=1.0, ego_state=ego, active_tracks=[], num_detections=0)
    logger.close()

    assert rec["status"] == "NORMAL"
    assert rec["num_detections"] == 0
    assert rec["num_active_tracks"] == 0
    assert rec["num_valid_traffic"] == 0
    assert rec["expected_risk"] == 0.0
    assert rec["worst_case_risk"] == 0.0
    assert rec["min_separation_m"] == ""
    assert rec["proposed_action"] == "accelerate"
    assert rec["approved_action"] == "accelerate"
    assert rec["intervention"] is False
    assert rec["latency_ms"] >= 0.0


def test_shadow_pipeline_filters_invalid_and_stale_tracks(tmp_path):
    logger = rc.ShadowModeLogger(log_dir=tmp_path)
    pipeline = rc.ShadowModePipeline(logger=logger, max_track_age=0.5)
    ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)

    stale_track = SimpleNamespace(
        track_id=1,
        last_seen=0.1,  # 0.9 s old at t=1.0 > 0.5 s
        x=-140.0,
        y=6.875,
        to_vehicle_state=lambda: VehicleState("R1", -140.0, 6.875, -15.0, 0.0, math.pi),
    )
    nan_track = SimpleNamespace(
        track_id=2,
        last_seen=1.0,
        x=float("nan"),
        y=6.875,
        to_vehicle_state=lambda: VehicleState("R2", float("nan"), 6.875, -15.0, 0.0, math.pi),
    )
    valid_track = SimpleNamespace(
        track_id=3,
        last_seen=1.0,
        x=-200.0,
        y=6.875,
        to_vehicle_state=lambda: VehicleState("R3", -200.0, 6.875, -15.0, 0.0, math.pi),
    )

    rec = pipeline.step(
        timestamp=1.0,
        ego_state=ego,
        active_tracks=[stale_track, nan_track, valid_track],
        num_detections=3,
    )
    logger.close()

    assert rec["num_active_tracks"] == 3
    assert rec["num_valid_traffic"] == 1
    targets = json.loads(rec["targets_json"])
    assert [t["id"] for t in targets] == ["R3"]


def test_shadow_pipeline_invalid_ego_and_non_finite_timestamp(tmp_path):
    logger = rc.ShadowModeLogger(log_dir=tmp_path)
    pipeline = rc.ShadowModePipeline(logger=logger)

    rec_none = pipeline.step(timestamp=1.0, ego_state=None, active_tracks=[])
    assert rec_none["status"] == "INVALID_EGO"
    assert rec_none["proposed_action"] == "none"
    assert rec_none["approved_action"] == "none"

    bad_ego = VehicleState("EGO", float("nan"), 6.875, -15.0, 0.0, heading=math.pi)
    rec_nan = pipeline.step(timestamp=1.1, ego_state=bad_ego, active_tracks=[])
    assert rec_nan["status"] == "INVALID_EGO"

    good_ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)
    rec_bad_t = pipeline.step(timestamp=float("nan"), ego_state=good_ego, active_tracks=[])
    assert rec_bad_t["status"] == "INVALID_EGO"
    logger.close()


def test_shadow_pipeline_planner_and_supervisor_intervention(monkeypatch, tmp_path):
    logger = rc.ShadowModeLogger(log_dir=tmp_path)
    pipeline = rc.ShadowModePipeline(logger=logger)
    ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)
    # Stopped obstacle 15 m ahead in -X: maintain is unsafe under CV supervisor.
    obs = VehicleState("R1", -135.0, 6.875, 0.0, 0.0, heading=math.pi)
    track = SimpleNamespace(
        track_id=1,
        last_seen=1.0,
        x=obs.x,
        y=obs.y,
        to_vehicle_state=lambda: obs,
    )

    # Simulate planner proposing an unsafe action so supervisor override is observed.
    monkeypatch.setattr(
        rc,
        "choose_action",
        lambda e, t: ("maintain", {"maintain": {"minimum_distance": 0.0}}),
    )
    rec = pipeline.step(timestamp=1.0, ego_state=ego, active_tracks=[track], num_detections=1)
    logger.close()

    assert rec["proposed_action"] == "maintain"
    assert rec["approved_action"] == "brake"
    assert rec["intervention"] is True
    assert rec["status"] == "INTERVENTION"
    assert rec["min_separation_m"] == 15.0


def test_shadow_pipeline_handles_prediction_failures_gracefully(tmp_path):
    logger = rc.ShadowModeLogger(log_dir=tmp_path)

    def failing_predictor(_history):
        raise RuntimeError("Simulated GPU failure")

    pipeline = rc.ShadowModePipeline(
        predictor_fn=failing_predictor, logger=logger
    )
    ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)
    hist_50 = np.zeros((50, 4), dtype=np.float32)
    hist_50[:, 2] = -15.0
    mature_track = SimpleNamespace(
        track_id=7,
        last_seen=5.0,
        x=-170.0,
        y=6.875,
        history=[(5.0, -170.0, 6.875, -15.0, 0.0)],
        make_lstm_history=lambda: hist_50,
        to_vehicle_state=lambda: VehicleState("R7", -170.0, 6.875, -15.0, 0.0, math.pi),
    )

    rec = pipeline.step(timestamp=5.0, ego_state=ego, active_tracks=[mature_track], num_detections=1)
    assert pipeline.prediction_failures == 1
    assert rec["pred_behavior"] == "unavailable"
    assert rec["proposed_action"] in rc.ACTIONS

    # Non-finite prediction values are also rejected safely without crashing.
    def nan_predictor(_history):
        arr = np.full((30, 2), np.nan, dtype=np.float32)
        return {
            "behavior": "stable",
            "prediction": arr,
            "lstm_weight": 0.2,
            "baseline_weight": 0.8,
        }

    pipeline2 = rc.ShadowModePipeline(predictor_fn=nan_predictor, logger=logger)
    rec2 = pipeline2.step(timestamp=5.1, ego_state=ego, active_tracks=[mature_track], num_detections=1)
    logger.close()

    assert pipeline2.prediction_failures == 1
    assert rec2["pred_behavior"] == "unavailable"
    assert rec2["proposed_action"] in rc.ACTIONS


def test_shadow_logger_bounds_and_oserror_safety(tmp_path):
    # Max rows cap prevents unbounded file growth
    logger = rc.ShadowModeLogger(log_dir=tmp_path / "bounded", max_rows=2, flush_every=1)
    pipeline = rc.ShadowModePipeline(logger=logger)
    ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)
    for i in range(5):
        pipeline.step(timestamp=0.1 * (i + 1), ego_state=ego, active_tracks=[])
    logger.close()

    assert logger.rows_written == 2
    with logger.step_path.open("r", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2

    # Unwritable path disables logger safely without raising
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("occupied", encoding="utf-8")
    bad_logger = rc.ShadowModeLogger(log_dir=blocking_file / "sub")
    assert bad_logger.disabled is True
    assert bad_logger.log_step({"sim_time_s": 0.1}) is False


def test_baseline_actuators_remain_shadow_mode_only():
    source = CONTROLLER_PATH.read_text(encoding="utf-8")
    assert "driver.setCruisingSpeed(speed)" in source
    assert "driver.setSteeringAngle(-angle)" in source
    assert "proposed_action" not in source.split("# 4. Existing baseline")[1]
    assert "approved_action" not in source.split("# 4. Existing baseline")[1]


def test_webots_vehicle_namespace_bridge(monkeypatch):
    import sys
    import types

    fake_webots_vehicle = types.ModuleType("vehicle")
    fake_webots_vehicle.Driver = object
    monkeypatch.setitem(sys.modules, "vehicle", fake_webots_vehicle)
    monkeypatch.delitem(sys.modules, "vehicle.state", raising=False)

    rc._bridge_webots_and_roadwise_vehicle_package()
    from vehicle.state import VehicleState as BridgedVehicleState

    vs = BridgedVehicleState("EGO", 0.0, 0.0, -10.0, 0.0, math.pi)
    assert vs.vehicle_id == "EGO"
    assert hasattr(fake_webots_vehicle, "state")


def test_min_external_radar_range_filters_self_reflection():
    assert rc.MIN_EXTERNAL_RADAR_RANGE_METRES >= 1.5
    detections = [
        {"distance": 1.0, "azimuth": -0.45, "radial_speed": 0.0, "received_power": -20.0},
        {"distance": 25.0, "azimuth": 0.05, "radial_speed": -5.0, "received_power": -40.0},
    ]
    external = [
        d for d in detections if d["distance"] > rc.MIN_EXTERNAL_RADAR_RANGE_METRES
    ]
    assert len(external) == 1
    assert external[0]["distance"] == 25.0
