"""Unit tests for P7 Stage A: GRU_v3 -> Planner interface, conformal calibration, and safety gates."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from control.safety_interfaces import (
    ActuatorLimits,
    BlindZoneMonitor,
    CommandSafetyLimiter,
    ControlCommand,
    EmergencyStopWatchdog,
    LaneChangeHysteresis,
    SideSensorEvidence,
)
from perception.radar_tracker import WorldRadarTracker
from planning.risk_aware_planner import choose_action
from prediction.forecast_interface import (
    CALIBRATION_PATH,
    ConformalCalibrationParams,
    build_traffic_forecasts,
    calibrate_sigma_trajectory,
    load_conformal_calibration,
)
from prediction.predictor_v3 import predict_with_v3_model_batch
from safety.road_geometry import DEFAULT_HIGHWAY_GEOMETRY
from simulation.webots.controllers.roadwise_controller.roadwise_controller import (
    ShadowModeLogger,
    ShadowModePipeline,
)
from vehicle.state import VehicleState


def test_p7_conformal_calibration_conditions_on_all_factors():
    params = load_conformal_calibration(CALIBRATION_PATH)
    assert CALIBRATION_PATH.is_file()
    assert params.val_samples_used == 780  # 480 HW val + 300 AV2 val only

    raw_sig = np.full((30, 2), 0.50, dtype=np.float64)
    clean_high = calibrate_sigma_trajectory(raw_sig, params, kalman_unc_m=0.0, track_quality="high", coasting=False, behavior="stable")
    med_qual = calibrate_sigma_trajectory(raw_sig, params, kalman_unc_m=0.0, track_quality="medium", coasting=False, behavior="stable")
    coasting = calibrate_sigma_trajectory(raw_sig, params, kalman_unc_m=0.8, track_quality="high", coasting=True, coasting_duration_s=1.0, behavior="stable")
    sudden_brk = calibrate_sigma_trajectory(raw_sig, params, kalman_unc_m=0.0, track_quality="high", coasting=False, behavior="changing_speed", sudden_braking=True)
    reacq = calibrate_sigma_trajectory(raw_sig, params, kalman_unc_m=0.0, track_quality="high", reacquired=True, behavior="stable")

    assert np.all(np.isfinite(clean_high)) and np.all(clean_high > 0.0)
    assert float(med_qual.mean()) > float(clean_high.mean())
    assert float(coasting.mean()) > float(clean_high.mean())
    assert float(sudden_brk.mean()) > float(clean_high.mean())
    assert float(reacq.mean()) > float(clean_high.mean())
    # Horizon growth (2.0 s >= 0.5 s)
    assert float(clean_high[19].mean()) >= float(clean_high[4].mean())


def test_p7_gru_v3_explicit_forecast_drives_planner_action_and_falls_back_cleanly():
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
    # Adjacent lane lead car slower (-14 m/s) cutting into ego lane according to GRU_v3,
    # whereas parallel CV keeps it clear in lane y=10.6!
    lead = VehicleState("T1", -122.0, 10.6, -14.0, 0.0, math.pi, 4.8, 1.9, "car")
    pts_cut_in = [(-122.0 - 14.0 * (0.1 * k), 10.6 - 0.14 * k) for k in range(1, 31)]
    sig_30 = np.full((30, 2), 0.35, dtype=np.float64)

    fc_gru = build_traffic_forecasts(
        [lead],
        horizon=15,
        dt=0.2,
        v3_predictions=[{"world_gru_v3_prediction": pts_cut_in, "v3_sigma": sig_30, "behavior": "changing_speed"}],
    )
    assert fc_gru[0].prediction_source == "gru_v3_calibrated"
    assert len(fc_gru[0].hypotheses) == 5 and fc_gru[0].hypotheses[0].name == "gru_v3_nominal"

    act_gru, res_gru = choose_action(ego, [lead], traffic_forecasts=fc_gru, road_geometry=DEFAULT_HIGHWAY_GEOMETRY)
    assert res_gru[act_gru]["prediction_source"] == "gru_v3_calibrated"
    assert res_gru["accelerate"]["expected_risk"] > 0.0

    # Without GRU_v3 (failure / NaN fallback), cleanly uses CV fallback without crashing
    fc_bad = build_traffic_forecasts([lead], horizon=15, dt=0.2, v3_predictions=[{"world_gru_v3_prediction": [[float("nan"), 0.0]] * 30, "v3_sigma": sig_30}])
    assert fc_bad[0].prediction_source == "cv_fallback"
    act_fb, res_fb = choose_action(ego, [lead], traffic_forecasts=fc_bad, road_geometry=DEFAULT_HIGHWAY_GEOMETRY)
    assert res_fb[act_fb]["prediction_source"] == "cv_fallback"


def test_p7_blind_zone_unknown_conservative_veto_and_hysteresis():
    bzm = BlindZoneMonitor(min_side_clearance_m=2.2, min_rear_side_clearance_m=6.0, max_sensor_age_s=0.25)

    # Missing coverage -> UNKNOWN -> conservatively vetoes lane change without fabricating detections
    act, st, vetoed = bzm.veto_action("move_left", 1.0, None)
    assert st == {"left": "UNKNOWN", "right": "UNKNOWN"}
    assert vetoed is True and act == "maintain"

    # Stale reading -> UNKNOWN -> vetoed
    stale = SideSensorEvidence(timestamp_s=0.5, left_clear_m=4.0, right_clear_m=4.0, rear_left_clear_m=10.0, rear_right_clear_m=10.0)
    act_st, st_st, vetoed_st = bzm.veto_action("move_right", 1.0, stale)
    assert st_st["right"] == "UNKNOWN" and vetoed_st is True and act_st == "maintain"

    # Left occupied, right clear
    ev = SideSensorEvidence(timestamp_s=1.0, left_clear_m=1.4, right_clear_m=3.8, rear_left_clear_m=9.0, rear_right_clear_m=9.5)
    act_l, st_l, vetoed_l = bzm.veto_action("move_left", 1.0, ev)
    assert st_l["left"] == "OCCUPIED" and vetoed_l is True and act_l == "maintain"
    act_r, st_r, vetoed_r = bzm.veto_action("move_right", 1.0, ev)
    assert st_r["right"] == "CLEAR" and vetoed_r is False and act_r == "move_right"

    # Lane change dwell & abort hysteresis
    hyst = LaneChangeHysteresis(min_dwell_s=0.8, cooldown_s=0.8)
    a1, h1 = hyst.filter_action("move_left", 1.0)
    assert a1 == "move_left" and h1 is False
    # Next step 0.2s later requesting maintain is held until min_dwell passes
    a2, h2 = hyst.filter_action("maintain", 1.2)
    assert a2 == "move_left" and h2 is True
    # Safety brake aborts active maneuver immediately
    a3, h3 = hyst.filter_action("brake", 1.3)
    assert a3 == "brake" and h3 is True


def test_p7_command_limiter_and_independent_estop_watchdog():
    lim = CommandSafetyLimiter(
        ActuatorLimits(max_speed_mps=5.0, max_accel_mps2=2.0, max_decel_mps2=4.0, max_jerk_mps3=5.0, max_steering_rad=0.4, max_steering_slew_rad_s=0.25)
    )
    # Valid command hits speed, accel, and steering clamps cleanly
    cmd = ControlCommand(target_speed_mps=12.0, longitudinal_accel_mps2=3.5, steering_angle_rad=0.6, timestamp_s=1.0, validity_duration_s=0.25)
    out1, ok1, r1 = lim.validate_and_limit(cmd, now_s=1.05, ego_valid=True, sensor_fresh=True)
    assert ok1 and r1 == "OK"
    assert math.isclose(out1.target_speed_mps, 5.0)
    assert math.isclose(out1.longitudinal_accel_mps2, 2.0)
    assert math.isclose(out1.steering_angle_rad, 0.4)

    # Next command 0.1s later must obey jerk & steering slew limits
    cmd2 = ControlCommand(target_speed_mps=4.0, longitudinal_accel_mps2=-4.0, steering_angle_rad=-0.4, timestamp_s=1.10, validity_duration_s=0.25)
    out2, ok2, _ = lim.validate_and_limit(cmd2, now_s=1.15)
    assert ok2
    assert out2.longitudinal_accel_mps2 >= 2.0 - 5.0 * 0.1 - 1e-9
    assert out2.steering_angle_rad >= 0.4 - 0.25 * 0.1 - 1e-9

    # Non-finite, stale, and invalid-ego commands rejected to safe-stop
    bad_nan = ControlCommand(float("nan"), 0.0, 0.0, 1.2)
    stop_nan, ok_nan, reason_nan = lim.validate_and_limit(bad_nan, now_s=1.2)
    assert not ok_nan and stop_nan.target_speed_mps == 0.0 and stop_nan.estop_active and reason_nan == "NONFINITE_COMMAND"

    stale = ControlCommand(3.0, 0.0, 0.0, 0.5, validity_duration_s=0.2)
    stop_st, ok_st, r_st = lim.validate_and_limit(stale, now_s=1.3)
    assert not ok_st and stop_st.target_speed_mps == 0.0 and r_st == "STALE_COMMAND"

    # Independent EmergencyStopWatchdog
    wd = EmergencyStopWatchdog(max_planner_gap_s=0.25, max_sensor_gap_s=0.25, hard_front_distance_m=4.0)
    ego_moving = VehicleState("EGO", -120.0, 6.875, -4.0, 0.0, math.pi)
    wd.kick_sensors(1.0)
    wd.kick_planner(1.0)
    es0, _ = wd.check(1.1, ego_moving, front_clearance_m=15.0)
    assert es0 is False

    # Planner stall triggers independent latched E-stop even if sensors are kicked
    wd.kick_sensors(1.4)
    es_hb, r_hb = wd.check(1.4, ego_moving, front_clearance_m=15.0)
    assert es_hb is True and r_hb == "WATCHDOG_PLANNER_TIMEOUT"

    # Cannot recover while vehicle is still moving
    assert wd.recover(1.5, ego_moving, sensor_fresh=True) is False
    ego_stopped = VehicleState("EGO", -120.0, 6.875, 0.0, 0.0, math.pi)
    assert wd.recover(1.6, ego_stopped, sensor_fresh=True) is True


def test_p7_shadow_pipeline_uses_gru_v3_and_logs_stage_a_fields(tmp_path):
    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
    det = {"distance": 25.0, "azimuth": 0.0, "radial_speed": 2.0, "received_power": -40.0}
    tracks = []
    for k in range(55):
        t = (k + 1) * 0.1
        ego = VehicleState("EGO", -100.0 - 20.0 * t, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
        tracks = tracker.update([det], ego, t)

    lg = ShadowModeLogger(log_dir=tmp_path, flush_every=5, enable_frame_log=True)
    pipe = ShadowModePipeline(
        logger=lg,
        road_bounds=(1.25, 12.5),
        road_geometry=DEFAULT_HIGHWAY_GEOMETRY,
        v3_batch_predictor_fn=predict_with_v3_model_batch,
    )
    rec = pipe.step(
        timestamp=5.5,
        ego_state=ego,
        active_tracks=tracks,
        num_detections=1,
        tracker=tracker,
        detections=[det],
        side_sensor_evidence=SideSensorEvidence(5.5, left_clear_m=4.0, right_clear_m=4.0, rear_left_clear_m=10.0, rear_right_clear_m=10.0),
        front_clearance_m=19.0,
    )
    lg.close()
    assert rec["planner_prediction_source"] == "gru_v3_calibrated"
    assert rec["blind_zone_left"] == "CLEAR" and rec["blind_zone_right"] == "CLEAR"
    assert rec["watchdog_estop"] is False and rec["cmd_valid"] is True
