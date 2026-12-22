import math
from unittest.mock import patch

import numpy as np
import pytest

from control.vehicle_controller import apply_control
from planning.risk_aware_planner import (
    ACTIONS,
    choose_action,
    evaluate_action,
    simulate_vehicle,
)
from prediction.adaptive_inference import (
    _MODEL_CACHE,
    load_adaptive_model,
    predict_with_adaptive_model,
)
from prediction.multi_hypothesis import predict_multiple
from safety.integrated_risk import evaluate_traffic_risk
from safety.supervisor import safety_check
from vehicle.state import VehicleState


HEADINGS = [0.0, math.pi / 2.0, math.pi, -math.pi / 2.0]


@pytest.mark.parametrize("heading", HEADINGS)
def test_multi_hypothesis_rotates_with_heading(heading):
    speed = 10.0
    vx, vy = speed * math.cos(heading), speed * math.sin(heading)
    state = VehicleState("V1", 0.0, 0.0, vx, vy, heading=heading)
    preds = {h.name: h for h in predict_multiple(state, horizon=10, dt=0.1)}

    # Expected world displacements for straight, accelerate, brake, left, right
    straight_end = preds["straight"].positions[-1]
    accel_end = preds["accelerate"].positions[-1]
    brake_end = preds["brake"].positions[-1]
    left_end = preds["turn_left"].positions[-1]
    right_end = preds["turn_right"].positions[-1]

    fwd_x, fwd_y = math.cos(heading), math.sin(heading)
    left_x, left_y = -math.sin(heading), math.cos(heading)

    # Accelerate goes further forward along heading than straight; brake goes less far.
    prog_straight = straight_end[0] * fwd_x + straight_end[1] * fwd_y
    prog_accel = accel_end[0] * fwd_x + accel_end[1] * fwd_y
    prog_brake = brake_end[0] * fwd_x + brake_end[1] * fwd_y
    assert prog_accel > prog_straight > prog_brake > 0.0

    # Turn left shifts toward +Y_body (left vector); turn right shifts opposite.
    lat_left = left_end[0] * left_x + left_end[1] * left_y
    lat_right = right_end[0] * left_x + right_end[1] * left_y
    assert lat_left > 0.0
    assert lat_right < 0.0
    assert math.isclose(lat_left, -lat_right, abs_tol=1e-6)


@pytest.mark.parametrize("heading", HEADINGS)
def test_apply_control_maneuvers_at_all_headings(heading):
    speed = 10.0
    vx, vy = speed * math.cos(heading), speed * math.sin(heading)
    ego = VehicleState("EGO", 0.0, 0.0, vx, vy, heading=heading)

    braked = apply_control(ego, "brake", dt=0.5)
    assert braked.speed < ego.speed

    accel = apply_control(ego, "accelerate", dt=0.5)
    assert accel.speed > ego.speed

    fwd_x, fwd_y = math.cos(heading), math.sin(heading)
    left_x, left_y = -math.sin(heading), math.cos(heading)

    moved_left = apply_control(ego, "move_left", dt=0.5)
    moved_right = apply_control(ego, "move_right", dt=0.5)
    assert (moved_left.vx * left_x + moved_left.vy * left_y) > 0.0
    assert (moved_right.vx * left_x + moved_right.vy * left_y) < 0.0
    assert (moved_left.vx * fwd_x + moved_left.vy * fwd_y) > 0.0


def test_braking_and_accelerating_in_negative_x():
    # Travelling along -X at 15 m/s (heading = pi)
    ego = VehicleState("EGO", -100.0, 6.875, -15.0, 0.0, heading=math.pi)

    braked = apply_control(ego, "brake", dt=1.0)
    assert math.isclose(braked.vx, -12.0, abs_tol=1e-9)
    assert braked.speed < ego.speed
    assert math.isclose(abs(braked.heading), math.pi, abs_tol=1e-9)

    accel = apply_control(ego, "accelerate", dt=1.0)
    assert math.isclose(accel.vx, -16.5, abs_tol=1e-9)
    assert accel.speed > ego.speed

    # Braking from low speed in -X stops cleanly without reversing into +X.
    slow_ego = VehicleState("EGO", -100.0, 6.875, -2.0, 0.0, heading=math.pi)
    stopped = apply_control(slow_ego, "brake", dt=2.0)
    assert stopped.vx <= 0.0
    assert math.isclose(stopped.speed, 0.0, abs_tol=1e-9)
    assert math.isclose(abs(stopped.heading), math.pi, abs_tol=1e-9)

    sim_x, sim_y = simulate_vehicle(slow_ego, *ACTIONS["brake"], t=3.0)
    # Max forward travel in -X before stopping is v^2/(2a) = 4/6 = 0.6667 m
    assert math.isclose(sim_x, -100.0 - (2.0 ** 2) / (2.0 * 3.0), abs_tol=1e-6)
    assert math.isclose(sim_y, 6.875, abs_tol=1e-9)


@pytest.mark.parametrize("heading", HEADINGS)
def test_planner_progress_follows_heading_not_positive_x(heading):
    speed = 10.0
    ego = VehicleState(
        "EGO",
        0.0,
        0.0,
        speed * math.cos(heading),
        speed * math.sin(heading),
        heading=heading,
    )
    res_maintain = evaluate_action(ego, [], *ACTIONS["maintain"])
    res_accel = evaluate_action(ego, [], *ACTIONS["accelerate"])
    res_brake = evaluate_action(ego, [], *ACTIONS["brake"])

    assert res_accel["score"] > res_maintain["score"] > res_brake["score"]
    action, _ = choose_action(ego, [])
    assert action == "accelerate"


def test_multiple_traffic_vehicles_expected_risk_bounded_and_monotonic():
    ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)

    # With 4.8 m OBB footprints, 18 m center spacing gives partial risk (< 1.0)
    # because accelerate/turn hypotheses remain clear while straight/brake close in.
    close_lead = VehicleState("T1", -138.0, 6.875, -10.0, 0.0, heading=math.pi)
    res_one = evaluate_action(ego, [close_lead], *ACTIONS["maintain"])
    assert 0.0 < res_one["expected_risk"] < 1.0
    assert 0.0 <= res_one["worst_case_risk"] <= 1.0

    # Adding a far vehicle with zero risk leaves expected_risk unchanged.
    far_car = VehicleState("T_FAR", -400.0, 10.6, -20.0, 0.0, heading=math.pi)
    res_one_plus_far = evaluate_action(
        ego, [close_lead, far_car], *ACTIONS["maintain"]
    )
    assert math.isclose(
        res_one_plus_far["expected_risk"], res_one["expected_risk"], abs_tol=1e-9
    )

    # Adding multiple nearby hazards stays bounded in [0, 1] and increases expected risk.
    second_hazard = VehicleState("T2", -130.0, 10.2, -10.0, 0.0, heading=math.pi)
    third_hazard = VehicleState("T3", -131.0, 3.6, -10.0, 0.0, heading=math.pi)
    res_three = evaluate_action(
        ego, [close_lead, second_hazard, third_hazard], *ACTIONS["maintain"]
    )
    assert 0.0 <= res_three["expected_risk"] <= 1.0
    assert 0.0 <= res_three["worst_case_risk"] <= 1.0
    assert res_three["expected_risk"] > res_one["expected_risk"]


def test_supervisor_and_planner_consistency_in_negative_x():
    ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)

    # 1. Stopped obstacle 15 m ahead in -X: maintain & accelerate collide -> brake.
    close_obs = VehicleState("OBS_CLOSE", -135.0, 6.875, 0.0, 0.0, heading=math.pi)
    assert safety_check(ego, [close_obs], "maintain") == "brake"
    assert safety_check(ego, [close_obs], "accelerate") == "brake"
    proposed_close, results_close = choose_action(ego, [close_obs])
    assert proposed_close == "brake"
    assert results_close["maintain"]["safe"] is False

    # 2. Adjacent vehicle in ego's RIGHT lane (Y=11.2 when heading=pi) driving alongside:
    #    move_right steers into +Y (rejected by supervisor), whereas move_left
    #    steers into -Y away from it (approved by supervisor).
    adj_right = VehicleState("ADJ_R", -120.0, 11.2, -15.0, 0.0, heading=math.pi)
    assert safety_check(ego, [adj_right], "move_right") == "brake"
    assert safety_check(ego, [adj_right], "move_left") == "move_left"
    assert safety_check(ego, [adj_right], "maintain") == "maintain"

    # 3. Boxed-in slow lead vehicle 25 m ahead at -10 m/s: planner chooses brake
    #    and supervisor approves brake.
    ego_10 = VehicleState("EGO", -120.0, 6.875, -10.0, 0.0, heading=math.pi)
    lead_25m = VehicleState("OBS2", -145.0, 6.875, 0.0, 0.0, heading=math.pi)
    assert safety_check(ego_10, [lead_25m], "maintain") == "brake"
    left_blocker = VehicleState("L", -125.0, 3.2, -10.0, 0.0, heading=math.pi)
    right_blocker = VehicleState("R", -125.0, 10.6, -10.0, 0.0, heading=math.pi)
    proposed_boxed, _ = choose_action(ego_10, [lead_25m, left_blocker, right_blocker])
    assert proposed_boxed == "brake"
    assert safety_check(ego_10, [lead_25m, left_blocker, right_blocker], proposed_boxed) == "brake"

    # 4. Planner and supervisor agree on safe accelerate/maintain when road is clear.
    far_ahead = VehicleState("FAR", -260.0, 6.875, -15.0, 0.0, heading=math.pi)
    proposed_clear, _ = choose_action(ego, [far_ahead])
    assert proposed_clear == "accelerate"
    assert safety_check(ego, [far_ahead], proposed_clear) == proposed_clear


def test_integrated_risk_with_ego_heading_pi():
    ego = VehicleState("EGO", -120.0, 6.875, -15.0, 0.0, heading=math.pi)
    lead = VehicleState("V1", -140.0, 6.875, -10.0, 0.0, heading=math.pi)

    risk_maintain = evaluate_traffic_risk(
        lead,
        ego_x=ego.x,
        ego_y=ego.y,
        ego_vx=ego.vx,
        ego_vy=ego.vy,
        ego_ax=ACTIONS["maintain"][0],
        ego_ay=ACTIONS["maintain"][1],
        ego_heading=ego.heading,
    )
    risk_brake = evaluate_traffic_risk(
        lead,
        ego_x=ego.x,
        ego_y=ego.y,
        ego_vx=ego.vx,
        ego_vy=ego.vy,
        ego_ax=ACTIONS["brake"][0],
        ego_ay=ACTIONS["brake"][1],
        ego_heading=ego.heading,
    )
    assert risk_brake["risk"]["minimum_distance"] > risk_maintain["risk"]["minimum_distance"]
    assert risk_brake["risk"]["expected_risk"] <= risk_maintain["risk"]["expected_risk"]


def test_adaptive_model_is_cached():
    _MODEL_CACHE.clear()
    m1, norm1 = load_adaptive_model()
    with patch("prediction.adaptive_inference.torch.load", side_effect=AssertionError("Reloaded!")):
        m2, norm2 = load_adaptive_model()
        assert m1 is m2
        assert norm1 is norm2

        history = np.zeros((50, 4), dtype=np.float32)
        history[:, 2] = -20.0
        result = predict_with_adaptive_model(history)
        assert result["prediction"].shape == (30, 2)
        assert np.isfinite(result["prediction"]).all()
