from vehicle.state import VehicleState
from planning.risk_aware_planner import (
    evaluate_action,
    choose_action,
    ACTIONS
)


def test_planner_evaluates_all_actions():

    ego = VehicleState(
        vehicle_id="EGO",
        x=0, y=0,
        vx=10, vy=0,
        heading=0
    )

    traffic = [
        VehicleState(
            vehicle_id="V1",
            x=30, y=0,
            vx=5, vy=0,
            heading=0
        )
    ]

    action, results = choose_action(ego, traffic)

    assert action in ACTIONS
    assert len(results) == len(ACTIONS)


def test_action_contains_risk_metrics():

    ego = VehicleState(
        vehicle_id="EGO",
        x=0, y=0,
        vx=10, vy=0,
        heading=0
    )

    traffic = [
        VehicleState(
            vehicle_id="V1",
            x=15, y=0,
            vx=5, vy=0,
            heading=0
        )
    ]

    result = evaluate_action(
        ego, traffic, 0.0, 0.0
    )

    assert "expected_risk" in result
    assert "worst_case_risk" in result
    assert "minimum_distance" in result
    assert 0 <= result["expected_risk"] <= 1
    assert 0 <= result["worst_case_risk"] <= 1