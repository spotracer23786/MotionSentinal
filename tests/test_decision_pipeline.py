from vehicle.state import VehicleState
from planning.risk_aware_planner import choose_action
from safety.supervisor import safety_check


def test_complete_decision_pipeline():

    ego = VehicleState(
        vehicle_id="EGO",
        x=0,
        y=0,
        vx=10,
        vy=0,
        heading=0
    )

    traffic = [
        VehicleState(
            vehicle_id="V1",
            x=100,
            y=50,
            vx=5,
            vy=0,
            heading=0
        )
    ]

    # Stage 1: Planner selects an action
    proposed_action, results = choose_action(
        ego, traffic
    )

    # Stage 2: Independent supervisor verifies the action
    approved_action = safety_check(
        ego, traffic, proposed_action
    )

    assert proposed_action in results

    assert approved_action in [
        "maintain",
        "brake",
        "accelerate",
        "move_left",
        "move_right"
    ]


def test_unsafe_action_is_overridden():

    ego = VehicleState(
        vehicle_id="EGO",
        x=0,
        y=0,
        vx=10,
        vy=0,
        heading=0
    )

    traffic = [
        VehicleState(
            vehicle_id="V1",
            x=10,
            y=0,
            vx=0,
            vy=0,
            heading=0
        )
    ]

    approved_action = safety_check(
        ego, traffic, "maintain"
    )

    assert approved_action == "brake"