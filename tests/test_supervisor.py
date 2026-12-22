from vehicle.state import VehicleState
from safety.supervisor import safety_check


def test_supervisor_allows_safe_action():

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

    result = safety_check(
        ego, traffic, "maintain"
    )

    assert result == "maintain"


def test_supervisor_rejects_unsafe_action():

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

    result = safety_check(
        ego, traffic, "maintain"
    )

    assert result == "brake"


def test_supervisor_rejects_invalid_action():

    ego = VehicleState(
        vehicle_id="EGO",
        x=0,
        y=0,
        vx=10,
        vy=0,
        heading=0
    )

    result = safety_check(
        ego, [], "fly"
    )

    assert result == "brake"