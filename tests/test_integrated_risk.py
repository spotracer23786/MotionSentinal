from vehicle.state import VehicleState
from safety.integrated_risk import evaluate_traffic_risk


def test_integrated_risk():

    vehicle = VehicleState(
        vehicle_id="V1",
        x=0,
        y=0,
        vx=10,
        vy=0,
        heading=0
    )

    result = evaluate_traffic_risk(
        vehicle,
        ego_x=20,
        ego_y=0
    )

    assert len(result["predictions"]) == 5

    assert result["uncertainty"]["mean_uncertainty"] >= 0

    assert 0 <= result["risk"]["expected_risk"] <= 1

    assert 0 <= result["risk"]["worst_case_risk"] <= 1