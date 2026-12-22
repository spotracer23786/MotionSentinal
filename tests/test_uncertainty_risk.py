from vehicle.state import VehicleState
from prediction.multi_hypothesis import predict_multiple
from safety.uncertainty_risk import evaluate_uncertainty_risk


def test_uncertainty_risk():

    state = VehicleState(
        vehicle_id="V1",
        x=0,
        y=0,
        vx=10,
        vy=0,
        heading=0
    )

    predictions = predict_multiple(state)

    result = evaluate_uncertainty_risk(
        predictions,
        ego_x=20,
        ego_y=0
    )

    assert len(result["hypothesis_risks"]) == 5
    assert 0 <= result["expected_risk"] <= 1
    assert 0 <= result["worst_case_risk"] <= 1