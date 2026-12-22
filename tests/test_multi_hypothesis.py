from vehicle.state import VehicleState
from prediction.multi_hypothesis import predict_multiple


def test_multiple_predictions():

    state = VehicleState(
        vehicle_id="V1",
        x=0,
        y=0,
        vx=10,
        vy=0,
        heading=0
    )

    predictions = predict_multiple(state)

    assert len(predictions) == 5

    for prediction in predictions:

        assert len(prediction.positions) == 30
        assert len(prediction.velocities) == 30

    total_probability = sum(
        p.probability for p in predictions
    )

    assert abs(total_probability - 1.0) < 1e-6