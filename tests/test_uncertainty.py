import numpy as np

from vehicle.state import VehicleState
from prediction.multi_hypothesis import predict_multiple
from prediction.uncertainty import calculate_uncertainty


def test_uncertainty():

    state = VehicleState(
        vehicle_id="V1",
        x=0,
        y=0,
        vx=10,
        vy=0,
        heading=0
    )

    predictions = predict_multiple(state)

    result = calculate_uncertainty(predictions)

    assert result["mean_trajectory"].shape == (30, 2)

    assert result["variance"].shape == (30, 2)

    assert result["uncertainty"].shape == (30,)

    assert np.all(result["uncertainty"] >= 0)

    assert result["maximum_uncertainty"] >= 0