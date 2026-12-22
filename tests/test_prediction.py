from vehicle.state import VehicleState
from prediction.constant_velocity import predict_position


def test_constant_velocity_prediction():

    car = VehicleState("CAR_01", 0, 0, 10, 0)

    x, y = predict_position(car, 3)

    assert x == 30
    assert y == 0