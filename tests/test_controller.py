from vehicle.state import VehicleState
from control.vehicle_controller import apply_control


def test_vehicle_moves_forward():

    ego = VehicleState("EGO", 0, 0, 10, 0)

    updated = apply_control(ego, "maintain", 1.0)

    assert updated.x > ego.x


def test_vehicle_accelerates():

    ego = VehicleState("EGO", 0, 0, 10, 0)

    updated = apply_control(ego, "accelerate", 1.0)

    assert updated.speed > ego.speed


def test_speed_limit():

    ego = VehicleState("EGO", 0, 0, 19.9, 0)

    updated = apply_control(ego, "accelerate", 1.0)

    assert updated.speed <= 20.0