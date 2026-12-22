from vehicle.state import VehicleState
from safety.collision_risk import closest_approach


def test_collision_prediction():

    ego = VehicleState("EGO", 0, 0, 10, 0)
    target = VehicleState("CAR", 30, 0, 0, 0)

    result = closest_approach(ego, target)

    assert result["distance"] == 0
    assert result["collision_risk"] is True