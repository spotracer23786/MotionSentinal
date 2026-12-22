from vehicle.state import VehicleState
from planning.risk_aware_planner import choose_action


def test_safe_road():

    ego = VehicleState("EGO", 0, 0, 10, 0)

    traffic = [
        VehicleState("CAR", 100, 0, 5, 0)
    ]

    action, results = choose_action(ego, traffic)

    assert action in results
    assert results[action]["safe"] is True