from vehicle.state import VehicleState
from control.closed_loop import run_simulation


def test_closed_loop_simulation():

    ego = VehicleState("EGO", 0, 0, 10, 0)

    traffic = [
        VehicleState("CAR", 100, 0, 5, 0)
    ]

    history = run_simulation(
        ego, traffic, duration=5.0
    )

    assert len(history) == 50
    assert history[-1]["x"] > 0