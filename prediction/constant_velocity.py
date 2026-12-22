from vehicle.state import VehicleState


def predict_position(state, time_seconds):

    predicted_x = state.x + state.vx * time_seconds
    predicted_y = state.y + state.vy * time_seconds

    return predicted_x, predicted_y