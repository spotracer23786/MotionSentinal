
import numpy as np

from prediction.fusion_config import get_fusion_weight


def predict_constant_velocity(history, horizon=30, dt=0.1):
    last_position = history[-1, :2]
    last_velocity = history[-1, 2:4]

    times = np.arange(1, horizon + 1) * dt

    return last_position + times[:, None] * last_velocity


def calculate_behavior(history, dt=0.1):
    velocities = history[:, 2:4]
    speeds = np.linalg.norm(velocities, axis=1)

    acceleration = np.diff(speeds) / dt
    mean_acceleration = np.mean(np.abs(acceleration))

    headings = np.arctan2(velocities[:, 1], velocities[:, 0])
    heading_changes = np.diff(headings)

    heading_changes = (
        heading_changes + np.pi
    ) % (2 * np.pi) - np.pi

    mean_turning = np.mean(np.abs(heading_changes))

    if mean_turning > 0.03:
        return "turning"

    if mean_acceleration > 0.5:
        return "changing_speed"

    return "stable"


def adaptive_predict(history, lstm_prediction):
    behavior = calculate_behavior(history)

    baseline = predict_constant_velocity(history)

    lstm_weight = get_fusion_weight(behavior)
    baseline_weight = 1.0 - lstm_weight

    prediction = (
        lstm_weight * lstm_prediction
        + baseline_weight * baseline
    )

    return {
        "behavior": behavior,
        "prediction": prediction,
        "lstm_weight": lstm_weight,
        "baseline_weight": baseline_weight
    }
