
import numpy as np

from prediction.adaptive_predictor import (
    adaptive_predict,
    calculate_behavior,
    predict_constant_velocity
)


def test_constant_velocity_shape():
    history = np.zeros((50, 4))
    history[:, 2] = 5.0

    prediction = predict_constant_velocity(history)

    assert prediction.shape == (30, 2)


def test_stable_behavior():
    history = np.zeros((50, 4))
    history[:, 2] = 5.0

    assert calculate_behavior(history) == "stable"


def test_adaptive_prediction():
    history = np.zeros((50, 4))
    history[:, 2] = 5.0

    result = adaptive_predict(history, np.ones((30, 2)))

    assert result["prediction"].shape == (30, 2)
    assert result["behavior"] == "stable"
    assert result["lstm_weight"] == 0.2
    assert result["baseline_weight"] == 0.8


def test_weights_sum_to_one():
    history = np.zeros((50, 4))
    history[:, 2] = 5.0

    result = adaptive_predict(history, np.ones((30, 2)))

    assert np.isclose(
        result["lstm_weight"] + result["baseline_weight"],
        1.0
    )


def test_prediction_is_finite():
    history = np.zeros((50, 4))
    history[:, 2] = 5.0

    result = adaptive_predict(history, np.ones((30, 2)))

    assert np.isfinite(result["prediction"]).all()


def test_changing_speed_behavior():
    history = np.zeros((50, 4))
    history[:, 2] = np.linspace(2, 10, 50)

    assert calculate_behavior(history) == "changing_speed"


def test_turning_behavior():
    history = np.zeros((50, 4))

    angles = np.linspace(0, 2.0, 50)

    history[:, 2] = 5 * np.cos(angles)
    history[:, 3] = 5 * np.sin(angles)

    assert calculate_behavior(history) == "turning"


def test_adaptive_weights_for_turning():
    history = np.zeros((50, 4))

    angles = np.linspace(0, 2.0, 50)

    history[:, 2] = 5 * np.cos(angles)
    history[:, 3] = 5 * np.sin(angles)

    result = adaptive_predict(history, np.ones((30, 2)))

    assert result["behavior"] == "turning"
    assert result["lstm_weight"] == 0.2
    assert result["baseline_weight"] == 0.8
