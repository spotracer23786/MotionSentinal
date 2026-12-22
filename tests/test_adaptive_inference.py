
import numpy as np
from pathlib import Path

from prediction.adaptive_inference import (
    predict_with_adaptive_model,
    DEVICE
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_adaptive_lstm_inference():

    dataset_path = (
        PROJECT_ROOT
        / "datasets"
        / "processed"
        / "roadwise_dataset_v2.npz"
    )

    assert dataset_path.exists(), "Dataset not found"

    data = np.load(dataset_path)

    test_index = int(data["test_indices"][0])

    history = data["inputs"][test_index]

    result = predict_with_adaptive_model(history)

    # Check prediction dimensions
    assert result["prediction"].shape == (30, 2)

    # Check LSTM prediction dimensions
    assert result["lstm_prediction"].shape == (30, 2)

    # Check prediction values
    assert np.isfinite(result["prediction"]).all()

    assert np.isfinite(result["lstm_prediction"]).all()

    # Check behaviour classification
    assert result["behavior"] in [
        "stable",
        "turning",
        "changing_speed"
    ]

    # Check fusion weights
    assert np.isclose(
        result["lstm_weight"] + result["baseline_weight"],
        1.0
    )

    assert result["device"] == str(DEVICE)

    print("\nAdaptive inference successful")
    print("Behaviour:", result["behavior"])
    print("LSTM weight:", result["lstm_weight"])
    print("CV weight:", result["baseline_weight"])
    print("Prediction shape:", result["prediction"].shape)
    print("Device:", result["device"])