import sys
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from torch.utils.data import DataLoader, TensorDataset

# Add ROADWISE project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from training.model import RoadwiseLSTM


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_PATH = "datasets/processed/roadwise_dataset_v2.npz"
MODEL_PATH = "checkpoints/roadwise_lstm_v2.pth"

DT = 0.1


def main():

    data = np.load(DATA_PATH)

    inputs = torch.tensor(
        data["inputs"],
        dtype=torch.float32
    )

    targets = torch.tensor(
        data["targets"],
        dtype=torch.float32
    )

    test_indices = data["test_indices"]

    x_test = inputs[test_indices]
    y_test = targets[test_indices]

    loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=16,
        shuffle=False
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = RoadwiseLSTM().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    input_mean = checkpoint["input_mean"].to(DEVICE)
    input_std = checkpoint["input_std"].to(DEVICE)

    target_mean = checkpoint["target_mean"].to(DEVICE)
    target_std = checkpoint["target_std"].to(DEVICE)

    lstm_errors = []
    baseline_errors = []

    with torch.no_grad():

        for history, future in loader:

            history = history.to(DEVICE)
            future = future.to(DEVICE)

            normalized = (
                history - input_mean
            ) / input_std

            prediction = model(normalized)

            prediction = (
                prediction * target_std
            ) + target_mean

            last_position = history[:, -1, :2]
            last_velocity = history[:, -1, 2:]

            times = torch.arange(
                1, 31,
                device=DEVICE,
                dtype=history.dtype
            ).view(1, 30, 1) * DT

            baseline = (
                last_position.unsqueeze(1)
                + last_velocity.unsqueeze(1) * times
            )

            lstm_distance = torch.linalg.vector_norm(
                prediction - future,
                dim=-1
            )

            baseline_distance = torch.linalg.vector_norm(
                baseline - future,
                dim=-1
            )

            lstm_errors.append(lstm_distance.cpu())
            baseline_errors.append(baseline_distance.cpu())

    lstm_errors = torch.cat(lstm_errors).numpy()
    baseline_errors = torch.cat(baseline_errors).numpy()

    lstm_mean = lstm_errors.mean(axis=0)
    baseline_mean = baseline_errors.mean(axis=0)

    results = pd.DataFrame({
        "time_seconds": np.arange(1, 31) * DT,
        "lstm_error_m": lstm_mean,
        "baseline_error_m": baseline_mean
    })

    results.to_csv(
        "evaluation/horizon_analysis.csv",
        index=False
    )

    print("\nPREDICTION HORIZON ANALYSIS")
    print("===========================")

    for index in [4, 9, 14, 19, 24, 29]:

        print(
            f"{(index + 1) * DT:.1f}s | "
            f"LSTM: {lstm_mean[index]:.4f} m | "
            f"Baseline: {baseline_mean[index]:.4f} m"
        )

    print("\nSaved: evaluation/horizon_analysis.csv")


if __name__ == "__main__":
    main()