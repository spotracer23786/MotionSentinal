import torch
import numpy as np
import pandas as pd

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

from model import RoadwiseLSTM


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_PATH = "datasets/processed/roadwise_dataset_v2.npz"

MODEL_PATH = "checkpoints/roadwise_lstm_v2.pth"

OUTPUT_PATH = Path("evaluation/test_results.csv")

DT = 0.1
BATCH_SIZE = 16


def calculate_metrics(predictions, targets):

    distances = torch.linalg.vector_norm(
        predictions - targets,
        dim=-1
    )

    ade = distances.mean(dim=1)
    fde = distances[:, -1]

    return ade, fde


def evaluate():

    # Load dataset
    data = np.load(DATA_PATH)

    inputs = torch.tensor(
        data["inputs"],
        dtype=torch.float32
    )

    targets = torch.tensor(
        data["targets"],
        dtype=torch.float32
    )

    scenario_ids = data["scenario_ids"]
    test_indices = data["test_indices"]

    # Load ONLY the reserved test scenarios
    x_test = inputs[test_indices]
    y_test = targets[test_indices]

    test_ids = scenario_ids[test_indices]

    print("Test scenarios:", len(test_indices))

    loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Load trained checkpoint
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

    lstm_predictions = []
    baseline_predictions = []
    actual_targets = []

    with torch.no_grad():

        for history, future in loader:

            history = history.to(DEVICE)
            future = future.to(DEVICE)

            # LSTM prediction
            normalized_history = (
                history - input_mean
            ) / input_std

            prediction = model(normalized_history)

            prediction = (
                prediction * target_std
            ) + target_mean

            # Constant velocity baseline
            last_position = history[:, -1, :2]
            last_velocity = history[:, -1, 2:]

            future_times = torch.arange(
                1, 31,
                device=DEVICE,
                dtype=history.dtype
            ).view(1, 30, 1) * DT

            baseline = (
                last_position.unsqueeze(1)
                + last_velocity.unsqueeze(1) * future_times
            )

            lstm_predictions.append(prediction.cpu())
            baseline_predictions.append(baseline.cpu())
            actual_targets.append(future.cpu())

    lstm_predictions = torch.cat(lstm_predictions)
    baseline_predictions = torch.cat(baseline_predictions)
    actual_targets = torch.cat(actual_targets)

    # Per-scenario metrics
    lstm_ade, lstm_fde = calculate_metrics(
        lstm_predictions,
        actual_targets
    )

    baseline_ade, baseline_fde = calculate_metrics(
        baseline_predictions,
        actual_targets
    )

    # Aggregate metrics
    lstm_ade_mean = lstm_ade.mean().item()
    lstm_fde_mean = lstm_fde.mean().item()

    baseline_ade_mean = baseline_ade.mean().item()
    baseline_fde_mean = baseline_fde.mean().item()

    ade_improvement = (
        (baseline_ade_mean - lstm_ade_mean)
        / baseline_ade_mean
    ) * 100

    fde_improvement = (
        (baseline_fde_mean - lstm_fde_mean)
        / baseline_fde_mean
    ) * 100

    # Save per-scenario results
    results = pd.DataFrame({
        "scenario_id": test_ids,
        "lstm_ADE": lstm_ade.numpy(),
        "lstm_FDE": lstm_fde.numpy(),
        "baseline_ADE": baseline_ade.numpy(),
        "baseline_FDE": baseline_fde.numpy()
    })

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Print report
    print("\n========== ROADWISE TEST RESULTS ==========")

    print("\nLSTM MODEL")
    print(f"ADE: {lstm_ade_mean:.4f} metres")
    print(f"FDE: {lstm_fde_mean:.4f} metres")

    print("\nCONSTANT VELOCITY BASELINE")
    print(f"ADE: {baseline_ade_mean:.4f} metres")
    print(f"FDE: {baseline_fde_mean:.4f} metres")

    print("\nIMPROVEMENT")
    print(f"ADE improvement: {ade_improvement:.2f}%")
    print(f"FDE improvement: {fde_improvement:.2f}%")

    print("\nRESULTS SAVED:", OUTPUT_PATH)

    print("\n============================================")


if __name__ == "__main__":
    evaluate()