import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from training.model import RoadwiseLSTM
from prediction.adaptive_predictor import (
    calculate_behavior,
    predict_constant_velocity
)


DATA_PATH = PROJECT_ROOT / "datasets/processed/roadwise_dataset_v2.npz"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints/roadwise_lstm_v2.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_metrics(prediction, target):
    errors = np.linalg.norm(prediction - target, axis=2)

    ade = errors.mean()
    fde = errors[:, -1].mean()

    return ade, fde


def main():

    print("Loading validation dataset...")

    data = np.load(DATA_PATH)

    inputs = data["inputs"]
    targets = data["targets"]
    val_indices = data["val_indices"]

    x_val = inputs[val_indices]
    y_val = targets[val_indices]

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = RoadwiseLSTM().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    input_mean = checkpoint["input_mean"].to(DEVICE)
    input_std = checkpoint["input_std"].to(DEVICE)

    target_mean = checkpoint["target_mean"].to(DEVICE)
    target_std = checkpoint["target_std"].to(DEVICE)

    print("Running LSTM inference...")

    with torch.no_grad():

        x_tensor = torch.tensor(
            x_val,
            dtype=torch.float32,
            device=DEVICE
        )

        normalized_input = (
            x_tensor - input_mean
        ) / input_std

        normalized_prediction = model(normalized_input)

        lstm_predictions = (
            normalized_prediction * target_std + target_mean
        ).cpu().numpy()

    cv_predictions = np.array([
        predict_constant_velocity(history)
        for history in x_val
    ])

    behaviors = [
        calculate_behavior(history)
        for history in x_val
    ]

    print("\nValidation scenarios:", len(val_indices))

    cv_ade, cv_fde = calculate_metrics(cv_predictions, y_val)
    lstm_ade, lstm_fde = calculate_metrics(lstm_predictions, y_val)

    print("\nBASELINE COMPARISON")
    print("------------------------------")
    print(f"CV ADE:   {cv_ade:.4f} m")
    print(f"CV FDE:   {cv_fde:.4f} m")
    print(f"LSTM ADE: {lstm_ade:.4f} m")
    print(f"LSTM FDE: {lstm_fde:.4f} m")

    print("\nOPTIMIZING FUSION WEIGHTS ON VALIDATION DATA")
    print("--------------------------------------------")

    selected_weights = {}

    for behavior in ["stable", "changing_speed", "turning"]:

        indices = [
            i for i, value in enumerate(behaviors)
            if value == behavior
        ]

        if not indices:
            print(f"{behavior}: no scenarios")
            continue

        best_ade = float("inf")
        best_weight = 0.0

        for weight in np.arange(0.0, 1.01, 0.1):

            fused = (
                weight * lstm_predictions[indices]
                + (1 - weight) * cv_predictions[indices]
            )

            ade, _ = calculate_metrics(
                fused,
                y_val[indices]
            )

            if ade < best_ade:
                best_ade = ade
                best_weight = float(weight)

        selected_weights[behavior] = best_weight

        print(
            f"{behavior}: "
            f"LSTM weight={best_weight:.1f}, "
            f"CV weight={1-best_weight:.1f}, "
            f"ADE={best_ade:.4f} m, "
            f"scenarios={len(indices)}"
        )

    fused_predictions = np.zeros_like(lstm_predictions)

    for i, behavior in enumerate(behaviors):

        weight = selected_weights.get(behavior, 0.0)

        fused_predictions[i] = (
            weight * lstm_predictions[i]
            + (1 - weight) * cv_predictions[i]
        )

    adaptive_ade, adaptive_fde = calculate_metrics(
        fused_predictions,
        y_val
    )

    print("\nFINAL VALIDATION COMPARISON")
    print("--------------------------------")
    print(f"CV ADE:       {cv_ade:.4f} m")
    print(f"LSTM ADE:     {lstm_ade:.4f} m")
    print(f"Adaptive ADE: {adaptive_ade:.4f} m")

    print(f"\nCV FDE:       {cv_fde:.4f} m")
    print(f"LSTM FDE:     {lstm_fde:.4f} m")
    print(f"Adaptive FDE: {adaptive_fde:.4f} m")

    print("\nSelected weights:", selected_weights)

    np.savez(
        PROJECT_ROOT / "evaluation/adaptive_validation_results.npz",
        selected_weights=selected_weights,
        adaptive_ade=adaptive_ade,
        adaptive_fde=adaptive_fde,
        cv_ade=cv_ade,
        cv_fde=cv_fde,
        lstm_ade=lstm_ade,
        lstm_fde=lstm_fde
    )

    print("\nValidation completed.")
    print("Results saved.")


if __name__ == "__main__":
    main()