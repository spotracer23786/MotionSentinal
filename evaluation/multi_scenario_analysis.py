import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import random_split

from training.dataset import TrajectoryDataset
from training.model import RoadwiseLSTM


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_PATH = "datasets/processed/roadwise_train.npz"
MODEL_PATH = "checkpoints/roadwise_lstm.pth"

OUTPUT_DIR = Path("evaluation/plots/multi_scenario")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def displacement_error(prediction, target):

    distances = torch.linalg.vector_norm(
        prediction - target,
        dim=-1
    )

    return distances.mean().item(), distances[-1].item()


def plot_scenario(history, future, prediction, baseline, title, filename):

    plt.figure(figsize=(9, 7))

    plt.plot(history[:, 0], history[:, 1], label="Observed")
    plt.plot(future[:, 0], future[:, 1], label="Ground Truth")
    plt.plot(prediction[:, 0], prediction[:, 1], label="ROADWISE LSTM")
    plt.plot(
        baseline[:, 0], baseline[:, 1],
        "--", label="Constant Velocity"
    )

    plt.scatter(history[-1, 0], history[-1, 1], label="Last observed")

    plt.title(title)
    plt.xlabel("X Position (metres)")
    plt.ylabel("Y Position (metres)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    plt.savefig(OUTPUT_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close()


def main():

    dataset = TrajectoryDataset(DATA_PATH)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    _, val_data = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    checkpoint = torch.load(
        MODEL_PATH,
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

    results = []

    count = min(20, len(val_data))

    with torch.no_grad():

        for i in range(count):

            history, future = val_data[i]

            x = history.unsqueeze(0).to(DEVICE)

            normalized = (x - input_mean) / input_std

            prediction = model(normalized)
            prediction = prediction * target_std + target_mean

            prediction = prediction.squeeze(0).cpu()

            last_position = history[-1, :2]
            last_velocity = history[-1, 2:]

            steps = torch.arange(1, 31).float().unsqueeze(1)

            baseline = last_position + last_velocity * steps

            lstm_ade, lstm_fde = displacement_error(prediction, future)
            base_ade, base_fde = displacement_error(baseline, future)

            results.append({
                "scenario": i,
                "lstm_ADE": lstm_ade,
                "lstm_FDE": lstm_fde,
                "baseline_ADE": base_ade,
                "baseline_FDE": base_fde
            })

            if i == 0:
                plot_scenario(
                    history.numpy(),
                    future.numpy(),
                    prediction.numpy(),
                    baseline.numpy(),
                    f"ROADWISE Scenario {i}",
                    f"scenario_{i}.png"
                )

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT_DIR / "multi_scenario_results.csv",
        index=False
    )

    best = df.loc[df["lstm_ADE"].idxmin()]
    worst = df.loc[df["lstm_ADE"].idxmax()]

    print("\n========== MULTI-SCENARIO RESULTS ==========")

    print("Scenarios evaluated:", count)

    print("\nAverage LSTM ADE:", round(df["lstm_ADE"].mean(), 4))
    print("Average LSTM FDE:", round(df["lstm_FDE"].mean(), 4))

    print("\nAverage Baseline ADE:", round(df["baseline_ADE"].mean(), 4))
    print("Average Baseline FDE:", round(df["baseline_FDE"].mean(), 4))

    print("\nBest scenario:", int(best["scenario"]))
    print("Best ADE:", round(best["lstm_ADE"], 4))

    print("\nWorst scenario:", int(worst["scenario"]))
    print("Worst ADE:", round(worst["lstm_ADE"], 4))

    print("\nResults saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()