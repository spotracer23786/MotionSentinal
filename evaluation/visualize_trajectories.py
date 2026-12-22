import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import random_split

from training.dataset import TrajectoryDataset
from training.model import RoadwiseLSTM


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def visualize():

    dataset = TrajectoryDataset(
        "datasets/processed/roadwise_train.npz"
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    _, val_data = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    history, future = val_data[0]

    checkpoint = torch.load(
        "checkpoints/roadwise_lstm.pth",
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

    with torch.no_grad():

        x = history.unsqueeze(0).to(DEVICE)

        x_normalized = (x - input_mean) / input_std

        prediction = model(x_normalized)

        prediction = prediction * target_std + target_mean

        prediction = prediction.squeeze(0).cpu().numpy()

    history = history.numpy()
    future = future.numpy()

    last_position = history[-1, :2]
    last_velocity = history[-1, 2:]

    steps = np.arange(1, 31).reshape(-1, 1)

    baseline = last_position + last_velocity * steps

    # Plot trajectories
    plt.figure(figsize=(10, 8))

    plt.plot(
        history[:, 0], history[:, 1],
        label="Observed trajectory",
        marker="."
    )

    plt.plot(
        future[:, 0], future[:, 1],
        label="Ground truth",
        marker="."
    )

    plt.plot(
        prediction[:, 0], prediction[:, 1],
        label="ROADWISE LSTM",
        marker="."
    )

    plt.plot(
        baseline[:, 0], baseline[:, 1],
        label="Constant velocity",
        linestyle="--"
    )

    plt.scatter(
        last_position[0],
        last_position[1],
        label="Last observed position"
    )

    plt.xlabel("X Position (metres)")
    plt.ylabel("Y Position (metres)")

    plt.title("ROADWISE Vehicle Trajectory Prediction")

    plt.legend()
    plt.grid(True)
    plt.axis("equal")

    output = Path("evaluation/plots")
    output.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output / "trajectory_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("Visualization saved successfully.")


if __name__ == "__main__":
    visualize()