import torch
from torch.utils.data import DataLoader, random_split

from training.dataset import TrajectoryDataset
from training.model import RoadwiseLSTM

from evaluation.prediction_metrics import (
    calculate_ade,
    calculate_fde
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_benchmark():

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

    loader = DataLoader(val_data, batch_size=16)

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

    all_predictions = []
    all_targets = []
    all_baselines = []

    with torch.no_grad():

        for history, future in loader:

            history = history.to(DEVICE)
            future = future.to(DEVICE)

            normalized = (history - input_mean) / input_std

            prediction = model(normalized)
            prediction = prediction * target_std + target_mean

            last_position = history[:, -1, :2]
            last_velocity = history[:, -1, 2:]

            steps = torch.arange(
                1, 31, device=DEVICE
            ).view(1, 30, 1)

            baseline = (
                last_position.unsqueeze(1)
                + last_velocity.unsqueeze(1) * steps
            )

            all_predictions.append(prediction.cpu())
            all_targets.append(future.cpu())
            all_baselines.append(baseline.cpu())

    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    baselines = torch.cat(all_baselines)

    print("\n========== ROADWISE BENCHMARK ==========")

    print("\nLSTM")
    print("ADE:", round(calculate_ade(predictions, targets), 4), "m")
    print("FDE:", round(calculate_fde(predictions, targets), 4), "m")

    print("\nCONSTANT VELOCITY")
    print("ADE:", round(calculate_ade(baselines, targets), 4), "m")
    print("FDE:", round(calculate_fde(baselines, targets), 4), "m")


if __name__ == "__main__":
    run_benchmark()