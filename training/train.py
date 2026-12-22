import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from model import RoadwiseLSTM


# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_PATH = "datasets/processed/roadwise_dataset_v2.npz"

CHECKPOINT_PATH = Path(
    "checkpoints/roadwise_lstm_v2.pth"
)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


def train_model():

    # Load dataset
    data = np.load(DATA_PATH)

    inputs = torch.tensor(
        data["inputs"], dtype=torch.float32
    )

    targets = torch.tensor(
        data["targets"], dtype=torch.float32
    )

    train_indices = data["train_indices"]
    val_indices = data["val_indices"]
    test_indices = data["test_indices"]

    # Verify split sizes and separation
    assert len(set(train_indices) & set(val_indices)) == 0
    assert len(set(train_indices) & set(test_indices)) == 0
    assert len(set(val_indices) & set(test_indices)) == 0

    print("Training scenarios:", len(train_indices))
    print("Validation scenarios:", len(val_indices))
    print("Test scenarios reserved:", len(test_indices))

    # Select training and validation data
    x_train = inputs[train_indices]
    y_train = targets[train_indices]

    x_val = inputs[val_indices]
    y_val = targets[val_indices]

    # Calculate normalization using training data only
    input_mean = x_train.mean(dim=(0, 1))
    input_std = x_train.std(dim=(0, 1)).clamp(min=1e-6)

    target_mean = y_train.mean(dim=(0, 1))
    target_std = y_train.std(dim=(0, 1)).clamp(min=1e-6)

    # Normalize datasets
    x_train = (x_train - input_mean) / input_std
    y_train = (y_train - target_mean) / target_std

    x_val = (x_val - input_mean) / input_std
    y_val = (y_val - target_mean) / target_std

    # Data loaders
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Initialize model
    model = RoadwiseLSTM().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.MSELoss()

    best_val_loss = float("inf")

    print("\nTraining device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Training loop
    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for history, future in train_loader:

            history = history.to(DEVICE)
            future = future.to(DEVICE)

            optimizer.zero_grad()

            prediction = model(history)

            loss = criterion(prediction, future)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for history, future in val_loader:

                history = history.to(DEVICE)
                future = future.to(DEVICE)

                prediction = model(history)

                loss = criterion(prediction, future)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} "
            f"Validation Loss: {val_loss:.6f}"
        )

        # Save best validation checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            CHECKPOINT_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_mean": input_mean,
                    "input_std": input_std,
                    "target_mean": target_mean,
                    "target_std": target_std,
                    "best_val_loss": best_val_loss,
                    "epochs": epoch + 1,
                    "seed": SEED,
                    "train_size": len(train_indices),
                    "val_size": len(val_indices),
                    "test_size": len(test_indices)
                },
                CHECKPOINT_PATH
            )

    print("\nTraining completed.")
    print("Best validation loss:", best_val_loss)
    print("Checkpoint saved:", CHECKPOINT_PATH)


if __name__ == "__main__":
    train_model()