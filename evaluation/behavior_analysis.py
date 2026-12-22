import numpy as np
import pandas as pd

DATA_PATH = "datasets/processed/roadwise_dataset_v2.npz"
RESULT_PATH = "evaluation/test_results.csv"

data = np.load(DATA_PATH)

inputs = data["inputs"]
test_indices = data["test_indices"]

results = pd.read_csv(RESULT_PATH)

test_inputs = inputs[test_indices]

# Velocity history
velocities = test_inputs[:, :, 2:4]

# Speed at every observed timestep
speeds = np.linalg.norm(velocities, axis=2)

# Average acceleration magnitude
acceleration = np.diff(speeds, axis=1) / 0.1
mean_acceleration = np.mean(
    np.abs(acceleration), axis=1
)

# Heading change using velocity direction
headings = np.arctan2(
    velocities[:, :, 1],
    velocities[:, :, 0]
)

heading_changes = np.diff(headings, axis=1)

# Wrap angle differences to [-pi, pi]
heading_changes = (
    heading_changes + np.pi
) % (2 * np.pi) - np.pi

mean_turning = np.mean(
    np.abs(heading_changes), axis=1
)

results["acceleration"] = mean_acceleration
results["turning"] = mean_turning

# Behaviour classification
results["behavior"] = "stable"

results.loc[
    results["acceleration"] > 0.5,
    "behavior"
] = "changing_speed"

results.loc[
    results["turning"] > 0.03,
    "behavior"
] = "turning"

print("\nROADWISE BEHAVIOUR ANALYSIS")
print("===========================")

for behavior in results["behavior"].unique():

    group = results[
        results["behavior"] == behavior
    ]

    print(f"\n{behavior.upper()}")

    print("Scenarios:", len(group))

    print(
        "LSTM ADE:",
        round(group["lstm_ADE"].mean(), 4)
    )

    print(
        "Baseline ADE:",
        round(group["baseline_ADE"].mean(), 4)
    )

    print(
        "LSTM FDE:",
        round(group["lstm_FDE"].mean(), 4)
    )

    print(
        "Baseline FDE:",
        round(group["baseline_FDE"].mean(), 4)
    )

results.to_csv(
    "evaluation/behavior_analysis.csv",
    index=False
)

print("\nSaved: evaluation/behavior_analysis.csv")