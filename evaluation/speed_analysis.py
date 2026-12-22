import numpy as np
import pandas as pd

DATA_PATH = "datasets/processed/roadwise_dataset_v2.npz"
RESULT_PATH = "evaluation/test_results.csv"

data = np.load(DATA_PATH)

inputs = data["inputs"]
test_indices = data["test_indices"]

results = pd.read_csv(RESULT_PATH)

# Calculate final observed vehicle speed
test_inputs = inputs[test_indices]

vx = test_inputs[:, -1, 2]
vy = test_inputs[:, -1, 3]

speed = np.sqrt(vx**2 + vy**2)

results["speed"] = speed

# Categorize scenarios
results["speed_category"] = pd.cut(
    results["speed"],
    bins=[-np.inf, 5, 15, np.inf],
    labels=["Low", "Medium", "High"]
)

print("\nROADWISE SPEED-BASED ERROR ANALYSIS")
print("===================================")

for category in ["Low", "Medium", "High"]:

    group = results[
        results["speed_category"] == category
    ]

    if len(group) == 0:
        continue

    print(f"\n{category} Speed")
    print("-----------------------")

    print("Scenarios:", len(group))
    print("Average speed:", round(group["speed"].mean(), 2), "m/s")

    print(
        "LSTM ADE:",
        round(group["lstm_ADE"].mean(), 4), "m"
    )

    print(
        "Baseline ADE:",
        round(group["baseline_ADE"].mean(), 4), "m"
    )

    print(
        "LSTM FDE:",
        round(group["lstm_FDE"].mean(), 4), "m"
    )

    print(
        "Baseline FDE:",
        round(group["baseline_FDE"].mean(), 4), "m"
    )

    wins = (
        group["lstm_ADE"] < group["baseline_ADE"]
    ).sum()

    print(
        "LSTM ADE wins:",
        wins,
        "/",
        len(group)
    )

# Save results
results.to_csv(
    "evaluation/speed_analysis.csv",
    index=False
)

print("\nSaved: evaluation/speed_analysis.csv")