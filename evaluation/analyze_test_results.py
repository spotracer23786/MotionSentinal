import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = "evaluation/test_results.csv"

df = pd.read_csv(DATA_PATH)

print("\nROADWISE TEST ERROR ANALYSIS")
print("============================")

# Average performance
print("\nAverage metrics:")
print(df[[
    "lstm_ADE",
    "baseline_ADE",
    "lstm_FDE",
    "baseline_FDE"
]].mean())

# Scenario-level wins
ade_wins = (
    df["lstm_ADE"] < df["baseline_ADE"]
).sum()

fde_wins = (
    df["lstm_FDE"] < df["baseline_FDE"]
).sum()

print("\nScenario-level comparison:")
print("LSTM ADE wins:", ade_wins, "/", len(df))
print("LSTM FDE wins:", fde_wins, "/", len(df))

print(
    "ADE win percentage:",
    round(100 * ade_wins / len(df), 2), "%"
)

print(
    "FDE win percentage:",
    round(100 * fde_wins / len(df), 2), "%"
)

# Best and worst scenarios by LSTM ADE
print("\nBest 5 LSTM scenarios:")
print(
    df.nsmallest(5, "lstm_ADE")[
        ["scenario_id", "lstm_ADE", "baseline_ADE"]
    ]
)

print("\nWorst 5 LSTM scenarios:")
print(
    df.nlargest(5, "lstm_ADE")[
        ["scenario_id", "lstm_ADE", "baseline_ADE"]
    ]
)

# Error differences
df["ADE_difference"] = (
    df["lstm_ADE"] - df["baseline_ADE"]
)

df["FDE_difference"] = (
    df["lstm_FDE"] - df["baseline_FDE"]
)

print("\nError difference statistics:")
print(df[[
    "ADE_difference",
    "FDE_difference"
]].describe())

# Save enhanced analysis
output = Path("evaluation/test_error_analysis.csv")

df.to_csv(output, index=False)

print("\nAnalysis saved:", output)