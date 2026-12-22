import numpy as np

DATA_PATH = "datasets/processed/roadwise_dataset_v2.npz"

data = np.load(DATA_PATH)

inputs = data["inputs"]
targets = data["targets"]
scenario_ids = data["scenario_ids"]

train = data["train_indices"]
val = data["val_indices"]
test = data["test_indices"]

print("DATASET INTEGRITY CHECK")
print("-----------------------")

print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)

print("\nSplit sizes:")
print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))

# Check for overlapping indices
assert len(set(train) & set(val)) == 0
assert len(set(train) & set(test)) == 0
assert len(set(val) & set(test)) == 0

# Check complete coverage
all_indices = np.concatenate([train, val, test])

assert len(all_indices) == len(inputs)
assert len(np.unique(all_indices)) == len(inputs)

# Check unique scenario IDs
assert len(np.unique(scenario_ids)) == len(scenario_ids)

# Check numerical validity
assert np.isfinite(inputs).all()
assert np.isfinite(targets).all()

print("\nAll integrity checks PASSED.")
print("No overlapping scenarios.")
print("No missing scenarios.")
print("All scenario IDs are unique.")
print("No NaN or Inf values.")