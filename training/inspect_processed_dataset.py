import numpy as np

DATA_PATH = "datasets/processed/roadwise_train.npz"

data = np.load(DATA_PATH)

print("Available arrays:", data.files)

inputs = data["inputs"]
targets = data["targets"]

print("\nDataset inspection")
print("------------------")

print("Number of scenarios:", len(inputs))
print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)

print("\nInput data type:", inputs.dtype)
print("Target data type:", targets.dtype)

print("\nInput finite:", np.isfinite(inputs).all())
print("Target finite:", np.isfinite(targets).all())

print("\nInput mean:", inputs.mean(axis=(0, 1)))
print("Input std:", inputs.std(axis=(0, 1)))

print("\nTarget mean:", targets.mean(axis=(0, 1)))
print("Target std:", targets.std(axis=(0, 1)))