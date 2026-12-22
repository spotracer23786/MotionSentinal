import numpy as np


def calculate_uncertainty(predictions):

    trajectories = np.array([
        hypothesis.positions
        for hypothesis in predictions
    ], dtype=np.float32)

    probabilities = np.array([
        hypothesis.probability
        for hypothesis in predictions
    ], dtype=np.float32)

    probabilities = probabilities / probabilities.sum()

    # Weighted mean trajectory
    mean_trajectory = np.average(
        trajectories,
        axis=0,
        weights=probabilities
    )

    # Weighted position variance
    variance = np.average(
        (trajectories - mean_trajectory) ** 2,
        axis=0,
        weights=probabilities
    )

    # Overall uncertainty at each timestep
    uncertainty = np.sqrt(variance.sum(axis=1))

    return {
        "mean_trajectory": mean_trajectory,
        "variance": variance,
        "uncertainty": uncertainty,
        "mean_uncertainty": float(uncertainty.mean()),
        "maximum_uncertainty": float(uncertainty.max())
    }