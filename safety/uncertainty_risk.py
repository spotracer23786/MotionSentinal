import numpy as np


def evaluate_uncertainty_risk(
    predictions,
    ego_x,
    ego_y,
    safe_distance=5.0
):

    results = []

    for hypothesis in predictions:

        positions = np.asarray(
            hypothesis.positions,
            dtype=np.float32
        )

        ego = np.array([ego_x, ego_y])

        distances = np.linalg.norm(
            positions - ego,
            axis=1
        )

        minimum_distance = float(distances.min())

        risk = max(
            0.0,
            (safe_distance - minimum_distance) / safe_distance
        )

        results.append({
            "hypothesis": hypothesis.name,
            "probability": hypothesis.probability,
            "minimum_distance": minimum_distance,
            "risk": risk
        })

    expected_risk = sum(
        r["probability"] * r["risk"]
        for r in results
    )

    worst_case_risk = max(
        r["risk"] for r in results
    )

    return {
        "hypothesis_risks": results,
        "expected_risk": float(expected_risk),
        "worst_case_risk": float(worst_case_risk)
    }