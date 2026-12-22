import numpy as np
import torch
from pathlib import Path
from typing import Iterable, Optional

from training.model import RoadwiseLSTM
from prediction.adaptive_predictor import adaptive_predict


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "roadwise_lstm_v2.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

_MODEL_CACHE = {}


def _validate_history(history) -> np.ndarray:
    arr = np.asarray(history, dtype=np.float32)
    if arr.shape != (50, 4):
        raise ValueError("History must have shape (50, 4)")
    if not np.isfinite(arr).all():
        raise ValueError("History contains NaN or infinite values")
    return arr


def _build_prediction_result(
    history_arr: np.ndarray,
    lstm_prediction: np.ndarray,
) -> dict:
    result = adaptive_predict(history_arr, lstm_prediction)
    return {
        "behavior": result["behavior"],
        "prediction": result["prediction"],
        "lstm_prediction": lstm_prediction,
        "lstm_weight": result["lstm_weight"],
        "baseline_weight": result["baseline_weight"],
        "device": str(DEVICE),
    }


def load_adaptive_model(checkpoint_path=CHECKPOINT_PATH, use_cache=True):

    resolved_path = Path(checkpoint_path).resolve()
    if use_cache and resolved_path in _MODEL_CACHE:
        return _MODEL_CACHE[resolved_path]

    checkpoint = torch.load(
        resolved_path,
        map_location=DEVICE,
        weights_only=True
    )

    model = RoadwiseLSTM().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    normalization = {
        "input_mean": checkpoint["input_mean"].to(DEVICE),
        "input_std": checkpoint["input_std"].to(DEVICE),
        "target_mean": checkpoint["target_mean"].to(DEVICE),
        "target_std": checkpoint["target_std"].to(DEVICE)
    }

    if use_cache:
        _MODEL_CACHE[resolved_path] = (model, normalization)

    return model, normalization


def predict_with_adaptive_model(history, checkpoint_path=CHECKPOINT_PATH, use_cache=True):
    """Run single-track adaptive RoadwiseLSTM + CV fusion."""
    history_arr = _validate_history(history)
    results = predict_with_adaptive_model_batch(
        [history_arr],
        checkpoint_path=checkpoint_path,
        use_cache=use_cache,
    )
    if results[0] is None:
        raise ValueError("Adaptive prediction failed for input history")
    return results[0]


def predict_with_adaptive_model_batch(
    histories: Iterable,
    checkpoint_path=CHECKPOINT_PATH,
    use_cache: bool = True,
) -> list[Optional[dict]]:
    """Run one batched GPU/CPU forward pass across multiple (50, 4) histories.

    Invalid or non-finite entries receive ``None`` at their original index without
    disrupting valid tracks or altering track-to-prediction correspondence.
    """
    raw_list = list(histories)
    if not raw_list:
        return []

    valid_indices: list[int] = []
    valid_arrays: list[np.ndarray] = []
    outputs: list[Optional[dict]] = [None] * len(raw_list)

    for idx, item in enumerate(raw_list):
        if item is None:
            continue
        try:
            valid_arrays.append(_validate_history(item))
            valid_indices.append(idx)
        except (TypeError, ValueError):
            continue

    if not valid_arrays:
        return outputs

    model, normalization = load_adaptive_model(
        checkpoint_path=checkpoint_path,
        use_cache=use_cache,
    )

    batch_np = np.stack(valid_arrays, axis=0)
    input_tensor = torch.from_numpy(batch_np).to(device=DEVICE, dtype=torch.float32)
    input_tensor = (
        input_tensor - normalization["input_mean"]
    ) / normalization["input_std"]

    with torch.no_grad():
        normalized_prediction = model(input_tensor)
        lstm_predictions = (
            normalized_prediction * normalization["target_std"]
            + normalization["target_mean"]
        )

    lstm_predictions_np = lstm_predictions.detach().cpu().numpy()

    for pos_idx, orig_idx in enumerate(valid_indices):
        lstm_pred = lstm_predictions_np[pos_idx]
        if not np.isfinite(lstm_pred).all():
            continue
        outputs[orig_idx] = _build_prediction_result(valid_arrays[pos_idx], lstm_pred)

    return outputs