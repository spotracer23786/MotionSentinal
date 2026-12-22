"""Batched inference & behavior-adaptive fusion for RoadwiseGRU_v3 (P6.4).

Completely separate from prediction/adaptive_inference.py and
checkpoints/roadwise_lstm_v2.pth so P5 models remain frozen.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch

from prediction.adaptive_predictor import calculate_behavior, predict_constant_velocity
from training.model_v3 import RoadwiseGRU_v3

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_V3_PATH = PROJECT_ROOT / "checkpoints" / "roadwise_v3_highway.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Versioned v3 fusion weights (behavior -> v3 neural weight; complement goes to CV)
FUSION_WEIGHTS_V3 = {
    "stable": 0.35,
    "changing_speed": 0.65,
    "turning": 0.60,
}

_MODEL_CACHE_V3: dict[Path, tuple[RoadwiseGRU_v3, dict]] = {}


def _validate_history(history) -> np.ndarray:
    arr = np.asarray(history, dtype=np.float32)
    if arr.shape != (50, 4):
        raise ValueError("History must have shape (50, 4)")
    if not np.isfinite(arr).all():
        raise ValueError("History contains NaN or infinite values")
    return arr


def load_v3_model(checkpoint_path: Path = CHECKPOINT_V3_PATH, use_cache: bool = True):
    resolved = Path(checkpoint_path).resolve()
    if use_cache and resolved in _MODEL_CACHE_V3:
        return _MODEL_CACHE_V3[resolved]

    ckpt = torch.load(resolved, map_location=DEVICE, weights_only=True)
    model = RoadwiseGRU_v3(
        hidden_size=int(ckpt.get("hidden_size", 128)),
        num_layers=int(ckpt.get("num_layers", 2)),
        horizon=int(ckpt.get("horizon", 30)),
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    meta = {
        "input_mean": ckpt["input_mean"].to(DEVICE),
        "input_std": ckpt["input_std"].to(DEVICE),
        "sigma_scale": float(ckpt.get("sigma_scale", 1.0)),
    }
    if use_cache:
        _MODEL_CACHE_V3[resolved] = (model, meta)
    return model, meta


def predict_with_v3_model_batch(
    histories: Iterable,
    checkpoint_path: Path = CHECKPOINT_V3_PATH,
    use_cache: bool = True,
) -> list[Optional[dict]]:
    """Run one batched CUDA/CPU forward pass with RoadwiseGRU_v3.

    Returns per-track dicts containing raw v3 trajectory, behavior-fused
    v3+CV prediction, and calibrated per-step (30, 2) standard deviations ``sigma``.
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

    model, meta = load_v3_model(checkpoint_path=checkpoint_path, use_cache=use_cache)
    batch_np = np.stack(valid_arrays, axis=0)
    x_t = torch.from_numpy(batch_np).to(device=DEVICE, dtype=torch.float32)
    x_norm = (x_t - meta["input_mean"]) / meta["input_std"]
    raw_vel = x_t[:, -1, 2:4]

    with torch.no_grad():
        mu, log_var = model(x_norm, raw_vel)
        sigma = torch.exp(0.5 * log_var) * meta["sigma_scale"]

    mu_np = mu.detach().cpu().numpy()
    sig_np = sigma.detach().cpu().numpy()

    for pos_idx, orig_idx in enumerate(valid_indices):
        pred_v3 = mu_np[pos_idx]
        sig_v3 = sig_np[pos_idx]
        if not (np.isfinite(pred_v3).all() and np.isfinite(sig_v3).all()):
            continue
        hist = valid_arrays[pos_idx]
        beh = calculate_behavior(hist)
        cv_pred = predict_constant_velocity(hist, horizon=30, dt=0.1)
        w = float(FUSION_WEIGHTS_V3.get(beh, 0.5))
        fused = w * pred_v3 + (1.0 - w) * cv_pred
        outputs[orig_idx] = {
            "behavior": beh,
            "v3_prediction": pred_v3,
            "prediction": fused,
            "sigma": sig_v3,
            "radial_sigma": np.hypot(sig_v3[:, 0], sig_v3[:, 1]),
            "v3_weight": w,
            "cv_weight": 1.0 - w,
            "device": str(DEVICE),
        }
    return outputs
