"""P6.6.3 & P6.6.4 comprehensive offline GRU_v3 audit, split verification, and horizon/class calibration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prediction.adaptive_inference import (
    CHECKPOINT_PATH as CKPT_V2,
    load_adaptive_model,
    predict_with_adaptive_model_batch,
)
from prediction.adaptive_predictor import calculate_behavior, predict_constant_velocity
from prediction.predictor_v3 import (
    CHECKPOINT_V3_PATH as CKPT_V3,
    load_v3_model,
    predict_with_v3_model_batch,
)
from prediction.uncertainty_calibration import (
    evaluate_2d_uncertainty_calibration,
    evaluate_stratified_calibration,
)

HW_DATA = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3.npz"
HW_META = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3_meta.json"
AV2_DATA = PROJECT_ROOT / "datasets" / "processed" / "roadwise_dataset_v2.npz"
V3_META = PROJECT_ROOT / "checkpoints" / "roadwise_v3_meta.json"
OUT_JSON = PROJECT_ROOT / "experiments" / "p66_offline_audit.json"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _audit_integrity() -> dict:
    hw = np.load(HW_DATA)
    av2 = np.load(AV2_DATA)

    hw_tr, hw_va, hw_te = set(hw["train_indices"].tolist()), set(hw["val_indices"].tolist()), set(hw["test_indices"].tolist())
    av_tr, av_va, av_te = set(av2["train_indices"].tolist()), set(av2["val_indices"].tolist()), set(av2["test_indices"].tolist())

    hw_seeds = set(int(s) for s in hw["episode_seeds"].tolist())
    tr_seeds = set(int(hw["episode_seeds"][i]) for i in hw_tr)
    va_seeds = set(int(hw["episode_seeds"][i]) for i in hw_va)
    te_seeds = set(int(hw["episode_seeds"][i]) for i in hw_te)
    p5_seeds = set(range(42, 49))

    ckpt_v3 = torch.load(CKPT_V3, map_location="cpu", weights_only=True)
    x_tr_comb = np.concatenate([hw["inputs"][hw["train_indices"]], av2["inputs"][av2["train_indices"]]], axis=0).astype(np.float32)
    calc_mean = x_tr_comb.mean(axis=(0, 1))
    calc_std = np.maximum(x_tr_comb.std(axis=(0, 1)), 1e-3)
    mean_diff = float(np.max(np.abs(ckpt_v3["input_mean"].numpy() - calc_mean)))
    std_diff = float(np.max(np.abs(ckpt_v3["input_std"].numpy() - calc_std)))

    last_xy_hw = float(np.max(np.abs(hw["inputs"][:, -1, :2])))
    last_xy_av = float(np.max(np.abs(av2["inputs"][:, -1, :2])))

    return {
        "checkpoints_sha256": {
            "roadwise_lstm_v2.pth": _sha256(CKPT_V2),
            "roadwise_v3_highway.pth": _sha256(CKPT_V3),
        },
        "v3_train_meta": json.loads(V3_META.read_text(encoding="utf-8")),
        "split_disjointness": {
            "hw_train_val_overlap": len(hw_tr & hw_va),
            "hw_train_test_overlap": len(hw_tr & hw_te),
            "hw_val_test_overlap": len(hw_va & hw_te),
            "av2_train_val_overlap": len(av_tr & av_va),
            "av2_train_test_overlap": len(av_tr & av_te),
            "hw_train_seeds": sorted(tr_seeds),
            "hw_val_seeds": sorted(va_seeds),
            "hw_test_seeds": sorted(te_seeds),
            "seed_leakage_into_p5_p6_eval": len(hw_seeds & p5_seeds),
            "train_val_seed_overlap": len(tr_seeds & va_seeds),
            "train_test_seed_overlap": len(tr_seeds & te_seeds),
        },
        "normalization_and_coordinates": {
            "ckpt_mean_max_abs_err": round(mean_diff, 7),
            "ckpt_std_max_abs_err": round(std_diff, 7),
            "sigma_scale_val_fitted": round(float(ckpt_v3["sigma_scale"]), 6),
            "hw_last_step_xy_max_abs": round(last_xy_hw, 6),
            "av2_last_step_xy_max_abs": round(last_xy_av, 6),
            "hw_speed_mean_mps": round(float(np.hypot(hw["inputs"][:, -1, 2], hw["inputs"][:, -1, 3]).mean()), 3),
            "av2_speed_mean_mps": round(float(np.hypot(av2["inputs"][:, -1, 2], av2["inputs"][:, -1, 3]).mean()), 3),
        },
    }


def _horizon_calibration(mu: np.ndarray, sig: np.ndarray, tgt: np.ndarray) -> dict:
    horizons = [("0.5s", 4), ("1.0s", 9), ("2.0s", 19), ("3.0s", 29)]
    out = {}
    for lbl, idx in horizons:
        out[lbl] = evaluate_2d_uncertainty_calibration(
            mu[:, idx : idx + 1, :], sig[:, idx : idx + 1, :], tgt[:, idx : idx + 1, :]
        )
    return out


def _eval_split_full(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    behaviors: list[str],
    classes: list[str] | None = None,
    coasting: list[str] | None = None,
) -> dict:
    load_adaptive_model(CKPT_V2, use_cache=True)
    load_v3_model(CKPT_V3, use_cache=True)

    cv = np.stack([predict_constant_velocity(h, horizon=30, dt=0.1) for h in x], axis=0)
    r2 = predict_with_adaptive_model_batch(list(x))
    r3 = predict_with_v3_model_batch(list(x))

    lstm_v2 = np.stack([r["lstm_prediction"] for r in r2], axis=0)
    adap_v2 = np.stack([r["prediction"] for r in r2], axis=0)
    gru_v3 = np.stack([r["v3_prediction"] for r in r3], axis=0)
    adap_v3 = np.stack([r["prediction"] for r in r3], axis=0)
    sig_v3 = np.stack([r["sigma"] for r in r3], axis=0)

    # Check numerical stability of covariance / predictions
    cov_checks = {
        "all_finite": bool(np.isfinite(gru_v3).all() and np.isfinite(sig_v3).all()),
        "sigma_min_m": round(float(sig_v3.min()), 5),
        "sigma_max_m": round(float(sig_v3.max()), 4),
        "any_nonpositive_sigma": int(np.sum(sig_v3 <= 0.0)),
    }

    # Sudden braking mask: future displacement substantially less than CV OR > 4 m/s decel
    sp0 = np.hypot(x[:, -1, 2], x[:, -1, 3])
    sp_start = np.hypot(x[:, 0, 2], x[:, 0, 3])
    future_disp_ratio = np.linalg.norm(y[:, -1, :], axis=-1) / np.maximum(1.0, np.linalg.norm(cv[:, -1, :], axis=-1))
    decel_mask = ((sp0 - sp_start) < -3.0) | (future_disp_ratio < 0.80)

    models = {"cv": cv, "lstm_v2": lstm_v2, "adaptive_v2": adap_v2, "gru_v3": gru_v3, "adaptive_v3": adap_v3}
    model_summary = {}
    for m_k, arr in models.items():
        e = np.linalg.norm(arr - y, axis=-1)
        model_summary[m_k] = {
            "ade_m": round(float(e.mean()), 4),
            "fde_m": round(float(e[:, -1].mean()), 4),
            "0.5s": round(float(e[:, 4].mean()), 4),
            "1.0s": round(float(e[:, 9].mean()), 4),
            "2.0s": round(float(e[:, 19].mean()), 4),
            "3.0s": round(float(e[:, 29].mean()), 4),
            "sudden_decel_ade_m": round(float(e[decel_mask].mean()), 4) if decel_mask.sum() else None,
            "sudden_decel_fde_m": round(float(e[decel_mask, -1].mean()), 4) if decel_mask.sum() else None,
            "sudden_decel_count": int(decel_mask.sum()),
        }

    strata = {"behavior": behaviors, "sudden_decel": [str(bool(d)) for d in decel_mask]}
    if classes is not None:
        strata["vehicle_class"] = classes
    if coasting is not None:
        strata["had_coasting"] = coasting

    cal_overall = evaluate_2d_uncertainty_calibration(gru_v3, sig_v3, y)
    cal_horizons = _horizon_calibration(gru_v3, sig_v3, y)
    cal_strata = evaluate_stratified_calibration(gru_v3, sig_v3, y, strata)

    by_class_err = {}
    if classes is not None:
        cls_arr = np.array(classes)
        for c in sorted(set(classes)):
            m = cls_arr == c
            by_class_err[c] = {
                "count": int(m.sum()),
                **{
                    k: round(float(np.linalg.norm(arr[m] - y[m], axis=-1).mean()), 4)
                    for k, arr in models.items()
                },
            }

    return {
        "split": name,
        "count": int(len(x)),
        "covariance_checks": cov_checks,
        "models": model_summary,
        "by_vehicle_class_ade_m": by_class_err,
        "calibration_overall": cal_overall,
        "calibration_by_horizon": cal_horizons,
        "calibration_stratified": cal_strata,
    }


def main() -> int:
    hw = np.load(HW_DATA)
    av2 = np.load(AV2_DATA)

    hw_te = hw["test_indices"]
    av_te = av2["test_indices"]

    out = {
        "integrity_verification": _audit_integrity(),
        "highway_heldout_test": _eval_split_full(
            "highway_v3_test (seeds 1011..1012)",
            hw["inputs"][hw_te],
            hw["targets"][hw_te],
            [str(b) for b in hw["behaviors"][hw_te]],
            [str(c) for c in hw["vehicle_classes"][hw_te]],
            [str(bool(o)) for o in hw["had_coasting"][hw_te]],
        ),
        "argoverse2_heldout_test": _eval_split_full(
            "argoverse2_v2_test (n=300)",
            av2["inputs"][av_te],
            av2["targets"][av_te],
            [calculate_behavior(h) for h in av2["inputs"][av_te]],
        ),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["integrity_verification"], indent=2))
    print("HIGHWAY SUDDEN DECEL:", json.dumps(out["highway_heldout_test"]["models"], indent=2))
    print("HIGHWAY CAL BY HORIZON PICP90:", {k: v["picp"]["90%"]["empirical_coverage"] for k, v in out["highway_heldout_test"]["calibration_by_horizon"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
