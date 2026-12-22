"""Quantitative uncertainty calibration evaluation (P6.4 E).

Evaluates 2D elliptical Mahalanobis Prediction Interval Coverage Probability
(PICP) using exact chi-squared df=2 quantiles q(p) = -2 * ln(1 - p), Expected
Calibration Error (ECE), sharpness, and error-vs-uncertainty correlation.

Heuristic dispersion (e.g. unweighted multi-hypothesis spread without empirical
validation) should never be reported as calibrated; calibration metrics are
reported strictly from held-out measurements.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

try:
    from scipy.stats import spearmanr
except ImportError:
    spearmanr = None


NOMINAL_LEVELS = (0.50, 0.80, 0.90, 0.95)


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    if spearmanr is not None:
        r = spearmanr(a, b).statistic
        return float(r) if math.isfinite(r) else 0.0
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    c = np.corrcoef(ra, rb)[0, 1]
    return float(c) if math.isfinite(c) else 0.0


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    return float(c) if math.isfinite(c) else 0.0


def evaluate_2d_uncertainty_calibration(
    pred_xy: np.ndarray,
    sigma_xy: np.ndarray,
    target_xy: np.ndarray,
    levels: tuple[float, ...] = NOMINAL_LEVELS,
) -> dict:
    """Evaluate 2D probabilistic calibration over arrays of shape (N, T, 2).

    Uses normalized squared Mahalanobis error ``z2 = (dx/sx)^2 + (dy/sy)^2``;
    under calibrated bivariate Gaussian residuals, ``z2 ~ Chi2(df=2)`` so
    theoretical coverage at confidence ``p`` corresponds to ``z2 <= -2*ln(1 - p)``.
    """
    pred = np.asarray(pred_xy, dtype=np.float64)
    sig = np.maximum(1e-3, np.asarray(sigma_xy, dtype=np.float64))
    tgt = np.asarray(target_xy, dtype=np.float64)

    if pred.shape != tgt.shape or pred.shape != sig.shape:
        raise ValueError("pred_xy, sigma_xy, and target_xy must share shape (..., 2)")

    diff = tgt - pred
    err_norm = np.linalg.norm(diff, axis=-1)
    sig_radial = np.hypot(sig[..., 0], sig[..., 1])
    z2 = np.sum((diff / sig) ** 2, axis=-1)

    flat_z2 = z2.reshape(-1)
    flat_err = err_norm.reshape(-1)
    flat_sig = sig_radial.reshape(-1)

    valid = np.isfinite(flat_z2) & np.isfinite(flat_err) & np.isfinite(flat_sig)
    flat_z2 = flat_z2[valid]
    flat_err = flat_err[valid]
    flat_sig = flat_sig[valid]

    if len(flat_z2) == 0:
        return {"count": 0, "ece": None, "picp": {}}

    picp: dict[str, dict] = {}
    ece_diffs: list[float] = []
    for p in levels:
        q = -2.0 * math.log(max(1e-9, 1.0 - float(p)))
        emp = float(np.mean(flat_z2 <= q))
        ece_diffs.append(abs(emp - float(p)))
        # Approximate 95% / p-level radius from radial sigma * sqrt(q / 2)
        mean_rad = float(np.mean(flat_sig * math.sqrt(q / 2.0)))
        picp[f"{int(round(p * 100))}%"] = {
            "nominal": float(p),
            "empirical_coverage": round(emp, 4),
            "abs_error": round(abs(emp - float(p)), 4),
            "mean_radius_m": round(mean_rad, 3),
        }

    # Final-step (t = horizon) slice if 3D (N, T, 2)
    final_picp = {}
    if pred.ndim == 3 and pred.shape[1] >= 1:
        fz2 = z2[:, -1]
        for p in levels:
            q = -2.0 * math.log(max(1e-9, 1.0 - float(p)))
            final_picp[f"{int(round(p * 100))}%"] = round(float(np.mean(fz2 <= q)), 4)

    return {
        "count": int(len(flat_z2)),
        "mean_error_m": round(float(np.mean(flat_err)), 4),
        "mean_radial_sigma_m": round(float(np.mean(flat_sig)), 4),
        "rms_standardized_residual": round(float(np.sqrt(np.mean(flat_z2) / 2.0)), 4),
        "ece": round(float(np.mean(ece_diffs)), 4),
        "pearson_r_err_unc": round(_pearson_corr(flat_err, flat_sig), 4),
        "spearman_rho_err_unc": round(_rank_corr(flat_err, flat_sig), 4),
        "picp": picp,
        "final_step_picp": final_picp,
    }


def evaluate_stratified_calibration(
    pred_xy: np.ndarray,
    sigma_xy: np.ndarray,
    target_xy: np.ndarray,
    strata: dict[str, Iterable[str]],
) -> dict[str, dict]:
    """Compute calibration across behavior, occlusion, or class strata."""
    out: dict[str, dict] = {}
    for stratum_name, labels in strata.items():
        labels_arr = np.asarray(list(labels))
        grp_out = {}
        for key in sorted(set(str(x) for x in labels_arr)):
            mask = np.array([str(x) == key for x in labels_arr], dtype=bool)
            if int(mask.sum()) == 0:
                continue
            grp_out[key] = {
                "samples": int(mask.sum()),
                **evaluate_2d_uncertainty_calibration(
                    pred_xy[mask], sigma_xy[mask], target_xy[mask]
                ),
            }
        out[stratum_name] = grp_out
    return out
