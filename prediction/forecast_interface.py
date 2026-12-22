"""Explicit calibrated forecast interface linking RoadwiseGRU_v3 to planner & risk evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from prediction.multi_hypothesis import TrajectoryHypothesis, predict_multiple
from vehicle.state import VehicleState

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_PATH = PROJECT_ROOT / "checkpoints" / "p7_conformal_calibration.json"


@dataclass
class ConformalCalibrationParams:
    """Validation-fitted conformal uncertainty scaling parameters (separate from model weights)."""

    version: str = "p7.conformal.v1"
    base_scale: float = 1.05
    horizon_factors: dict[str, float] = field(
        default_factory=lambda: {"0.5s": 0.98, "1.0s": 1.06, "2.0s": 1.12, "3.0s": 1.16}
    )
    quality_factors: dict[str, float] = field(
        default_factory=lambda: {"high": 1.00, "medium": 1.18, "low": 1.35}
    )
    behavior_factors: dict[str, float] = field(
        default_factory=lambda: {"stable": 0.95, "changing_speed": 1.15, "turning": 1.15, "sudden_braking": 1.30}
    )
    coasting_factor: float = 1.12
    coasting_rate_per_s: float = 0.25
    reacquired_factor: float = 1.15
    kalman_coupling: float = 1.00
    max_scale: float = 3.00
    val_samples_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "base_scale": self.base_scale,
            "horizon_factors": dict(self.horizon_factors),
            "quality_factors": dict(self.quality_factors),
            "behavior_factors": dict(self.behavior_factors),
            "coasting_factor": self.coasting_factor,
            "coasting_rate_per_s": self.coasting_rate_per_s,
            "reacquired_factor": self.reacquired_factor,
            "kalman_coupling": self.kalman_coupling,
            "max_scale": self.max_scale,
            "val_samples_used": self.val_samples_used,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConformalCalibrationParams":
        return cls(
            version=str(data.get("version", "p7.conformal.v1")),
            base_scale=float(data.get("base_scale", 1.05)),
            horizon_factors=dict(data.get("horizon_factors", {"0.5s": 0.98, "1.0s": 1.06, "2.0s": 1.12, "3.0s": 1.16})),
            quality_factors=dict(data.get("quality_factors", {"high": 1.0, "medium": 1.18, "low": 1.35})),
            behavior_factors=dict(data.get("behavior_factors", {"stable": 0.95, "changing_speed": 1.15, "turning": 1.15, "sudden_braking": 1.30})),
            coasting_factor=float(data.get("coasting_factor", 1.12)),
            coasting_rate_per_s=float(data.get("coasting_rate_per_s", 0.25)),
            reacquired_factor=float(data.get("reacquired_factor", 1.15)),
            kalman_coupling=float(data.get("kalman_coupling", 1.00)),
            max_scale=float(data.get("max_scale", 3.00)),
            val_samples_used=int(data.get("val_samples_used", 0)),
        )


def load_conformal_calibration(path: Path = CALIBRATION_PATH) -> ConformalCalibrationParams:
    if path.is_file():
        try:
            return ConformalCalibrationParams.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            pass
    return ConformalCalibrationParams()


def calibrate_sigma_trajectory(
    raw_sigma_xy: np.ndarray,
    params: Optional[ConformalCalibrationParams] = None,
    kalman_unc_m: float = 0.0,
    track_quality: str = "high",
    coasting: bool = False,
    coasting_duration_s: float = 0.0,
    behavior: str = "stable",
    reacquired: bool = False,
    sudden_braking: bool = False,
    dt: float = 0.1,
) -> np.ndarray:
    """Apply conformal horizon, track-quality, Kalman, and occlusion calibration to (T, 2) sigma."""
    p = params or ConformalCalibrationParams()
    sig = np.maximum(1e-3, np.asarray(raw_sigma_xy, dtype=np.float64))
    steps = sig.shape[0]

    times = np.arange(1, steps + 1, dtype=np.float64) * float(dt)
    h_keys = [0.5, 1.0, 2.0, 3.0]
    h_vals = [float(p.horizon_factors.get(f"{k:.1f}s", 1.0)) for k in h_keys]
    h_curve = np.interp(times, h_keys, h_vals)[:, None]

    q_mult = float(p.quality_factors.get(str(track_quality), 1.15))
    beh_key = "sudden_braking" if sudden_braking else str(behavior)
    b_mult = float(p.behavior_factors.get(beh_key, 1.05))
    c_mult = (
        float(p.coasting_factor) + float(p.coasting_rate_per_s) * max(0.0, float(coasting_duration_s))
        if (coasting or coasting_duration_s > 0.0)
        else 1.0
    )
    r_mult = float(p.reacquired_factor) if reacquired else 1.0

    total_mult = np.clip(float(p.base_scale) * h_curve * q_mult * b_mult * c_mult * r_mult, 0.5, float(p.max_scale))
    scaled = sig * total_mult

    # Couple current tracker Kalman 1-sigma uncertainty across prediction horizon
    k_unc = max(0.0, float(kalman_unc_m)) * float(p.kalman_coupling)
    if k_unc > 0.0 and math.isfinite(k_unc):
        scaled = np.hypot(scaled, k_unc * 0.70710678)
    return scaled


@dataclass
class PredictedTrafficForecast:
    """Explicit prediction-to-planning object carrying hypotheses, source, and calibrated uncertainty."""

    vehicle_state: VehicleState
    hypotheses: list[TrajectoryHypothesis]
    prediction_source: str = "cv_fallback"
    sigma_xy: Optional[np.ndarray] = None
    kalman_unc_m: float = 0.0
    track_quality: str = "high"
    behavior: str = "stable"


def build_traffic_forecasts(
    vehicles: Sequence[VehicleState],
    horizon: int = 15,
    dt: float = 0.2,
    v3_predictions: Optional[Sequence[Optional[dict]]] = None,
    calibration_params: Optional[ConformalCalibrationParams] = None,
    track_metadata: Optional[Sequence[dict]] = None,
) -> list[PredictedTrafficForecast]:
    """Build planner-consumable hypotheses directly from GRU_v3 + calibrated sigma, with CV fallback.

    Note: Planner horizons run at ``dt = 0.2 s, horizon = 15`` (3.0 s total), while
    ``GRU_v3`` outputs 30 steps @ ``0.1 s`` (3.0 s total). When matching 3.0 s horizon
    is available, we subsample ``[1::2]`` cleanly so GRU_v3 aligns to every 0.2 s planner step.
    """
    cal_p = calibration_params or load_conformal_calibration()
    out: list[PredictedTrafficForecast] = []

    for idx, veh in enumerate(vehicles):
        meta = (track_metadata[idx] if track_metadata is not None and idx < len(track_metadata) else {}) or {}
        k_unc = float(meta.get("kalman_unc_m", 0.0))
        t_qual = str(meta.get("track_quality", "high"))
        is_coast = bool(meta.get("coasting", False))
        coast_dur = float(meta.get("coasting_duration_s", 0.0))
        reacq = bool(meta.get("reacquired", False))

        v3_res = v3_predictions[idx] if (v3_predictions is not None and idx < len(v3_predictions)) else None
        fallback_hyps = predict_multiple(veh, horizon=horizon, dt=dt)

        if (
            v3_res is not None
            and "world_gru_v3_prediction" in v3_res
            and "v3_sigma" in v3_res
        ):
            try:
                pts30 = np.asarray(v3_res["world_gru_v3_prediction"], dtype=np.float64)
                sig30 = np.asarray(v3_res["v3_sigma"], dtype=np.float64)
                if pts30.shape == (30, 2) and sig30.shape == (30, 2) and np.isfinite(pts30).all() and np.isfinite(sig30).all():
                    beh = str(v3_res.get("behavior", "stable"))
                    speed_now = math.hypot(veh.vx, veh.vy)
                    disp_end = math.hypot(pts30[-1, 0] - veh.x, pts30[-1, 1] - veh.y)
                    sudden_brk = speed_now > 3.0 and (disp_end / max(1.0, speed_now * 3.0)) < 0.72
                    cal_sig30 = calibrate_sigma_trajectory(
                        sig30,
                        params=cal_p,
                        kalman_unc_m=k_unc,
                        track_quality=t_qual,
                        coasting=is_coast,
                        coasting_duration_s=coast_dur,
                        behavior=beh,
                        reacquired=reacq,
                        sudden_braking=sudden_brk,
                        dt=0.1,
                    )

                    # Align 30 x 0.1s predictions cleanly to planner steps (default 15 x 0.2s)
                    if horizon == 15 and math.isclose(dt, 0.2, abs_tol=1e-4):
                        pts = pts30[1::2]
                        sig = cal_sig30[1::2]
                    else:
                        t_grid = np.arange(1, horizon + 1, dtype=np.float64) * float(dt)
                        t30 = np.arange(1, 31, dtype=np.float64) * 0.1
                        pts = np.column_stack([np.interp(t_grid, t30, pts30[:, 0]), np.interp(t_grid, t30, pts30[:, 1])])
                        sig = np.column_stack([np.interp(t_grid, t30, cal_sig30[:, 0]), np.interp(t_grid, t30, cal_sig30[:, 1])])

                    # Finite velocities along trajectory
                    vels = np.zeros_like(pts)
                    vels[0] = (pts[0] - np.array([veh.x, veh.y])) / max(1e-3, float(dt))
                    if len(pts) > 1:
                        vels[1:] = np.diff(pts, axis=0) / max(1e-3, float(dt))

                    hdg = math.atan2(veh.vy, veh.vx) if speed_now > 0.2 else float(veh.heading)
                    nx, ny = -math.sin(hdg), math.cos(hdg)  # lateral normal
                    tx_u, ty_u = math.cos(hdg), math.sin(hdg)

                    sig_lat = np.minimum(1.8, np.hypot(sig[:, 0] * nx, sig[:, 1] * ny))
                    sig_lon = np.minimum(2.8, np.hypot(sig[:, 0] * tx_u, sig[:, 1] * ty_u))

                    p_list = pts.tolist()
                    v_list = vels.tolist()
                    p_left = np.column_stack([pts[:, 0] + sig_lat * nx, pts[:, 1] + sig_lat * ny]).tolist()
                    p_right = np.column_stack([pts[:, 0] - sig_lat * nx, pts[:, 1] - sig_lat * ny]).tolist()
                    p_short = np.column_stack([pts[:, 0] - sig_lon * tx_u, pts[:, 1] - sig_lon * ty_u]).tolist()

                    hyps = [
                        TrajectoryHypothesis("gru_v3_nominal", 0.50, [tuple(p) for p in p_list], [tuple(v) for v in v_list]),
                        TrajectoryHypothesis("gru_v3_lat_left", 0.125, [tuple(p) for p in p_left], [tuple(v) for v in v_list]),
                        TrajectoryHypothesis("gru_v3_lat_right", 0.125, [tuple(p) for p in p_right], [tuple(v) for v in v_list]),
                        TrajectoryHypothesis("gru_v3_brake_env", 0.15, [tuple(p) for p in p_short], [tuple(v) for v in v_list]),
                        TrajectoryHypothesis("cv_straight_guard", 0.10, fallback_hyps[0].positions, fallback_hyps[0].velocities),
                    ]
                    out.append(
                        PredictedTrafficForecast(
                            vehicle_state=veh,
                            hypotheses=hyps,
                            prediction_source="gru_v3_calibrated",
                            sigma_xy=cal_sig30,
                            kalman_unc_m=k_unc,
                            track_quality=t_qual,
                            behavior=beh,
                        )
                    )
                    continue
            except Exception:
                pass

        out.append(
            PredictedTrafficForecast(
                vehicle_state=veh,
                hypotheses=fallback_hyps,
                prediction_source="cv_fallback",
                sigma_xy=None,
                kalman_unc_m=k_unc,
                track_quality=t_qual,
                behavior="cv",
            )
        )
    return out
