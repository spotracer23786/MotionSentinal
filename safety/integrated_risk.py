"""Multi-hypothesis uncertainty and vectorized footprint-aware ego-traffic risk metrics."""
import math
from typing import Iterable, Optional
import numpy as np

from perception.frames import body_to_world_vector
from prediction.multi_hypothesis import (
    TrajectoryHypothesis,
    _HYPOTHESES_SPEC,
    predict_multiple,
    predict_multiple_batch,
)
from prediction.uncertainty import calculate_uncertainty
from safety.geometry import obb_distance_batch
from safety.road_geometry import (
    DividedCarriagewayGeometry,
    filter_traffic_by_carriageway,
)

_DEFAULT_PREDICT_MULTIPLE = predict_multiple


def _simulate_ego_trajectory(
    ego_x: float,
    ego_y: float,
    ego_vx: float,
    ego_vy: float,
    ego_ax: float,
    ego_ay: float,
    ego_heading: Optional[float],
    steps: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    times = np.arange(1, steps + 1, dtype=np.float64) * float(dt)
    half_t2 = 0.5 * times * times

    if ego_heading is not None:
        heading = float(ego_heading)
        ch = math.cos(heading)
        sh = math.sin(heading)
        world_ax, world_ay = body_to_world_vector(ego_ax, ego_ay, heading)
        v_lon = ego_vx * ch + ego_vy * sh
        v_lat = -ego_vx * sh + ego_vy * ch

        ex = ego_x + ego_vx * times + world_ax * half_t2
        ey = ego_y + ego_vy * times + world_ay * half_t2

        if ego_ax < 0.0 and v_lon >= 0.0:
            stop_mask = (v_lon + ego_ax * times) < 0.0
            if np.any(stop_mask):
                t_stop = v_lon / (-ego_ax)
                disp_lon = v_lon * t_stop + 0.5 * ego_ax * t_stop * t_stop
                disp_lat = v_lat * times + 0.5 * ego_ay * times * times
                sx = ego_x + disp_lon * ch - disp_lat * sh
                sy = ego_y + disp_lon * sh + disp_lat * ch
                ex = np.where(stop_mask, sx, ex)
                ey = np.where(stop_mask, sy, ey)
        eff_heading = heading
    else:
        world_ax, world_ay = float(ego_ax), float(ego_ay)
        ex = ego_x + ego_vx * times + world_ax * half_t2
        ey = ego_y + ego_vy * times + world_ay * half_t2
        eff_heading = (
            math.atan2(ego_vy, ego_vx)
            if math.hypot(ego_vx, ego_vy) > 0.2
            else 0.0
        )
    return ex, ey, eff_heading


def evaluate_traffic_risk_batch(
    vehicles: Iterable,
    ego_x: float,
    ego_y: float,
    horizon: int = 30,
    dt: float = 0.1,
    safe_distance: float = 3.0,
    ego_vx: float = 0.0,
    ego_vy: float = 0.0,
    ego_ax: float = 0.0,
    ego_ay: float = 0.0,
    ego_heading: Optional[float] = None,
    ego_length: float = 4.8,
    ego_width: float = 1.9,
    coasting_uncertainties: Optional[Iterable[float]] = None,
    road_geometry: Optional[DividedCarriagewayGeometry] = None,
    ego_state_for_geo=None,
    build_hypotheses: bool = True,
    include_details: bool = True,
    traffic_forecasts=None,
) -> list[dict]:
    """Vectorized multi-hypothesis uncertainty & OBB risk assessment for N vehicles."""
    values = (ego_x, ego_y, ego_vx, ego_vy, ego_ax, ego_ay)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("Ego pose and motion values must be finite")
    if ego_heading is not None and not math.isfinite(float(ego_heading)):
        raise ValueError("Ego heading must be finite")
    if horizon <= 0 or dt <= 0 or safe_distance <= 0:
        raise ValueError("horizon, dt and safe_distance must be positive")

    veh_list = list(vehicles)
    n = len(veh_list)
    if n == 0:
        return []

    coast_list = (
        [max(0.0, float(u)) for u in coasting_uncertainties]
        if coasting_uncertainties is not None
        else [0.0] * n
    )
    if len(coast_list) != n:
        raise ValueError("coasting_uncertainties length must match vehicles")

    ex, ey, eff_ego_heading = _simulate_ego_trajectory(
        float(ego_x), float(ego_y), float(ego_vx), float(ego_vy),
        float(ego_ax), float(ego_ay), ego_heading, int(horizon), float(dt),
    )

    if traffic_forecasts is not None:
        fc_list = list(traffic_forecasts)
        custom_hyps = [fc.hypotheses for fc in fc_list]
        for hyps in custom_hyps:
            if not hyps:
                raise ValueError("Forecast returned no hypotheses")
        steps = min(
            int(horizon),
            min(len(h.positions) for hyps in custom_hyps for h in hyps),
        )
        if steps <= 0:
            raise ValueError("Predictions contain no future positions")
        h_cnt = len(custom_hyps[0])
        pos_arr = np.zeros((n, h_cnt, steps, 2), dtype=np.float64)
        vel_arr = np.zeros((n, h_cnt, steps, 2), dtype=np.float64)
        probs_arr = np.zeros((n, h_cnt), dtype=np.float64)
        for vi, hyps in enumerate(custom_hyps):
            for hi, h in enumerate(hyps):
                probs_arr[vi, hi] = float(h.probability)
                pos_arr[vi, hi] = np.asarray(h.positions[:steps], dtype=np.float64)
                if h.velocities:
                    vel_arr[vi, hi] = np.asarray(h.velocities[:steps], dtype=np.float64)
        use_batch_hyp_objs = False
    elif predict_multiple is _DEFAULT_PREDICT_MULTIPLE:
        pos_arr, vel_arr, base_probs = predict_multiple_batch(veh_list, horizon=horizon, dt=dt)
        pos_arr = pos_arr.astype(np.float64, copy=False)
        vel_arr = vel_arr.astype(np.float64, copy=False)
        probs_arr = np.broadcast_to(base_probs[None, :], (n, len(_HYPOTHESES_SPEC))).copy()
        steps = pos_arr.shape[2]
        use_batch_hyp_objs = True
        custom_hyps = None
    else:
        custom_hyps = [predict_multiple(v, horizon=horizon, dt=dt) for v in veh_list]
        for hyps in custom_hyps:
            if not hyps:
                raise ValueError("Predictor returned no hypotheses")
        steps = min(
            int(horizon),
            min(len(h.positions) for hyps in custom_hyps for h in hyps),
        )
        if steps <= 0:
            raise ValueError("Predictions contain no future positions")
        h_cnt = len(custom_hyps[0])
        pos_arr = np.zeros((n, h_cnt, steps, 2), dtype=np.float64)
        vel_arr = np.zeros((n, h_cnt, steps, 2), dtype=np.float64)
        probs_arr = np.zeros((n, h_cnt), dtype=np.float64)
        for vi, hyps in enumerate(custom_hyps):
            for hi, h in enumerate(hyps):
                probs_arr[vi, hi] = float(h.probability)
                pos_arr[vi, hi] = np.asarray(h.positions[:steps], dtype=np.float64)
                if h.velocities:
                    vel_arr[vi, hi] = np.asarray(h.velocities[:steps], dtype=np.float64)
        use_batch_hyp_objs = False

    if (
        not np.isfinite(probs_arr).all()
        or (probs_arr < 0.0).any()
        or np.any(probs_arr.sum(axis=1) <= 0.0)
    ):
        raise ValueError("Invalid hypothesis probabilities")
    probs_arr = probs_arr / probs_arr.sum(axis=1, keepdims=True)

    # Compute uncertainty (vectorized across N vehicles, matching calculate_uncertainty float32 behavior)
    traj_f32 = pos_arr.astype(np.float32)
    probs_f32 = probs_arr.astype(np.float32)
    w_exp = probs_f32[:, :, None, None]
    mean_trajs = np.sum(w_exp * traj_f32, axis=1)
    vars_xy = np.sum(w_exp * ((traj_f32 - mean_trajs[:, None, :, :]) ** 2), axis=1)
    uncs_all = np.sqrt(np.sum(vars_xy, axis=2))
    unc_list = []
    for vi in range(n):
        unc = uncs_all[vi]
        extra = coast_list[vi]
        if extra > 0.0:
            unc = np.hypot(unc, extra)
        unc_list.append(
            {
                "mean_trajectory": mean_trajs[vi],
                "variance": vars_xy[vi],
                "uncertainty": unc,
                "mean_uncertainty": float(unc.mean()),
                "maximum_uncertainty": float(unc.max()),
            }
        )

    # Carriageway direction filtering (when road_geometry is configured)
    if road_geometry is not None:
        if ego_state_for_geo is None:
            from vehicle.state import VehicleState
            ego_state_for_geo = VehicleState(
                "EGO", float(ego_x), float(ego_y), float(ego_vx), float(ego_vy),
                eff_ego_heading, float(ego_length), float(ego_width), "ego",
            )
        _, _, geo_classes = filter_traffic_by_carriageway(ego_state_for_geo, veh_list, road_geometry)
    else:
        geo_classes = [
            {"direction": "unfiltered", "lane": "unknown", "exclude_from_risk": False}
            for _ in range(n)
        ]

    veh_lens = np.array([float(getattr(v, "length", 4.8)) for v in veh_list], dtype=np.float64)[:, None, None]
    veh_wids = np.array([float(getattr(v, "width", 1.9)) for v in veh_list], dtype=np.float64)[:, None, None]
    veh_hdgs = np.array([float(v.heading) for v in veh_list], dtype=np.float64)[:, None, None]

    speed_sq = vel_arr[..., 0] ** 2 + vel_arr[..., 1] ** 2
    t_hdgs = np.where(speed_sq > 0.04, np.arctan2(vel_arr[..., 1], vel_arr[..., 0]), veh_hdgs)

    clearances = obb_distance_batch(
        ex[None, None, :steps],
        ey[None, None, :steps],
        eff_ego_heading,
        float(ego_length),
        float(ego_width),
        pos_arr[..., 0],
        pos_arr[..., 1],
        t_hdgs,
        veh_lens,
        veh_wids,
    )
    min_per_hyp = np.min(clearances, axis=2)  # (N, H)
    pos_py = pos_arr.tolist() if (use_batch_hyp_objs and build_hypotheses) else None
    vel_py = vel_arr.tolist() if (use_batch_hyp_objs and build_hypotheses and include_details) else None

    results: list[dict] = []
    for vi in range(n):
        extra = coast_list[vi]
        eff_safe = float(safe_distance) + min(2.0, 0.5 * extra)
        geo = geo_classes[vi]
        excluded = bool(geo["exclude_from_risk"])

        if not build_hypotheses:
            hyps_out = ()
        elif use_batch_hyp_objs:
            vi_pos = pos_py[vi]
            vi_vel = vel_py[vi] if vel_py is not None else None
            hyps_out = [
                TrajectoryHypothesis(
                    name=_HYPOTHESES_SPEC[hi][0],
                    probability=_HYPOTHESES_SPEC[hi][3],
                    positions=vi_pos[hi],
                    velocities=vi_vel[hi] if vi_vel is not None else (),
                )
                for hi in range(len(_HYPOTHESES_SPEC))
            ]
        else:
            hyps_out = custom_hyps[vi]

        details = [] if include_details else None
        h_cnt = len(_HYPOTHESES_SPEC) if use_batch_hyp_objs else len(hyps_out)
        if excluded:
            expected_risk = 0.0
            worst_case_risk = 0.0
            global_minimum = float(np.min(min_per_hyp[vi]))
            if details is not None:
                for hi in range(h_cnt):
                    details.append(
                        {
                            "name": _HYPOTHESES_SPEC[hi][0] if use_batch_hyp_objs else hyps_out[hi].name,
                            "probability": float(probs_arr[vi, hi]),
                            "minimum_distance": float(min_per_hyp[vi, hi]),
                            "risk_score": 0.0,
                        }
                    )
        else:
            expected_risk = 0.0
            worst_case_risk = 0.0
            global_minimum = float("inf")
            for hi in range(h_cnt):
                prob = float(probs_arr[vi, hi])
                min_d = float(min_per_hyp[vi, hi])
                risk = max(0.0, min(1.0, (eff_safe - min_d) / eff_safe))
                expected_risk += prob * risk
                if risk > worst_case_risk:
                    worst_case_risk = risk
                if min_d < global_minimum:
                    global_minimum = min_d
                if details is not None:
                    details.append(
                        {
                            "name": _HYPOTHESES_SPEC[hi][0] if use_batch_hyp_objs else hyps_out[hi].name,
                            "probability": prob,
                            "minimum_distance": min_d,
                            "risk_score": risk,
                        }
                    )

        results.append(
            {
                "predictions": hyps_out,
                "uncertainty": unc_list[vi],
                "carriageway": geo,
                "risk": {
                    "minimum_distance": global_minimum,
                    "expected_risk": expected_risk,
                    "worst_case_risk": worst_case_risk,
                    "safe": True if excluded else (global_minimum >= eff_safe),
                    "excluded_opposite_carriageway": excluded,
                    "per_hypothesis": details,
                },
            }
        )
    return results


def evaluate_traffic_risk(vehicle, ego_x, ego_y, horizon=30, dt=0.1,
                          safe_distance=3.0, ego_vx=0.0, ego_vy=0.0,
                          ego_ax=0.0, ego_ay=0.0, ego_heading=None,
                          ego_length=4.8, ego_width=1.9,
                          coasting_uncertainty=0.0,
                          road_geometry: Optional[DividedCarriagewayGeometry] = None):
    return evaluate_traffic_risk_batch(
        [vehicle],
        ego_x=ego_x,
        ego_y=ego_y,
        horizon=horizon,
        dt=dt,
        safe_distance=safe_distance,
        ego_vx=ego_vx,
        ego_vy=ego_vy,
        ego_ax=ego_ax,
        ego_ay=ego_ay,
        ego_heading=ego_heading,
        ego_length=ego_length,
        ego_width=ego_width,
        coasting_uncertainties=[coasting_uncertainty],
        road_geometry=road_geometry,
    )[0]
