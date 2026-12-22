"""ROADWISE heading-aware, vectorized footprint-aware action evaluation (research prototype)."""
import math
from typing import Optional, Tuple
import numpy as np

from perception.frames import body_to_world_vector
from prediction.multi_hypothesis import predict_multiple, predict_multiple_batch
from safety.geometry import (
    footprint_positions_within_road_bounds,
    footprint_within_road_bounds,
    obb_distance_batch,
)
from safety.road_geometry import (
    DividedCarriagewayGeometry,
    filter_traffic_by_carriageway,
)

# Body-frame (longitudinal, lateral) accelerations in m/s^2 (+X fwd, +Y left).
ACTIONS = {
    "maintain": (0.0, 0.0),
    "brake": (-3.0, 0.0),
    "accelerate": (1.5, 0.0),
    "move_left": (0.0, 1.2),
    "move_right": (0.0, -1.2),
}
DEFAULT_HORIZON = 3.0
DEFAULT_DT = 0.2
COLLISION_DISTANCE = 0.0
SAFE_DISTANCE = 1.5
RISK_DISTANCE = 3.0

_DEFAULT_PREDICT_MULTIPLE = predict_multiple


def _valid_state(state):
    return all(math.isfinite(float(v)) for v in
               (state.x, state.y, state.vx, state.vy, state.heading))


def simulate_vehicle(state, ax, ay, t):
    """Simulate position after ``t`` s for body-frame (a_lon=ax, a_lat=ay)."""
    heading = float(state.heading)
    c = math.cos(heading)
    s = math.sin(heading)
    v_lon = state.vx * c + state.vy * s

    if ax < 0.0 and v_lon >= 0.0 and v_lon + ax * t < 0.0:
        t_stop = v_lon / (-ax)
        v_lat = -state.vx * s + state.vy * c
        disp_lon = v_lon * t_stop + 0.5 * ax * t_stop * t_stop
        disp_lat = v_lat * t + 0.5 * ay * t * t
        dx, dy = body_to_world_vector(disp_lon, disp_lat, heading)
        return (state.x + dx, state.y + dy)

    ax_w, ay_w = body_to_world_vector(ax, ay, heading)
    return (state.x + state.vx * t + 0.5 * ax_w * t * t,
            state.y + state.vy * t + 0.5 * ay_w * t * t)


def _simulate_ego_steps(ego, ax: float, ay: float, horizon: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    steps = int(math.ceil(horizon / dt))
    times = np.minimum(np.arange(1, steps + 1, dtype=np.float64) * dt, float(horizon))
    heading = float(ego.heading)
    c = math.cos(heading)
    s = math.sin(heading)
    v_lon = float(ego.vx) * c + float(ego.vy) * s
    ax_w, ay_w = body_to_world_vector(ax, ay, heading)

    ex = float(ego.x) + float(ego.vx) * times + 0.5 * ax_w * times * times
    ey = float(ego.y) + float(ego.vy) * times + 0.5 * ay_w * times * times

    if ax < 0.0 and v_lon >= 0.0:
        stop_mask = (v_lon + ax * times) < 0.0
        if np.any(stop_mask):
            t_stop = v_lon / (-ax)
            v_lat = -float(ego.vx) * s + float(ego.vy) * c
            disp_lon = v_lon * t_stop + 0.5 * ax * t_stop * t_stop
            disp_lat = v_lat * times + 0.5 * ay * times * times
            sx = float(ego.x) + (disp_lon * c - disp_lat * s)
            sy = float(ego.y) + (disp_lon * s + disp_lat * c)
            ex = np.where(stop_mask, sx, ex)
            ey = np.where(stop_mask, sy, ey)
    return ex, ey


def _score_vectorized_actions(
    ego,
    traffic_list: list,
    action_items: list[tuple[str, tuple[float, float]]],
    horizon: float,
    dt: float,
    safe_distance: float,
    road_bounds: Optional[Tuple[float, float]],
    _precomputed_hypotheses=None,
) -> dict[str, dict]:
    if not _valid_state(ego):
        raise ValueError("Ego state contains non-finite values")
    if horizon <= 0 or dt <= 0 or safe_distance <= COLLISION_DISTANCE:
        raise ValueError("Invalid horizon, dt, or safe distance")

    steps = int(math.ceil(horizon / dt))
    ego_len = float(getattr(ego, "length", 4.8))
    ego_wid = float(getattr(ego, "width", 1.9))
    ego_heading = float(ego.heading)
    risk_distance = max(float(safe_distance), RISK_DISTANCE)

    # Simulate all candidate actions: (A, T)
    a_cnt = len(action_items)
    ex_mat = np.empty((a_cnt, steps), dtype=np.float64)
    ey_mat = np.empty((a_cnt, steps), dtype=np.float64)
    bounds_ok = [True] * a_cnt

    for ai, (_, (ax, ay)) in enumerate(action_items):
        ex_v, ey_v = _simulate_ego_steps(ego, ax, ay, horizon, dt)
        ex_mat[ai] = ex_v
        ey_mat[ai] = ey_v
        if road_bounds is not None:
            y_min, y_max = float(road_bounds[0]), float(road_bounds[1])
            bounds_ok[ai] = footprint_positions_within_road_bounds(
                ex_v, ey_v, ego_heading, ego_len, ego_wid, y_min, y_max
            )

    m = len(traffic_list)
    if m == 0:
        out: dict[str, dict] = {}
        for ai, (name, _) in enumerate(action_items):
            progress = (
                (float(ex_mat[ai, -1]) - ego.x) * math.cos(ego_heading)
                + (float(ey_mat[ai, -1]) - ego.y) * math.sin(ego_heading)
            )
            in_bounds = bounds_ok[ai]
            boundary_penalty = 0.0 if in_bounds else 200.0
            out[name] = {
                "minimum_distance": float("inf"),
                "expected_risk": 0.0,
                "worst_case_risk": 0.0,
                "score": progress - boundary_penalty,
                "in_road_bounds": in_bounds,
                "safe": in_bounds,
                "evaluated_hypotheses": 0,
            }
        return out

    for vehicle in traffic_list:
        if not _valid_state(vehicle):
            raise ValueError("Traffic state contains non-finite values")

    # Gather hypotheses into tensors: (M, H, T)
    if _precomputed_hypotheses is None and predict_multiple is _DEFAULT_PREDICT_MULTIPLE:
        pos_arr, vel_arr, base_probs = predict_multiple_batch(traffic_list, horizon=steps, dt=dt)
        pos_arr = pos_arr.astype(np.float64, copy=False)
        vel_arr = vel_arr.astype(np.float64, copy=False)
        h_cnt = pos_arr.shape[1]
        norm_weights = np.broadcast_to((base_probs / base_probs.sum())[None, :], (m, h_cnt))
    else:
        hyps_per_v = (
            _precomputed_hypotheses
            if _precomputed_hypotheses is not None
            else [predict_multiple(v, horizon=steps, dt=dt) for v in traffic_list]
        )
        for hyps in hyps_per_v:
            if not hyps:
                raise ValueError("Predictor returned no hypotheses")
            for h in hyps:
                if len(h.positions) < steps:
                    raise ValueError("Hypothesis has insufficient future positions")
        h_cnt = len(hyps_per_v[0])
        pos_arr = np.empty((m, h_cnt, steps, 2), dtype=np.float64)
        vel_arr = np.zeros((m, h_cnt, steps, 2), dtype=np.float64)
        weights_arr = np.empty((m, h_cnt), dtype=np.float64)
        for vi, hyps in enumerate(hyps_per_v):
            for hi, h in enumerate(hyps):
                weights_arr[vi, hi] = float(h.probability)
                pos_arr[vi, hi] = np.asarray(h.positions[:steps], dtype=np.float64)
                if h.velocities:
                    vel_arr[vi, hi] = np.asarray(h.velocities[:steps], dtype=np.float64)
        if (
            not np.isfinite(weights_arr).all()
            or (weights_arr < 0.0).any()
            or np.any(weights_arr.sum(axis=1) <= 0.0)
        ):
            raise ValueError("Invalid hypothesis probabilities")
        if not np.isfinite(pos_arr).all():
            raise ValueError("Prediction contains non-finite coordinates")
        norm_weights = weights_arr / weights_arr.sum(axis=1, keepdims=True)

    if not np.isfinite(pos_arr).all():
        raise ValueError("Prediction contains non-finite coordinates")

    veh_lens = np.array([float(getattr(v, "length", 4.8)) for v in traffic_list], dtype=np.float64)[None, :, None, None]
    veh_wids = np.array([float(getattr(v, "width", 1.9)) for v in traffic_list], dtype=np.float64)[None, :, None, None]
    veh_hdgs = np.array([float(v.heading) for v in traffic_list], dtype=np.float64)[None, :, None, None]

    speed_sq = vel_arr[..., 0] ** 2 + vel_arr[..., 1] ** 2
    t_hdgs = np.where(speed_sq > 0.04, np.arctan2(vel_arr[..., 1], vel_arr[..., 0]), veh_hdgs[0])[None, ...]

    # Broadcast shapes: (A, 1, 1, T) vs (1, M, H, T) -> clearances (A, M, H, T)
    clearances = obb_distance_batch(
        ex_mat[:, None, None, :],
        ey_mat[:, None, None, :],
        ego_heading,
        ego_len,
        ego_wid,
        pos_arr[None, ..., 0],
        pos_arr[None, ..., 1],
        t_hdgs,
        veh_lens,
        veh_wids,
    )

    min_per_hyp = np.min(clearances, axis=3)  # (A, M, H)
    risks = np.clip(
        (risk_distance - min_per_hyp) / (risk_distance - COLLISION_DISTANCE),
        0.0,
        1.0,
    )
    veh_exp_risk = np.sum(norm_weights[None, :, :] * risks, axis=2)  # (A, M)
    survival = np.prod(1.0 - np.clip(veh_exp_risk, 0.0, 1.0), axis=1)  # (A,)

    out = {}
    for ai, (name, _) in enumerate(action_items):
        min_d = float(np.min(min_per_hyp[ai]))
        exp_risk = float(1.0 - survival[ai])
        worst_risk = float(np.max(risks[ai]))
        progress = (
            (float(ex_mat[ai, -1]) - ego.x) * math.cos(ego_heading)
            + (float(ey_mat[ai, -1]) - ego.y) * math.sin(ego_heading)
        )
        in_bounds = bounds_ok[ai]
        boundary_penalty = 0.0 if in_bounds else 200.0
        score = progress - 100.0 * exp_risk - 50.0 * worst_risk - boundary_penalty
        out[name] = {
            "minimum_distance": min_d,
            "expected_risk": exp_risk,
            "worst_case_risk": worst_risk,
            "score": score,
            "in_road_bounds": in_bounds,
            "safe": in_bounds and (min_d >= safe_distance),
            "evaluated_hypotheses": m * h_cnt,
        }
    return out


def evaluate_action(
    ego,
    traffic,
    ax,
    ay,
    horizon=DEFAULT_HORIZON,
    dt=DEFAULT_DT,
    safe_distance=SAFE_DISTANCE,
    road_bounds: Optional[Tuple[float, float]] = None,
    _precomputed_hypotheses=None,
    road_geometry: Optional[DividedCarriagewayGeometry] = None,
):
    traffic_list, _, _ = filter_traffic_by_carriageway(ego, traffic, road_geometry)
    return _score_vectorized_actions(
        ego,
        traffic_list,
        [("action", (float(ax), float(ay)))],
        horizon=horizon,
        dt=dt,
        safe_distance=safe_distance,
        road_bounds=road_bounds,
        _precomputed_hypotheses=_precomputed_hypotheses,
    )["action"]


def choose_action(
    ego,
    traffic,
    horizon=DEFAULT_HORIZON,
    dt=DEFAULT_DT,
    road_bounds: Optional[Tuple[float, float]] = None,
    road_geometry: Optional[DividedCarriagewayGeometry] = None,
    traffic_forecasts=None,
    blind_zone_status: Optional[dict] = None,
):
    if not _valid_state(ego):
        raise ValueError("Ego state contains non-finite values")
    if horizon <= 0 or dt <= 0:
        raise ValueError("Invalid horizon or dt")

    precomputed_hyps = None
    pred_source = "cv_fallback"
    if traffic_forecasts is not None:
        fc_list = list(traffic_forecasts)
        traffic_all = [fc.vehicle_state for fc in fc_list]
        for vehicle in traffic_all:
            if not _valid_state(vehicle):
                raise ValueError("Traffic state contains non-finite values")
        traffic_list, _, geo_classes = filter_traffic_by_carriageway(ego, traffic_all, road_geometry)
        rel_fcs = [fc for fc, gc in zip(fc_list, geo_classes) if not gc.get("exclude_from_risk", False)]
        if rel_fcs:
            precomputed_hyps = [fc.hypotheses for fc in rel_fcs]
            if any(getattr(fc, "prediction_source", "") == "gru_v3_calibrated" for fc in rel_fcs):
                pred_source = "gru_v3_calibrated"
    else:
        traffic_all = list(traffic)
        for vehicle in traffic_all:
            if not _valid_state(vehicle):
                raise ValueError("Traffic state contains non-finite values")
        traffic_list, _, _ = filter_traffic_by_carriageway(ego, traffic_all, road_geometry)

    eff_bounds = (
        road_bounds
        if road_bounds is not None
        else (road_geometry.road_bounds if road_geometry is not None else None)
    )
    results = _score_vectorized_actions(
        ego,
        traffic_list,
        list(ACTIONS.items()),
        horizon=horizon,
        dt=dt,
        safe_distance=SAFE_DISTANCE,
        road_bounds=eff_bounds,
        _precomputed_hypotheses=precomputed_hyps,
    )
    for act_name, res in results.items():
        res["prediction_source"] = pred_source if precomputed_hyps is not None else "multi_hypothesis_cv"
        if blind_zone_status is not None and act_name in ("move_left", "move_right"):
            side_key = "left" if act_name == "move_left" else "right"
            bz_state = str(blind_zone_status.get(side_key, "UNKNOWN"))
            res["blind_zone_state"] = bz_state
            if bz_state != "CLEAR":
                res["safe"] = False
                res["score"] = float(res["score"]) - 150.0

    safe = [(name, result) for name, result in results.items() if result["safe"]]
    if not safe:
        return "brake", results
    return max(safe, key=lambda item: item[1]["score"])[0], results
