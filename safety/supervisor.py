"""Independent vectorized constant-velocity safety gate with footprint & boundary checks."""
import math
from typing import Optional, Tuple
import numpy as np

from planning.risk_aware_planner import ACTIONS, SAFE_DISTANCE, _simulate_ego_steps, simulate_vehicle
from safety.geometry import footprint_positions_within_road_bounds, obb_distance, obb_distance_batch
from safety.road_geometry import (
    DividedCarriagewayGeometry,
    filter_traffic_by_carriageway,
)


def _valid_state(state):
    return all(math.isfinite(float(v)) for v in
               (state.x, state.y, state.vx, state.vy, state.heading))


def _minimum_separation(
    ego, traffic, a_lon, a_lat, horizon, dt, _ego_positions=None
):
    ego_len = float(getattr(ego, "length", 4.8))
    ego_wid = float(getattr(ego, "width", 1.9))
    ego_heading = float(ego.heading)
    veh_len = float(getattr(traffic, "length", 4.8))
    veh_wid = float(getattr(traffic, "width", 1.9))
    veh_heading = float(traffic.heading)

    steps = int(math.ceil(horizon / dt))
    if _ego_positions is not None:
        ex = np.array([p[0] for p in _ego_positions], dtype=np.float64)
        ey = np.array([p[1] for p in _ego_positions], dtype=np.float64)
    else:
        ex, ey = _simulate_ego_steps(ego, a_lon, a_lat, horizon, dt)
    times = np.minimum(np.arange(1, steps + 1, dtype=np.float64) * dt, float(horizon))
    tx = float(traffic.x) + float(traffic.vx) * times
    ty = float(traffic.y) + float(traffic.vy) * times
    clearances = obb_distance_batch(
        ex, ey, ego_heading, ego_len, ego_wid,
        tx, ty, veh_heading, veh_len, veh_wid,
    )
    return float(np.min(clearances))


def safety_check(
    ego,
    traffic,
    proposed_action,
    horizon=3.0,
    dt=0.1,
    safe_distance=SAFE_DISTANCE,
    road_bounds: Optional[Tuple[float, float]] = None,
    road_geometry: Optional[DividedCarriagewayGeometry] = None,
):
    if proposed_action not in ACTIONS or horizon <= 0 or dt <= 0:
        return "brake"
    if safe_distance <= 0 or not _valid_state(ego):
        return "brake"

    traffic_all = list(traffic)
    for vehicle in traffic_all:
        if not _valid_state(vehicle):
            return "brake"

    traffic_list, _, _ = filter_traffic_by_carriageway(ego, traffic_all, road_geometry)
    eff_bounds = (
        road_bounds
        if road_bounds is not None
        else (road_geometry.road_bounds if road_geometry is not None else None)
    )

    a_lon, a_lat = ACTIONS[proposed_action]
    steps = int(math.ceil(horizon / dt))
    ego_len = float(getattr(ego, "length", 4.8))
    ego_wid = float(getattr(ego, "width", 1.9))
    ego_heading = float(ego.heading)
    ex, ey = _simulate_ego_steps(ego, a_lon, a_lat, horizon, dt)

    if eff_bounds is not None and proposed_action != "brake":
        y_min, y_max = float(eff_bounds[0]), float(eff_bounds[1])
        if not footprint_positions_within_road_bounds(
            ex, ey, ego_heading, ego_len, ego_wid, y_min, y_max
        ):
            return "brake"

    if not traffic_list:
        return proposed_action

    # Separate independent CV kinematics across all risk-relevant vehicles at once: (M, T)
    times = np.minimum(np.arange(1, steps + 1, dtype=np.float64) * dt, float(horizon))[None, :]
    vx = np.array([float(v.vx) for v in traffic_list], dtype=np.float64)[:, None]
    vy = np.array([float(v.vy) for v in traffic_list], dtype=np.float64)[:, None]
    tx = np.array([float(v.x) for v in traffic_list], dtype=np.float64)[:, None] + vx * times
    ty = np.array([float(v.y) for v in traffic_list], dtype=np.float64)[:, None] + vy * times

    veh_lens = np.array([float(getattr(v, "length", 4.8)) for v in traffic_list], dtype=np.float64)[:, None]
    veh_wids = np.array([float(getattr(v, "width", 1.9)) for v in traffic_list], dtype=np.float64)[:, None]
    veh_hdgs = np.array([float(v.heading) for v in traffic_list], dtype=np.float64)[:, None]

    # Fast bounding-circle filter per vehicle before exact OBB
    ego_r = 0.5 * math.hypot(ego_len, ego_wid)
    r_sum_safe = ego_r + 0.5 * np.hypot(veh_lens, veh_wids) + float(safe_distance)
    dist_sq = (tx - ex[None, :]) ** 2 + (ty - ey[None, :]) ** 2
    candidate_mask = np.any(dist_sq < r_sum_safe ** 2, axis=1)
    if not np.any(candidate_mask):
        return proposed_action

    clearances = obb_distance_batch(
        ex[None, :],
        ey[None, :],
        ego_heading,
        ego_len,
        ego_wid,
        tx[candidate_mask],
        ty[candidate_mask],
        veh_hdgs[candidate_mask],
        veh_lens[candidate_mask],
        veh_wids[candidate_mask],
    )
    min_sep = float(np.min(clearances))
    if not math.isfinite(min_sep) or min_sep < safe_distance:
        return "brake"
    return proposed_action
