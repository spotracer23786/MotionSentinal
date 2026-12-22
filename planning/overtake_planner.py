"""Smooth quintic polynomial lateral trajectory generator and dynamic collision evaluator (P8)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

from perception.frames import body_to_world_vector
from safety.geometry import footprint_positions_within_road_bounds, obb_distance_batch
from vehicle.state import VehicleState


@dataclass(frozen=True)
class TrajectoryConstraints:
    """Hard kinematic, comfort, and safety bounds enforced on lane-change splines."""

    max_lat_accel_mps2: float = 2.2
    max_lat_jerk_mps3: float = 5.8
    max_steering_rad: float = 0.35
    wheelbase_m: float = 2.85
    road_bounds: tuple[float, float] = (1.25, 12.50)
    min_obb_clearance_m: float = 1.65
    candidate_durations_s: tuple[float, ...] = (3.4, 3.8, 4.2, 4.6)


@dataclass
class QuinticLaneTrajectory:
    """Sampled smooth lane-change or lane-keeping trajectory with kinematics & safety metrics."""

    start_time_s: float
    duration_s: float
    start_y: float
    target_y: float
    target_speed_mps: float
    ego_heading: float
    times_rel_s: np.ndarray
    world_x: np.ndarray
    world_y: np.ndarray
    vy_lat: np.ndarray
    ay_lat: np.ndarray
    jy_lat: np.ndarray
    curvature: np.ndarray
    max_lat_accel: float
    max_lat_jerk: float
    max_steer_rad: float
    min_obb_clearance_m: float
    in_road_bounds: bool
    feasible: bool
    cost: float
    rejection_reason: str = "OK"

    def sample_reference(self, now_s: float) -> tuple[float, float, float, float]:
        """Return ``(ref_y, ref_vy_world, ref_heading_rad, ff_steer_rad)`` at ``now_s``."""
        dt = max(0.0, min(self.duration_s, float(now_s) - self.start_time_s))
        T = max(1e-3, self.duration_s)
        tau = dt / T
        dy = self.target_y - self.start_y

        # C^2 minimum-jerk quintic polynomial: s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
        t2 = tau * tau
        t3 = t2 * tau
        t4 = t3 * tau
        t5 = t4 * tau
        s = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
        ds_dt = (30.0 * t2 - 60.0 * t3 + 30.0 * t4) / T
        d2s_dt2 = (60.0 * tau - 180.0 * t2 + 120.0 * t3) / (T * T)

        ref_y = self.start_y + dy * s
        vy_w = dy * ds_dt
        ay_w = dy * d2s_dt2

        # Compute road heading assuming forward along ego_heading (~pi means vx < 0)
        ch = math.cos(self.ego_heading)
        sh = math.sin(self.ego_heading)
        v_lon = max(1.5, float(self.target_speed_mps))
        vx_w = v_lon * ch
        vy_tot = v_lon * sh + vy_w
        ref_hdg = math.atan2(vy_tot, vx_w)

        spd2 = max(2.25, vx_w * vx_w + vy_tot * vy_tot)
        # Signed curvature in world (+left around +Z): (vx*ay - vy*ax)/v^3, ax = 0
        kappa_world = (vx_w * ay_w) / (spd2 ** 1.5)
        # Convert positive-left world curvature to Webots steering angle (negative steers left)
        ff_steer = max(-0.35, min(0.35, -math.atan(2.85 * kappa_world)))
        return ref_y, vy_w, ref_hdg, ff_steer


def evaluate_quintic_trajectory(
    ego: VehicleState,
    target_y: float,
    target_speed_mps: float,
    now_s: float,
    duration_s: float,
    forecasts: Sequence[Any] = (),
    tracks: Sequence[Any] = (),
    dt: float = 0.2,
    constraints: Optional[TrajectoryConstraints] = None,
) -> QuinticLaneTrajectory:
    """Evaluate a single quintic lateral trajectory against dynamics, bounds, and predicted OBB risk."""
    cfg = constraints or TrajectoryConstraints()
    T = max(0.5, float(duration_s))
    steps = max(2, int(math.ceil(T / float(dt))))
    t_rel = np.linspace(float(dt), T, steps, dtype=np.float64)
    tau = t_rel / T

    y0 = float(ego.y)
    dy = float(target_y) - y0
    s = 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5
    ds = (30.0 * tau ** 2 - 60.0 * tau ** 3 + 30.0 * tau ** 4) / T
    d2s = (60.0 * tau - 180.0 * tau ** 2 + 120.0 * tau ** 3) / (T * T)
    d3s = (60.0 - 360.0 * tau + 360.0 * tau ** 2) / (T * T * T)

    wy = y0 + dy * s
    vy = dy * ds
    ay = dy * d2s
    jy = dy * d3s

    ch = math.cos(float(ego.heading))
    sh = math.sin(float(ego.heading))
    v_lon0 = max(0.5, float(ego.vx) * ch + float(ego.vy) * sh)
    v_lon_avg = max(1.0, 0.5 * (v_lon0 + max(0.5, float(target_speed_mps))))
    wx = float(ego.x) + v_lon_avg * ch * t_rel

    max_ay = float(np.max(np.abs(ay)))
    max_jy = float(np.max(np.abs(jy)))
    vx_w = v_lon_avg * ch
    spd3 = np.maximum(1.5, np.hypot(vx_w, v_lon_avg * sh + vy)) ** 3
    kappa = (vx_w * ay) / spd3
    max_steer = float(np.max(np.abs(np.arctan(cfg.wheelbase_m * kappa))))

    ego_len = float(getattr(ego, "length", 4.93))
    ego_wid = float(getattr(ego, "width", 1.86))
    y_min, y_max = cfg.road_bounds
    in_bounds = footprint_positions_within_road_bounds(
        wx, wy, float(ego.heading), ego_len, ego_wid, y_min, y_max
    )

    reason = "OK"
    if not in_bounds:
        reason = "OUT_OF_ROAD_BOUNDS"
    elif max_ay > cfg.max_lat_accel_mps2:
        reason = "EXCESS_LAT_ACCEL"
    elif max_jy > cfg.max_lat_jerk_mps3:
        reason = "EXCESS_LAT_JERK"
    elif max_steer > cfg.max_steering_rad:
        reason = "EXCESS_STEERING"

    min_clr = float("inf")
    # Build future target trajectories from forecasts where available, else CV from tracks
    fc_map = {str(fc.vehicle_state.vehicle_id): fc for fc in forecasts}
    track_states: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []

    if tracks:
        for tr in tracks:
            tx0 = float(getattr(tr, "x", float("nan")))
            ty0 = float(getattr(tr, "y", float("nan")))
            tvx = float(getattr(tr, "vx", float("nan")))
            tvy = float(getattr(tr, "vy", float("nan")))
            if not all(math.isfinite(v) for v in (tx0, ty0, tvx, tvy)):
                continue
            if int(getattr(tr, "hits", 2)) < 2:
                continue
            if ty0 < 0.0 and (tvx * ch + tvy * sh) < -0.5:
                continue

            tid_s = f"R{getattr(tr, 'track_id', getattr(tr, 'vehicle_id', ''))}"
            fc = fc_map.get(tid_s) or fc_map.get(str(getattr(tr, "track_id", ""))) or fc_map.get(str(getattr(tr, "vehicle_id", "")))
            unc_pad = 0.0
            pts_raw = None
            unc_raw = None
            if fc is not None:
                if getattr(fc, "hypotheses", None):
                    pts_raw = fc.hypotheses[0].positions
                    unc_raw = getattr(fc, "sigma_xy", None)
                elif getattr(fc, "trajectory_xy", None) is not None:
                    pts_raw = fc.trajectory_xy
                    unc_raw = getattr(fc, "uncertainty_xy", None)

            if pts_raw is not None and len(pts_raw) > 0:
                pts = np.asarray(pts_raw, dtype=np.float64)
                fc_t = np.arange(1, len(pts) + 1, dtype=np.float64) * 0.2
                # Extrapolate tail with final velocity beyond 3.0s if T > 3.0s
                tail_dt = np.maximum(0.0, t_rel - fc_t[-1])
                pred_x = np.interp(np.minimum(t_rel, fc_t[-1]), fc_t, pts[:, 0]) + tvx * tail_dt
                pred_y = np.interp(np.minimum(t_rel, fc_t[-1]), fc_t, pts[:, 1]) + tvy * tail_dt
                if unc_raw is not None and len(unc_raw) > 0:
                    unc_arr = np.asarray(unc_raw, dtype=np.float64)
                    unc_pad = float(min(3.0, 0.5 * np.mean(np.hypot(unc_arr[:, 0], unc_arr[:, 1]))))
                else:
                    unc_pad = float(min(3.0, 0.5 * float(getattr(fc, "kalman_unc_m", getattr(tr, "position_uncertainty", 0.25)))))
            else:
                pred_x = tx0 + tvx * t_rel
                pred_y = ty0 + tvy * t_rel
                unc_pad = float(min(3.0, 0.5 * float(getattr(tr, "position_uncertainty", 0.25))))

            th = math.atan2(tvy, tvx) if math.hypot(tvx, tvy) > 0.4 else float(ego.heading)
            # Operational safety margin includes uncertainty inflation cleanly
            track_states.append((pred_x, pred_y, th, 4.8 + unc_pad, 1.9 + 0.6 * unc_pad))

    if track_states:
        tx_m = np.stack([item[0] for item in track_states], axis=0)
        ty_m = np.stack([item[1] for item in track_states], axis=0)
        th_m = np.array([[item[2]] for item in track_states], dtype=np.float64)
        tl_m = np.array([[item[3]] for item in track_states], dtype=np.float64)
        tw_m = np.array([[item[4]] for item in track_states], dtype=np.float64)
        clrs = obb_distance_batch(
            wx[None, :], wy[None, :], float(ego.heading), ego_len, ego_wid,
            tx_m, ty_m, th_m, tl_m, tw_m,
        )
        min_clr = float(np.min(clrs))
        if not math.isfinite(min_clr) or min_clr < cfg.min_obb_clearance_m:
            if reason == "OK":
                reason = "COLLISION_RISK"

    feasible = reason == "OK"
    clr_pen = 0.0 if not math.isfinite(min_clr) else max(0.0, 5.0 - min_clr) * 4.0
    cost = 0.8 * T + 0.6 * max_ay + 0.3 * max_jy + clr_pen + (0.0 if feasible else 1000.0)

    return QuinticLaneTrajectory(
        start_time_s=float(now_s),
        duration_s=T,
        start_y=y0,
        target_y=float(target_y),
        target_speed_mps=float(target_speed_mps),
        ego_heading=float(ego.heading),
        times_rel_s=t_rel,
        world_x=wx,
        world_y=wy,
        vy_lat=vy,
        ay_lat=ay,
        jy_lat=jy,
        curvature=kappa,
        max_lat_accel=max_ay,
        max_lat_jerk=max_jy,
        max_steer_rad=max_steer,
        min_obb_clearance_m=min_clr,
        in_road_bounds=in_bounds,
        feasible=feasible,
        cost=float(cost),
        rejection_reason=reason,
    )


class QuinticOvertakePlanner:
    """Selects optimal collision-free, dynamically constrained quintic lane-change spline."""

    def __init__(self, constraints: Optional[TrajectoryConstraints] = None) -> None:
        self.constraints = constraints or TrajectoryConstraints()

    def plan_lane_change(
        self,
        ego: VehicleState,
        target_y: float,
        target_speed_mps: float,
        now_s: float,
        forecasts: Sequence[Any] = (),
        tracks: Sequence[Any] = (),
    ) -> QuinticLaneTrajectory:
        candidates = [
            evaluate_quintic_trajectory(
                ego=ego,
                target_y=target_y,
                target_speed_mps=target_speed_mps,
                now_s=now_s,
                duration_s=dur,
                forecasts=forecasts,
                tracks=tracks,
                constraints=self.constraints,
            )
            for dur in self.constraints.candidate_durations_s
        ]
        feasible = [c for c in candidates if c.feasible]
        if feasible:
            return min(feasible, key=lambda c: c.cost)
        return min(candidates, key=lambda c: c.cost)
