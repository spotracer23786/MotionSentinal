"""Independent P8 Overtake & Lateral Safety Supervisor.

Validates every proposed lane change, return manoeuvre, and active transition
independently from the quintic planner using constant-velocity conservative rollouts,
rear-radar gap/TTC gates, side blind-zone freshness, and dual-lane abort evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

from perception.surround_radar import LaneOccupancy, SurroundPerceptionSnapshot, nearest_lane_index
from planning.lane_change_fsm import OvertakeState
from planning.overtake_planner import QuinticLaneTrajectory
from safety.geometry import footprint_positions_within_road_bounds, obb_distance_batch
from vehicle.state import VehicleState


@dataclass(frozen=True)
class OvertakeSupervisorConfig:
    """Strict independent safety parameters for lateral & rear-gap validation."""

    min_obb_clearance_m: float = 1.65
    min_rear_gap_m: float = 24.0
    min_rear_ttc_s: float = 4.2
    min_adjacent_front_gap_m: float = 25.0
    min_track_confidence: float = 0.55
    min_manoeuvre_ahead_m: float = 32.0
    road_bounds: tuple[float, float] = (1.25, 12.50)
    horizon_s: float = 4.0
    dt_s: float = 0.2


@dataclass
class SupervisorVerdict:
    approved: bool
    reason: str
    recovery_lane_y: Optional[float] = None
    recommend_brake: bool = False
    min_cv_clearance_m: float = float("inf")


class OvertakeSafetySupervisor:
    """Independent constant-velocity safety gate validating P8 overtake maneuvers."""

    def __init__(self, cfg: Optional[OvertakeSupervisorConfig] = None) -> None:
        self.cfg = cfg or OvertakeSupervisorConfig()
        self.rejections: int = 0
        self.abort_interventions: int = 0

    def _pick_safer_abort_lane(
        self,
        ego: VehicleState,
        snap: SurroundPerceptionSnapshot,
        origin_y: float,
        target_y: float,
        lane_centers: Sequence[float] = (10.6, 6.875, 3.2),
    ) -> float:
        orig_occ = snap.lanes.get(nearest_lane_index(origin_y, lane_centers))
        targ_occ = snap.lanes.get(nearest_lane_index(target_y, lane_centers))

        def _score(occ: Optional[LaneOccupancy]) -> float:
            if occ is None or occ.blind_zone_status == "UNKNOWN":
                return -500.0
            s = 100.0
            if occ.side_occupied:
                s -= 300.0
            if occ.front_gap_m < 10.0:
                s -= 150.0
            if occ.rear_gap_m < 15.0:
                s -= 200.0
            if math.isfinite(occ.rear_ttc_s) and occ.rear_ttc_s < 3.2:
                s -= 250.0
            return s - 2.0 * abs(float(ego.y) - float(occ.lane_y))

        so, st = _score(orig_occ), _score(targ_occ)
        if max(so, st) < -50.0:
            return max(self.cfg.road_bounds[0] + 0.8, min(self.cfg.road_bounds[1] - 0.8, float(ego.y)))
        return float(origin_y) if so >= st else float(target_y)

    def _independent_cv_clearance(
        self,
        now_s: float,
        ego: VehicleState,
        trajectory: QuinticLaneTrajectory,
        tracks: Sequence[Any],
    ) -> float:
        if not tracks:
            return float("inf")
        abs_times = trajectory.start_time_s + trajectory.times_rel_s
        rem_mask = abs_times >= (float(now_s) - 0.05)
        if not np.any(rem_mask):
            return float("inf")
        wx = trajectory.world_x[rem_mask]
        wy = trajectory.world_y[rem_mask]
        t_future = np.maximum(0.0, abs_times[rem_mask] - float(now_s))
        ch, sh = math.cos(float(ego.heading)), math.sin(float(ego.heading))
        ego_len = float(getattr(ego, "length", 4.93))
        ego_wid = float(getattr(ego, "width", 1.86))

        tx_list, ty_list, th_list, tl_list, tw_list = [], [], [], [], []
        for tr in tracks:
            tx = float(getattr(tr, "x", float("nan")))
            ty = float(getattr(tr, "y", float("nan")))
            tvx = float(getattr(tr, "vx", float("nan")))
            tvy = float(getattr(tr, "vy", float("nan")))
            if not all(math.isfinite(v) for v in (tx, ty, tvx, tvy)):
                continue
            if int(getattr(tr, "hits", 0)) < 3:
                continue
            if bool(getattr(tr, "coasting", False)) and int(getattr(tr, "hits", 0)) < 5:
                continue
            if ty < 0.0 and (tvx * ch + tvy * sh) < -0.5:
                continue
            unc = float(min(1.5, 0.5 * float(getattr(tr, "position_uncertainty", 0.25))))
            tx_list.append(tx + tvx * t_future)
            ty_list.append(ty + tvy * t_future)
            th_list.append([math.atan2(tvy, tvx) if math.hypot(tvx, tvy) > 0.4 else float(ego.heading)])
            tl_list.append([4.8 + unc])
            tw_list.append([1.9 + 0.6 * unc])

        if not tx_list:
            return float("inf")

        clrs = obb_distance_batch(
            wx[None, :], wy[None, :], float(ego.heading), ego_len, ego_wid,
            np.stack(tx_list, axis=0),
            np.stack(ty_list, axis=0),
            np.array(th_list, dtype=np.float64),
            np.array(tl_list, dtype=np.float64),
            np.array(tw_list, dtype=np.float64),
        )
        return float(np.min(clrs))

    def validate(
        self,
        now_s: float,
        ego: VehicleState,
        fsm_state: OvertakeState,
        snap: SurroundPerceptionSnapshot,
        trajectory: Optional[QuinticLaneTrajectory],
        active_tracks: Sequence[Any],
        origin_lane_y: float,
        target_lane_y: float,
        lane_centers: Sequence[float] = (10.6, 6.875, 3.2),
    ) -> SupervisorVerdict:
        """Independently verify lateral maneuver request or active trajectory safety."""
        # Non-lateral cruise / following states: check front proximity only
        is_lateral = fsm_state in (
            OvertakeState.REQUEST_LANE_CHANGE,
            OvertakeState.EXECUTE_LANE_CHANGE,
            OvertakeState.RETURN_TO_LANE,
            OvertakeState.CHECK_RETURN_GAP,
        )
        if not is_lateral:
            return SupervisorVerdict(approved=True, reason="NON_LATERAL_OK")

        # 1. Sensor health & freshness check
        if not snap.health.is_fresh(now_s) or not snap.health.front_ok or not snap.health.rear_ok:
            self.rejections += 1
            rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
            return SupervisorVerdict(False, "STALE_OR_MISSING_RADARS", recovery_lane_y=rec, recommend_brake=True)

        targ_idx = nearest_lane_index(target_lane_y, lane_centers)
        targ_occ = snap.lanes.get(targ_idx)
        if targ_occ is None or targ_occ.blind_zone_status == "UNKNOWN":
            self.rejections += 1
            rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
            return SupervisorVerdict(False, "BLIND_ZONE_UNKNOWN", recovery_lane_y=rec, recommend_brake=True)

        # 2. Target lane side/blind-zone occupancy & tracking confidence
        if targ_occ.side_occupied or targ_occ.blind_zone_status == "OCCUPIED":
            self.rejections += 1
            if fsm_state in (OvertakeState.EXECUTE_LANE_CHANGE, OvertakeState.RETURN_TO_LANE):
                self.abort_interventions += 1
            rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
            return SupervisorVerdict(False, "ADJACENT_LANE_OCCUPIED", recovery_lane_y=rec, recommend_brake=True)

        if targ_occ.track_confidence < self.cfg.min_track_confidence:
            self.rejections += 1
            rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
            return SupervisorVerdict(False, "LOW_TRACKING_CONFIDENCE", recovery_lane_y=rec, recommend_brake=True)

        # 3. Rear approaching vehicle gate (strictly enforced for outgoing overtake requests; relaxed when already ahead on return)
        min_r_gap = self.cfg.min_rear_gap_m if fsm_state != OvertakeState.RETURN_TO_LANE else 15.0
        min_r_ttc = self.cfg.min_rear_ttc_s if fsm_state != OvertakeState.RETURN_TO_LANE else 3.0
        if targ_occ.rear_gap_m < min_r_gap:
            self.rejections += 1
            rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
            return SupervisorVerdict(False, "REAR_GAP_INSUFFICIENT", recovery_lane_y=rec, recommend_brake=True)

        if targ_occ.rear_closing_speed_mps is not None and targ_occ.rear_closing_speed_mps > 2.0:
            req_gap = max(min_r_gap, targ_occ.rear_closing_speed_mps * min_r_ttc + 10.0)
            if targ_occ.rear_gap_m < req_gap or (math.isfinite(targ_occ.rear_ttc_s) and targ_occ.rear_ttc_s < min_r_ttc):
                self.rejections += 1
                if fsm_state in (OvertakeState.EXECUTE_LANE_CHANGE, OvertakeState.RETURN_TO_LANE):
                    self.abort_interventions += 1
                rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
                return SupervisorVerdict(False, "REAR_APPROACHING_TOO_FAST", recovery_lane_y=rec, recommend_brake=True)

        # 4. Safe maneuver distance / target lane forward obstruction check (especially on return feasibility)
        if fsm_state == OvertakeState.REQUEST_LANE_CHANGE:
            if targ_occ.front_gap_m < self.cfg.min_adjacent_front_gap_m:
                self.rejections += 1
                return SupervisorVerdict(False, "NO_SAFE_RETURN_MANOEUVRE_SPACE", recovery_lane_y=origin_lane_y, recommend_brake=True)

        # 5. Trajectory validity, road boundary & independent CV + OBB clearance
        if trajectory is None or not trajectory.feasible:
            self.rejections += 1
            rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
            return SupervisorVerdict(False, "TRAJECTORY_CONSTRAINTS_VIOLATED", recovery_lane_y=rec, recommend_brake=True)

        if not footprint_positions_within_road_bounds(
            trajectory.world_x,
            trajectory.world_y,
            float(ego.heading),
            float(getattr(ego, "length", 4.93)),
            float(getattr(ego, "width", 1.86)),
            self.cfg.road_bounds[0],
            self.cfg.road_bounds[1],
        ):
            self.rejections += 1
            rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
            return SupervisorVerdict(False, "TRAJECTORY_LEAVES_ROAD_BOUNDS", recovery_lane_y=rec, recommend_brake=True)

        min_cv_clr = self._independent_cv_clearance(now_s, ego, trajectory, active_tracks)
        if not math.isfinite(min_cv_clr) or min_cv_clr < self.cfg.min_obb_clearance_m:
            self.rejections += 1
            if fsm_state in (OvertakeState.EXECUTE_LANE_CHANGE, OvertakeState.RETURN_TO_LANE):
                self.abort_interventions += 1
            rec = self._pick_safer_abort_lane(ego, snap, origin_lane_y, target_lane_y, lane_centers)
            return SupervisorVerdict(
                False,
                "CV_COLLISION_RISK_EXCEEDED",
                recovery_lane_y=rec,
                recommend_brake=True,
                min_cv_clearance_m=min_cv_clr,
            )

        return SupervisorVerdict(approved=True, reason="SUPERVISOR_APPROVED", min_cv_clearance_m=min_cv_clr)
