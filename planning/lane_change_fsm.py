"""12-State Autonomous Overtake & Obstacle Avoidance State Machine (P8)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional

from perception.surround_radar import LaneOccupancy, SurroundPerceptionSnapshot, nearest_lane_index
from vehicle.state import VehicleState


class OvertakeState(str, Enum):
    KEEP_LANE = "KEEP_LANE"
    FOLLOW_LEAD = "FOLLOW_LEAD"
    PREPARE_OVERTAKE = "PREPARE_OVERTAKE"
    CHECK_ADJACENT_LANE = "CHECK_ADJACENT_LANE"
    CHECK_REAR_GAP = "CHECK_REAR_GAP"
    REQUEST_LANE_CHANGE = "REQUEST_LANE_CHANGE"
    EXECUTE_LANE_CHANGE = "EXECUTE_LANE_CHANGE"
    PASS_OBSTACLE = "PASS_OBSTACLE"
    CHECK_RETURN_GAP = "CHECK_RETURN_GAP"
    RETURN_TO_LANE = "RETURN_TO_LANE"
    COMPLETE = "COMPLETE"
    ABORT_AND_RECOVER = "ABORT_AND_RECOVER"


@dataclass
class OvertakeConfig:
    """Validated timing, gap, and TTC thresholds for state transitions."""

    lane_centers: tuple[float, ...] = (10.6, 6.875, 3.2)  # index 2=left passing, 1=center, 0=right
    lead_trigger_gap_m: float = 55.0
    stationary_speed_mps: float = 1.2
    min_speed_advantage_mps: float = 1.8
    prepare_dwell_s: float = 0.35
    adjacent_confirm_s: float = 0.30
    rear_confirm_s: float = 0.30
    min_front_adj_gap_m: float = 28.0
    min_rear_gap_m: float = 24.0
    min_rear_ttc_s: float = 4.2
    pass_clear_long_m: float = 11.5
    min_return_front_gap_m: float = 14.0
    min_return_rear_gap_m: float = 16.0
    min_return_rear_ttc_s: float = 3.2
    lane_arrival_tol_m: float = 0.45
    cooldown_after_abort_s: float = 1.8
    cooldown_after_complete_s: float = 1.2
    min_track_confidence: float = 0.55


@dataclass
class FSMDecision:
    state: OvertakeState
    active_target_lane_y: float
    origin_lane_y: float
    passing_lane_y: Optional[float]
    passed_track_id: Optional[int]
    abort_reason: str = ""
    transitioned_from: Optional[OvertakeState] = None


class LaneChangeFSM:
    """Deterministic 12-state overtaking & obstacle avoidance FSM with dual-lane safe abort."""

    def __init__(self, origin_lane_y: float = 6.875, cfg: Optional[OvertakeConfig] = None) -> None:
        self.cfg = cfg or OvertakeConfig()
        self.state: OvertakeState = OvertakeState.KEEP_LANE
        self.state_entered_at_s: float = 0.0
        self.origin_lane_y: float = float(origin_lane_y)
        self.target_lane_y: float = float(origin_lane_y)
        self.passing_lane_y: Optional[float] = None
        self.target_track_id: Optional[int] = None
        self.last_obstacle_world: Optional[tuple[float, float]] = None
        self.cooldown_until_s: float = -1e9
        self.abort_reason: str = ""

        self.overtake_attempts: int = 0
        self.overtake_successes: int = 0
        self.abort_count: int = 0

    def _transition(self, new_state: OvertakeState, now_s: float) -> OvertakeState:
        old = self.state
        if new_state != old:
            self.state = new_state
            self.state_entered_at_s = float(now_s)
        return old

    def _pick_passing_lane(self, ego_lane_idx: int, snap: SurroundPerceptionSnapshot) -> Optional[LaneOccupancy]:
        """Prefer passing to left faster lane (higher lane_index in (10.6, 6.875, 3.2)), fallback right."""
        candidates: list[LaneOccupancy] = []
        # Left lane = idx + 1 toward y=3.2; Right lane = idx - 1 toward y=10.6
        if (ego_lane_idx + 1) in snap.lanes:
            candidates.append(snap.lanes[ego_lane_idx + 1])
        if (ego_lane_idx - 1) in snap.lanes:
            candidates.append(snap.lanes[ego_lane_idx - 1])
        for cand in candidates:
            if cand.blind_zone_status == "CLEAR" and not cand.side_occupied:
                return cand
        return candidates[0] if candidates else None

    @staticmethod
    def _lane_safe_for_recovery(
        occ: Optional[LaneOccupancy],
        ego: VehicleState,
        min_front_m: float = 8.0,
        min_rear_m: float = 12.0,
        min_rear_ttc_s: float = 2.8,
    ) -> float:
        """Score a candidate recovery lane based on blind-zone confidence, front/rear OBB, and rear TTC."""
        if occ is None:
            return -1e6
        if occ.blind_zone_status == "UNKNOWN":
            return -500.0
        score = 100.0
        if occ.side_occupied:
            score -= 250.0
        if occ.front_gap_m < min_front_m:
            score -= 120.0 + 10.0 * (min_front_m - occ.front_gap_m)
        if occ.rear_gap_m < min_rear_m:
            score -= 160.0 + 10.0 * (min_rear_m - occ.rear_gap_m)
        if math.isfinite(occ.rear_ttc_s) and occ.rear_ttc_s < min_rear_ttc_s:
            score -= 200.0 + 25.0 * (min_rear_ttc_s - occ.rear_ttc_s)
        # Mild preference for closer lane center to avoid wide emergency swerves if both are equal
        score -= 2.5 * abs(float(ego.y) - float(occ.lane_y))
        return score

    def select_safe_recovery_lane(
        self,
        ego: VehicleState,
        snap: SurroundPerceptionSnapshot,
        preferred_lane_y: Optional[float] = None,
    ) -> float:
        """Evaluate BOTH origin lane and target lane before choosing recovery target (never blind return!)."""
        orig_idx = nearest_lane_index(self.origin_lane_y, self.cfg.lane_centers)
        targ_idx = nearest_lane_index(self.passing_lane_y or self.target_lane_y, self.cfg.lane_centers)
        orig_occ = snap.lanes.get(orig_idx)
        targ_occ = snap.lanes.get(targ_idx)

        s_orig = self._lane_safe_for_recovery(orig_occ, ego)
        s_targ = self._lane_safe_for_recovery(targ_occ, ego)
        if preferred_lane_y is not None:
            pref_idx = nearest_lane_index(preferred_lane_y, self.cfg.lane_centers)
            if pref_idx == orig_idx:
                s_orig += 10.0
            elif pref_idx == targ_idx:
                s_targ += 10.0

        # If BOTH lanes are actively blocked/threatened, hold current lateral position & brake
        if max(s_orig, s_targ) < -50.0:
            clamped_y = max(1.9, min(11.8, float(ego.y)))
            return clamped_y
        return self.origin_lane_y if s_orig >= s_targ else float((targ_occ.lane_y if targ_occ else ego.y))

    def _adjacent_check_ok(self, occ: Optional[LaneOccupancy], ego: VehicleState) -> tuple[bool, str]:
        if occ is None:
            return False, "NO_ADJACENT_LANE"
        if occ.blind_zone_status != "CLEAR":
            return False, f"BLIND_ZONE_{occ.blind_zone_status}"
        if occ.side_occupied:
            return False, "SIDE_LANE_OCCUPIED"
        if occ.track_confidence < self.cfg.min_track_confidence:
            return False, "LOW_ADJ_CONFIDENCE"
        if occ.front_gap_m < self.cfg.min_front_adj_gap_m:
            return False, "ADJ_FRONT_BLOCKED"
        if math.isfinite(occ.front_ttc_s) and occ.front_ttc_s < 4.5:
            return False, "ADJ_FRONT_TTC"
        _ = ego
        return True, "OK"

    def _rear_gap_ok(self, occ: Optional[LaneOccupancy]) -> tuple[bool, str]:
        if occ is None:
            return False, "NO_TARGET_LANE"
        if occ.blind_zone_status != "CLEAR":
            return False, f"REAR_COVERAGE_{occ.blind_zone_status}"
        if occ.rear_gap_m < self.cfg.min_rear_gap_m:
            return False, "REAR_GAP_TOO_SMALL"
        if occ.rear_closing_speed_mps is not None and occ.rear_closing_speed_mps > 2.0:
            req_gap = max(self.cfg.min_rear_gap_m, occ.rear_closing_speed_mps * self.cfg.min_rear_ttc_s + 12.0)
            if occ.rear_gap_m < req_gap or (math.isfinite(occ.rear_ttc_s) and occ.rear_ttc_s < self.cfg.min_rear_ttc_s):
                return False, "FAST_REAR_APPROACHING"
        return True, "OK"

    def step(
        self,
        now_s: float,
        ego: VehicleState,
        snap: SurroundPerceptionSnapshot,
        cruise_speed_mps: float,
        trajectory_feasible: bool = True,
        supervisor_approved: bool = True,
        supervisor_reason: str = "OK",
        supervisor_recovery_y: Optional[float] = None,
    ) -> FSMDecision:
        """Advance state machine cleanly using surround occupancy, kinematics, and supervisor verdict."""
        now = float(now_s)
        cfg = self.cfg
        ego_lane_idx = nearest_lane_index(float(ego.y), cfg.lane_centers)
        ego_occ = snap.lanes.get(ego_lane_idx)
        ch, sh = math.cos(float(ego.heading)), math.sin(float(ego.heading))
        prev_state = self.state

        if ego_occ is None:
            self._transition(OvertakeState.KEEP_LANE, now)
            return FSMDecision(self.state, self.origin_lane_y, self.origin_lane_y, None, self.target_track_id)

        lead_present = ego_occ.front_track_id is not None and ego_occ.front_gap_m <= cfg.lead_trigger_gap_m
        lead_spd = ego_occ.front_speed_mps if ego_occ.front_speed_mps is not None else cruise_speed_mps
        speed_deficit = (cruise_speed_mps - lead_spd) >= cfg.min_speed_advantage_mps or lead_spd <= cfg.stationary_speed_mps

        # Update remembered world position of lead obstacle while tracked
        if self.target_track_id is not None and ego_occ.front_track_id == self.target_track_id:
            pass  # refreshed during PASS_OBSTACLE below if needed

        # Handle active mid-maneuver abort if supervisor fails or hazard arises
        if self.state in (OvertakeState.EXECUTE_LANE_CHANGE, OvertakeState.RETURN_TO_LANE):
            if (not supervisor_approved) or (not trajectory_feasible):
                self.abort_count += 1
                self.abort_reason = supervisor_reason if not supervisor_approved else "TRAJECTORY_INFEASIBLE"
                self.target_lane_y = self.select_safe_recovery_lane(ego, snap, supervisor_recovery_y)
                self.cooldown_until_s = now + cfg.cooldown_after_abort_s
                self._transition(OvertakeState.ABORT_AND_RECOVER, now)
                return FSMDecision(self.state, self.target_lane_y, self.origin_lane_y, self.passing_lane_y, self.target_track_id, self.abort_reason, prev_state)

        # State transitions
        if self.state == OvertakeState.KEEP_LANE:
            self.origin_lane_y = float(cfg.lane_centers[ego_lane_idx])
            self.target_lane_y = self.origin_lane_y
            self.passing_lane_y = None
            self.abort_reason = ""
            if lead_present:
                self.target_track_id = ego_occ.front_track_id
                self._transition(OvertakeState.FOLLOW_LEAD, now)

        elif self.state == OvertakeState.FOLLOW_LEAD:
            self.target_lane_y = self.origin_lane_y
            if not lead_present:
                self.target_track_id = None
                self._transition(OvertakeState.KEEP_LANE, now)
            elif speed_deficit and now >= self.cooldown_until_s:
                self.target_track_id = ego_occ.front_track_id
                self._transition(OvertakeState.PREPARE_OVERTAKE, now)

        elif self.state == OvertakeState.PREPARE_OVERTAKE:
            if not (lead_present and speed_deficit):
                self._transition(OvertakeState.FOLLOW_LEAD, now)
            elif (now - self.state_entered_at_s) >= cfg.prepare_dwell_s:
                cand_occ = self._pick_passing_lane(ego_lane_idx, snap)
                self.passing_lane_y = cand_occ.lane_y if cand_occ is not None else None
                self.last_obstacle_world = (
                    float(ego.x) + ch * (ego_occ.front_gap_m + 5.0),
                    self.origin_lane_y,
                )
                self._transition(OvertakeState.CHECK_ADJACENT_LANE, now)

        elif self.state == OvertakeState.CHECK_ADJACENT_LANE:
            pass_idx = nearest_lane_index(self.passing_lane_y or self.origin_lane_y, cfg.lane_centers)
            pass_occ = snap.lanes.get(pass_idx) if self.passing_lane_y is not None else None
            ok, why = self._adjacent_check_ok(pass_occ, ego)
            if not (lead_present and speed_deficit):
                self._transition(OvertakeState.FOLLOW_LEAD, now)
            elif not ok:
                self.abort_reason = why
                self.cooldown_until_s = now + 0.6
                self._transition(OvertakeState.FOLLOW_LEAD, now)
            elif (now - self.state_entered_at_s) >= cfg.adjacent_confirm_s:
                self._transition(OvertakeState.CHECK_REAR_GAP, now)

        elif self.state == OvertakeState.CHECK_REAR_GAP:
            pass_idx = nearest_lane_index(self.passing_lane_y or self.origin_lane_y, cfg.lane_centers)
            pass_occ = snap.lanes.get(pass_idx) if self.passing_lane_y is not None else None
            adj_ok, adj_why = self._adjacent_check_ok(pass_occ, ego)
            rear_ok, rear_why = self._rear_gap_ok(pass_occ)
            if not (adj_ok and rear_ok):
                self.abort_reason = adj_why if not adj_ok else rear_why
                self.cooldown_until_s = now + 0.9
                self._transition(OvertakeState.FOLLOW_LEAD, now)
            elif (now - self.state_entered_at_s) >= cfg.rear_confirm_s:
                self.overtake_attempts += 1
                self._transition(OvertakeState.REQUEST_LANE_CHANGE, now)

        elif self.state == OvertakeState.REQUEST_LANE_CHANGE:
            if trajectory_feasible and supervisor_approved and self.passing_lane_y is not None:
                self.target_lane_y = self.passing_lane_y
                self.abort_reason = ""
                self._transition(OvertakeState.EXECUTE_LANE_CHANGE, now)
            else:
                self.abort_reason = supervisor_reason if not supervisor_approved else "TRAJECTORY_INFEASIBLE"
                self.cooldown_until_s = now + 1.0
                self._transition(OvertakeState.FOLLOW_LEAD, now)

        elif self.state == OvertakeState.EXECUTE_LANE_CHANGE:
            assert self.passing_lane_y is not None
            self.target_lane_y = self.passing_lane_y
            if abs(float(ego.y) - self.passing_lane_y) <= cfg.lane_arrival_tol_m:
                self._transition(OvertakeState.PASS_OBSTACLE, now)

        elif self.state == OvertakeState.PASS_OBSTACLE:
            assert self.passing_lane_y is not None
            self.target_lane_y = self.passing_lane_y
            orig_idx = nearest_lane_index(self.origin_lane_y, cfg.lane_centers)
            orig_occ = snap.lanes.get(orig_idx)
            # Must have cleared overtaken obstacle in origin lane (not still ahead of us, no side overlap, >= pass_clear_long_m behind)
            passed = False
            still_ahead = orig_occ is not None and self.target_track_id is not None and orig_occ.front_track_id == self.target_track_id
            if orig_occ is not None and not still_ahead and (not orig_occ.side_occupied) and orig_occ.rear_gap_m >= cfg.pass_clear_long_m:
                if math.isfinite(orig_occ.rear_gap_m) or self.last_obstacle_world is None:
                    passed = True
                else:
                    dx = float(ego.x) - self.last_obstacle_world[0]
                    long_prog = dx * ch
                    if long_prog >= cfg.pass_clear_long_m:
                        passed = True
            if passed:
                self._transition(OvertakeState.CHECK_RETURN_GAP, now)

        elif self.state == OvertakeState.CHECK_RETURN_GAP:
            orig_idx = nearest_lane_index(self.origin_lane_y, cfg.lane_centers)
            orig_occ = snap.lanes.get(orig_idx)
            ret_ok = (
                orig_occ is not None
                and orig_occ.blind_zone_status == "CLEAR"
                and not orig_occ.side_occupied
                and orig_occ.front_gap_m >= cfg.min_return_front_gap_m
                and orig_occ.rear_gap_m >= cfg.min_return_rear_gap_m
                and (not math.isfinite(orig_occ.rear_ttc_s) or orig_occ.rear_ttc_s >= cfg.min_return_rear_ttc_s)
            )
            if ret_ok and trajectory_feasible and supervisor_approved:
                if (now - self.state_entered_at_s) >= 0.20:
                    self.target_lane_y = self.origin_lane_y
                    self._transition(OvertakeState.RETURN_TO_LANE, now)
            else:
                # Hold safely in passing lane while waiting for return pocket
                self.target_lane_y = float(self.passing_lane_y or self.origin_lane_y)

        elif self.state == OvertakeState.RETURN_TO_LANE:
            self.target_lane_y = self.origin_lane_y
            if abs(float(ego.y) - self.origin_lane_y) <= cfg.lane_arrival_tol_m:
                self.overtake_successes += 1
                self._transition(OvertakeState.COMPLETE, now)

        elif self.state == OvertakeState.COMPLETE:
            self.target_lane_y = self.origin_lane_y
            self.passing_lane_y = None
            self.target_track_id = None
            self.last_obstacle_world = None
            self.cooldown_until_s = now + cfg.cooldown_after_complete_s
            self._transition(OvertakeState.KEEP_LANE, now)

        elif self.state == OvertakeState.ABORT_AND_RECOVER:
            # Re-evaluate recovery lane dynamically if new closing threat enters origin lane
            safe_y = self.select_safe_recovery_lane(ego, snap, self.target_lane_y)
            self.target_lane_y = safe_y
            if abs(float(ego.y) - safe_y) <= cfg.lane_arrival_tol_m or (now - self.state_entered_at_s) >= 2.5:
                self.origin_lane_y = float(cfg.lane_centers[nearest_lane_index(safe_y, cfg.lane_centers)])
                self.passing_lane_y = None
                self.target_track_id = None
                self._transition(OvertakeState.KEEP_LANE, now)

        return FSMDecision(
            state=self.state,
            active_target_lane_y=self.target_lane_y,
            origin_lane_y=self.origin_lane_y,
            passing_lane_y=self.passing_lane_y,
            passed_track_id=self.target_track_id,
            abort_reason=self.abort_reason,
            transitioned_from=prev_state,
        )
