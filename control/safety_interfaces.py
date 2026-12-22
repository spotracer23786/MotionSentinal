"""Modular safety interfaces, blind-zone veto, lane hysteresis, and independent E-stop watchdog (P7 Stage A -> B)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

from planning.risk_aware_planner import ACTIONS
from vehicle.state import VehicleState


@dataclass
class ControlCommand:
    """Validated closed-loop command interface between planner/supervisor and vehicle actuators."""

    target_speed_mps: float
    longitudinal_accel_mps2: float
    steering_angle_rad: float
    timestamp_s: float
    validity_duration_s: float = 0.25
    safety_status: str = "SAFE"
    estop_active: bool = False
    action_name: str = "maintain"

    def is_finite(self) -> bool:
        return all(
            math.isfinite(float(v))
            for v in (
                self.target_speed_mps,
                self.longitudinal_accel_mps2,
                self.steering_angle_rad,
                self.timestamp_s,
                self.validity_duration_s,
            )
        )


@dataclass(frozen=True)
class ActuatorLimits:
    """Hard physical actuator limits enforced independently of neural planners."""

    max_speed_mps: float = 20.0
    min_speed_mps: float = 0.0
    max_accel_mps2: float = 2.5
    max_decel_mps2: float = 4.5
    max_jerk_mps3: float = 6.0
    max_steering_rad: float = 0.45
    max_steering_slew_rad_s: float = 0.30
    max_command_age_s: float = 0.30


class CommandSafetyLimiter:
    """Validates timestamps, finiteness, and enforces speed/accel/decel/jerk/steering slew limits."""

    def __init__(self, limits: Optional[ActuatorLimits] = None) -> None:
        self.limits = limits or ActuatorLimits()
        self._last_accel: Optional[float] = None
        self._last_steer: Optional[float] = None
        self._last_time_s: Optional[float] = None
        self.rejected_count: int = 0

    def reset(self) -> None:
        self._last_accel = None
        self._last_steer = None
        self._last_time_s = None

    def safe_stop_command(
        self,
        now_s: float,
        reason: str = "SAFE_STOP",
        estop_active: bool = False,
    ) -> ControlCommand:
        t = float(now_s) if math.isfinite(float(now_s)) else 0.0
        self._last_accel = -abs(self.limits.max_decel_mps2)
        self._last_steer = 0.0
        self._last_time_s = t
        return ControlCommand(
            target_speed_mps=0.0,
            longitudinal_accel_mps2=-abs(self.limits.max_decel_mps2),
            steering_angle_rad=0.0,
            timestamp_s=t,
            validity_duration_s=self.limits.max_command_age_s,
            safety_status=reason,
            estop_active=bool(estop_active),
            action_name="brake",
        )

    def validate_and_limit(
        self,
        cmd: Optional[ControlCommand],
        now_s: float,
        ego_valid: bool = True,
        sensor_fresh: bool = True,
        estop_active: bool = False,
    ) -> tuple[ControlCommand, bool, str]:
        """Validate & rate-limit a command; reject critically invalid ones into safe-stop."""
        if not math.isfinite(float(now_s)):
            self.rejected_count += 1
            return self.safe_stop_command(0.0, "INVALID_TIME", estop_active=True), False, "INVALID_TIME"
        now = float(now_s)

        if estop_active:
            self.rejected_count += 1
            return self.safe_stop_command(now, "ESTOP_ACTIVE", estop_active=True), False, "ESTOP_ACTIVE"
        if not ego_valid:
            self.rejected_count += 1
            return self.safe_stop_command(now, "INVALID_EGO", estop_active=True), False, "INVALID_EGO"
        if not sensor_fresh:
            self.rejected_count += 1
            return self.safe_stop_command(now, "STALE_SENSORS", estop_active=True), False, "STALE_SENSORS"
        if cmd is None or not cmd.is_finite():
            self.rejected_count += 1
            return self.safe_stop_command(now, "NONFINITE_COMMAND", estop_active=True), False, "NONFINITE_COMMAND"
        if cmd.estop_active:
            self.rejected_count += 1
            return self.safe_stop_command(now, "COMMAND_ESTOP", estop_active=True), False, "COMMAND_ESTOP"
        if cmd.validity_duration_s <= 0.0:
            self.rejected_count += 1
            return self.safe_stop_command(now, "INVALID_VALIDITY_DURATION", estop_active=False), False, "INVALID_VALIDITY_DURATION"

        age = now - float(cmd.timestamp_s)
        if age < -0.05 or age > min(float(cmd.validity_duration_s), self.limits.max_command_age_s):
            self.rejected_count += 1
            return self.safe_stop_command(now, "STALE_COMMAND", estop_active=False), False, "STALE_COMMAND"

        lim = self.limits
        dt = (
            max(1e-3, min(0.5, now - self._last_time_s))
            if self._last_time_s is not None and now > self._last_time_s
            else 0.05
        )

        # Enforce hard physical actuator bounds
        tgt_speed = max(lim.min_speed_mps, min(lim.max_speed_mps, float(cmd.target_speed_mps)))
        accel = max(-abs(lim.max_decel_mps2), min(lim.max_accel_mps2, float(cmd.longitudinal_accel_mps2)))
        steer = max(-lim.max_steering_rad, min(lim.max_steering_rad, float(cmd.steering_angle_rad)))

        # Enforce longitudinal jerk limit
        if self._last_accel is not None:
            max_da = lim.max_jerk_mps3 * dt
            accel = max(self._last_accel - max_da, min(self._last_accel + max_da, accel))

        # Enforce steering slew-rate limit
        if self._last_steer is not None:
            max_ds = lim.max_steering_slew_rad_s * dt
            steer = max(self._last_steer - max_ds, min(self._last_steer + max_ds, steer))

        self._last_accel = accel
        self._last_steer = steer
        self._last_time_s = now

        out = ControlCommand(
            target_speed_mps=tgt_speed,
            longitudinal_accel_mps2=accel,
            steering_angle_rad=steer,
            timestamp_s=now,
            validity_duration_s=float(cmd.validity_duration_s),
            safety_status=str(cmd.safety_status),
            estop_active=False,
            action_name=str(cmd.action_name),
        )
        return out, True, "OK"


@dataclass
class SideSensorEvidence:
    """Explicit physical side/rear proximity readings (never fabricated from front radar)."""

    timestamp_s: float
    left_clear_m: Optional[float] = None
    right_clear_m: Optional[float] = None
    rear_left_clear_m: Optional[float] = None
    rear_right_clear_m: Optional[float] = None


class BlindZoneMonitor:
    """Evaluates left/right blind zones; treats missing/stale coverage as UNKNOWN (conservative veto)."""

    def __init__(
        self,
        min_side_clearance_m: float = 2.2,
        min_rear_side_clearance_m: float = 6.0,
        max_sensor_age_s: float = 0.25,
    ) -> None:
        self.min_side_clearance_m = float(min_side_clearance_m)
        self.min_rear_side_clearance_m = float(min_rear_side_clearance_m)
        self.max_sensor_age_s = float(max_sensor_age_s)

    def _side_status(
        self,
        now_s: float,
        evidence: Optional[SideSensorEvidence],
        side_val: Optional[float],
        rear_val: Optional[float],
    ) -> str:
        if evidence is None or not math.isfinite(float(evidence.timestamp_s)):
            return "UNKNOWN"
        if (float(now_s) - float(evidence.timestamp_s)) > self.max_sensor_age_s:
            return "UNKNOWN"
        if side_val is None or not math.isfinite(float(side_val)):
            return "UNKNOWN"
        if float(side_val) < self.min_side_clearance_m:
            return "OCCUPIED"
        if rear_val is not None:
            if not math.isfinite(float(rear_val)):
                return "UNKNOWN"
            if float(rear_val) < self.min_rear_side_clearance_m:
                return "OCCUPIED"
        return "CLEAR"

    def evaluate(
        self, now_s: float, evidence: Optional[SideSensorEvidence]
    ) -> dict[str, str]:
        if evidence is None:
            return {"left": "UNKNOWN", "right": "UNKNOWN"}
        return {
            "left": self._side_status(
                now_s, evidence, evidence.left_clear_m, evidence.rear_left_clear_m
            ),
            "right": self._side_status(
                now_s, evidence, evidence.right_clear_m, evidence.rear_right_clear_m
            ),
        }

    def veto_action(
        self,
        action: str,
        now_s: float,
        evidence: Optional[SideSensorEvidence],
        fallback_action: str = "maintain",
    ) -> tuple[str, dict[str, str], bool]:
        status = self.evaluate(now_s, evidence)
        if action == "move_left" and status["left"] != "CLEAR":
            return fallback_action, status, True
        if action == "move_right" and status["right"] != "CLEAR":
            return fallback_action, status, True
        return action, status, False


class LaneChangeHysteresis:
    """Minimum dwell and cooldown hysteresis preventing 10 Hz lateral lane-change chattering."""

    def __init__(self, min_dwell_s: float = 0.80, cooldown_s: float = 0.80) -> None:
        self.min_dwell_s = float(min_dwell_s)
        self.cooldown_s = float(cooldown_s)
        self._active_dir: Optional[str] = None
        self._started_at: float = -1e9
        self._ended_at: float = -1e9

    def filter_action(
        self,
        proposed_action: str,
        now_s: float,
        allow_lateral: bool = True,
    ) -> tuple[str, bool]:
        """Return ``(filtered_action, aborted_or_held)`` enforcing dwell/cooldown."""
        now = float(now_s)
        if not allow_lateral:
            if self._active_dir is not None:
                self._active_dir = None
                self._ended_at = now
            if proposed_action in ("move_left", "move_right"):
                return "brake", True
            return proposed_action, False

        if self._active_dir is not None:
            elapsed = now - self._started_at
            if elapsed < self.min_dwell_s:
                if proposed_action == "brake":
                    # Safety braking always aborts active lateral maneuver immediately
                    self._active_dir = None
                    self._ended_at = now
                    return "brake", True
                return self._active_dir, proposed_action != self._active_dir
            self._active_dir = None
            self._ended_at = now

        if proposed_action in ("move_left", "move_right"):
            if (now - self._ended_at) < self.cooldown_s:
                return "maintain", True
            self._active_dir = proposed_action
            self._started_at = now
            return proposed_action, False

        return proposed_action, False


class EmergencyStopWatchdog:
    """Independent safety watchdog executing outside normal planner heuristics."""

    def __init__(
        self,
        max_planner_gap_s: float = 0.25,
        max_sensor_gap_s: float = 0.25,
        hard_front_distance_m: float = 4.0,
    ) -> None:
        self.max_planner_gap_s = float(max_planner_gap_s)
        self.max_sensor_gap_s = float(max_sensor_gap_s)
        self.hard_front_distance_m = float(hard_front_distance_m)
        self.latched: bool = False
        self.latch_reason: str = ""
        self._last_planner_hb: Optional[float] = None
        self._last_sensor_hb: Optional[float] = None

    def kick_planner(self, now_s: float) -> None:
        if math.isfinite(float(now_s)):
            self._last_planner_hb = float(now_s)

    def kick_sensors(self, now_s: float) -> None:
        if math.isfinite(float(now_s)):
            self._last_sensor_hb = float(now_s)

    def trigger(self, reason: str) -> None:
        self.latched = True
        if not self.latch_reason:
            self.latch_reason = str(reason)

    def recover(
        self,
        now_s: float,
        ego_state: Optional[VehicleState],
        sensor_fresh: bool,
        stopped_speed_tol_mps: float = 0.35,
    ) -> bool:
        """Allow safe restart ONLY when ego is valid, stopped, and sensors are fresh."""
        if (
            ego_state is None
            or not all(math.isfinite(float(v)) for v in (ego_state.x, ego_state.y, ego_state.vx, ego_state.vy))
            or ego_state.speed > stopped_speed_tol_mps
            or not sensor_fresh
        ):
            return False
        self.latched = False
        self.latch_reason = ""
        self.kick_sensors(now_s)
        self.kick_planner(now_s)
        return True

    def check(
        self,
        now_s: float,
        ego_state: Optional[VehicleState],
        front_clearance_m: Optional[float] = None,
        require_planner_hb: bool = True,
    ) -> tuple[bool, str]:
        """Independently check hardware, heartbeat, ego, and close obstacle conditions."""
        if not math.isfinite(float(now_s)):
            self.trigger("NONFINITE_CLOCK")
            return True, self.latch_reason
        now = float(now_s)

        if ego_state is None or not all(
            math.isfinite(float(v))
            for v in (ego_state.x, ego_state.y, ego_state.vx, ego_state.vy, ego_state.heading)
        ):
            self.trigger("INVALID_EGO_STATE")
            return True, self.latch_reason

        if self._last_sensor_hb is None or (now - self._last_sensor_hb) > self.max_sensor_gap_s:
            self.trigger("SENSOR_TIMEOUT")
            return True, self.latch_reason

        if require_planner_hb and (
            self._last_planner_hb is None or (now - self._last_planner_hb) > self.max_planner_gap_s
        ):
            self.trigger("WATCHDOG_PLANNER_TIMEOUT")
            return True, self.latch_reason

        if front_clearance_m is not None:
            fc = float(front_clearance_m)
            if not math.isfinite(fc) or (fc < self.hard_front_distance_m and ego_state.speed > 0.5):
                self.trigger("HARD_FRONT_PROXIMITY_ESTOP")
                return True, self.latch_reason

        return self.latched, (self.latch_reason if self.latched else "OK")
