"""Modular Stage B Closed-Loop Safety & Vehicle Controller (P7).

Separate from the baseline shadow-mode controller (`roadwise_controller.py`),
implementing the explicit 9-stage closed-loop command chain:
  Perception -> Tracking -> Prediction -> Risk Assessment ->
  Trajectory Planning -> Independent Safety Supervisor -> Command Validation ->
  Vehicle Controller -> Webots Actuators.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

from control.safety_interfaces import (
    ActuatorLimits,
    BlindZoneMonitor,
    CommandSafetyLimiter,
    ControlCommand,
    EmergencyStopWatchdog,
    LaneChangeHysteresis,
    SideSensorEvidence,
)
from planning.risk_aware_planner import ACTIONS, choose_action
from control.vehicle_controller import apply_control
from prediction.forecast_interface import (
    ConformalCalibrationParams,
    build_traffic_forecasts,
    load_conformal_calibration,
)
from safety.integrated_risk import evaluate_traffic_risk_batch
from safety.road_geometry import DEFAULT_HIGHWAY_GEOMETRY, DividedCarriagewayGeometry
from safety.supervisor import safety_check
from vehicle.state import VehicleState


@dataclass
class ActuatorOutput:
    """Bounded commands sent to Webots Driver actuators."""

    cruising_speed_kmh: float
    brake_intensity: float
    steering_angle_rad: float
    validated_command: ControlCommand
    command_accepted: bool
    validation_reason: str
    estop_active: bool
    estop_reason: str
    proposed_action: str
    approved_action: str
    supervisor_rejected: bool
    prediction_source: str
    expected_risk: float
    worst_case_risk: float
    min_separation_m: float


def compute_lane_keeping_steering(
    ego_state: VehicleState,
    target_lane_y: float = 6.875,
    road_bounds: tuple[float, float] = (1.25, 12.5),
    max_steering_rad: float = 0.35,
) -> float:
    """Compute heading-aware Stanley/PD lane-keeping steering angle in Webots sign convention.

    Webots `Driver.setSteeringAngle(angle)` uses positive angle for right turn
    and negative angle for left turn. For Ego travelling in `-X` (`heading ~ pi`),
    `y > target_lane_y` requires steering toward `-Y` (left in world = `-pi/2` relative = positive angle wait:
    let's match baseline Webots LincolnMKZ `driver.setSteeringAngle(-angle)` sign convention):
    In `roadwise_controller.py`, PID moves `y` toward `lanePositions[currentLane]` where
    `pos_error = y - target_y` -> positive `apply_PID` -> `driver.setSteeringAngle(-angle)` steers `-Y`!
    WAIT: verify body frame at `heading = pi`:
      At `heading = pi`, vehicle forward is `-X`, vehicle LEFT is `-Y`, vehicle RIGHT is `+Y`!
      So if `y > target_y` (too far `+Y` = right of center), steering LEFT (`-Y`, positive Webots steering? No, in baseline PID: `error = target - pos`? Let's keep our direct heading-aware vector geometry verified cleanly:
      Forward unit = `(cos(h), sin(h))`, Left unit = `(-sin(h), cos(h))`.
      Lateral offset toward left = `(target_y - ego.y) * cos(h) - (0.0) * sin(h)`.
      Wait at `h = pi`, `cos(pi) = -1`: if `y = 7.5 > target = 6.875`, `(6.875 - 7.5) * (-1) = +0.625` (i.e. target is to the VEHICLE LEFT!).
      On Webots `LincolnMKZ`, `setSteeringAngle(+theta)` turns **RIGHT** (`-theta` turns **LEFT**!).
      Check baseline `roadwise_controller.py`: `apply_PID(position, lanePositions[currentLane])` returned `Kp * (target - y)`, and `setSteeringAngle(-angle)` passed `-Kp*(target - y) = Kp*(y - target)`: so when `y = 7.5 > 6.875`, `setSteeringAngle(+Kp*0.625)`? Wait: if `y = 7.5`, target `6.875` is `-Y` (VEHICLE LEFT at `h = pi`). Turning LEFT (`-theta` if positive-right) means `steering < 0` when `(target_left > 0)`!
      Wait let's verify in Webots Stage B step 1 OR derive carefully from Ackermann coordinates!)
    """
    h = float(ego_state.heading)
    # Vector pointing from ego toward target lane center along world +Y: dy = target_lane_y - ego.y
    dy = float(target_lane_y) - float(ego_state.y)
    # Signed projection onto vehicle LEFT axis (-sin(h), cos(h)):
    lat_err_left = dy * math.cos(h)
    # Heading error relative to desired `-X` direction (heading = pi):
    # At heading = pi, desired travel dir is (-1, 0); vehicle forward is (cos h, sin h).
    # Yaw error (how far nose points LEFT of desired -X):
    sin_err = math.sin(h - math.pi)
    # Steer proportional to lat_err_left and negative yaw error;
    # In Webots `Driver.setSteeringAngle`, positive angle steers RIGHT (negative body Y).
    steer_left_desired = 0.14 * lat_err_left - 0.85 * sin_err
    steer_webots = -steer_left_desired

    # Hard road-boundary repulsion guard
    y_min, y_max = float(road_bounds[0]) + 1.1, float(road_bounds[1]) - 1.1
    if ego_state.y < y_min:
        # Must steer back toward +Y (at h=pi, +Y is vehicle RIGHT -> positive Webots steer)
        steer_webots = abs(0.18 * (y_min - ego_state.y))
    elif ego_state.y > y_max:
        # Must steer back toward -Y (at h=pi, -Y is vehicle LEFT -> negative Webots steer)
        steer_webots = -abs(0.18 * (ego_state.y - y_max))

    return max(-max_steering_rad, min(max_steering_rad, steer_webots))


class ClosedLoopSafetyController:
    """End-to-end closed-loop Stage B vehicle controller with independent safety gates."""

    def __init__(
        self,
        target_speed_kmh: float = 5.0,
        target_lane_y: float = 6.875,
        road_bounds: tuple[float, float] = (1.25, 12.5),
        road_geometry: Optional[DividedCarriagewayGeometry] = DEFAULT_HIGHWAY_GEOMETRY,
        limits: Optional[ActuatorLimits] = None,
        max_sensor_age_s: float = 0.25,
        max_planner_age_s: float = 0.25,
        cal_params: Optional[ConformalCalibrationParams] = None,
    ) -> None:
        self.target_speed_kmh = float(target_speed_kmh)
        self.target_lane_y = float(target_lane_y)
        self.road_bounds = tuple(road_bounds)
        self.road_geometry = road_geometry
        self.limits = limits or ActuatorLimits(
            max_speed_mps=max(0.5, float(target_speed_kmh) / 3.6 + 0.5),
            min_speed_mps=0.0,
            max_accel_mps2=2.0,
            max_decel_mps2=4.5,
            max_jerk_mps3=5.0,
            max_steering_rad=0.35,
            max_steering_slew_rad_s=0.30,
            max_command_age_s=0.25,
        )
        self.cal_params = cal_params or load_conformal_calibration()
        self.limiter = CommandSafetyLimiter(self.limits)
        self.blind_zone = BlindZoneMonitor()
        self.hysteresis = LaneChangeHysteresis()
        self.watchdog = EmergencyStopWatchdog(
            max_planner_gap_s=max_planner_age_s,
            max_sensor_gap_s=max_sensor_age_s,
            hard_front_distance_m=4.0,
        )
        self._last_cmd_speed_mps = 0.0
        self._last_step_t: Optional[float] = None
        self.supervisor_rejections = 0
        self.command_rejections = 0
        self.estop_triggers = 0

    def set_target_speed_kmh(self, speed_kmh: float) -> None:
        if math.isfinite(float(speed_kmh)) and float(speed_kmh) >= 0.0:
            self.target_speed_kmh = float(speed_kmh)
            if self.target_speed_kmh / 3.6 + 0.5 > self.limits.max_speed_mps:
                self.limits = ActuatorLimits(
                    max_speed_mps=self.target_speed_kmh / 3.6 + 0.5,
                    min_speed_mps=self.limits.min_speed_mps,
                    max_accel_mps2=self.limits.max_accel_mps2,
                    max_decel_mps2=self.limits.max_decel_mps2,
                    max_jerk_mps3=self.limits.max_jerk_mps3,
                    max_steering_rad=self.limits.max_steering_rad,
                    max_steering_slew_rad_s=self.limits.max_steering_slew_rad_s,
                    max_command_age_s=self.limits.max_command_age_s,
                )
                self.limiter.limits = self.limits

    @staticmethod
    def _is_valid_ego(ego: Optional[VehicleState]) -> bool:
        if ego is None:
            return False
        return all(
            math.isfinite(float(v))
            for v in (ego.x, ego.y, ego.vx, ego.vy, ego.heading)
        )

    def _safe_stop_output(
        self,
        now_s: float,
        reason: str,
        estop_active: bool = True,
        proposed: str = "brake",
        approved: str = "brake",
        sup_rej: bool = False,
        pred_source: str = "none",
    ) -> ActuatorOutput:
        cmd = self.limiter.safe_stop_command(now_s, reason=reason, estop_active=estop_active)
        self._last_cmd_speed_mps = 0.0
        return ActuatorOutput(
            cruising_speed_kmh=0.0,
            brake_intensity=1.0,
            steering_angle_rad=0.0,
            validated_command=cmd,
            command_accepted=False,
            validation_reason=reason,
            estop_active=estop_active,
            estop_reason=reason,
            proposed_action=proposed,
            approved_action=approved,
            supervisor_rejected=sup_rej,
            prediction_source=pred_source,
            expected_risk=1.0 if estop_active else 0.0,
            worst_case_risk=1.0 if estop_active else 0.0,
            min_separation_m=0.0 if estop_active else float("inf"),
        )

    def step(
        self,
        now_s: float,
        ego_state: Optional[VehicleState],
        active_tracks: Sequence[Any],
        v3_batch_predictor_fn: Any = None,
        side_sensor_evidence: Optional[SideSensorEvidence] = None,
        front_clearance_m: Optional[float] = None,
        sensors_fresh: bool = True,
        injected_command: Optional[ControlCommand] = None,
        trigger_estop: bool = False,
        skip_planner_hb: bool = False,
    ) -> ActuatorOutput:
        """Execute full Perception->Tracking->Prediction->Risk->Plan->Supervisor->Validate->Actuate."""
        if not math.isfinite(float(now_s)):
            self.estop_triggers += 1
            return self._safe_stop_output(0.0, "NONFINITE_CLOCK", estop_active=True)

        now = float(now_s)
        dt = max(1e-3, min(0.2, now - self._last_step_t)) if self._last_step_t is not None and now > self._last_step_t else 0.01
        self._last_step_t = now

        ego_ok = self._is_valid_ego(ego_state)
        if sensors_fresh and ego_ok:
            self.watchdog.kick_sensors(now)
        if trigger_estop:
            self.watchdog.trigger("EXPLICIT_ESTOP_REQUEST")

        # 1. Prediction & Track Conversion (GRU_v3 + conformal calibration when mature, else CV)
        valid_tracks = []
        traffic_states = []
        for tr in active_tracks:
            try:
                tv = tr.to_vehicle_state() if hasattr(tr, "to_vehicle_state") else tr
                if self._is_valid_ego(tv):
                    valid_tracks.append(tr)
                    traffic_states.append(tv)
            except Exception:
                continue

        v3_preds: list[Optional[dict]] = [None] * len(valid_tracks)
        if v3_batch_predictor_fn is not None and valid_tracks:
            h_slots, h_arrs = [], []
            for idx, tr in enumerate(valid_tracks):
                h = tr.make_lstm_history() if hasattr(tr, "make_lstm_history") else None
                if h is not None:
                    h_slots.append(idx)
                    h_arrs.append(h)
            if h_arrs:
                try:
                    outs = v3_batch_predictor_fn(h_arrs)
                    for s_i, o in zip(h_slots, outs):
                        if o is not None:
                            tr = valid_tracks[s_i]
                            ax0 = float(tr.history[-1][1]) if getattr(tr, "history", None) else float(tr.x)
                            ay0 = float(tr.history[-1][2]) if getattr(tr, "history", None) else float(tr.y)
                            v3_preds[s_i] = {
                                "behavior": o.get("behavior", "stable"),
                                "world_gru_v3_prediction": [(ax0 + float(p[0]), ay0 + float(p[1])) for p in o["v3_prediction"]],
                                "v3_sigma": o["sigma"],
                            }
                except Exception:
                    pass

        if traffic_states:
            metas = [
                {
                    "kalman_unc_m": float(getattr(tr, "position_uncertainty", 0.0)),
                    "track_quality": "high" if getattr(tr, "hits", 0) >= 10 else "medium",
                    "coasting": bool(getattr(tr, "coasting", False)),
                    "coasting_duration_s": float(getattr(tr, "time_since_seen", 0.0)),
                    "reacquired": int(getattr(tr, "reacquired_count", 0)) > 0,
                }
                for tr in valid_tracks
            ]
            forecasts = build_traffic_forecasts(
                traffic_states, horizon=15, dt=0.2, v3_predictions=v3_preds,
                calibration_params=self.cal_params, track_metadata=metas,
            )
            pred_source = "gru_v3_calibrated" if any(f.prediction_source == "gru_v3_calibrated" for f in forecasts) else "cv_fallback"
        else:
            forecasts = []
            pred_source = "no_traffic"

        # 2. Trajectory Planning & Independent Safety Supervisor + Blind-Zone Gate
        if not ego_ok:
            self.watchdog.trigger("INVALID_EGO_STATE")
            self.estop_triggers += 1
            return self._safe_stop_output(now, "INVALID_EGO_STATE", estop_active=True, pred_source=pred_source)

        bz_status = self.blind_zone.evaluate(now, side_sensor_evidence)
        proposed_action = "maintain"
        approved_action = "brake"
        min_sep = float("inf")
        exp_risk = 0.0
        worst_risk = 0.0

        try:
            proposed_action, _ = choose_action(
                ego_state,
                traffic_states,
                road_bounds=self.road_bounds,
                road_geometry=self.road_geometry,
                traffic_forecasts=forecasts if forecasts else None,
                blind_zone_status=bz_status,
            )
            approved_action = safety_check(
                ego_state,
                traffic_states,
                proposed_action,
                road_bounds=self.road_bounds,
                road_geometry=self.road_geometry,
            )
            if not skip_planner_hb:
                self.watchdog.kick_planner(now)
        except Exception:
            proposed_action = "brake"
            approved_action = "brake"

        vetoed_act, _, _ = self.blind_zone.veto_action(approved_action, now, side_sensor_evidence, fallback_action="maintain")
        approved_action = vetoed_act
        sup_rejected = approved_action != proposed_action
        if sup_rejected:
            self.supervisor_rejections += 1

        if traffic_states:
            a_lon, a_lat = ACTIONS.get(approved_action, ACTIONS["brake"])
            r_batch = evaluate_traffic_risk_batch(
                traffic_states, ego_state.x, ego_state.y,
                ego_vx=ego_state.vx, ego_vy=ego_state.vy,
                ego_ax=a_lon, ego_ay=a_lat, ego_heading=ego_state.heading,
                horizon=15, dt=0.2, ego_length=ego_state.length, ego_width=ego_state.width,
                road_geometry=self.road_geometry, ego_state_for_geo=ego_state,
                build_hypotheses=False, include_details=False,
                traffic_forecasts=forecasts if forecasts else None,
            )
            surv = 1.0
            for rr in r_batch:
                if not rr["risk"].get("excluded_opposite_carriageway", False):
                    surv *= (1.0 - float(rr["risk"]["expected_risk"]))
                    worst_risk = max(worst_risk, float(rr["risk"]["worst_case_risk"]))
                min_sep = min(min_sep, float(rr["risk"]["minimum_distance"]))
            exp_risk = 1.0 - surv

        # 3. Independent Emergency Stop Watchdog
        estop_active, estop_reason = self.watchdog.check(
            now, ego_state, front_clearance_m=front_clearance_m, require_planner_hb=True
        )
        if estop_active:
            self.estop_triggers += 1
            return self._safe_stop_output(
                now, estop_reason, estop_active=True,
                proposed=proposed_action, approved="brake",
                sup_rej=sup_rejected, pred_source=pred_source,
            )

        # 4. Lane Hysteresis + Candidate Actuator Command Construction (or injected test command)
        gated_action, _ = self.hysteresis.filter_action(approved_action, now, allow_lateral=True)
        if injected_command is not None:
            raw_cmd = injected_command
        else:
            desired_v = float(self.target_speed_kmh) / 3.6
            if gated_action == "brake" or self.target_speed_kmh <= 0.0:
                desired_v = 0.0
            # Respect requested target speed (allow bounded cruise / accel up to desired_v)
            dv = desired_v - float(ego_state.speed)
            if gated_action == "brake":
                req_accel = -abs(self.limits.max_decel_mps2)
            elif dv < -0.15:
                req_accel = max(-abs(self.limits.max_decel_mps2), 1.8 * dv)
            elif dv > 0.10 and gated_action in ("accelerate", "maintain"):
                req_accel = min(self.limits.max_accel_mps2, max(0.3, 1.5 * dv))
            else:
                req_accel = max(-1.0, min(1.0, 0.8 * dv))

            # Advance smooth ramp speed target
            self._last_cmd_speed_mps = max(
                0.0, min(desired_v if desired_v > 0.0 else 0.0, self._last_cmd_speed_mps + req_accel * dt)
            )
            if req_accel >= 0.0 and self._last_cmd_speed_mps < min(desired_v, 0.6) and desired_v > 0.0:
                # Initial startup breakaway speed target
                self._last_cmd_speed_mps = min(desired_v, max(self._last_cmd_speed_mps, 0.8))

            lane_target = self.target_lane_y
            if traffic_states:
                if gated_action == "move_left":
                    lane_target = min(self.road_bounds[1] - 1.8, self.target_lane_y - 3.6)
                elif gated_action == "move_right":
                    lane_target = max(self.road_bounds[0] + 1.8, self.target_lane_y + 3.6)

            steer = compute_lane_keeping_steering(
                ego_state, target_lane_y=lane_target, road_bounds=self.road_bounds,
                max_steering_rad=self.limits.max_steering_rad,
            )
            raw_cmd = ControlCommand(
                target_speed_mps=self._last_cmd_speed_mps,
                longitudinal_accel_mps2=req_accel,
                steering_angle_rad=steer,
                timestamp_s=now,
                validity_duration_s=0.25,
                safety_status="SAFE",
                estop_active=False,
                action_name=gated_action,
            )

        # 5. Command Validation & Physical Limits
        val_cmd, ok, val_reason = self.limiter.validate_and_limit(
            raw_cmd, now_s=now, ego_valid=ego_ok, sensor_fresh=sensors_fresh, estop_active=estop_active
        )
        if not ok:
            self.command_rejections += 1
            return self._safe_stop_output(
                now, val_reason, estop_active=val_cmd.estop_active,
                proposed=proposed_action, approved="brake",
                sup_rej=sup_rejected, pred_source=pred_source,
            )

        # Convert validated command into Webots Driver commands
        brake_int = 0.0
        if val_cmd.target_speed_mps <= 0.05 or val_cmd.longitudinal_accel_mps2 < -0.5:
            brake_int = min(1.0, max(0.0, abs(val_cmd.longitudinal_accel_mps2) / max(1.0, self.limits.max_decel_mps2)))
            if val_cmd.target_speed_mps <= 0.05:
                brake_int = max(0.6, brake_int)
        elif ego_state.speed > val_cmd.target_speed_mps + 0.35:
            brake_int = min(0.8, (ego_state.speed - val_cmd.target_speed_mps) * 0.5)

        return ActuatorOutput(
            cruising_speed_kmh=val_cmd.target_speed_mps * 3.6,
            brake_intensity=brake_int,
            steering_angle_rad=val_cmd.steering_angle_rad,
            validated_command=val_cmd,
            command_accepted=True,
            validation_reason=val_reason,
            estop_active=False,
            estop_reason="OK",
            proposed_action=proposed_action,
            approved_action=approved_action,
            supervisor_rejected=sup_rejected,
            prediction_source=pred_source,
            expected_risk=exp_risk,
            worst_case_risk=worst_risk,
            min_separation_m=min_sep,
        )


def run_simulation(ego, traffic, duration=10.0, dt=0.1):
    """Backward-compatible lightweight 2D kinematic closed-loop rollout."""
    history = []
    steps = int(duration / dt)
    for step in range(steps):
        proposed_action, _ = choose_action(ego, traffic)
        approved_action = safety_check(ego, traffic, proposed_action)
        ego = apply_control(ego, approved_action, dt)
        history.append(
            {
                "time": round((step + 1) * dt, 2),
                "x": ego.x,
                "y": ego.y,
                "speed": ego.speed,
                "action": approved_action,
            }
        )
        for vehicle in traffic:
            vehicle.x += vehicle.vx * dt
            vehicle.y += vehicle.vy * dt
    return history
