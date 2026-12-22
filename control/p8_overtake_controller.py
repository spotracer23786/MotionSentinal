"""P8 Closed-Loop Autonomous Overtaking & Dynamic Obstacle Avoidance Controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Optional, Sequence

from control.closed_loop import compute_lane_keeping_steering
from control.safety_interfaces import (
    ActuatorLimits,
    CommandSafetyLimiter,
    ControlCommand,
    EmergencyStopWatchdog,
)
from perception.surround_radar import (
    SurroundPerceptionSnapshot,
    SurroundSensorHealth,
    assess_surround_zones,
    nearest_lane_index,
)
from planning.lane_change_fsm import FSMDecision, LaneChangeFSM, OvertakeConfig, OvertakeState
from planning.overtake_planner import QuinticLaneTrajectory, QuinticOvertakePlanner, TrajectoryConstraints
from prediction.forecast_interface import ConformalCalibrationParams, build_traffic_forecasts, load_conformal_calibration
from safety.geometry import obb_distance
from safety.overtake_supervisor import OvertakeSafetySupervisor, OvertakeSupervisorConfig, SupervisorVerdict
from vehicle.state import VehicleState


@dataclass
class P8ActuatorOutput:
    cruising_speed_kmh: float
    brake_intensity: float
    steering_angle_rad: float
    validated_command: ControlCommand
    command_accepted: bool
    validation_reason: str
    estop_active: bool
    estop_reason: str
    fsm_state: str
    target_lane_y: float
    origin_lane_y: float
    supervisor_approved: bool
    supervisor_reason: str
    min_separation_m: float
    front_gap_m: float
    front_ttc_s: float
    rear_passing_gap_m: float
    rear_passing_ttc_s: float
    planning_latency_ms: float
    control_latency_ms: float
    lateral_accel_mps2: float
    lateral_jerk_mps3: float


class P8OvertakeController:
    """Integrated P8 surround tracking, quintic lane-change planner, supervisor, and control."""

    def __init__(
        self,
        cruise_speed_kmh: float = 43.2,  # 12.0 m/s nominal highway speed
        origin_lane_y: float = 6.875,
        lane_centers: tuple[float, ...] = (10.6, 6.875, 3.2),
        road_bounds: tuple[float, float] = (1.25, 12.50),
        planning_interval_s: float = 0.10,
        hard_front_estop_m: float = 2.8,
        fsm_cfg: Optional[OvertakeConfig] = None,
        traj_cfg: Optional[TrajectoryConstraints] = None,
        sup_cfg: Optional[OvertakeSupervisorConfig] = None,
        cal_params: Optional[ConformalCalibrationParams] = None,
    ) -> None:
        self.cruise_speed_kmh = float(cruise_speed_kmh)
        self.cruise_speed_mps = float(cruise_speed_kmh) / 3.6
        self.lane_centers = tuple(lane_centers)
        self.road_bounds = tuple(road_bounds)
        self.planning_interval_s = float(planning_interval_s)

        self.limits = ActuatorLimits(
            max_speed_mps=max(2.0, self.cruise_speed_mps + 2.5),
            min_speed_mps=0.0,
            max_accel_mps2=2.5,
            max_decel_mps2=4.5,
            max_jerk_mps3=6.5,
            max_steering_rad=0.35,
            max_steering_slew_rad_s=0.45,
            max_command_age_s=0.25,
        )
        self.limiter = CommandSafetyLimiter(self.limits)
        self.watchdog = EmergencyStopWatchdog(
            max_planner_gap_s=0.25,
            max_sensor_gap_s=0.25,
            hard_front_distance_m=float(hard_front_estop_m),
        )
        self.fsm = LaneChangeFSM(origin_lane_y=origin_lane_y, cfg=fsm_cfg)
        self.planner = QuinticOvertakePlanner(traj_cfg or TrajectoryConstraints(road_bounds=self.road_bounds))
        self.supervisor = OvertakeSafetySupervisor(sup_cfg or OvertakeSupervisorConfig(road_bounds=self.road_bounds))
        self.cal_params = cal_params or load_conformal_calibration()

        self._last_step_t: Optional[float] = None
        self._last_plan_t: float = -1e9
        self._cmd_speed_mps: float = 0.0
        self._active_spline: Optional[QuinticLaneTrajectory] = None
        self._last_verdict = SupervisorVerdict(approved=True, reason="INIT")
        self._last_snap: Optional[SurroundPerceptionSnapshot] = None
        self._last_plan_ms: float = 0.0

    @staticmethod
    def _is_valid_ego(ego: Optional[VehicleState]) -> bool:
        if ego is None:
            return False
        return all(math.isfinite(float(v)) for v in (ego.x, ego.y, ego.vx, ego.vy, ego.heading))

    @staticmethod
    def _radar_only_states(active_tracks: Sequence[Any]) -> tuple[list[Any], list[VehicleState]]:
        valid_tr: list[Any] = []
        out: list[VehicleState] = []
        for tr in active_tracks:
            tx = float(getattr(tr, "x", float("nan")))
            ty = float(getattr(tr, "y", float("nan")))
            tvx = float(getattr(tr, "vx", float("nan")))
            tvy = float(getattr(tr, "vy", float("nan")))
            if not all(math.isfinite(v) for v in (tx, ty, tvx, tvy)):
                continue
            spd = math.hypot(tvx, tvy)
            valid_tr.append(tr)
            out.append(VehicleState(
                vehicle_id=getattr(tr, "track_id", -1),
                x=tx, y=ty, vx=tvx, vy=tvy,
                heading=math.atan2(tvy, tvx) if spd >= 0.4 else math.pi,
                length=4.8, width=1.9, vehicle_class="unknown",
            ))
        return valid_tr, out

    def step(
        self,
        now_s: float,
        ego_state: Optional[VehicleState],
        active_tracks: Sequence[Any],
        sensor_health: SurroundSensorHealth,
        v3_predictor_fn: Any = None,
        front_clearance_m: Optional[float] = None,
        injected_command: Optional[ControlCommand] = None,
    ) -> P8ActuatorOutput:
        t_ctrl_0 = time.perf_counter()
        if not math.isfinite(float(now_s)):
            cmd = self.limiter.safe_stop_command(0.0, "NONFINITE_CLOCK", estop_active=True)
            return P8ActuatorOutput(0.0, 1.0, 0.0, cmd, False, "NONFINITE_CLOCK", True, "NONFINITE_CLOCK", self.fsm.state.value, self.fsm.target_lane_y, self.fsm.origin_lane_y, False, "NONFINITE_CLOCK", 0.0, float("inf"), float("inf"), float("inf"), float("inf"), 0.0, 0.0, 0.0, 0.0)

        now = float(now_s)
        dt = max(1e-3, min(0.2, now - self._last_step_t)) if self._last_step_t is not None else 0.01
        self._last_step_t = now

        ego_ok = self._is_valid_ego(ego_state)
        fresh = sensor_health.is_fresh(now) and sensor_health.front_ok
        if fresh:
            self.watchdog.kick_sensors(now)
        else:
            # Stale sensors must fail fast inside Watchdog even if kicked previously
            self.watchdog._last_sensor_hb = min(
                self.watchdog._last_sensor_hb if self.watchdog._last_sensor_hb is not None else -1e9,
                now - self.watchdog.max_sensor_gap_s - 0.05,
            )

        estop_active, estop_reason = self.watchdog.check(
            now_s=now,
            ego_state=ego_state,
            front_clearance_m=front_clearance_m,
            require_planner_hb=(now - self._last_plan_t) >= 0.0 if self._last_plan_t > -1e8 else False,
        )
        if not ego_ok or estop_active:
            cmd = self.limiter.safe_stop_command(now, estop_reason or "INVALID_EGO", estop_active=True)
            self._cmd_speed_mps = 0.0
            return P8ActuatorOutput(0.0, 1.0, 0.0, cmd, False, estop_reason, True, estop_reason, self.fsm.state.value, self.fsm.target_lane_y, self.fsm.origin_lane_y, False, estop_reason, 0.0, float("inf"), float("inf"), float("inf"), float("inf"), 0.0, (time.perf_counter() - t_ctrl_0) * 1000.0, 0.0, 0.0)

        assert ego_state is not None
        snap = assess_surround_zones(
            now_s=now,
            ego=ego_state,
            active_tracks=active_tracks,
            health=sensor_health,
            lane_centers=self.lane_centers,
        )
        self._last_snap = snap

        # 10 Hz Planning, Trajectory Generation, Supervisor Verification, & FSM Update
        if (now - self._last_plan_t) >= (self.planning_interval_s - 1e-6):
            t_p0 = time.perf_counter()
            self._last_plan_t = now
            self.watchdog.kick_planner(now)

            valid_tracks, tvs = self._radar_only_states(active_tracks)
            v3_preds: Optional[list[Optional[dict]]] = None
            if v3_predictor_fn is not None and valid_tracks:
                histories = [tr.make_lstm_history() if hasattr(tr, "make_lstm_history") else None for tr in valid_tracks]
                mature_idx = [i for i, h in enumerate(histories) if h is not None]
                if mature_idx:
                    try:
                        res_list = v3_predictor_fn([histories[i] for i in mature_idx])
                        v3_preds = [None] * len(valid_tracks)
                        for idx_m, res_m in zip(mature_idx, res_list):
                            v3_preds[idx_m] = res_m
                    except Exception:
                        v3_preds = None
            metas = [
                {
                    "kalman_unc_m": float(getattr(tr, "position_uncertainty", 0.25)),
                    "track_quality": "high" if int(getattr(tr, "hits", 0)) >= 10 else ("medium" if int(getattr(tr, "hits", 0)) >= 4 else "low"),
                    "coasting": bool(getattr(tr, "coasting", False)),
                    "coasting_duration_s": float(getattr(tr, "time_since_seen", 0.0)),
                    "reacquired": int(getattr(tr, "reacquired_count", 0)) > 0,
                }
                for tr in valid_tracks
            ]
            forecasts = build_traffic_forecasts(
                tvs,
                horizon=15,
                dt=0.2,
                v3_predictions=v3_preds,
                calibration_params=self.cal_params,
                track_metadata=metas,
            ) if tvs else []

            pass_y = self.fsm.passing_lane_y or self.lane_centers[-1]
            candidate_y = self.fsm.target_lane_y
            if self.fsm.state == OvertakeState.CHECK_REAR_GAP or self.fsm.state == OvertakeState.REQUEST_LANE_CHANGE:
                candidate_y = pass_y
            elif self.fsm.state == OvertakeState.CHECK_RETURN_GAP:
                candidate_y = self.fsm.origin_lane_y

            # Compute a fresh quintic spline ONLY when target lane changes or none exists yet
            # (never restart start_time_s every 100 ms mid-maneuver!).
            spline = self._active_spline
            need_new_spline = (
                spline is None
                or abs(spline.target_y - candidate_y) > 0.25
            )
            if abs(ego_state.y - candidate_y) > 0.35 and need_new_spline and self.fsm.state in (
                OvertakeState.CHECK_REAR_GAP,
                OvertakeState.REQUEST_LANE_CHANGE,
                OvertakeState.EXECUTE_LANE_CHANGE,
                OvertakeState.CHECK_RETURN_GAP,
                OvertakeState.RETURN_TO_LANE,
                OvertakeState.ABORT_AND_RECOVER,
            ):
                ego_occ_p = snap.lanes.get(nearest_lane_index(ego_state.y, self.lane_centers))
                fg_p = ego_occ_p.front_gap_m if ego_occ_p else float("inf")
                fspd_p = ego_occ_p.front_speed_mps if (ego_occ_p and ego_occ_p.front_speed_mps is not None) else self.cruise_speed_mps
                if math.isfinite(fg_p) and fg_p < 40.0 and candidate_y != self.fsm.origin_lane_y:
                    # Ensure lateral sweep clears front obstacle before longitudinal overlap (especially for stationary leads)
                    safe_sweep_v = max(4.5, fspd_p + max(0.0, fg_p - 6.0) / 2.6)
                    spline_speed = min(self.cruise_speed_mps, safe_sweep_v)
                else:
                    spline_speed = min(self.limits.max_speed_mps, max(ego_state.speed + 1.0, self.cruise_speed_mps))
                spline = self.planner.plan_lane_change(
                    ego=ego_state,
                    target_y=candidate_y,
                    target_speed_mps=spline_speed,
                    now_s=now,
                    forecasts=forecasts,
                    tracks=active_tracks,
                )
            elif abs(ego_state.y - candidate_y) <= 0.35 and self.fsm.state not in (
                OvertakeState.EXECUTE_LANE_CHANGE,
                OvertakeState.RETURN_TO_LANE,
            ):
                spline = None

            verdict = self.supervisor.validate(
                now_s=now,
                ego=ego_state,
                fsm_state=self.fsm.state,
                snap=snap,
                trajectory=spline,
                active_tracks=active_tracks,
                origin_lane_y=self.fsm.origin_lane_y,
                target_lane_y=candidate_y,
                lane_centers=self.lane_centers,
            )
            self._last_verdict = verdict

            dec: FSMDecision = self.fsm.step(
                now_s=now,
                ego=ego_state,
                snap=snap,
                cruise_speed_mps=self.cruise_speed_mps,
                trajectory_feasible=(spline.feasible if spline is not None else True),
                supervisor_approved=verdict.approved,
                supervisor_reason=verdict.reason,
                supervisor_recovery_y=verdict.recovery_lane_y,
            )
            if dec.state in (OvertakeState.EXECUTE_LANE_CHANGE, OvertakeState.RETURN_TO_LANE, OvertakeState.ABORT_AND_RECOVER):
                if spline is not None and spline.feasible and abs(spline.target_y - dec.active_target_lane_y) <= 0.25:
                    self._active_spline = spline
                elif self._active_spline is None or abs(self._active_spline.target_y - dec.active_target_lane_y) > 0.25:
                    cand_abort = self.planner.plan_lane_change(
                        ego=ego_state,
                        target_y=dec.active_target_lane_y,
                        target_speed_mps=4.5 if dec.state == OvertakeState.ABORT_AND_RECOVER else self.cruise_speed_mps,
                        now_s=now,
                        forecasts=forecasts,
                        tracks=active_tracks,
                    )
                    self._active_spline = cand_abort if cand_abort.feasible else None
            else:
                self._active_spline = None

            self._last_plan_ms = (time.perf_counter() - t_p0) * 1000.0

        # Longitudinal ACC / Overtake Speed Policy + Lateral Steering Tracking
        ego_occ = snap.lanes.get(nearest_lane_index(ego_state.y, self.lane_centers))
        front_gap = ego_occ.front_gap_m if ego_occ else float("inf")
        front_ttc = ego_occ.front_ttc_s if ego_occ else float("inf")
        front_spd = ego_occ.front_speed_mps if (ego_occ and ego_occ.front_speed_mps is not None) else self.cruise_speed_mps

        # Desired speed profile by FSM state
        tgt_v = self.cruise_speed_mps
        if self.fsm.state == OvertakeState.ABORT_AND_RECOVER:
            tgt_v = min(ego_state.speed, max(0.0, front_spd * 0.8)) if front_gap < 22.0 else max(4.0, ego_state.speed * 0.85)
        elif self.fsm.state in (OvertakeState.PASS_OBSTACLE, OvertakeState.CHECK_RETURN_GAP):
            tgt_v = min(self.limits.max_speed_mps, self.cruise_speed_mps + 1.5)
        elif self.fsm.state in (OvertakeState.EXECUTE_LANE_CHANGE, OvertakeState.RETURN_TO_LANE):
            sp_v = self._active_spline.target_speed_mps if self._active_spline is not None else self.cruise_speed_mps
            tgt_v = min(self.limits.max_speed_mps, max(4.5, sp_v))

        # In-lane ACC longitudinal safety constraint (skip car-following headway freeze during approved sweep out)
        if math.isfinite(front_gap):
            if self.fsm.state == OvertakeState.EXECUTE_LANE_CHANGE:
                if front_gap <= 5.5:
                    tgt_v = 0.0
            else:
                stop_buf = 12.0 if front_spd <= 1.5 else 7.5
                desired_gap = stop_buf + 1.65 * max(0.0, ego_state.speed)
                if front_gap <= (stop_buf - 1.0):
                    tgt_v = 0.0
                elif front_gap < desired_gap:
                    gap_err = front_gap - desired_gap
                    tgt_v = min(tgt_v, max(0.0, front_spd + 0.55 * gap_err))

        # Compute acceleration & steering
        a_cmd = max(-4.5, min(2.5, (tgt_v - ego_state.speed) / max(0.25, dt * 10.0)))
        self._cmd_speed_mps = max(0.0, min(self.limits.max_speed_mps, ego_state.speed + a_cmd * dt))

        lat_ay = 0.0
        lat_jy = 0.0
        if self._active_spline is not None and self.fsm.state in (
            OvertakeState.EXECUTE_LANE_CHANGE,
            OvertakeState.RETURN_TO_LANE,
            OvertakeState.ABORT_AND_RECOVER,
        ):
            ref_y, _, ref_hdg, ff_steer = self._active_spline.sample_reference(now)
            # Heading-aware Stanley tracking onto spline (ref_y, ref_hdg) + feedforward curvature
            h = float(ego_state.heading)
            lat_err_left = (float(ref_y) - float(ego_state.y)) * math.cos(h)
            sin_hdg_err = math.sin(h - float(ref_hdg))
            steer_left_des = 0.28 * lat_err_left - 0.90 * sin_hdg_err
            fb_steer = -steer_left_des
            steer_req = max(-self.limits.max_steering_rad, min(self.limits.max_steering_rad, ff_steer + fb_steer))
            # Soft boundary guard
            if ego_state.y < self.road_bounds[0] + 1.0:
                steer_req = max(steer_req, abs(0.20 * ((self.road_bounds[0] + 1.0) - ego_state.y)))
            elif ego_state.y > self.road_bounds[1] - 1.0:
                steer_req = min(steer_req, -abs(0.20 * (ego_state.y - (self.road_bounds[1] - 1.0))))
            lat_ay = self._active_spline.max_lat_accel
            lat_jy = self._active_spline.max_lat_jerk
        else:
            steer_req = compute_lane_keeping_steering(
                ego_state,
                target_lane_y=self.fsm.target_lane_y,
                road_bounds=self.road_bounds,
                max_steering_rad=self.limits.max_steering_rad,
            )

        raw_cmd = injected_command or ControlCommand(
            target_speed_mps=tgt_v,
            longitudinal_accel_mps2=a_cmd,
            steering_angle_rad=steer_req,
            timestamp_s=now,
            validity_duration_s=0.25,
            safety_status="SAFE" if self._last_verdict.approved else self._last_verdict.reason,
            estop_active=False,
            action_name=self.fsm.state.value,
        )

        validated, accepted, val_reason = self.limiter.validate_and_limit(
            raw_cmd, now_s=now, ego_valid=ego_ok, sensor_fresh=fresh, estop_active=False
        )
        if not accepted:
            brake_int = 1.0
            cruise_kmh = 0.0
        else:
            decel_gap = max(0.0, ego_state.speed - validated.target_speed_mps)
            if decel_gap > 0.35 or validated.longitudinal_accel_mps2 < -0.35:
                brake_int = max(0.0, min(1.0, abs(validated.longitudinal_accel_mps2) / 4.5))
                cruise_kmh = validated.target_speed_mps * 3.6
            else:
                brake_int = 0.0
                cruise_kmh = validated.target_speed_mps * 3.6

        pass_idx = nearest_lane_index(self.fsm.passing_lane_y or self.lane_centers[-1], self.lane_centers)
        pass_occ = snap.lanes.get(pass_idx)

        ctrl_ms = (time.perf_counter() - t_ctrl_0) * 1000.0
        return P8ActuatorOutput(
            cruising_speed_kmh=float(cruise_kmh),
            brake_intensity=float(brake_int),
            steering_angle_rad=float(validated.steering_angle_rad),
            validated_command=validated,
            command_accepted=accepted,
            validation_reason=val_reason,
            estop_active=False,
            estop_reason="OK",
            fsm_state=self.fsm.state.value,
            target_lane_y=float(self.fsm.target_lane_y),
            origin_lane_y=float(self.fsm.origin_lane_y),
            supervisor_approved=bool(self._last_verdict.approved),
            supervisor_reason=str(self._last_verdict.reason),
            min_separation_m=float(snap.min_all_round_clearance_m),
            front_gap_m=float(front_gap),
            front_ttc_s=float(front_ttc),
            rear_passing_gap_m=float(pass_occ.rear_gap_m) if pass_occ else float("inf"),
            rear_passing_ttc_s=float(pass_occ.rear_ttc_s) if pass_occ else float("inf"),
            planning_latency_ms=float(self._last_plan_ms),
            control_latency_ms=float(ctrl_ms),
            lateral_accel_mps2=float(lat_ay),
            lateral_jerk_mps3=float(lat_jy),
        )
