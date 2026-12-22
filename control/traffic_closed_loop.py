"""P7 Stages C-E Closed-Loop Traffic Following & Safe Interaction Controller.

Strictly separates radar-derived operational control from simulation ground truth.
Uses:
  - Radar tracks + GRU v3 conformal forecasts (with CV fallback)
  - Following-distance, relative-speed, and TTC estimation in ego lane corridor
  - Integrated risk evaluation & risk-aware planner
  - Independent safety supervisor
  - Blind-zone unknown/insufficient conservative veto (no overtaking in C-E without rear/side coverage)
  - CommandSafetyLimiter + independent EmergencyStopWatchdog.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

from control.closed_loop import compute_lane_keeping_steering
from control.safety_interfaces import (
    ActuatorLimits,
    BlindZoneMonitor,
    CommandSafetyLimiter,
    ControlCommand,
    EmergencyStopWatchdog,
    SideSensorEvidence,
)
from planning.risk_aware_planner import ACTIONS, choose_action
from prediction.forecast_interface import (
    ConformalCalibrationParams,
    build_traffic_forecasts,
    load_conformal_calibration,
)
from safety.geometry import obb_distance
from safety.integrated_risk import evaluate_traffic_risk_batch
from safety.road_geometry import (
    DEFAULT_HIGHWAY_GEOMETRY,
    DividedCarriagewayGeometry,
    filter_traffic_by_carriageway,
)
from safety.supervisor import safety_check
from vehicle.state import VehicleState


# Fixed conservative operational assumption for radar-only bumper offset when SUMO
# ground-truth dimensions are intentionally withheld from the controller.
OPERATIONAL_CONSERVATIVE_TARGET_HALF_LEN_M = 2.6


@dataclass
class TrafficFollowingMetrics:
    """Radar-derived longitudinal following telemetry for the critical in-lane target."""

    lead_track_id: Optional[int]
    following_distance_m: Optional[float]
    lead_speed_mps: Optional[float]
    relative_speed_mps: Optional[float]
    ttc_s: Optional[float]
    predicted_min_gap_m: Optional[float]
    cut_in_detected: bool


@dataclass
class TrafficActuatorOutput:
    """Validated closed-loop command output + safety telemetry for Stages C-E."""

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
    blind_zone_vetoed: bool
    prediction_source: str
    expected_risk: float
    worst_case_risk: float
    min_separation_m: float
    following: TrafficFollowingMetrics
    decision_updated: bool
    decision_latency_ms: float
    min_pred_horizon_clearance_m: float = float("inf")


def _to_radar_only_vehicle_state(track: Any) -> Optional[VehicleState]:
    """Build operational VehicleState strictly from radar kinematics (NO SUMO class/length)."""
    x = float(getattr(track, "x", float("nan")))
    y = float(getattr(track, "y", float("nan")))
    vx = float(getattr(track, "vx", float("nan")))
    vy = float(getattr(track, "vy", float("nan")))
    if not all(math.isfinite(v) for v in (x, y, vx, vy)):
        return None
    spd = math.hypot(vx, vy)
    hdg = math.atan2(vy, vx) if spd >= 0.4 else math.pi
    tid = getattr(track, "track_id", -1)
    # Fixed conservative passenger-car dimensions; never read track.length / track.vehicle_class
    # populated by offline SUMO metadata attribution.
    return VehicleState(
        vehicle_id=tid,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        heading=hdg,
        length=4.8,
        width=1.9,
        vehicle_class="unknown",
    )


class ClosedLoopTrafficController:
    """Safe adaptive lead-following controller for Stages C-E (lane keeping + following)."""

    def __init__(
        self,
        cruise_speed_kmh: float = 36.0,
        target_lane_y: float = 6.875,
        road_bounds: tuple[float, float] = (1.25, 12.5),
        road_geometry: Optional[DividedCarriagewayGeometry] = DEFAULT_HIGHWAY_GEOMETRY,
        limits: Optional[ActuatorLimits] = None,
        planning_interval_s: float = 0.10,
        standstill_gap_m: float = 7.5,
        time_headway_s: float = 1.65,
        lane_corridor_half_width_m: float = 2.05,
        hard_front_estop_m: float = 3.0,
        allow_lane_changes: bool = False,
        cal_params: Optional[ConformalCalibrationParams] = None,
    ) -> None:
        self.cruise_speed_kmh = float(cruise_speed_kmh)
        self.target_lane_y = float(target_lane_y)
        self.road_bounds = tuple(road_bounds)
        self.road_geometry = road_geometry
        self.planning_interval_s = float(planning_interval_s)
        self.standstill_gap_m = float(standstill_gap_m)
        self.time_headway_s = float(time_headway_s)
        self.lane_corridor_half_width_m = float(lane_corridor_half_width_m)
        self.allow_lane_changes = bool(allow_lane_changes)

        self.limits = limits or ActuatorLimits(
            max_speed_mps=max(1.0, float(cruise_speed_kmh) / 3.6 + 1.0),
            min_speed_mps=0.0,
            max_accel_mps2=2.2,
            max_decel_mps2=4.5,
            max_jerk_mps3=6.5,
            max_steering_rad=0.35,
            max_steering_slew_rad_s=0.35,
            max_command_age_s=0.25,
        )
        self.cal_params = cal_params or load_conformal_calibration()
        self.limiter = CommandSafetyLimiter(self.limits)
        self.blind_zone = BlindZoneMonitor()
        self.watchdog = EmergencyStopWatchdog(
            max_planner_gap_s=0.25,
            max_sensor_gap_s=0.25,
            hard_front_distance_m=float(hard_front_estop_m),
        )

        self._last_step_t: Optional[float] = None
        self._last_plan_t: float = -1e9
        self._cmd_speed_mps: float = 0.0

        # Cached 10 Hz operational planner state
        self._cached_proposed: str = "maintain"
        self._cached_approved: str = "maintain"
        self._cached_sup_rejected: bool = False
        self._cached_bz_vetoed: bool = False
        self._cached_pred_src: str = "no_traffic"
        self._cached_exp_risk: float = 0.0
        self._cached_worst_risk: float = 0.0
        self._cached_min_sep: float = float("inf")
        self._cached_min_pred_sep: float = float("inf")
        self._cached_forecasts: list[Any] = []
        self._cached_risk_batch: list[dict] = []
        self._cached_risk_by_id: dict[str, dict] = {}
        self._cached_action_results: dict = {}

        self.supervisor_interventions: int = 0
        self.blind_zone_vetoes: int = 0
        self.command_rejections: int = 0
        self.estop_triggers: int = 0

    @staticmethod
    def _is_valid_ego(ego: Optional[VehicleState]) -> bool:
        if ego is None:
            return False
        return all(math.isfinite(float(v)) for v in (ego.x, ego.y, ego.vx, ego.vy, ego.heading))

    def _safe_stop_output(
        self,
        now_s: float,
        reason: str,
        estop_active: bool,
        proposed: str = "brake",
        approved: str = "brake",
        sup_rej: bool = False,
        bz_veto: bool = False,
        pred_source: str = "none",
        exp_risk: float = 1.0,
        worst_risk: float = 1.0,
        min_sep: float = 0.0,
        min_pred_sep: float = 0.0,
        following: Optional[TrafficFollowingMetrics] = None,
    ) -> TrafficActuatorOutput:
        cmd = self.limiter.safe_stop_command(now_s, reason=reason, estop_active=estop_active)
        self._cmd_speed_mps = 0.0
        fl = following or TrafficFollowingMetrics(None, None, None, None, None, None, False)
        return TrafficActuatorOutput(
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
            blind_zone_vetoed=bz_veto,
            prediction_source=pred_source,
            expected_risk=exp_risk,
            worst_case_risk=worst_risk,
            min_separation_m=min_sep,
            following=fl,
            decision_updated=False,
            decision_latency_ms=0.0,
            min_pred_horizon_clearance_m=min_pred_sep,
        )

    def _compute_instant_same_dir_clearance(
        self,
        ego: VehicleState,
        tracks: Sequence[Any],
        tvs: Sequence[VehicleState],
    ) -> float:
        """Compute minimum instantaneous finite OBB clearance over same-carriageway tracks."""
        if not tvs:
            return float("inf")
        if self.road_geometry is not None:
            _, _, geo_classes = filter_traffic_by_carriageway(ego, tvs, self.road_geometry)
        else:
            geo_classes = [{"exclude_from_risk": False} for _ in tvs]
        min_clr = float("inf")
        el = float(getattr(ego, "length", 4.93))
        ew = float(getattr(ego, "width", 1.86))
        for tr, tv, geo in zip(tracks, tvs, geo_classes):
            if geo.get("exclude_from_risk", False):
                continue
            if not all(
                math.isfinite(float(v))
                for v in (tv.x, tv.y, tv.heading, getattr(tv, "length", 4.8), getattr(tv, "width", 1.9))
            ):
                continue
            # Ignore unconfirmed 1-hit transient radar glints
            if int(getattr(tr, "hits", 2)) < 2:
                continue
            d = float(
                obb_distance(
                    float(ego.x), float(ego.y), float(ego.heading), el, ew,
                    float(tv.x), float(tv.y), float(tv.heading),
                    float(getattr(tv, "length", 4.8)), float(getattr(tv, "width", 1.9)),
                )
            )
            if math.isfinite(d):
                min_clr = min(min_clr, max(0.0, d))
        return min_clr

    def _assess_following(
        self,
        ego: VehicleState,
        tracks: Sequence[Any],
        tvs: Sequence[VehicleState],
        forecasts: Sequence[Any],
    ) -> TrafficFollowingMetrics:
        """Select closest forward in-lane OR impending cut-in vehicle strictly from radar."""
        if not tvs:
            return TrafficFollowingMetrics(None, None, None, None, None, None, False)

        # Follow corridor aligned with desired highway lane (`self.target_lane_y`, `-X` if hdg ~ pi)
        # while projecting longitudinal distance along ego heading.
        h = float(ego.heading)
        ch, sh = math.cos(h), math.sin(h)
        ego_half_l = 0.5 * float(getattr(ego, "length", 4.93))
        bumper_margin = ego_half_l + OPERATIONAL_CONSERVATIVE_TARGET_HALF_LEN_M

        fc_by_id = {str(fc.vehicle_state.vehicle_id): fc for fc in forecasts}
        best: Optional[tuple[float, TrafficFollowingMetrics]] = None

        for tr, tv in zip(tracks, tvs):
            # Reject ghost / unconfirmed noise glints (require >= 2 radar hits or mature)
            hits = int(getattr(tr, "hits", 2))
            if hits < 2:
                continue
            dx = float(tv.x) - float(ego.x)
            dy = float(tv.y) - float(ego.y)
            long_s = dx * ch + dy * sh
            lat_d = -dx * sh + dy * ch
            if long_s <= 0.5 or long_s > 75.0:
                continue

            v_long = float(tv.vx) * ch + float(tv.vy) * sh
            v_lat_body = -float(tv.vx) * sh + float(tv.vy) * ch
            # Require same-direction or slow/stopped traffic on ego carriageway
            if v_long < -2.0:
                continue

            in_lane_now = abs(lat_d) <= self.lane_corridor_half_width_m
            # Early cut-in check using predicted trajectory (GRU v3 nominal or CV)
            cut_in = False
            pred_min_gap = float("inf")
            fc = fc_by_id.get(str(tv.vehicle_id))
            if fc is not None and fc.hypotheses:
                nom_pos = fc.hypotheses[0].positions
                for k, (px, py) in enumerate(nom_pos[:12]):  # up to 2.4 s lookahead
                    t_s = 0.2 * (k + 1)
                    ego_px = float(ego.x) + float(ego.vx) * t_s
                    ego_py = float(ego.y) + float(ego.vy) * t_s
                    pdx = float(px) - ego_px
                    pdy = float(py) - ego_py
                    p_long = pdx * ch + pdy * sh
                    p_lat = -pdx * sh + pdy * ch
                    moving_toward_lane = (lat_d > 0.5 and v_lat_body < -0.25) or (
                        lat_d < -0.5 and v_lat_body > 0.25
                    )
                    if not in_lane_now and moving_toward_lane and abs(p_lat) <= 1.85 and p_long > 0.0:
                        cut_in = True
                    if (in_lane_now or cut_in) and abs(p_lat) <= self.lane_corridor_half_width_m + 0.35:
                        pred_min_gap = min(pred_min_gap, p_long - bumper_margin)
            else:
                for k in range(1, 13):
                    t_s = 0.2 * k
                    pdx = (float(tv.x) + float(tv.vx) * t_s) - (float(ego.x) + float(ego.vx) * t_s)
                    pdy = (float(tv.y) + float(tv.vy) * t_s) - (float(ego.y) + float(ego.vy) * t_s)
                    p_long = pdx * ch + pdy * sh
                    p_lat = -pdx * sh + pdy * ch
                    moving_toward_lane = (lat_d > 0.5 and v_lat_body < -0.25) or (
                        lat_d < -0.5 and v_lat_body > 0.25
                    )
                    if not in_lane_now and moving_toward_lane and abs(p_lat) <= 1.85 and p_long > 0.0:
                        cut_in = True
                    if (in_lane_now or cut_in) and abs(p_lat) <= self.lane_corridor_half_width_m + 0.35:
                        pred_min_gap = min(pred_min_gap, p_long - bumper_margin)

            if not (in_lane_now or cut_in):
                continue

            gap = max(0.0, long_s - bumper_margin)
            rel_v = float(ego.speed) - v_long
            ttc = (gap / rel_v) if rel_v > 0.10 else None
            if not math.isfinite(pred_min_gap):
                pred_min_gap = gap

            # Sort key prioritizes closer longitudinal gap
            cand = TrafficFollowingMetrics(
                lead_track_id=int(getattr(tr, "track_id", -1)) if str(getattr(tr, "track_id", "-1")).lstrip("-").isdigit() else None,
                following_distance_m=round(gap, 3),
                lead_speed_mps=round(max(0.0, v_long), 3),
                relative_speed_mps=round(rel_v, 3),
                ttc_s=round(ttc, 3) if ttc is not None else None,
                predicted_min_gap_m=round(pred_min_gap, 3),
                cut_in_detected=bool(cut_in),
            )
            if best is None or gap < best[0]:
                best = (gap, cand)

        if best is None:
            return TrafficFollowingMetrics(None, None, None, None, None, None, False)
        return best[1]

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
        force_plan: bool = False,
    ) -> TrafficActuatorOutput:
        """Run complete radar->tracking->GRU_v3->risk->plan->supervisor->validate->actuate step."""
        import time

        if not math.isfinite(float(now_s)):
            self.estop_triggers += 1
            return self._safe_stop_output(0.0, "NONFINITE_CLOCK", estop_active=True)

        now = float(now_s)
        is_first_step = self._last_step_t is None
        dt = (
            max(1e-3, min(0.2, now - self._last_step_t))
            if self._last_step_t is not None and now > self._last_step_t
            else 0.01
        )
        self._last_step_t = now
        if is_first_step and self._is_valid_ego(ego_state):
            self._cmd_speed_mps = min(float(self.cruise_speed_kmh) / 3.6, float(ego_state.speed))

        ego_ok = self._is_valid_ego(ego_state)
        if sensors_fresh and ego_ok:
            self.watchdog.kick_sensors(now)
        if trigger_estop:
            self.watchdog.trigger("EXPLICIT_ESTOP_REQUEST")

        if not ego_ok:
            self.watchdog.trigger("INVALID_EGO_STATE")
            self.estop_triggers += 1
            return self._safe_stop_output(now, "INVALID_EGO_STATE", estop_active=True)

        # Build radar-only operational traffic states (strictly excluding SUMO metadata)
        valid_tracks: list[Any] = []
        traffic_states: list[VehicleState] = []
        for tr in active_tracks:
            tv = _to_radar_only_vehicle_state(tr)
            if tv is not None:
                valid_tracks.append(tr)
                traffic_states.append(tv)

        # 10 Hz Neural GRU v3 + Risk + Planner + Supervisor decision step
        decision_updated = False
        decision_lat_ms = 0.0
        if force_plan or (now - self._last_plan_t) >= self.planning_interval_s - 1e-6:
            t_plan0 = time.perf_counter()
            decision_updated = True
            self._last_plan_t = now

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
                                    "world_gru_v3_prediction": [
                                        (ax0 + float(p[0]), ay0 + float(p[1])) for p in o["v3_prediction"]
                                    ],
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
                    traffic_states,
                    horizon=15,
                    dt=0.2,
                    v3_predictions=v3_preds,
                    calibration_params=self.cal_params,
                    track_metadata=metas,
                )
                pred_src = (
                    "gru_v3_calibrated"
                    if any(fc.prediction_source == "gru_v3_calibrated" for fc in forecasts)
                    else "cv_fallback"
                )
            else:
                forecasts = []
                pred_src = "no_traffic"

            # Rear/side long-range blind-zone coverage is unavailable from short-range Webots distance sensors;
            # represent missing rear evidence strictly as UNKNOWN without fabricating detections.
            if not self.allow_lane_changes:
                eff_side_ev = (
                    SideSensorEvidence(
                        timestamp_s=side_sensor_evidence.timestamp_s,
                        left_clear_m=side_sensor_evidence.left_clear_m,
                        right_clear_m=side_sensor_evidence.right_clear_m,
                        rear_left_clear_m=None,
                        rear_right_clear_m=None,
                    )
                    if side_sensor_evidence is not None
                    else None
                )
            else:
                eff_side_ev = side_sensor_evidence

            bz_status = self.blind_zone.evaluate(now, eff_side_ev)

            try:
                prop_act, act_res = choose_action(
                    ego_state,
                    traffic_states,
                    road_bounds=self.road_bounds,
                    road_geometry=self.road_geometry,
                    traffic_forecasts=forecasts if forecasts else None,
                    blind_zone_status=bz_status,
                )
                appr_act = safety_check(
                    ego_state,
                    traffic_states,
                    prop_act,
                    road_bounds=self.road_bounds,
                    road_geometry=self.road_geometry,
                )
                if not skip_planner_hb:
                    self.watchdog.kick_planner(now)
            except Exception:
                prop_act = "brake"
                appr_act = "brake"
                act_res = {}

            exp_r = 0.0
            worst_r = 0.0
            min_s = float("inf")
            r_batch: list[dict] = []
            if traffic_states:
                a_lon, a_lat = ACTIONS.get(appr_act, ACTIONS["brake"])
                r_batch = evaluate_traffic_risk_batch(
                    traffic_states,
                    ego_state.x,
                    ego_state.y,
                    ego_vx=ego_state.vx,
                    ego_vy=ego_state.vy,
                    ego_ax=a_lon,
                    ego_ay=a_lat,
                    ego_heading=ego_state.heading,
                    horizon=15,
                    dt=0.2,
                    ego_length=ego_state.length,
                    ego_width=ego_state.width,
                    road_geometry=self.road_geometry,
                    ego_state_for_geo=ego_state,
                    build_hypotheses=True,
                    include_details=False,
                    traffic_forecasts=forecasts if forecasts else None,
                )
                surv = 1.0
                for rr in r_batch:
                    if not rr["risk"].get("excluded_opposite_carriageway", False):
                        surv *= (1.0 - float(rr["risk"]["expected_risk"]))
                        worst_r = max(worst_r, float(rr["risk"]["worst_case_risk"]))
                        d_pred = float(rr["risk"]["minimum_distance"])
                        if math.isfinite(d_pred):
                            min_s = min(min_s, max(0.0, d_pred))
                exp_r = 1.0 - surv

            # Apply unknown blind-zone conservative veto on lane-change actions
            bz_vetoed = False
            if not self.allow_lane_changes and appr_act in ("move_left", "move_right"):
                fb = "brake" if worst_r >= 0.35 else "maintain"
                appr_act = fb
                bz_vetoed = True
            else:
                vetoed_act, _, bz_vetoed = self.blind_zone.veto_action(
                    appr_act, now, eff_side_ev, fallback_action=("brake" if worst_r >= 0.35 else "maintain")
                )
                appr_act = vetoed_act

            sup_rej = appr_act != prop_act
            if bz_vetoed:
                self.blind_zone_vetoes += 1
            if sup_rej:
                self.supervisor_interventions += 1

            self._cached_proposed = prop_act
            self._cached_approved = appr_act
            self._cached_sup_rejected = sup_rej
            self._cached_bz_vetoed = bz_vetoed
            self._cached_pred_src = pred_src
            self._cached_exp_risk = exp_r
            self._cached_worst_risk = worst_r
            self._cached_min_pred_sep = min_s
            self._cached_forecasts = forecasts
            self._cached_risk_batch = r_batch
            self._cached_risk_by_id = {
                str(tv.vehicle_id): rr for tv, rr in zip(traffic_states, r_batch)
            }
            self._cached_action_results = act_res
            decision_lat_ms = (time.perf_counter() - t_plan0) * 1000.0
        elif not skip_planner_hb and sensors_fresh:
            # Hardware loop remains synced to valid recent plan between 10 Hz ticks
            pass

        following = self._assess_following(ego_state, valid_tracks, traffic_states, self._cached_forecasts)
        self._cached_min_sep = self._compute_instant_same_dir_clearance(ego_state, valid_tracks, traffic_states)

        # Independent Emergency Stop Watchdog
        estop_active, estop_reason = self.watchdog.check(
            now, ego_state, front_clearance_m=front_clearance_m, require_planner_hb=True
        )
        if estop_active:
            self.estop_triggers += 1
            return self._safe_stop_output(
                now,
                estop_reason,
                estop_active=True,
                proposed=self._cached_proposed,
                approved="brake",
                sup_rej=self._cached_sup_rejected,
                bz_veto=self._cached_bz_vetoed,
                pred_source=self._cached_pred_src,
                exp_risk=self._cached_exp_risk,
                worst_risk=self._cached_worst_risk,
                min_sep=self._cached_min_sep,
                min_pred_sep=self._cached_min_pred_sep,
                following=following,
            )

        # Compute Adaptive Following Longitudinal Control
        cruise_mps = float(self.cruise_speed_kmh) / 3.6
        v_ego = float(ego_state.speed)

        if injected_command is not None:
            raw_cmd = injected_command
        else:
            gap = following.following_distance_m
            v_lead = following.lead_speed_mps
            rel_v = following.relative_speed_mps
            ttc = following.ttc_s
            pred_min_gap = following.predicted_min_gap_m

            must_stop_lead = (
                gap is not None
                and v_lead is not None
                and v_lead <= 0.65
                and gap <= (self.standstill_gap_m + 6.5)
            )
            must_emergency_brake = (
                (gap is not None and gap < self.standstill_gap_m)
                or (ttc is not None and ttc <= 2.6)
                or (pred_min_gap is not None and pred_min_gap < self.standstill_gap_m - 1.5 and (rel_v or 0.0) > 0.3)
            )

            if gap is None:
                # Open lane ahead
                if self._cached_approved == "brake" and self._cached_worst_risk >= 0.5:
                    req_accel = -abs(self.limits.max_decel_mps2) * 0.7
                    desired_v = max(0.0, v_ego + req_accel * dt)
                else:
                    desired_v = cruise_mps
                    dv = desired_v - v_ego
                    req_accel = max(-1.5, min(self.limits.max_accel_mps2, 1.2 * dv))
            elif must_stop_lead or must_emergency_brake:
                desired_v = 0.0
                # Scale deceleration smoothly by gap/TTC urgency so vehicle stops comfortably at ~6.5-7.5 m
                if gap <= self.standstill_gap_m:
                    req_accel = -abs(self.limits.max_decel_mps2)
                else:
                    req_accel = max(
                        -abs(self.limits.max_decel_mps2),
                        -max(1.8, (v_ego ** 2) / max(1.0, 2.0 * (gap - self.standstill_gap_m + 1.5))),
                    )
            else:
                # IDM smooth following law bounded by planner/supervisor risk
                a_max = float(self.limits.max_accel_mps2)
                b_comf = 2.6
                s_star = self.standstill_gap_m + max(
                    0.0,
                    v_ego * self.time_headway_s
                    + (v_ego * max(-4.0, float(rel_v or 0.0))) / (2.0 * math.sqrt(a_max * b_comf)),
                )
                free_term = 1.0 - (v_ego / max(0.5, cruise_mps)) ** 4
                int_term = (s_star / max(0.5, gap)) ** 2
                req_accel = max(-abs(self.limits.max_decel_mps2), min(a_max, a_max * (free_term - int_term)))

                if self._cached_approved == "brake" or self._cached_worst_risk >= 0.45:
                    req_accel = min(req_accel, -1.8)
                elif following.cut_in_detected and (rel_v or 0.0) > -0.5:
                    req_accel = min(req_accel, -1.4)

                desired_v = max(0.0, min(cruise_mps, v_ego + req_accel * 0.5))

            self._cmd_speed_mps = max(0.0, min(cruise_mps, self._cmd_speed_mps + req_accel * dt))
            if desired_v <= 0.05 and (must_stop_lead or must_emergency_brake):
                self._cmd_speed_mps = min(self._cmd_speed_mps, max(0.0, v_ego + req_accel * 0.25))
                if gap is not None and gap <= self.standstill_gap_m + 1.0 and v_lead is not None and v_lead <= 0.7:
                    self._cmd_speed_mps = 0.0
            elif req_accel > 0.1 and self._cmd_speed_mps < min(desired_v, 0.8) and desired_v > 0.5:
                self._cmd_speed_mps = min(desired_v, 0.8)

            steer = compute_lane_keeping_steering(
                ego_state,
                target_lane_y=self.target_lane_y,
                road_bounds=self.road_bounds,
                max_steering_rad=self.limits.max_steering_rad,
            )
            raw_cmd = ControlCommand(
                target_speed_mps=self._cmd_speed_mps,
                longitudinal_accel_mps2=req_accel,
                steering_angle_rad=steer,
                timestamp_s=now,
                validity_duration_s=0.25,
                safety_status="SAFE" if not self._cached_sup_rejected else "SUPERVISOR_INTERVENTION",
                estop_active=False,
                action_name=self._cached_approved,
            )

        val_cmd, ok, val_reason = self.limiter.validate_and_limit(
            raw_cmd, now_s=now, ego_valid=ego_ok, sensor_fresh=sensors_fresh, estop_active=estop_active
        )
        if not ok:
            self.command_rejections += 1
            return self._safe_stop_output(
                now,
                val_reason,
                estop_active=val_cmd.estop_active,
                proposed=self._cached_proposed,
                approved="brake",
                sup_rej=self._cached_sup_rejected,
                bz_veto=self._cached_bz_vetoed,
                pred_source=self._cached_pred_src,
                exp_risk=self._cached_exp_risk,
                worst_risk=self._cached_worst_risk,
                min_sep=self._cached_min_sep,
                min_pred_sep=self._cached_min_pred_sep,
                following=following,
            )

        brake_int = 0.0
        if val_cmd.target_speed_mps <= 0.05:
            brake_int = 0.85
        elif val_cmd.longitudinal_accel_mps2 < -0.35:
            brake_int = min(1.0, abs(val_cmd.longitudinal_accel_mps2) / max(1.0, self.limits.max_decel_mps2))
        elif v_ego > val_cmd.target_speed_mps + 0.35:
            brake_int = min(0.75, (v_ego - val_cmd.target_speed_mps) * 0.45)

        return TrafficActuatorOutput(
            cruising_speed_kmh=val_cmd.target_speed_mps * 3.6,
            brake_intensity=brake_int,
            steering_angle_rad=val_cmd.steering_angle_rad,
            validated_command=val_cmd,
            command_accepted=True,
            validation_reason=val_reason,
            estop_active=False,
            estop_reason="OK",
            proposed_action=self._cached_proposed,
            approved_action=self._cached_approved,
            supervisor_rejected=self._cached_sup_rejected,
            blind_zone_vetoed=self._cached_bz_vetoed,
            prediction_source=self._cached_pred_src,
            expected_risk=self._cached_exp_risk,
            worst_case_risk=self._cached_worst_risk,
            min_separation_m=self._cached_min_sep,
            following=following,
            decision_updated=decision_updated,
            decision_latency_ms=decision_lat_ms,
            min_pred_horizon_clearance_m=self._cached_min_pred_sep,
        )
