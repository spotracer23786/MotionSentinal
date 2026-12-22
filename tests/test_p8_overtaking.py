"""Unit and kinematic closed-loop tests for ROADWISE P8 autonomous overtaking (Steps 1-3)."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from control.p8_overtake_controller import P8OvertakeController
from perception.frames import body_to_world_vector, world_to_body_vector
from perception.radar_tracker import WorldRadarTracker
from perception.surround_radar import (
    DEFAULT_SURROUND_EXTRINSICS,
    MAX_P8_RADAR_TARGETS,
    P8_HEADER_FORMAT,
    P8_PACKET_SIZE,
    P8_RADAR_MAGIC,
    P8_RECORD_FORMAT,
    SENSOR_FRONT,
    SENSOR_LEFT_BSM,
    SENSOR_REAR,
    SENSOR_RIGHT_BSM,
    SurroundSensorHealth,
    assess_surround_zones,
    decode_p8_radar_packet,
)
from planning.lane_change_fsm import LaneChangeFSM, OvertakeConfig, OvertakeState
from planning.overtake_planner import QuinticOvertakePlanner, TrajectoryConstraints, evaluate_quintic_trajectory
from prediction.forecast_interface import PredictedTrafficForecast
from prediction.multi_hypothesis import TrajectoryHypothesis
from safety.overtake_supervisor import OvertakeSafetySupervisor, OvertakeSupervisorConfig
from vehicle.state import VehicleState


def _ego(x=-120.0, y=6.875, spd=12.0, heading=math.pi) -> VehicleState:
    return VehicleState(
        vehicle_id="EGO",
        x=x,
        y=y,
        vx=spd * math.cos(heading),
        vy=spd * math.sin(heading),
        heading=heading,
        length=4.93,
        width=1.86,
        vehicle_class="ego",
    )


class _DummyTrack:
    def __init__(self, track_id, x, y, vx, vy, hits=20, unc=0.2, length=4.8, width=1.9, coasting=False):
        self.track_id = track_id
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.hits = hits
        self.position_uncertainty = unc
        self.confidence = min(1.0, hits / 8.0) * (0.6 if coasting else 1.0)
        self.coasting = coasting
        self.length = length
        self.width = width
        self.history = [(0.1 * k, x, y, vx, vy) for k in range(50)]


def _healthy(t: float, rear_ok: bool = True, left_ok: bool = True, right_ok: bool = True) -> SurroundSensorHealth:
    return SurroundSensorHealth(
        timestamp_s=t,
        front_ok=True,
        rear_ok=rear_ok,
        left_bsm_ok=left_ok,
        right_bsm_ok=right_ok,
        side_dist_left_m=4.0,
        side_dist_right_m=4.0,
        rear_dist_m=10.0,
    )


def _pack_rwp8(records: list[tuple[float, float, float, float, int]], mask: int = 0x0F) -> bytes:
    header = struct.pack(P8_HEADER_FORMAT, P8_RADAR_MAGIC, len(records), mask)
    body = bytearray()
    for d, az, vr, pwr, sid in records:
        body.extend(struct.pack(P8_RECORD_FORMAT, d, az, vr, pwr, sid))
    pad_cnt = MAX_P8_RADAR_TARGETS - len(records)
    body.extend(b"\x00" * (pad_cnt * struct.calcsize(P8_RECORD_FORMAT)))
    return header + bytes(body)


def _synthetic_radar_det(ego: VehicleState, tx: float, ty: float, tvx: float, tvy: float, sensor_id: int) -> dict:
    """Convert target world pose & velocity into exact sensor-local (distance, azimuth, radial_speed)."""
    ext = DEFAULT_SURROUND_EXTRINSICS.get(sensor_id)
    dx_b, dy_b = world_to_body_vector(tx - ego.x, ty - ego.y, ego.heading)
    rx = dx_b - ext.radar_offset_x
    ry = dy_b - ext.radar_offset_y
    c, s = math.cos(ext.radar_yaw_offset), math.sin(ext.radar_yaw_offset)
    sx = rx * c + ry * s
    sy = -rx * s + ry * c
    dist = math.hypot(sx, sy)
    az = math.atan2(-sy, sx)  # Webots positive-right azimuth
    s_ang = ext.radar_yaw_offset - az + ego.heading
    ux_w, uy_w = math.cos(s_ang), math.sin(s_ang)
    vrad = (tvx - ego.vx) * ux_w + (tvy - ego.vy) * uy_w
    return {
        "distance": dist,
        "azimuth": az,
        "radial_speed": vrad,
        "received_power": -20.0,
        "sensor_id": sensor_id,
        "extrinsics": ext,
    }


class TestP8Overtaking(unittest.TestCase):
    def test_rwp8_packet_decode_and_malformed_rejection(self):
        raw = _pack_rwp8([(22.5, 0.05, -4.0, -18.0, SENSOR_FRONT), (38.0, -0.1, 6.5, -22.0, SENSOR_REAR), (0.5, 0.0, 0.0, -10.0, SENSOR_LEFT_BSM)], mask=0b1111)
        self.assertEqual(len(raw), P8_PACKET_SIZE)
        dets, health = decode_p8_radar_packet(raw, timestamp_s=1.0)
        self.assertTrue(health.front_ok and health.rear_ok and health.left_bsm_ok and health.right_bsm_ok)
        self.assertEqual(len(dets), 2)  # < 1.2 m self-bounce filtered out
        self.assertEqual(dets[1]["sensor_id"], SENSOR_REAR)
        with self.assertRaises(ValueError):
            decode_p8_radar_packet(b"BAD!" + raw[4:])

    def test_persistent_front_side_rear_tracking_handoff(self):
        tracker = WorldRadarTracker()
        # Vehicle in adjacent left lane passes Ego backward (ego 12 m/s, adj 6 m/s) across front -> left_bsm -> rear radars
        ex, tx = -120.0, -150.0
        for step in range(90):
            t = 0.05 * (step + 1)
            ego = _ego(x=ex, y=6.875, spd=12.0)
            rel = tx - ex  # < 0 ahead, > 0 behind
            if rel < -6.0:
                sid = SENSOR_FRONT
            elif rel <= 4.0:
                sid = SENSOR_LEFT_BSM
            else:
                sid = SENSOR_REAR
            det = _synthetic_radar_det(ego, tx, 3.2, -6.0, 0.0, sid)
            tracks = tracker.update([det], ego, t)
            ex -= 12.0 * 0.05
            tx -= 6.0 * 0.05

        self.assertEqual(len(tracks), 1)
        self.assertGreater(tracks[0].hits, 80)
        self.assertAlmostEqual(tracks[0].vx, -6.0, delta=0.8)
        self.assertAlmostEqual(tracks[0].y, 3.2, delta=0.5)

    def test_stale_and_missing_rear_side_sensors_veto_overtake_and_estop(self):
        ego = _ego(spd=12.0)
        lead = _DummyTrack(1, -150.0, 6.875, -5.0, 0.0)
        ctrl = P8OvertakeController(cruise_speed_kmh=43.2)

        # Missing rear_ok / left_bsm_ok must keep blind_zone UNKNOWN and never allow lane change
        for k in range(30):
            t = 0.1 * (k + 1)
            h_missing = _healthy(t, rear_ok=False, left_ok=True)
            out = ctrl.step(now_s=t, ego_state=ego, active_tracks=[lead], sensor_health=h_missing)
            self.assertEqual(out.target_lane_y, 6.875)
            self.assertNotIn(out.fsm_state, ("EXECUTE_LANE_CHANGE", "PASS_OBSTACLE", "RETURN_TO_LANE"))

        # Stale sensors (timestamp far behind now_s) must trigger safety E-stop
        out_stale = ctrl.step(now_s=10.0, ego_state=ego, active_tracks=[lead], sensor_health=_healthy(1.0))
        self.assertTrue(out_stale.estop_active)
        self.assertFalse(out_stale.command_accepted)

    def test_rear_fast_approaching_vehicle_and_occupied_adjacent_rejection(self):
        sup = OvertakeSafetySupervisor()
        planner = QuinticOvertakePlanner()
        ego = _ego(x=-200.0, y=6.875, spd=10.0)
        lead = _DummyTrack(1, -222.0, 6.875, -5.0, 0.0)

        # 1. Fast vehicle approaching from behind in left passing lane (y=3.2) at 20 m/s (+10 m/s closing!)
        fast_rear = _DummyTrack(2, -165.0, 3.2, -20.0, 0.0)
        snap_rear = assess_surround_zones(1.0, ego, [lead, fast_rear], _healthy(1.0))
        spline = planner.plan_lane_change(ego, 3.2, 12.0, 1.0, tracks=[lead])  # even if spline forgets rear
        v_rear = sup.validate(1.0, ego, OvertakeState.REQUEST_LANE_CHANGE, snap_rear, spline, [lead, fast_rear], 6.875, 3.2)
        self.assertFalse(v_rear.approved)
        self.assertIn(v_rear.reason, ("REAR_APPROACHING_TOO_FAST", "CV_COLLISION_RISK_EXCEEDED"))

        # 2. Adjacent lane vehicle beside Ego (side blind-zone occupied)
        side_veh = _DummyTrack(3, -198.0, 3.2, -10.0, 0.0)
        snap_side = assess_surround_zones(1.0, ego, [lead, side_veh], _healthy(1.0))
        v_side = sup.validate(1.0, ego, OvertakeState.REQUEST_LANE_CHANGE, snap_side, spline, [lead, side_veh], 6.875, 3.2)
        self.assertFalse(v_side.approved)
        self.assertEqual(v_side.reason, "ADJACENT_LANE_OCCUPIED")

    def test_uncertainty_and_collision_prediction_reject_risky_spline(self):
        ego = _ego(x=-200.0, y=6.875, spd=12.0)
        # Borderline vehicle in passing lane 8 m ahead travelling at same speed (-12 m/s):
        # Clear at low uncertainty (~3.0 m bumper gap > 1.65 m), blocked when uncertainty is high!
        border_car = _DummyTrack(5, -208.0, 3.2, -12.0, 0.0, unc=0.1)
        tr_low = evaluate_quintic_trajectory(ego, 3.2, 12.0, 1.0, duration_s=4.0, tracks=[border_car])
        self.assertTrue(tr_low.feasible)

        # High forecast uncertainty on that same vehicle inflates OBB clearance check -> rejected
        pts = np.array([[-208.0 - 12.0 * (0.2 * k), 3.2] for k in range(1, 16)], dtype=np.float64)
        unc_hi = np.full((15, 2), 4.5, dtype=np.float64)
        vs = VehicleState(5, -208.0, 3.2, -12.0, 0.0, math.pi, 4.8, 1.9, "unknown")
        vels = np.tile([-12.0, 0.0], (15, 1))
        fc_hi = PredictedTrafficForecast(vs, [TrajectoryHypothesis("gru_v3", 1.0, pts, vels)], "gru_v3_calibrated", sigma_xy=unc_hi)
        tr_hi = evaluate_quintic_trajectory(ego, 3.2, 12.0, 1.0, duration_s=4.0, forecasts=[fc_hi], tracks=[border_car])
        self.assertFalse(tr_hi.feasible)
        self.assertEqual(tr_hi.rejection_reason, "COLLISION_RISK")

        # Out-of-bounds shoulder target (y=14.0 > 12.5) rejected cleanly
        tr_oob = evaluate_quintic_trajectory(ego, 14.0, 12.0, 1.0, duration_s=3.5)
        self.assertFalse(tr_oob.feasible)
        self.assertEqual(tr_oob.rejection_reason, "OUT_OF_ROAD_BOUNDS")

    def test_mid_manoeuvre_abort_evaluates_both_origin_and_target_lanes(self):
        fsm = LaneChangeFSM(origin_lane_y=6.875)
        sup = OvertakeSafetySupervisor()
        ego = _ego(x=-200.0, y=5.0, spd=12.0)  # midway between y=6.875 (origin) and y=3.2 (target)

        # Force FSM into EXECUTE_LANE_CHANGE toward 3.2
        fsm.state = OvertakeState.EXECUTE_LANE_CHANGE
        fsm.passing_lane_y = 3.2
        fsm.target_lane_y = 3.2

        # Scenario A: Fast vehicle cuts behind in target lane (y=3.2), origin lane (y=6.875) is clear -> return to origin
        fast_target = _DummyTrack(10, -172.0, 3.2, -22.0, 0.0)
        far_lead_orig = _DummyTrack(11, -260.0, 6.875, -8.0, 0.0)
        snap_a = assess_surround_zones(2.0, ego, [fast_target, far_lead_orig], _healthy(2.0))
        rec_a = fsm.select_safe_recovery_lane(ego, snap_a)
        self.assertAlmostEqual(rec_a, 6.875)

        # Scenario B: Mid-maneuver abort triggered, AND ANOTHER fast vehicle is approaching in ORIGIN lane (y=6.875)!
        # Must NOT blindly return to 6.875 -> must hold/continue safely into clear target lane (y=3.2)!
        fast_origin = _DummyTrack(12, -182.0, 6.875, -24.0, 0.0)
        snap_b = assess_surround_zones(2.0, ego, [fast_origin], _healthy(2.0))
        dec_b = fsm.step(
            now_s=2.0,
            ego=ego,
            snap=snap_b,
            cruise_speed_mps=12.0,
            trajectory_feasible=False,
            supervisor_approved=False,
            supervisor_reason="MID_MANOEUVRE_HAZARD",
            supervisor_recovery_y=sup._pick_safer_abort_lane(ego, snap_b, 6.875, 3.2),
        )
        self.assertEqual(dec_b.state, OvertakeState.ABORT_AND_RECOVER)
        self.assertAlmostEqual(dec_b.active_target_lane_y, 3.2)  # Did NOT return blindly to threatened origin!

    def test_end_to_end_slow_overtake_and_stationary_avoidance_lifecycles(self):
        # Simulate closed-loop 2D kinematic plant verifying full 12-state overtake and stationary avoidance
        for lead_speed in (5.0, 0.0):
            ctrl = P8OvertakeController(cruise_speed_kmh=43.2)  # 12.0 m/s
            ex, ey, ev, eh = -120.0, 6.875, 11.5, math.pi
            lx, ly = -168.0, 6.875
            seen_states: list[str] = []
            passed_min_y = ey

            for k in range(360):
                t = 0.05 * (k + 1)
                ego = _ego(x=ex, y=ey, spd=ev, heading=eh)
                lead = _DummyTrack(1, lx, ly, -lead_speed, 0.0)
                out = ctrl.step(now_s=t, ego_state=ego, active_tracks=[lead], sensor_health=_healthy(t))
                seen_states.append(out.fsm_state)
                passed_min_y = min(passed_min_y, ey)

                self.assertTrue(out.command_accepted)
                self.assertLessEqual(out.lateral_accel_mps2, 2.2 + 1e-6)
                self.assertLessEqual(out.lateral_jerk_mps3, 5.8 + 1e-6)
                self.assertGreaterEqual(ey, 1.25)
                self.assertLessEqual(ey, 12.50)

                # Simple bicycle kinematics matching Webots (-steer turns left/y decreases at heading=pi)
                tgt_spd = out.cruising_speed_kmh / 3.6
                if out.brake_intensity > 0.05:
                    ev = max(0.0, ev - 4.0 * out.brake_intensity * 0.05)
                else:
                    ev += 2.2 * (tgt_spd - ev) * 0.05
                # Webots setSteeringAngle: negative steers left (increases heading around +Z -> decreases Y from pi)
                yaw_rate = -(ev / 2.85) * math.tan(out.steering_angle_rad)
                eh += yaw_rate * 0.05
                ex += ev * math.cos(eh) * 0.05
                ey += ev * math.sin(eh) * 0.05
                lx -= lead_speed * 0.05

                # OBB separation check against obstacle throughout pass
                self.assertGreater(math.hypot(ex - lx, ey - ly), 2.8)

            self.assertIn("EXECUTE_LANE_CHANGE", seen_states)
            self.assertIn("PASS_OBSTACLE", seen_states)
            self.assertIn("RETURN_TO_LANE", seen_states)
            self.assertIn("COMPLETE", seen_states)
            self.assertLess(passed_min_y, 3.8)  # actually moved into passing lane y=3.2
            self.assertAlmostEqual(ey, 6.875, delta=0.6)  # returned cleanly to origin lane!

    def test_closed_loop_mid_manoeuvre_abort_with_controller_and_dual_lane_recovery(self):
        ctrl = P8OvertakeController(cruise_speed_kmh=43.2)
        ex, ey, ev, eh = -120.0, 6.875, 11.5, math.pi
        lx = -168.0
        aborted = False
        rec_target = None

        for k in range(200):
            t = 0.05 * (k + 1)
            ego = _ego(x=ex, y=ey, spd=ev, heading=eh)
            tracks = [_DummyTrack(1, lx, 6.875, -5.0, 0.0)]
            # Once Ego has committed partway into EXECUTE_LANE_CHANGE, inject fast rear closing vehicle in y=3.2
            if ctrl.fsm.state == OvertakeState.EXECUTE_LANE_CHANGE and ey < 6.45:
                tracks.append(_DummyTrack(9, ex + 26.0, 3.2, -26.0, 0.0))
            out = ctrl.step(now_s=t, ego_state=ego, active_tracks=tracks, sensor_health=_healthy(t))
            if out.fsm_state == "ABORT_AND_RECOVER":
                aborted = True
                rec_target = out.target_lane_y
            tgt_spd = out.cruising_speed_kmh / 3.6
            ev = max(0.0, ev - 4.0 * out.brake_intensity * 0.05) if out.brake_intensity > 0.05 else ev + 2.2 * (tgt_spd - ev) * 0.05
            eh += (-(ev / 2.85) * math.tan(out.steering_angle_rad)) * 0.05
            ex += ev * math.cos(eh) * 0.05
            ey += ev * math.sin(eh) * 0.05
            lx -= 5.0 * 0.05

        self.assertTrue(aborted)
        self.assertAlmostEqual(rec_target, 6.875, delta=0.1)  # returned to safe origin lane when passing lane threatened
        self.assertAlmostEqual(ey, 6.875, delta=0.6)

    def test_stationary_obstacle_with_blocked_passing_lane_waits_then_passes(self):
        ctrl = P8OvertakeController(cruise_speed_kmh=43.2)
        ex, ey, ev, eh = -120.0, 6.875, 11.5, math.pi
        lx = -168.0
        blocker_x = -128.0
        seen_states: list[str] = []

        for k in range(380):
            t = 0.05 * (k + 1)
            ego = _ego(x=ex, y=ey, spd=ev, heading=eh)
            tracks = [_DummyTrack(1, lx, 6.875, 0.0, 0.0)]
            if t < 4.5:
                # Passing vehicle occupies y=3.2 alongside Ego until t=4.5 s
                blocker_x -= 13.5 * 0.05
                tracks.append(_DummyTrack(2, blocker_x, 3.2, -13.5, 0.0))
            out = ctrl.step(now_s=t, ego_state=ego, active_tracks=tracks, sensor_health=_healthy(t))
            seen_states.append(out.fsm_state)
            if t < 4.5:
                self.assertNotEqual(out.fsm_state, "EXECUTE_LANE_CHANGE")

            tgt_spd = out.cruising_speed_kmh / 3.6
            ev = max(0.0, ev - 4.0 * out.brake_intensity * 0.05) if out.brake_intensity > 0.05 else ev + 2.2 * (tgt_spd - ev) * 0.05
            eh += (-(ev / 2.85) * math.tan(out.steering_angle_rad)) * 0.05
            ex += ev * math.cos(eh) * 0.05
            ey += ev * math.sin(eh) * 0.05
            self.assertGreater(math.hypot(ex - lx, ey - 6.875), 3.0)

        self.assertIn("EXECUTE_LANE_CHANGE", seen_states)
        self.assertIn("PASS_OBSTACLE", seen_states)
        self.assertIn("COMPLETE", seen_states)


if __name__ == "__main__":
    unittest.main()
