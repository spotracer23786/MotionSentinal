"""Unit tests for P7 Stage B closed-loop safety controller, limits, watchdog, and empty world."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from control.closed_loop import ClosedLoopSafetyController, compute_lane_keeping_steering
from control.safety_interfaces import ActuatorLimits, ControlCommand
from vehicle.state import VehicleState


def _ego(x=-120.0, y=6.875, vx=-1.39, vy=0.0, heading=math.pi):
    return VehicleState(
        vehicle_id=0, x=x, y=y, vx=vx, vy=vy, heading=heading,
        length=4.93, width=1.86, vehicle_class="ego",
    )


class TestP7StageBClosedLoop(unittest.TestCase):
    def test_speed_tracking_progression_5_10_15_kmh(self):
        for target_kmh in (5.0, 10.0, 15.0):
            ctrl = ClosedLoopSafetyController(target_speed_kmh=target_kmh)
            spd_mps = 0.0
            x, y, hdg = -120.0, 6.875, math.pi
            for k in range(300):
                t = 0.01 * (k + 1)
                ego = _ego(x=x, y=y, vx=spd_mps * math.cos(hdg), vy=spd_mps * math.sin(hdg), heading=hdg)
                out = ctrl.step(now_s=t, ego_state=ego, active_tracks=[], front_clearance_m=100.0)
                self.assertTrue(out.command_accepted, f"Unexpected reject at {target_kmh} km/h: {out.validation_reason}")
                self.assertFalse(out.estop_active)
                tgt_mps = out.cruising_speed_kmh / 3.6
                # Simple longitudinal plant response
                spd_mps += 2.5 * (tgt_mps - spd_mps) * 0.01
                x += spd_mps * math.cos(hdg) * 0.01
                y += spd_mps * math.sin(hdg) * 0.01
            self.assertAlmostEqual(spd_mps * 3.6, target_kmh, delta=0.8)

    def test_steering_keeps_vehicle_in_road_bounds_and_correct_sign(self):
        ego_right = _ego(y=8.2, vx=-2.5, heading=math.pi)
        steer_r = compute_lane_keeping_steering(ego_right, target_lane_y=6.875)
        self.assertLess(steer_r, 0.0)  # Must match Webots LincolnMKZ negative sign when y > target

        ego_near_wall = _ego(y=12.0, vx=-2.5, heading=math.pi)
        steer_wall = compute_lane_keeping_steering(ego_near_wall, target_lane_y=6.875, road_bounds=(1.25, 12.5))
        self.assertLess(steer_wall, 0.0)

    def test_physical_limits_accel_decel_jerk_steer_slew(self):
        limits = ActuatorLimits(
            max_speed_mps=5.0, max_accel_mps2=2.0, max_decel_mps2=4.0,
            max_jerk_mps3=5.0, max_steering_rad=0.35, max_steering_slew_rad_s=0.30,
        )
        ctrl = ClosedLoopSafetyController(target_speed_kmh=15.0, limits=limits)
        prev_accel = None
        prev_steer = None
        for k in range(40):
            t = 0.05 * (k + 1)
            out = ctrl.step(now_s=t, ego_state=_ego(vx=-1.0), active_tracks=[], front_clearance_m=100.0)
            a = out.validated_command.longitudinal_accel_mps2
            s = out.validated_command.steering_angle_rad
            self.assertLessEqual(a, limits.max_accel_mps2 + 1e-6)
            self.assertGreaterEqual(a, -limits.max_decel_mps2 - 1e-6)
            self.assertLessEqual(abs(s), limits.max_steering_rad + 1e-6)
            if prev_accel is not None:
                self.assertLessEqual(abs(a - prev_accel) / 0.05, limits.max_jerk_mps3 + 1e-4)
                self.assertLessEqual(abs(s - prev_steer) / 0.05, limits.max_steering_slew_rad_s + 1e-4)
            prev_accel, prev_steer = a, s

    def test_estop_watchdog_timeout_invalid_cmds_and_safe_recovery(self):
        ctrl = ClosedLoopSafetyController(target_speed_kmh=10.0)
        # Warm heartbeat
        out0 = ctrl.step(now_s=0.10, ego_state=_ego(vx=-2.0), active_tracks=[], front_clearance_m=100.0)
        self.assertTrue(out0.command_accepted)

        # 1. Invalid NaN steering command rejected safely
        bad_nan = ControlCommand(
            target_speed_mps=2.0, longitudinal_accel_mps2=0.5,
            steering_angle_rad=float("nan"), timestamp_s=0.15,
        )
        out_nan = ctrl.step(now_s=0.15, ego_state=_ego(vx=-2.0), active_tracks=[], injected_command=bad_nan)
        self.assertFalse(out_nan.command_accepted)
        self.assertEqual(out_nan.validation_reason, "NONFINITE_COMMAND")
        self.assertEqual(out_nan.brake_intensity, 1.0)
        self.assertEqual(out_nan.cruising_speed_kmh, 0.0)

        # 2. Stale command rejected safely
        bad_stale = ControlCommand(
            target_speed_mps=2.0, longitudinal_accel_mps2=0.5,
            steering_angle_rad=0.0, timestamp_s=0.01, validity_duration_s=0.10,
        )
        out_stale = ctrl.step(now_s=0.50, ego_state=_ego(vx=-2.0), active_tracks=[], injected_command=bad_stale)
        self.assertFalse(out_stale.command_accepted)

        # 3. Sensor timeout trips independent watchdog
        out_sens = ctrl.step(now_s=0.90, ego_state=_ego(vx=-2.0), active_tracks=[], sensors_fresh=False)
        self.assertTrue(out_sens.estop_active)
        self.assertEqual(out_sens.estop_reason, "SENSOR_TIMEOUT")

        # Cannot recover while still moving fast
        self.assertFalse(ctrl.watchdog.recover(0.95, _ego(vx=-2.0), sensor_fresh=True))
        # Can recover once stopped & sensors fresh
        self.assertTrue(ctrl.watchdog.recover(1.00, _ego(vx=0.0), sensor_fresh=True))

        # 4. Planner heartbeat timeout trips watchdog
        out_wd = ctrl.step(now_s=1.35, ego_state=_ego(vx=-1.0), active_tracks=[], skip_planner_hb=True)
        self.assertTrue(out_wd.estop_active)
        self.assertEqual(out_wd.estop_reason, "WATCHDOG_PLANNER_TIMEOUT")

        # 5. Invalid NaN ego state enters E-stop
        bad_ego = _ego(x=float("nan"), vx=0.0)
        out_bad_ego = ctrl.step(now_s=1.40, ego_state=bad_ego, active_tracks=[])
        self.assertTrue(out_bad_ego.estop_active)

    def test_stage_b_empty_world_exists_and_uses_closed_loop_controller(self):
        wbt = PROJECT_ROOT / "simulation" / "webots" / "worlds" / "roadwise_p7_closed_loop_empty.wbt"
        self.assertTrue(wbt.is_file())
        txt = wbt.read_text(encoding="utf-8")
        self.assertIn('controller "roadwise_closed_loop_controller"', txt)
        self.assertNotIn("DEF WEBOTS_VEHICLE1", txt)
        self.assertNotIn("SumoInterface {", txt)


if __name__ == "__main__":
    unittest.main()
