"""Unit tests for P7 Stages C-E adaptive traffic closed-loop following and safety gates."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from control.safety_interfaces import ControlCommand, SideSensorEvidence
from control.traffic_closed_loop import ClosedLoopTrafficController
from evaluation.evaluate_p7_traffic_demo import check_collisions_and_road_bounds, evaluate_traffic_run
from perception.radar_tracker import WorldRadarTracker
from vehicle.state import VehicleState


class _DummyTrack:
    def __init__(self, track_id, x, y, vx, vy, hits=30, coasting=False, history=None, length=12.0, vcls="trailer"):
        self.track_id = track_id
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.hits = hits
        self.coasting = coasting
        self.position_uncertainty = 0.2
        self.time_since_seen = 0.0
        self.reacquired_count = 0
        # Populate misleading ground-truth length/class to verify operational controller ignores them
        self.length = length
        self.width = 2.5
        self.vehicle_class = vcls
        self.eval_sumo_id = f"sumo_{track_id}"
        self.history = history or [(0.1 * k, x, y, vx, vy) for k in range(50)]

    def make_lstm_history(self):
        return None


def _ego(x=-120.0, y=6.875, spd=10.0, heading=math.pi):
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


class TestP7TrafficClosedLoop(unittest.TestCase):
    def test_lead_following_speed_match_and_distance_control(self):
        ctrl = ClosedLoopTrafficController(cruise_speed_kmh=40.0)
        ex, spd_e = -120.0, 0.0
        lx, spd_l = -148.0, 7.5  # 28 m ahead travelling 7.5 m/s in -X
        for k in range(1400):
            t = 0.01 * (k + 1)
            ego = _ego(x=ex, spd=spd_e)
            lead = _DummyTrack(1, lx, 6.875, -spd_l, 0.0)
            out = ctrl.step(now_s=t, ego_state=ego, active_tracks=[lead], front_clearance_m=50.0)
            self.assertTrue(out.command_accepted)
            self.assertFalse(out.estop_active)
            tgt = out.cruising_speed_kmh / 3.6
            spd_e += 2.2 * (tgt - spd_e) * 0.01
            ex -= spd_e * 0.01
            lx -= spd_l * 0.01
            self.assertGreater(ex - lx, 5.0)  # zero collision; gap preserved

        self.assertAlmostEqual(spd_e, 7.5, delta=1.0)
        self.assertGreaterEqual(ex - lx, 12.0)

    def test_lead_sudden_braking_full_stop_and_restart(self):
        ctrl = ClosedLoopTrafficController(cruise_speed_kmh=36.0)
        ex, spd_e = -120.0, 9.0
        lx, spd_l = -152.0, 9.0
        ctrl.step(now_s=0.01, ego_state=_ego(x=ex, spd=spd_e), active_tracks=[_DummyTrack(1, lx, 6.875, -spd_l, 0.0)], front_clearance_m=20.0)

        # Phase 1: Lead suddenly brakes to 0 m/s
        for k in range(1, 700):
            t = 0.01 * (k + 1)
            if t >= 0.5 and spd_l > 0.0:
                spd_l = max(0.0, spd_l - 6.0 * 0.01)
            lx -= spd_l * 0.01
            ego = _ego(x=ex, spd=spd_e)
            lead = _DummyTrack(1, lx, 6.875, -spd_l, 0.0)
            out = ctrl.step(now_s=t, ego_state=ego, active_tracks=[lead], front_clearance_m=max(4.0, (ex - lx) - 5.0))
            tgt = out.cruising_speed_kmh / 3.6
            if out.brake_intensity > 0.1:
                spd_e = max(0.0, spd_e - 4.2 * out.brake_intensity * 0.01)
            else:
                spd_e += 2.0 * (tgt - spd_e) * 0.01
            ex -= spd_e * 0.01
            self.assertGreater(ex - lx, 5.2)  # never collides behind lead

        self.assertLess(spd_e, 0.2)  # ego reached full stop safely

        # Phase 2: Lead restarts at 7.5 m/s -> ego safely restarts following
        for k in range(700, 1250):
            t = 0.01 * (k + 1)
            spd_l = min(7.5, spd_l + 2.0 * 0.01)
            lx -= spd_l * 0.01
            ego = _ego(x=ex, spd=spd_e)
            lead = _DummyTrack(1, lx, 6.875, -spd_l, 0.0)
            out = ctrl.step(now_s=t, ego_state=ego, active_tracks=[lead], front_clearance_m=max(4.0, (ex - lx) - 5.0))
            tgt = out.cruising_speed_kmh / 3.6
            if out.brake_intensity > 0.1:
                spd_e = max(0.0, spd_e - 4.2 * out.brake_intensity * 0.01)
            else:
                spd_e += 2.0 * (tgt - spd_e) * 0.01
            ex -= spd_e * 0.01

        self.assertGreater(spd_e, 3.5)  # restarted cleanly!

    def test_stale_sensor_invalid_command_estop_and_unknown_blindzone_override(self):
        ctrl = ClosedLoopTrafficController(cruise_speed_kmh=36.0, allow_lane_changes=False)
        # Slow lead close ahead encourages choose_action to propose lateral lane change -> must be vetoed!
        lead = _DummyTrack(2, -133.0, 6.875, -2.0, 0.0)
        side_ev = SideSensorEvidence(timestamp_s=0.1, left_clear_m=4.0, right_clear_m=4.0, rear_left_clear_m=10.0, rear_right_clear_m=10.0)
        out = ctrl.step(now_s=0.10, ego_state=_ego(spd=9.0), active_tracks=[lead], side_sensor_evidence=side_ev, front_clearance_m=8.0)
        self.assertIn(out.approved_action, ("maintain", "brake"))

        # Invalid NaN command rejected safely
        bad = ControlCommand(target_speed_mps=5.0, longitudinal_accel_mps2=0.5, steering_angle_rad=float("nan"), timestamp_s=0.15)
        out_nan = ctrl.step(now_s=0.15, ego_state=_ego(spd=5.0), active_tracks=[lead], injected_command=bad)
        self.assertFalse(out_nan.command_accepted)
        self.assertEqual(out_nan.validation_reason, "NONFINITE_COMMAND")

        # Reset E-stop latch and verify stale sensor timeout triggers E-stop
        ctrl.watchdog.recover(0.20, _ego(spd=0.0), sensor_fresh=True)
        out_stale_sens = ctrl.step(now_s=0.60, ego_state=_ego(spd=5.0), active_tracks=[lead], sensors_fresh=False)
        self.assertTrue(out_stale_sens.estop_active)
        self.assertEqual(out_stale_sens.estop_reason, "SENSOR_TIMEOUT")

        # Close emergency proximity triggers hard E-stop
        ctrl2 = ClosedLoopTrafficController(cruise_speed_kmh=36.0, hard_front_estop_m=3.0)
        out_prox = ctrl2.step(now_s=0.10, ego_state=_ego(spd=4.0), active_tracks=[lead], front_clearance_m=2.2)
        self.assertTrue(out_prox.estop_active)
        self.assertEqual(out_prox.estop_reason, "HARD_FRONT_PROXIMITY_ESTOP")

    def test_collision_and_road_boundary_offline_evaluator(self):
        frames = [
            {
                "sim_time_s": 1.0,
                "ego": {"x": -150.0, "y": 6.875, "vx": -8.0, "vy": 0.0, "heading_rad": math.pi, "length": 4.93, "width": 1.86},
                "sumo_eval_ground_truth": [{"sumo_id": "car1", "x": -165.0, "y": 6.875, "length": 4.8, "width": 1.9}],
                "tracks": [],
            },
            {
                "sim_time_s": 2.0,
                "ego": {"x": -160.0, "y": 13.0, "vx": -8.0, "vy": 0.0, "heading_rad": math.pi, "length": 4.93, "width": 1.86},
                "sumo_eval_ground_truth": [{"sumo_id": "car1", "x": -161.0, "y": 13.0, "length": 4.8, "width": 1.9}],
                "tracks": [],
            },
        ]
        res = check_collisions_and_road_bounds(frames)
        self.assertEqual(res["collisions"], 1)
        self.assertEqual(res["road_departures"], 1)

    def test_zero_birth_velocity_recovery_in_radar_tracker(self):
        tracker = WorldRadarTracker()
        tx = -165.0
        for step in range(40):
            t = 0.01 * (step + 1)
            ego = _ego(x=-120.0 - 5.0 * t, spd=5.0)
            # Simulate SUMO stepping every 0.1 s with zero radial speed on birth step
            if step % 10 == 0 and step > 0:
                tx -= 0.8  # -8.0 m/s
            v_rad = 0.0 if step < 10 else (-(-8.0 - (-5.0)))  # opening speed along -X radar ray: +3.0
            dx = tx - (ego.x + 0.11 * math.cos(ego.heading))
            dist = abs(dx)
            det = {"distance": dist, "azimuth": 0.0, "radial_speed": v_rad, "received_power": -20.0}
            tracks = tracker.update([det], ego, t)
        self.assertEqual(len(tracks), 1)
        self.assertLess(tracks[0].vx, -5.0)  # recovered from 0 birth to real -8.0 m/s motion

    def test_supervisor_override_and_blind_zone_veto_in_traffic_controller(self):
        ctrl = ClosedLoopTrafficController(cruise_speed_kmh=40.0, allow_lane_changes=False)
        # Force scenario where traffic risk is moderate and planner chooses move_left/move_right if not vetoed:
        # verify controller blocks unsafe lateral output cleanly & logs blind_zone_vetoed when triggered
        lead = _DummyTrack(10, -135.0, 6.875, -1.0, 0.0, hits=20)
        adj_l = _DummyTrack(11, -138.0, 10.6, -9.0, 0.0, hits=20)
        out = ctrl.step(now_s=0.1, ego_state=_ego(spd=10.5), active_tracks=[lead, adj_l], front_clearance_m=10.0)
        self.assertNotIn(out.approved_action, ("move_left", "move_right"))
        self.assertGreater(out.brake_intensity, 0.2)

    def test_opposite_carriageway_excluded_and_instant_vs_predicted_separation(self):
        ctrl = ClosedLoopTrafficController(cruise_speed_kmh=40.0)
        # Opposite carriageway track right next to ego (y=-3.18, travelling +X): must be excluded
        opp = _DummyTrack(20, -120.0, -3.18, 12.0, 0.0, hits=10, length=4.8, vcls="car")
        out_opp = ctrl.step(now_s=0.1, ego_state=_ego(x=-120.0, y=6.875, spd=10.0), active_tracks=[opp], front_clearance_m=50.0)
        self.assertTrue(math.isinf(out_opp.min_separation_m))
        self.assertTrue(math.isinf(out_opp.min_pred_horizon_clearance_m))

        # Fast-closing same-dir lead 18 m ahead (center dx=23 m, ego_l=4.93, opp default track len=4.8 -> ~18.135 m instant gap)
        # Plus NaN track and 1-hit glint right on top of ego that must both be ignored cleanly
        lead = _DummyTrack(21, -143.0, 6.875, -2.0, 0.0, hits=10, length=4.8, vcls="car")
        nan_tr = _DummyTrack(22, float("nan"), 6.875, -5.0, 0.0, hits=10)
        glint_tr = _DummyTrack(23, -121.0, 6.875, -5.0, 0.0, hits=1)
        out_same = ctrl.step(
            now_s=0.2,
            ego_state=_ego(x=-120.0, y=6.875, spd=10.0),
            active_tracks=[opp, lead, nan_tr, glint_tr],
            front_clearance_m=18.1,
        )
        self.assertGreater(out_same.min_separation_m, 15.0)
        self.assertLess(out_same.min_separation_m, 20.0)
        self.assertLess(out_same.min_pred_horizon_clearance_m, out_same.min_separation_m)
        self.assertGreaterEqual(out_same.min_pred_horizon_clearance_m, 0.0)

    def test_evaluate_traffic_run_paired_prediction_breakdown(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "traffic_cl_steps.csv").write_text(
                "sim_time_s,following_distance_m,min_separation_m,min_pred_horizon_clearance_m,"
                "lead_speed_mps,relative_speed_mps,ttc_s,ego_speed_mps,cmd_brake_intensity,"
                "approved_action,step_latency_ms,decision_latency_ms\n"
                "0.1,20.0,18.2,3.1,8.0,2.0,5.0,10.0,0.0,maintain,2.0,10.0\n",
                encoding="utf-8",
            )
            (run_dir / "traffic_cl_summary.json").write_text(
                json.dumps({"tag": "unit_test", "sumo_track_eval": {"same_dir_detection_rate": 0.9, "same_dir_track_continuity": 0.95, "id_switches": 0}}),
                encoding="utf-8",
            )
            (run_dir / "shadow_frames.jsonl").write_text(
                json.dumps({
                    "sim_time_s": 0.1,
                    "ego": {"x": -120.0, "y": 6.875, "vx": -10.0, "vy": 0.0, "heading_rad": math.pi, "length": 4.93, "width": 1.86},
                    "sumo_eval_ground_truth": [],
                    "tracks": [],
                }) + "\n",
                encoding="utf-8",
            )
            (run_dir / "delayed_eval.csv").write_text(
                "sim_time_s,track_id,vehicle_class,behavior,cv_ade_m,cv_fde_m,gru_v3_ade_m,gru_v3_fde_m,"
                "cv_06s_m,cv_10s_m,cv_20s_m,gru_v3_06s_m,gru_v3_10s_m,gru_v3_20s_m\n"
                "3.1,1,car,cv,1.0,2.0,,,,,,\n"
                "5.5,2,car,gru_v3_adaptive,2.0,3.0,2.5,4.0,0.5,1.0,1.8,0.8,1.5,2.3\n"
                "5.6,3,truck,gru_v3_adaptive,4.0,5.0,3.5,4.2,1.5,2.2,3.4,1.2,1.8,3.0\n",
                encoding="utf-8",
            )
            res = evaluate_traffic_run(run_dir)
            pred = res["prediction"]
            self.assertEqual(pred["completed_forecasts"], 3)
            self.assertEqual(pred["paired_count"], 2)
            # All-row CV (1+2+4)/3 = 2.333 vs Paired CV (2+4)/2 = 3.0 vs Paired GRU (2.5+3.5)/2 = 3.0
            self.assertAlmostEqual(pred["cv_all_ade_m"], 2.333, places=3)
            self.assertAlmostEqual(pred["cv_ade_m"], 3.0, places=3)
            self.assertAlmostEqual(pred["gru_v3_ade_m"], 3.0, places=3)
            self.assertEqual(pred["by_class"]["car"]["count"], 1)
            self.assertEqual(pred["by_class"]["truck"]["count"], 1)
            self.assertAlmostEqual(pred["by_horizon_s"]["0.6s"]["cv_m"], 1.0, places=3)
            self.assertAlmostEqual(pred["by_horizon_s"]["0.6s"]["gru_v3_m"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
