"""P8 Closed-Loop Autonomous Overtaking & Obstacle Avoidance Webots Controller.

Uses `RWP8` multi-radar packets (front, rear, left/right blind-spot radars) +
Webots proximity sensors + GPS for operational overtaking and braking control.
SUMO `RWM3` metadata (channel 1) is reserved strictly for offline evaluation.
"""

from __future__ import annotations

import csv
from datetime import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Optional

try:
    from vehicle import Driver
except ImportError:
    Driver = None

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _bridge_webots_and_roadwise_vehicle_package() -> None:
    webots_vehicle = sys.modules.get("vehicle")
    if webots_vehicle is None or hasattr(webots_vehicle, "state"):
        return
    if hasattr(webots_vehicle, "__path__"):
        roadwise_vehicle_dir = str(PROJECT_ROOT / "vehicle")
        if roadwise_vehicle_dir not in webots_vehicle.__path__:
            webots_vehicle.__path__.append(roadwise_vehicle_dir)
    if "vehicle.state" not in sys.modules:
        state_path = PROJECT_ROOT / "vehicle" / "state.py"
        spec = importlib.util.spec_from_file_location("vehicle.state", state_path)
        if spec is not None and spec.loader is not None:
            state_mod = importlib.util.module_from_spec(spec)
            sys.modules["vehicle.state"] = state_mod
            spec.loader.exec_module(state_mod)
            setattr(webots_vehicle, "state", state_mod)


_bridge_webots_and_roadwise_vehicle_package()

from control.p8_overtake_controller import P8ActuatorOutput, P8OvertakeController
from perception.ego_estimator import EgoStateEstimator
from perception.eval_attribution import SumoTrackEvaluator
from perception.frames import (
    DEFAULT_EXTRINSICS,
    SUMO_METADATA_MAGIC,
    SUMO_METADATA_MAGIC_V2,
    SUMO_METADATA_MAGIC_V3,
    decode_sumo_metadata_packet,
    radar_detection_to_world,
)
from perception.radar_tracker import (
    TRACK_GATE_METRES,
    TRACK_HISTORY_INTERVAL,
    TRACK_HISTORY_LENGTH,
    TRACK_MAX_AGE_SECONDS,
    WorldRadarTracker,
)
from perception.surround_radar import (
    P8_RADAR_MAGIC,
    SurroundSensorHealth,
    decode_p8_radar_packet,
)
from safety.geometry import VEHICLE_CLASS_DIMENSIONS
from vehicle.state import VehicleState
from visualization.frame_schema import build_shadow_frame, format_track_viz_entry

CHECKPOINT_V3_PATH = PROJECT_ROOT / "checkpoints" / "roadwise_v3_highway.pth"

try:
    from prediction.predictor_v3 import load_v3_model, predict_with_v3_model_batch
except Exception:
    load_v3_model = None
    predict_with_v3_model_batch = None


def _run_p8_controller() -> None:
    if Driver is None:
        raise RuntimeError("Webots 'vehicle.Driver' module is not available.")

    tag = os.environ.get("ROADWISE_P8_TAG", "p8_run")
    cruise_kmh = float(os.environ.get("ROADWISE_P8_CRUISE_KMH", "46.8"))  # 13.0 m/s
    max_duration_s = float(os.environ.get("ROADWISE_P8_DURATION_S", "28.0"))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = PROJECT_ROOT / "experiments" / f"p8_{tag}_{stamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    driver = Driver()
    time_step = int(driver.getBasicTimeStep())

    gps = driver.getDevice("gps")
    gps.enable(time_step)

    receiver = driver.getDevice("roadwise_receiver")
    if receiver is not None:
        receiver.enable(time_step)
        receiver.setChannel(-1)

    sensors = {}
    for name in ("front", "left", "right", "rear", "rear left", "rear right"):
        dev = driver.getDevice("distance sensor " + name)
        if dev is not None:
            dev.enable(time_step)
            sensors[name] = dev

    driver.setCruisingSpeed(0.0)
    driver.setBrakeIntensity(0.4)
    driver.setSteeringAngle(0.0)

    ego_len, ego_wid = VEHICLE_CLASS_DIMENSIONS["ego"]
    ego_estimator = EgoStateEstimator(initial_heading=math.pi, extrinsics=DEFAULT_EXTRINSICS)
    radar_tracker = WorldRadarTracker(
        extrinsics=DEFAULT_EXTRINSICS,
        gate_metres=TRACK_GATE_METRES,
        max_age_seconds=TRACK_MAX_AGE_SECONDS,
        history_length=TRACK_HISTORY_LENGTH,
        history_interval=TRACK_HISTORY_INTERVAL,
    )
    sumo_evaluator = SumoTrackEvaluator(extrinsics=DEFAULT_EXTRINSICS)

    ctrl = P8OvertakeController(
        cruise_speed_kmh=cruise_kmh,
        origin_lane_y=6.875,
        lane_centers=(10.6, 6.875, 3.2),
        road_bounds=(1.25, 12.50),
    )

    v3_predictor_fn = None
    if CHECKPOINT_V3_PATH.is_file() and load_v3_model is not None and predict_with_v3_model_batch is not None:
        try:
            load_v3_model(CHECKPOINT_V3_PATH, use_cache=True)
            v3_predictor_fn = lambda hs: predict_with_v3_model_batch(hs, checkpoint_path=CHECKPOINT_V3_PATH)
        except Exception:
            v3_predictor_fn = None

    csv_path = exp_dir / "p8_steps.csv"
    jsonl_path = exp_dir / "shadow_frames.jsonl"
    summary_path = exp_dir / "p8_summary.json"

    csv_fields = [
        "sim_time_s",
        "sim_step",
        "ego_x",
        "ego_y",
        "ego_vx",
        "ego_vy",
        "ego_speed_mps",
        "ego_speed_kmh",
        "ego_heading_rad",
        "fsm_state",
        "target_lane_y",
        "origin_lane_y",
        "cmd_speed_kmh",
        "cmd_brake_intensity",
        "cmd_steering_rad",
        "command_accepted",
        "validation_reason",
        "estop_active",
        "supervisor_approved",
        "supervisor_reason",
        "min_separation_m",
        "front_gap_m",
        "front_ttc_s",
        "rear_passing_gap_m",
        "rear_passing_ttc_s",
        "planning_latency_ms",
        "control_latency_ms",
        "lateral_accel_mps2",
        "lateral_jerk_mps3",
        "num_detections",
        "num_active_tracks",
        "in_road_bounds",
        "step_latency_ms",
    ]
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()
    jsonl_file = jsonl_path.open("w", encoding="utf-8")

    latest_detections: list[dict] = []
    latest_health = SurroundSensorHealth(timestamp_s=0.0, front_ok=True, rear_ok=True, left_bsm_ok=True, right_bsm_ok=True)
    latest_sumo_meta: list[dict] = []
    step_idx = 0
    last_frame_t = -1.0
    sim_t = 0.0

    print(
        f"ROADWISE P8 OVERTAKE CONTROLLER START | tag={tag} | cruise={cruise_kmh:.1f} km/h | log={exp_dir}",
        flush=True,
    )

    try:
        while driver.step() != -1:
            t0 = time.perf_counter()
            step_idx += 1
            sim_t += time_step / 1000.0
            if sim_t > max_duration_s:
                break

            gps_values = gps.getValues()
            ego_state = ego_estimator.update(
                gps_values=gps_values,
                timestamp=sim_t,
                speed_kmh=driver.getCurrentSpeed(),
            )
            if ego_state is None:
                driver.setCruisingSpeed(0.0)
                driver.setBrakeIntensity(0.5)
                driver.setSteeringAngle(0.0)
                continue

            ego_state = VehicleState(
                vehicle_id="EGO",
                x=ego_state.x,
                y=ego_state.y,
                vx=ego_state.vx,
                vy=ego_state.vy,
                heading=ego_state.heading,
                length=ego_len,
                width=ego_wid,
                vehicle_class="ego",
            )

            while receiver is not None and receiver.getQueueLength() > 0:
                data = receiver.getBytes()
                if len(data) >= 8 and data[:4] in (SUMO_METADATA_MAGIC, SUMO_METADATA_MAGIC_V2, SUMO_METADATA_MAGIC_V3):
                    meta = decode_sumo_metadata_packet(data)
                    if meta is not None:
                        latest_sumo_meta = meta
                elif len(data) >= 12 and data[:4] == P8_RADAR_MAGIC:
                    try:
                        dets, health = decode_p8_radar_packet(data, timestamp_s=sim_t)
                        latest_detections = dets
                        latest_health = health
                    except ValueError:
                        pass
                receiver.nextPacket()

            # Read physical proximity sensors into SurroundSensorHealth (without mutating freshness clock unless radar fresh)
            front_clr = float(sensors["front"].getValue()) if "front" in sensors else None
            latest_health.side_dist_left_m = float(sensors["left"].getValue()) if "left" in sensors else None
            latest_health.side_dist_right_m = float(sensors["right"].getValue()) if "right" in sensors else None
            latest_health.rear_dist_m = float(sensors["rear"].getValue()) if "rear" in sensors else None
            if sim_t <= 0.25 and not latest_health.is_fresh(sim_t):
                latest_health.timestamp_s = sim_t  # brief Webots step-0 startup grace before first bridge packet

            active_tracks = radar_tracker.update(latest_detections, ego_state, sim_t)
            # Attach SUMO metadata STRICTLY AFTER tracker update for offline evaluation ONLY
            radar_tracker.attach_sumo_metadata(latest_sumo_meta)
            sumo_evaluator.step(sim_t, ego_state, active_tracks, latest_sumo_meta, latest_detections)

            out: P8ActuatorOutput = ctrl.step(
                now_s=sim_t,
                ego_state=ego_state,
                active_tracks=active_tracks,
                sensor_health=latest_health,
                v3_predictor_fn=v3_predictor_fn,
                front_clearance_m=front_clr,
            )

            driver.setCruisingSpeed(float(out.cruising_speed_kmh))
            driver.setBrakeIntensity(float(out.brake_intensity))
            driver.setSteeringAngle(float(out.steering_angle_rad))

            lat_ms = (time.perf_counter() - t0) * 1000.0
            in_bounds = 1.25 <= ego_state.y <= 12.50

            csv_writer.writerow({
                "sim_time_s": round(sim_t, 3),
                "sim_step": step_idx,
                "ego_x": round(ego_state.x, 4),
                "ego_y": round(ego_state.y, 4),
                "ego_vx": round(ego_state.vx, 4),
                "ego_vy": round(ego_state.vy, 4),
                "ego_speed_mps": round(ego_state.speed, 4),
                "ego_speed_kmh": round(ego_state.speed * 3.6, 3),
                "ego_heading_rad": round(ego_state.heading, 5),
                "fsm_state": out.fsm_state,
                "target_lane_y": round(out.target_lane_y, 3),
                "origin_lane_y": round(out.origin_lane_y, 3),
                "cmd_speed_kmh": round(out.cruising_speed_kmh, 3),
                "cmd_brake_intensity": round(out.brake_intensity, 3),
                "cmd_steering_rad": round(out.steering_angle_rad, 4),
                "command_accepted": bool(out.command_accepted),
                "validation_reason": out.validation_reason,
                "estop_active": bool(out.estop_active),
                "supervisor_approved": bool(out.supervisor_approved),
                "supervisor_reason": out.supervisor_reason,
                "min_separation_m": round(out.min_separation_m, 3) if math.isfinite(out.min_separation_m) else "",
                "front_gap_m": round(out.front_gap_m, 3) if math.isfinite(out.front_gap_m) else "",
                "front_ttc_s": round(out.front_ttc_s, 3) if math.isfinite(out.front_ttc_s) else "",
                "rear_passing_gap_m": round(out.rear_passing_gap_m, 3) if math.isfinite(out.rear_passing_gap_m) else "",
                "rear_passing_ttc_s": round(out.rear_passing_ttc_s, 3) if math.isfinite(out.rear_passing_ttc_s) else "",
                "planning_latency_ms": round(out.planning_latency_ms, 3),
                "control_latency_ms": round(out.control_latency_ms, 3),
                "lateral_accel_mps2": round(out.lateral_accel_mps2, 3),
                "lateral_jerk_mps3": round(out.lateral_jerk_mps3, 3),
                "num_detections": len(latest_detections),
                "num_active_tracks": len(active_tracks),
                "in_road_bounds": in_bounds,
                "step_latency_ms": round(lat_ms, 3),
            })

            # Log 10 Hz roadwise.shadow_frame.v1 + SUMO GT for independent evaluation
            if sim_t - last_frame_t >= 0.099:
                last_frame_t = sim_t
                dets_world = []
                for d in latest_detections:
                    wx, wy, _, _ = radar_detection_to_world(
                        d["distance"], d["azimuth"],
                        ego_state.x, ego_state.y, ego_state.heading,
                        d.get("extrinsics", DEFAULT_EXTRINSICS),
                    )
                    dets_world.append({
                        "x_world": round(wx, 3),
                        "y_world": round(wy, 3),
                        "distance": round(float(d["distance"]), 3),
                        "azimuth": round(float(d["azimuth"]), 4),
                        "radial_speed": round(float(d["radial_speed"]), 3),
                        "received_power": round(float(d["received_power"]), 2),
                    })
                viz_tracks = [
                    format_track_viz_entry(
                        tr,
                        tr.to_vehicle_state(default_heading=math.pi),
                        None,
                        [[round(tr.x + tr.vx * (0.2 * k), 2), round(tr.y + tr.vy * (0.2 * k), 2)] for k in range(1, 16)],
                        None,
                        {},
                    )
                    for tr in active_tracks
                ]
                frame = build_shadow_frame(
                    sim_time_s=sim_t,
                    sim_step=step_idx,
                    ego_state=ego_state,
                    road_bounds=(1.25, 12.50),
                    radar_detections_world=dets_world,
                    sumo_ground_truth=latest_sumo_meta,
                    track_entries=viz_tracks,
                    proposed_action=out.fsm_state,
                    action_results={},
                    approved_action=out.fsm_state if out.supervisor_approved else "SUP_REJECT",
                    intervention=not bool(out.supervisor_approved),
                    status="P8_OVERTAKE" if out.supervisor_approved else out.supervisor_reason,
                    pipeline_counts={
                        "detections": len(latest_detections),
                        "active_tracks": len(active_tracks),
                        "predicted_tracks": sum(1 for t in active_tracks if t.is_mature),
                    },
                    latency_ms={"total": out.control_latency_ms, "prediction": out.planning_latency_ms},
                )
                frame["p8"] = {
                    "fsm_state": out.fsm_state,
                    "target_lane_y": round(out.target_lane_y, 3),
                    "origin_lane_y": round(out.origin_lane_y, 3),
                    "supervisor_approved": bool(out.supervisor_approved),
                    "supervisor_reason": out.supervisor_reason,
                }
                jsonl_file.write(json.dumps(frame) + "\n")

            if step_idx % 20 == 0:
                csv_file.flush()
                jsonl_file.flush()
    finally:
        csv_file.close()
        jsonl_file.close()
        sumo_res = sumo_evaluator.summary()
        summary = {
            "tag": tag,
            "cruise_speed_kmh": cruise_kmh,
            "exp_dir": str(exp_dir),
            "sim_end_s": round(sim_t, 3),
            "total_steps": step_idx,
            "overtake_attempts": int(ctrl.fsm.overtake_attempts),
            "overtake_successes": int(ctrl.fsm.overtake_successes),
            "abort_count": int(ctrl.fsm.abort_count),
            "supervisor_rejections": int(ctrl.supervisor.rejections),
            "supervisor_aborts": int(ctrl.supervisor.abort_interventions),
            "sumo_track_eval": sumo_res,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"ROADWISE P8 OVERTAKE COMPLETE | {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    _run_p8_controller()
