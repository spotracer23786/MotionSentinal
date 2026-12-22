"""P7 Stage B Dedicated Controlled Closed-Loop Controller (Empty Highway).

This controller is intentionally SEPARATE from `roadwise_controller.py` (which remains
shadow-only and preserves baseline actuator rules).

Command chain per step:
  Perception (GPS + Radar + Side/Front Distance Sensors)
  -> Tracking (WorldRadarTracker)
  -> Prediction (GRU v3 + Conformal Calibration)
  -> Risk Assessment (Integrated Risk)
  -> Trajectory Planning (Risk-Aware Planner)
  -> Independent Safety Supervisor
  -> Command Validation & Physical Limits (CommandSafetyLimiter)
  -> Independent Emergency-Stop Watchdog
  -> Webots Driver Actuators (setCruisingSpeed, setBrakeIntensity, setSteeringAngle).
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
import traceback
from typing import Optional

try:
    from vehicle import Driver
except ImportError:
    Driver = None

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _bridge_webots_and_roadwise_vehicle_package() -> None:
    """Resolve `vehicle.state` from ROADWISE when Webots provides `vehicle.Driver`."""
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

from control.closed_loop import ActuatorOutput, ClosedLoopSafetyController
from control.safety_interfaces import ControlCommand, SideSensorEvidence
from perception.ego_estimator import EgoStateEstimator
from perception.frames import DEFAULT_EXTRINSICS, decode_radar_packet
from perception.radar_tracker import (
    TRACK_GATE_METRES,
    TRACK_HISTORY_INTERVAL,
    TRACK_HISTORY_LENGTH,
    TRACK_MAX_AGE_SECONDS,
    WorldRadarTracker,
)
from vehicle.state import VehicleState
from visualization.frame_schema import build_shadow_frame

MIN_EXTERNAL_RADAR_RANGE_METRES = 1.5
CHECKPOINT_V3_PATH = PROJECT_ROOT / "checkpoints" / "roadwise_v3_highway.pth"

try:
    from prediction.adaptive_inference import (
        load_v3_model,
        predict_with_v3_model_batch,
    )
except Exception:
    load_v3_model = None
    predict_with_v3_model_batch = None


def _run_stage_b_controller() -> None:
    if Driver is None:
        raise RuntimeError("Webots 'vehicle.Driver' module is not available.")

    target_kmh = float(os.environ.get("ROADWISE_P7B_TARGET_KMH", "5.0"))
    tag = os.environ.get("ROADWISE_P7B_TAG", f"{int(round(target_kmh))}kmh")
    max_duration_s = float(os.environ.get("ROADWISE_P7B_DURATION_S", "24.2"))
    test_profile = os.environ.get("ROADWISE_P7B_TEST_PROFILE", "1") == "1"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = PROJECT_ROOT / "experiments" / f"p7b_{tag}_{stamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_debug = exp_dir / "controller_debug.log"
    try:
        _run_stage_b_inner(exp_dir, target_kmh, tag, max_duration_s, test_profile, log_debug)
    except Exception:
        log_debug.write_text(traceback.format_exc(), encoding="utf-8")
        raise


def _run_stage_b_inner(
    exp_dir: Path,
    target_kmh: float,
    tag: str,
    max_duration_s: float,
    test_profile: bool,
    log_debug: Path,
) -> None:
    log_debug.write_text("stage: init driver\n", encoding="utf-8")

    driver = Driver()
    time_step = int(driver.getBasicTimeStep())

    gps = driver.getDevice("gps")
    gps.enable(time_step)

    receiver = driver.getDevice("roadwise_receiver")
    if receiver is not None:
        receiver.enable(time_step)
        receiver.setChannel(-1)

    sensor_names = [
        "front",
        "front right 0",
        "front right 1",
        "front right 2",
        "front left 0",
        "front left 1",
        "front left 2",
        "rear",
        "rear left",
        "rear right",
        "left",
        "right",
    ]
    sensors = {}
    for name in sensor_names:
        dev = driver.getDevice("distance sensor " + name)
        if dev is not None:
            dev.enable(time_step)
            sensors[name] = dev

    driver.setCruisingSpeed(0.0)
    driver.setBrakeIntensity(0.6)
    driver.setSteeringAngle(0.0)

    ego_estimator = EgoStateEstimator(
        initial_heading=math.pi,
        extrinsics=DEFAULT_EXTRINSICS,
    )
    radar_tracker = WorldRadarTracker(
        extrinsics=DEFAULT_EXTRINSICS,
        gate_metres=TRACK_GATE_METRES,
        max_age_seconds=TRACK_MAX_AGE_SECONDS,
        history_length=TRACK_HISTORY_LENGTH,
        history_interval=TRACK_HISTORY_INTERVAL,
    )
    closed_loop = ClosedLoopSafetyController(
        target_speed_kmh=0.0,
        target_lane_y=6.875,
        road_bounds=(1.25, 12.5),
    )

    v3_predictor_fn = None
    if (
        CHECKPOINT_V3_PATH.is_file()
        and load_v3_model is not None
        and predict_with_v3_model_batch is not None
    ):
        try:
            load_v3_model(CHECKPOINT_V3_PATH, use_cache=True)
            v3_predictor_fn = lambda hs: predict_with_v3_model_batch(
                hs, checkpoint_path=CHECKPOINT_V3_PATH
            )
        except Exception:
            v3_predictor_fn = None

    csv_path = exp_dir / "closed_loop_steps.csv"
    jsonl_path = exp_dir / "shadow_frames.jsonl"
    summary_path = exp_dir / "stage_b_run_summary.json"

    csv_fields = [
        "sim_time_s",
        "sim_step",
        "phase",
        "target_speed_kmh",
        "ego_x",
        "ego_y",
        "ego_vx",
        "ego_vy",
        "ego_speed_mps",
        "ego_speed_kmh",
        "ego_heading_rad",
        "cmd_speed_kmh",
        "cmd_accel_mps2",
        "cmd_brake_intensity",
        "cmd_steering_rad",
        "command_accepted",
        "validation_reason",
        "estop_active",
        "estop_reason",
        "proposed_action",
        "approved_action",
        "supervisor_rejected",
        "prediction_source",
        "min_separation_m",
        "front_clearance_m",
        "in_road_bounds",
        "step_latency_ms",
    ]

    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()
    jsonl_file = jsonl_path.open("w", encoding="utf-8")

    step_idx = 0
    last_frame_log_t = -1.0
    recovered_after_wd = False
    latest_detections: list[dict] = []

    print(
        f"ROADWISE P7 STAGE B CLOSED-LOOP START | target={target_kmh:.1f} km/h | "
        f"log={exp_dir}",
        flush=True,
    )

    try:
        while driver.step() != -1:
            t0 = time.perf_counter()
            step_idx += 1
            sim_t = float(driver.getTime())
            if sim_t > max_duration_s:
                break

            gps_values = gps.getValues()
            ego_state = ego_estimator.update(
                gps_values=gps_values,
                timestamp=sim_t,
                speed_kmh=driver.getCurrentSpeed(),
            )
            if ego_state is not None:
                ego_state = VehicleState(
                    vehicle_id=0,
                    x=ego_state.x,
                    y=ego_state.y,
                    vx=ego_state.vx,
                    vy=ego_state.vy,
                    heading=ego_state.heading,
                    length=4.93,
                    width=1.86,
                    vehicle_class="ego",
                )

            while receiver.getQueueLength() > 0:
                data = receiver.getBytes()
                dets = decode_radar_packet(data)
                if dets is not None:
                    latest_detections = dets
                receiver.nextPacket()

            ext_dets = [d for d in latest_detections if d["distance"] > MIN_EXTERNAL_RADAR_RANGE_METRES]
            if ego_state is not None:
                active_tracks = radar_tracker.update(ext_dets, ego_state, sim_t)
            else:
                active_tracks = []
                # Safe warmup hold during step-0 before first finite GPS reading
                driver.setCruisingSpeed(0.0)
                driver.setBrakeIntensity(0.8)
                driver.setSteeringAngle(0.0)
                continue

            front_clr = float(sensors["front"].getValue()) if "front" in sensors else None
            side_ev = SideSensorEvidence(
                timestamp_s=sim_t,
                left_clear_m=float(sensors["left"].getValue()) if "left" in sensors else None,
                right_clear_m=float(sensors["right"].getValue()) if "right" in sensors else None,
                rear_left_clear_m=float(sensors["rear left"].getValue()) if "rear left" in sensors else None,
                rear_right_clear_m=float(sensors["rear right"].getValue()) if "rear right" in sensors else None,
            )

            # Determine scripted Stage B test phase & fault-injection schedule
            phase = "cruise"
            req_kmh = target_kmh
            sensors_fresh = True
            injected_cmd: Optional[ControlCommand] = None
            trigger_estop = False
            skip_hb = False

            if test_profile:
                if sim_t < 1.50:
                    phase = "startup_rest"
                    req_kmh = 0.0
                elif sim_t < 9.50:
                    phase = "accel_and_cruise_1"
                    req_kmh = target_kmh
                elif sim_t < 13.00:
                    phase = "controlled_decel"
                    req_kmh = 0.0
                elif sim_t < 14.70:
                    req_kmh = 0.0
                    if 13.15 <= sim_t < 13.25:
                        phase = "fault_invalid_nan_cmd"
                        injected_cmd = ControlCommand(
                            target_speed_mps=1.5,
                            longitudinal_accel_mps2=0.5,
                            steering_angle_rad=float("nan"),
                            timestamp_s=sim_t,
                            validity_duration_s=0.25,
                            action_name="maintain",
                        )
                    elif 13.40 <= sim_t < 13.50:
                        phase = "fault_stale_cmd"
                        injected_cmd = ControlCommand(
                            target_speed_mps=1.5,
                            longitudinal_accel_mps2=0.5,
                            steering_angle_rad=0.0,
                            timestamp_s=sim_t - 1.0,
                            validity_duration_s=0.25,
                            action_name="maintain",
                        )
                    elif 13.60 <= sim_t < 13.95:
                        phase = "fault_sensor_timeout"
                        sensors_fresh = False
                    elif 13.95 <= sim_t < 14.05:
                        phase = "recover_after_sensor"
                        closed_loop.watchdog.recover(sim_t, ego_state, sensor_fresh=True)
                    elif 14.05 <= sim_t < 14.45:
                        phase = "fault_watchdog_timeout"
                        skip_hb = True
                    elif sim_t >= 14.50 and not recovered_after_wd:
                        phase = "recover_safe_restart"
                        recovered_after_wd = closed_loop.watchdog.recover(
                            sim_t, ego_state, sensor_fresh=True
                        )
                    else:
                        phase = "standstill_hold"
                elif sim_t < 20.00:
                    phase = "safe_restart_cruise_2"
                    if not recovered_after_wd:
                        recovered_after_wd = closed_loop.watchdog.recover(
                            sim_t, ego_state, sensor_fresh=True
                        )
                    req_kmh = target_kmh
                else:
                    phase = "live_estop_and_hold"
                    req_kmh = 0.0
                    trigger_estop = True

            closed_loop.set_target_speed_kmh(req_kmh)

            out: ActuatorOutput = closed_loop.step(
                now_s=sim_t,
                ego_state=ego_state,
                active_tracks=active_tracks,
                v3_batch_predictor_fn=v3_predictor_fn,
                side_sensor_evidence=side_ev,
                front_clearance_m=front_clr,
                sensors_fresh=sensors_fresh,
                injected_command=injected_cmd,
                trigger_estop=trigger_estop,
                skip_planner_hb=skip_hb,
            )

            # Actuate Webots LincolnMKZ Driver EXCLUSIVELY via Stage B validated output
            driver.setCruisingSpeed(float(out.cruising_speed_kmh))
            driver.setBrakeIntensity(float(out.brake_intensity))
            driver.setSteeringAngle(float(out.steering_angle_rad))

            in_bounds = 1.25 <= ego_state.y <= 12.5
            lat_ms = (time.perf_counter() - t0) * 1000.0

            csv_writer.writerow({
                "sim_time_s": round(sim_t, 3),
                "sim_step": step_idx,
                "phase": phase,
                "target_speed_kmh": round(req_kmh, 3),
                "ego_x": round(ego_state.x, 4),
                "ego_y": round(ego_state.y, 4),
                "ego_vx": round(ego_state.vx, 4),
                "ego_vy": round(ego_state.vy, 4),
                "ego_speed_mps": round(ego_state.speed, 4),
                "ego_speed_kmh": round(ego_state.speed * 3.6, 4),
                "ego_heading_rad": round(ego_state.heading, 5),
                "cmd_speed_kmh": round(out.cruising_speed_kmh, 4),
                "cmd_accel_mps2": round(out.validated_command.longitudinal_accel_mps2, 4),
                "cmd_brake_intensity": round(out.brake_intensity, 4),
                "cmd_steering_rad": round(out.steering_angle_rad, 5),
                "command_accepted": bool(out.command_accepted),
                "validation_reason": out.validation_reason,
                "estop_active": bool(out.estop_active),
                "estop_reason": out.estop_reason,
                "proposed_action": out.proposed_action,
                "approved_action": out.approved_action,
                "supervisor_rejected": bool(out.supervisor_rejected),
                "prediction_source": out.prediction_source,
                "min_separation_m": round(out.min_separation_m, 3) if math.isfinite(out.min_separation_m) else "",
                "front_clearance_m": round(front_clr, 3) if front_clr is not None and math.isfinite(front_clr) else "",
                "in_road_bounds": bool(in_bounds),
                "step_latency_ms": round(lat_ms, 3),
            })
            if step_idx % 20 == 0:
                csv_file.flush()

            if sim_t - last_frame_log_t >= 0.1 - 1e-6:
                last_frame_log_t = sim_t
                frame = build_shadow_frame(
                    sim_time_s=sim_t,
                    sim_step=step_idx,
                    ego_state=ego_state,
                    road_bounds=(1.25, 12.5),
                    radar_detections_world=[],
                    sumo_ground_truth=[],
                    track_entries=[],
                    proposed_action=out.proposed_action,
                    action_results={},
                    approved_action=out.approved_action,
                    intervention=out.supervisor_rejected,
                    status="ESTOP" if out.estop_active else "NORMAL",
                    pipeline_counts={
                        "detections": len(ext_dets),
                        "active_tracks": len(active_tracks),
                        "valid_traffic": 0,
                        "predicted_tracks": 0,
                        "immature_tracks": 0,
                        "invalid_tracks": 0,
                        "rejected_tracks": 0,
                    },
                    latency_ms={
                        "total": lat_ms,
                        "prediction": 0.0,
                        "risk_and_planning": lat_ms,
                    },
                )
                frame["closed_loop"] = {
                    "phase": phase,
                    "target_speed_kmh": round(req_kmh, 3),
                    "cmd_speed_kmh": round(out.cruising_speed_kmh, 3),
                    "cmd_brake_intensity": round(out.brake_intensity, 3),
                    "cmd_steering_rad": round(out.steering_angle_rad, 4),
                    "estop_active": bool(out.estop_active),
                    "estop_reason": out.estop_reason,
                    "command_accepted": bool(out.command_accepted),
                    "validation_reason": out.validation_reason,
                }
                jsonl_file.write(json.dumps(frame, separators=(",", ":")) + "\n")
    finally:
        csv_file.close()
        jsonl_file.close()
        summary = {
            "target_speed_kmh": target_kmh,
            "tag": tag,
            "exp_dir": str(exp_dir),
            "total_steps": step_idx,
            "supervisor_rejections": closed_loop.supervisor_rejections,
            "command_rejections": closed_loop.command_rejections,
            "estop_triggers": closed_loop.estop_triggers,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"ROADWISE P7 STAGE B COMPLETE | {summary}", flush=True)


if __name__ == "__main__":
    _run_stage_b_controller()
