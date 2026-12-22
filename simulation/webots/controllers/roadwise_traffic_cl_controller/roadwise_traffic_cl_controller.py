"""P7 Stages C-E Closed-Loop Traffic Webots Controller.

Separate from `roadwise_controller.py` (shadow-only) and `roadwise_closed_loop_controller.py` (Stage B).
Uses radar observations ONLY (channel 0) for operational ego control; receives `RWM3` (channel 1)
strictly into `SumoTrackEvaluator` + `shadow_frames.jsonl` for offline evaluation.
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

from control.safety_interfaces import SideSensorEvidence
from control.traffic_closed_loop import ClosedLoopTrafficController, TrafficActuatorOutput
from perception.ego_estimator import EgoStateEstimator
from perception.eval_attribution import SumoTrackEvaluator
from perception.frames import (
    DEFAULT_EXTRINSICS,
    SUMO_METADATA_MAGIC,
    SUMO_METADATA_MAGIC_V2,
    SUMO_METADATA_MAGIC_V3,
    decode_radar_packet,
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
from safety.geometry import VEHICLE_CLASS_DIMENSIONS, obb_distance
from vehicle.state import VehicleState
from visualization.frame_schema import build_shadow_frame, format_track_viz_entry

MIN_EXTERNAL_RADAR_RANGE_METRES = 1.5
CHECKPOINT_V3_PATH = PROJECT_ROOT / "checkpoints" / "roadwise_v3_highway.pth"

try:
    from prediction.predictor_v3 import load_v3_model, predict_with_v3_model_batch
except Exception:
    load_v3_model = None
    predict_with_v3_model_batch = None


def _run_traffic_cl_controller() -> None:
    if Driver is None:
        raise RuntimeError("Webots 'vehicle.Driver' module is not available.")

    tag = os.environ.get("ROADWISE_P7_TRAFFIC_TAG", "stage_c")
    cruise_kmh = float(os.environ.get("ROADWISE_P7_CRUISE_KMH", "36.0"))
    max_duration_s = float(os.environ.get("ROADWISE_P7_DURATION_S", "25.5"))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = PROJECT_ROOT / "experiments" / f"p7t_{tag}_{stamp}"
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
    for name in (
        "front",
        "front right 0",
        "front left 0",
        "rear left",
        "rear right",
        "left",
        "right",
    ):
        dev = driver.getDevice("distance sensor " + name)
        if dev is not None:
            dev.enable(time_step)
            sensors[name] = dev

    driver.setCruisingSpeed(0.0)
    driver.setBrakeIntensity(0.5)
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

    ctrl = ClosedLoopTrafficController(
        cruise_speed_kmh=cruise_kmh,
        target_lane_y=6.875,
        road_bounds=(1.25, 12.5),
        allow_lane_changes=False,
    )

    v3_predictor_fn = None
    if CHECKPOINT_V3_PATH.is_file() and load_v3_model is not None and predict_with_v3_model_batch is not None:
        try:
            load_v3_model(CHECKPOINT_V3_PATH, use_cache=True)
            v3_predictor_fn = lambda hs: predict_with_v3_model_batch(hs, checkpoint_path=CHECKPOINT_V3_PATH)
        except Exception:
            v3_predictor_fn = None

    csv_path = exp_dir / "traffic_cl_steps.csv"
    jsonl_path = exp_dir / "shadow_frames.jsonl"
    delayed_path = exp_dir / "delayed_eval.csv"
    summary_path = exp_dir / "traffic_cl_summary.json"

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
        "target_speed_kmh",
        "cmd_speed_kmh",
        "cmd_brake_intensity",
        "cmd_steering_rad",
        "command_accepted",
        "validation_reason",
        "estop_active",
        "estop_reason",
        "proposed_action",
        "approved_action",
        "supervisor_rejected",
        "blind_zone_vetoed",
        "prediction_source",
        "lead_track_id",
        "following_distance_m",
        "lead_speed_mps",
        "relative_speed_mps",
        "ttc_s",
        "predicted_min_gap_m",
        "cut_in_detected",
        "expected_risk",
        "worst_case_risk",
        "min_separation_m",
        "min_pred_horizon_clearance_m",
        "front_clearance_m",
        "num_detections",
        "num_active_tracks",
        "in_road_bounds",
        "step_latency_ms",
        "decision_latency_ms",
    ]
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()
    jsonl_file = jsonl_path.open("w", encoding="utf-8")

    delayed_fields = [
        "sim_time_s",
        "track_id",
        "vehicle_class",
        "behavior",
        "coasting",
        "reacquired",
        "matched_steps",
        "cv_ade_m",
        "cv_fde_m",
        "gru_v3_ade_m",
        "gru_v3_fde_m",
        "cv_06s_m",
        "cv_10s_m",
        "cv_20s_m",
        "gru_v3_06s_m",
        "gru_v3_10s_m",
        "gru_v3_20s_m",
        "horizon_s",
    ]
    delayed_file = delayed_path.open("w", newline="", encoding="utf-8")
    delayed_writer = csv.DictWriter(delayed_file, fieldnames=delayed_fields)
    delayed_writer.writeheader()

    latest_detections: list[dict] = []
    latest_sumo_meta: list[dict] = []
    pending_forecasts: list[dict] = []
    gt_history_by_time: dict[float, dict[str, tuple[float, float]]] = {}
    step_idx = 0
    last_frame_t = -1.0
    sim_t = 0.0

    print(
        f"ROADWISE P7 TRAFFIC CLOSED-LOOP START | tag={tag} | cruise={cruise_kmh:.1f} km/h | log={exp_dir}",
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
                driver.setBrakeIntensity(0.6)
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
                else:
                    dets = decode_radar_packet(data)
                    if dets is not None:
                        latest_detections = dets
                receiver.nextPacket()

            ext_dets = [d for d in latest_detections if d["distance"] > MIN_EXTERNAL_RADAR_RANGE_METRES]
            active_tracks = radar_tracker.update(ext_dets, ego_state, sim_t)
            # Attach SUMO metadata STRICTLY AFTER tracker update for offline evaluation logging only;
            # ClosedLoopTrafficController ignores track.vehicle_class/length/eval_sumo_id.
            radar_tracker.attach_sumo_metadata(latest_sumo_meta)
            sumo_eval = sumo_evaluator.step(sim_t, ego_state, active_tracks, latest_sumo_meta, ext_dets)

            front_clr = float(sensors["front"].getValue()) if "front" in sensors else None
            side_ev = SideSensorEvidence(
                timestamp_s=sim_t,
                left_clear_m=float(sensors["left"].getValue()) if "left" in sensors else None,
                right_clear_m=float(sensors["right"].getValue()) if "right" in sensors else None,
                rear_left_clear_m=float(sensors["rear left"].getValue()) if "rear left" in sensors else None,
                rear_right_clear_m=float(sensors["rear right"].getValue()) if "rear right" in sensors else None,
            )

            out: TrafficActuatorOutput = ctrl.step(
                now_s=sim_t,
                ego_state=ego_state,
                active_tracks=active_tracks,
                v3_batch_predictor_fn=v3_predictor_fn,
                side_sensor_evidence=side_ev,
                front_clearance_m=front_clr,
                sensors_fresh=True,
            )

            driver.setCruisingSpeed(float(out.cruising_speed_kmh))
            driver.setBrakeIntensity(float(out.brake_intensity))
            driver.setSteeringAngle(float(out.steering_angle_rad))

            lat_ms = (time.perf_counter() - t0) * 1000.0
            in_bounds = 1.25 <= ego_state.y <= 12.5
            fl = out.following

            csv_writer.writerow({
                "sim_time_s": round(sim_t, 3),
                "sim_step": step_idx,
                "ego_x": round(ego_state.x, 4),
                "ego_y": round(ego_state.y, 4),
                "ego_vx": round(ego_state.vx, 4),
                "ego_vy": round(ego_state.vy, 4),
                "ego_speed_mps": round(ego_state.speed, 4),
                "ego_speed_kmh": round(ego_state.speed * 3.6, 4),
                "ego_heading_rad": round(ego_state.heading, 5),
                "target_speed_kmh": round(cruise_kmh, 2),
                "cmd_speed_kmh": round(out.cruising_speed_kmh, 3),
                "cmd_brake_intensity": round(out.brake_intensity, 4),
                "cmd_steering_rad": round(out.steering_angle_rad, 5),
                "command_accepted": bool(out.command_accepted),
                "validation_reason": out.validation_reason,
                "estop_active": bool(out.estop_active),
                "estop_reason": out.estop_reason,
                "proposed_action": out.proposed_action,
                "approved_action": out.approved_action,
                "supervisor_rejected": bool(out.supervisor_rejected),
                "blind_zone_vetoed": bool(out.blind_zone_vetoed),
                "prediction_source": out.prediction_source,
                "lead_track_id": "" if fl.lead_track_id is None else fl.lead_track_id,
                "following_distance_m": "" if fl.following_distance_m is None else fl.following_distance_m,
                "lead_speed_mps": "" if fl.lead_speed_mps is None else fl.lead_speed_mps,
                "relative_speed_mps": "" if fl.relative_speed_mps is None else fl.relative_speed_mps,
                "ttc_s": "" if fl.ttc_s is None else fl.ttc_s,
                "predicted_min_gap_m": "" if fl.predicted_min_gap_m is None else fl.predicted_min_gap_m,
                "cut_in_detected": bool(fl.cut_in_detected),
                "expected_risk": round(out.expected_risk, 4),
                "worst_case_risk": round(out.worst_case_risk, 4),
                "min_separation_m": round(out.min_separation_m, 3) if math.isfinite(out.min_separation_m) else "",
                "min_pred_horizon_clearance_m": (
                    round(out.min_pred_horizon_clearance_m, 3)
                    if math.isfinite(out.min_pred_horizon_clearance_m)
                    else ""
                ),
                "front_clearance_m": round(front_clr, 3) if front_clr is not None and math.isfinite(front_clr) else "",
                "num_detections": len(ext_dets),
                "num_active_tracks": len(active_tracks),
                "in_road_bounds": bool(in_bounds),
                "step_latency_ms": round(lat_ms, 3),
                "decision_latency_ms": round(out.decision_latency_ms, 3),
            })

            if step_idx % 20 == 0:
                csv_file.flush()

            # Record 10 Hz shadow_frame.v1 + evaluate delayed forecast error cleanly
            if sim_t - last_frame_t >= 0.1 - 1e-6:
                last_frame_t = sim_t
                dets_world = []
                for det in ext_dets:
                    try:
                        wx, wy, _, _ = radar_detection_to_world(
                            float(det["distance"]), float(det["azimuth"]),
                            ego_state.x, ego_state.y, ego_state.heading,
                        )
                        dets_world.append({
                            "distance": round(float(det["distance"]), 3),
                            "azimuth": round(float(det["azimuth"]), 4),
                            "radial_speed": round(float(det["radial_speed"]), 3),
                            "x_world": round(wx, 3),
                            "y_world": round(wy, 3),
                        })
                    except Exception:
                        continue

                fc_map = {str(fc.vehicle_state.vehicle_id): fc for fc in ctrl._cached_forecasts}
                risk_map = dict(ctrl._cached_risk_by_id)
                viz_tracks = []
                gt_by_id = {
                    str(g.get("sumo_id")): (float(g["x"]), float(g["y"]))
                    for g in latest_sumo_meta
                    if g.get("sumo_id")
                    and math.isfinite(float(g.get("x", float("nan"))))
                    and math.isfinite(float(g.get("y", float("nan"))))
                }
                ts_key = round(sim_t, 1)
                if gt_by_id:
                    gt_history_by_time[ts_key] = gt_by_id
                    for old_k in [k for k in gt_history_by_time if k < sim_t - 4.2]:
                        gt_history_by_time.pop(old_k, None)

                # Evaluate mature 3.0s forecasts across all 15 steps (0.2s..3.0s) using recorded GT
                keep_pending = []
                for pf in pending_forecasts:
                    if sim_t >= pf["target_t"] - 0.05:
                        cv_errs: list[float] = []
                        v3_errs: list[float] = []
                        cv_by_idx: dict[int, float] = {}
                        v3_by_idx: dict[int, float] = {}
                        sid_pf = pf["sumo_id"]
                        t0_pf = float(pf["t0"])
                        for k in range(15):
                            tk = round(t0_pf + 0.2 * (k + 1), 1)
                            obs_xy = (gt_history_by_time.get(tk) or {}).get(sid_pf)
                            if obs_xy is None:
                                continue
                            ox, oy = obs_xy
                            ce = math.hypot(pf["cv_pts"][k][0] - ox, pf["cv_pts"][k][1] - oy)
                            cv_errs.append(ce)
                            cv_by_idx[k] = ce
                            if pf["v3_pts"] is not None and k < len(pf["v3_pts"]):
                                ve = math.hypot(pf["v3_pts"][k][0] - ox, pf["v3_pts"][k][1] - oy)
                                v3_errs.append(ve)
                                v3_by_idx[k] = ve
                        if len(cv_errs) >= 10:
                            delayed_writer.writerow({
                                "sim_time_s": round(sim_t, 2),
                                "track_id": pf["track_id"],
                                "vehicle_class": pf["cls"],
                                "behavior": pf["behavior"],
                                "coasting": pf["coasting"],
                                "reacquired": pf["reacquired"],
                                "matched_steps": len(cv_errs),
                                "cv_ade_m": round(sum(cv_errs) / len(cv_errs), 3),
                                "cv_fde_m": round(cv_by_idx[14], 3) if 14 in cv_by_idx else round(cv_errs[-1], 3),
                                "gru_v3_ade_m": round(sum(v3_errs) / len(v3_errs), 3) if len(v3_errs) >= 10 else "",
                                "gru_v3_fde_m": round(v3_by_idx[14], 3) if 14 in v3_by_idx else (round(v3_errs[-1], 3) if len(v3_errs) >= 10 else ""),
                                "cv_06s_m": round(cv_by_idx[2], 3) if 2 in cv_by_idx else "",
                                "cv_10s_m": round(cv_by_idx[4], 3) if 4 in cv_by_idx else "",
                                "cv_20s_m": round(cv_by_idx[9], 3) if 9 in cv_by_idx else "",
                                "gru_v3_06s_m": round(v3_by_idx[2], 3) if 2 in v3_by_idx else "",
                                "gru_v3_10s_m": round(v3_by_idx[4], 3) if 4 in v3_by_idx else "",
                                "gru_v3_20s_m": round(v3_by_idx[9], 3) if 9 in v3_by_idx else "",
                                "horizon_s": 3.0,
                            })
                    elif sim_t < pf["target_t"] + 0.5:
                        keep_pending.append(pf)
                pending_forecasts = keep_pending

                for tr in active_tracks[:32]:
                    tv_eval = tr.to_vehicle_state()
                    fc = fc_map.get(str(tr.track_id))
                    rr = risk_map.get(str(tr.track_id))
                    cv_pts = [(tr.x + tr.vx * 0.2 * k, tr.y + tr.vy * 0.2 * k) for k in range(1, 16)]
                    v3_pts = fc.hypotheses[0].positions if (fc and fc.prediction_source == "gru_v3_calibrated" and fc.hypotheses) else None
                    fp_now = obb_distance(
                        ego_state.x, ego_state.y, ego_state.heading, ego_len, ego_wid,
                        tv_eval.x, tv_eval.y, tv_eval.heading,
                        float(getattr(tv_eval, "length", 4.8)), float(getattr(tv_eval, "width", 1.9)),
                    )
                    rk_sum = {
                        "expected_risk": round(float(rr["risk"]["expected_risk"]), 4) if rr else 0.0,
                        "worst_case_risk": round(float(rr["risk"]["worst_case_risk"]), 4) if rr else 0.0,
                        "minimum_distance_m": round(float(rr["risk"]["minimum_distance"]), 3) if rr and math.isfinite(float(rr["risk"]["minimum_distance"])) else None,
                        "min_footprint_clearance_m": round(float(fp_now), 3) if math.isfinite(fp_now) else None,
                        "excluded_opposite": bool(rr["risk"].get("excluded_opposite_carriageway", False)) if rr else False,
                    }
                    hyps = rr.get("predictions") if rr else None
                    pred_res_stub = {"behavior": fc.behavior if fc else "stable", "lstm_weight": 0.0}
                    entry = format_track_viz_entry(
                        track=tr, tv=tv_eval, pred_res=pred_res_stub,
                        cv_world=cv_pts, multi_hypotheses=hyps, risk_summary=rk_sum,
                    )
                    if v3_pts is not None:
                        entry["trajectories"]["v3"] = [[round(p[0], 2), round(p[1], 2)] for p in v3_pts]
                        entry["trajectories"]["adaptive"] = entry["trajectories"]["v3"]
                    viz_tracks.append(entry)

                    if tr.eval_sumo_id and len(pending_forecasts) < 250:
                        pending_forecasts.append({
                            "t0": sim_t,
                            "target_t": sim_t + 3.0,
                            "sumo_id": str(tr.eval_sumo_id),
                            "track_id": int(tr.track_id),
                            "cls": str(tr.vehicle_class),
                            "behavior": fc.behavior if fc else "stable",
                            "coasting": bool(tr.coasting),
                            "reacquired": int(getattr(tr, "reacquired_count", 0)) > 0,
                            "cv_pts": cv_pts,
                            "v3_pts": [(float(p[0]), float(p[1])) for p in v3_pts[:15]] if v3_pts is not None else None,
                        })

                frame = build_shadow_frame(
                    sim_time_s=sim_t,
                    sim_step=step_idx,
                    ego_state=ego_state,
                    road_bounds=(1.25, 12.5),
                    radar_detections_world=dets_world,
                    sumo_ground_truth=latest_sumo_meta,
                    track_entries=viz_tracks,
                    proposed_action=out.proposed_action,
                    action_results=ctrl._cached_action_results,
                    approved_action=out.approved_action,
                    intervention=out.supervisor_rejected,
                    status="ESTOP" if out.estop_active else ("INTERVENTION" if out.supervisor_rejected else "CLOSED_LOOP"),
                    pipeline_counts={
                        "detections": len(ext_dets),
                        "active_tracks": len(active_tracks),
                        "valid_traffic": len(active_tracks),
                        "predicted_tracks": sum(1 for t in viz_tracks if "v3" in (t.get("trajectories") or {})),
                        "immature_tracks": sum(1 for t in viz_tracks if "v3" not in (t.get("trajectories") or {})),
                        "invalid_tracks": 0,
                        "rejected_tracks": 0,
                    },
                    latency_ms={
                        "total": lat_ms,
                        "prediction": out.decision_latency_ms,
                        "risk_and_planning": out.decision_latency_ms,
                    },
                )
                frame["closed_loop"] = {
                    "mode": "traffic_closed_loop",
                    "target_speed_kmh": round(cruise_kmh, 2),
                    "cmd_speed_kmh": round(out.cruising_speed_kmh, 2),
                    "actual_speed_kmh": round(ego_state.speed * 3.6, 2),
                    "cmd_brake_intensity": round(out.brake_intensity, 3),
                    "cmd_steering_rad": round(out.steering_angle_rad, 4),
                    "estop_active": bool(out.estop_active),
                    "estop_reason": out.estop_reason,
                    "validation_reason": out.validation_reason,
                    "prediction_source": out.prediction_source,
                    "blind_zone_vetoed": bool(out.blind_zone_vetoed),
                    "lead_track_id": fl.lead_track_id,
                    "following_distance_m": fl.following_distance_m,
                    "lead_speed_mps": fl.lead_speed_mps,
                    "relative_speed_mps": fl.relative_speed_mps,
                    "ttc_s": fl.ttc_s,
                    "predicted_min_gap_m": fl.predicted_min_gap_m,
                }
                jsonl_file.write(json.dumps(frame, separators=(",", ":")) + "\n")
    finally:
        csv_file.close()
        jsonl_file.close()
        delayed_file.close()
        sum_eval = sumo_evaluator.summary()
        summary = {
            "tag": tag,
            "cruise_speed_kmh": cruise_kmh,
            "exp_dir": str(exp_dir),
            "sim_end_s": round(sim_t, 3),
            "total_steps": step_idx,
            "supervisor_interventions": ctrl.supervisor_interventions,
            "blind_zone_vetoes": ctrl.blind_zone_vetoes,
            "command_rejections": ctrl.command_rejections,
            "estop_triggers": ctrl.estop_triggers,
            "sumo_track_eval": sum_eval,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"ROADWISE P7 TRAFFIC CLOSED-LOOP COMPLETE | {summary}", flush=True)


if __name__ == "__main__":
    _run_traffic_cl_controller()
