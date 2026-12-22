"""Bird's-eye visualization and rich shadow-mode experiment frame schema (P4.3 -> P4.4)."""

from typing import Any, Optional, Sequence

import numpy as np

SHADOW_FRAME_SCHEMA_VERSION = "roadwise.shadow_frame.v1"


def _round_xy_seq(points: Optional[Sequence[Sequence[float]]], decimals: int = 2) -> Optional[list[list[float]]]:
    if points is None:
        return None
    arr = np.asarray(points, dtype=np.float64)
    if arr.size == 0:
        return []
    return np.round(arr, decimals).tolist()


def build_shadow_frame(
    sim_time_s: float,
    sim_step: int,
    ego_state: Any,
    road_bounds: Optional[tuple[float, float]],
    radar_detections_world: Sequence[dict],
    sumo_ground_truth: Sequence[dict],
    track_entries: Sequence[dict],
    proposed_action: str,
    action_results: dict,
    approved_action: str,
    intervention: bool,
    status: str,
    pipeline_counts: dict,
    latency_ms: dict,
) -> dict:
    """Construct a schema-validated, bounded JSON-serializable bird's-eye frame record.

    SUMO ground-truth records are kept under ``sumo_eval_ground_truth`` strictly
    for evaluation and overlay rendering, never mixed into radar perception inputs.
    """
    action_scores = {}
    for act_name, res in (action_results or {}).items():
        if isinstance(res, dict):
            min_d = res.get("minimum_distance", float("inf"))
            action_scores[str(act_name)] = {
                "score": round(float(res.get("score", 0.0)), 3),
                "safe": bool(res.get("safe", False)),
                "in_road_bounds": bool(res.get("in_road_bounds", True)),
                "minimum_distance_m": round(float(min_d), 3) if min_d != float("inf") else None,
                "expected_risk": round(float(res.get("expected_risk", 0.0)), 4),
                "worst_case_risk": round(float(res.get("worst_case_risk", 0.0)), 4),
            }

    return {
        "schema_version": SHADOW_FRAME_SCHEMA_VERSION,
        "sim_time_s": round(float(sim_time_s), 3),
        "sim_step": int(sim_step),
        "ego": {
            "x": round(float(ego_state.x), 3),
            "y": round(float(ego_state.y), 3),
            "vx": round(float(ego_state.vx), 3),
            "vy": round(float(ego_state.vy), 3),
            "speed_mps": round(float(ego_state.speed), 3),
            "heading_rad": round(float(ego_state.heading), 4),
            "length": round(float(getattr(ego_state, "length", 4.93)), 2),
            "width": round(float(getattr(ego_state, "width", 1.86)), 2),
            "road_bounds": list(road_bounds) if road_bounds is not None else None,
        },
        "radar_detections": list(radar_detections_world),
        "sumo_eval_ground_truth": [
            {
                "sumo_id": str(rec.get("sumo_id", "")),
                "x": round(float(rec["x"]), 3),
                "y": round(float(rec["y"]), 3),
                "length": round(float(rec.get("length", 4.8)), 2),
                "width": round(float(rec.get("width", 1.9)), 2),
                "vehicle_class": str(rec.get("vehicle_class", "unknown")),
            }
            for rec in sumo_ground_truth
        ],
        "tracks": list(track_entries),
        "planner": {
            "proposed_action": str(proposed_action),
            "action_scores": action_scores,
            "road_bounds": list(road_bounds) if road_bounds is not None else None,
        },
        "supervisor": {
            "approved_action": str(approved_action),
            "intervention": bool(intervention),
            "status": str(status),
        },
        "pipeline_counts": dict(pipeline_counts),
        "latency_ms": {k: round(float(v), 3) for k, v in latency_ms.items()},
    }


def format_track_viz_entry(
    track: Any,
    tv: Any,
    pred_res: Optional[dict],
    cv_world: Sequence[Sequence[float]],
    multi_hypotheses: Optional[Sequence[Any]],
    risk_summary: dict,
) -> dict:
    """Format one tracked vehicle with CV, LSTM, Adaptive, hypotheses, and risk."""
    if pred_res is not None:
        trajectories = {
            "behavior": str(pred_res.get("behavior", "unknown")),
            "lstm_weight": round(float(pred_res.get("lstm_weight", 0.0)), 3),
            "baseline_weight": round(float(pred_res.get("baseline_weight", 1.0)), 3),
            "cv": _round_xy_seq(pred_res.get("world_cv_prediction") or cv_world),
            "lstm": _round_xy_seq(pred_res.get("world_lstm_prediction")),
            "adaptive": _round_xy_seq(pred_res.get("world_prediction")),
        }
    else:
        trajectories = {
            "behavior": "cv_only",
            "lstm_weight": 0.0,
            "baseline_weight": 1.0,
            "cv": _round_xy_seq(cv_world),
            "lstm": None,
            "adaptive": None,
        }

    hyps_out = []
    for hyp in multi_hypotheses or ():
        hyps_out.append(
            {
                "name": str(getattr(hyp, "name", "unknown")),
                "probability": round(float(getattr(hyp, "probability", 0.0)), 3),
                "positions": _round_xy_seq(getattr(hyp, "positions", ())[::2]),
            }
        )

    return {
        "track_id": int(getattr(track, "track_id", -1)),
        "id": str(tv.vehicle_id),
        "eval_sumo_id": getattr(track, "eval_sumo_id", None),
        "vehicle_class": str(tv.vehicle_class),
        "length": round(float(tv.length), 2),
        "width": round(float(tv.width), 2),
        "x": round(float(tv.x), 3),
        "y": round(float(tv.y), 3),
        "vx": round(float(tv.vx), 3),
        "vy": round(float(tv.vy), 3),
        "heading_rad": round(float(tv.heading), 4),
        "confidence": round(float(getattr(track, "confidence", 1.0)), 3),
        "coasting": bool(getattr(track, "coasting", False)),
        "hits": int(getattr(track, "hits", 1)),
        "age_s": round(float(getattr(track, "age", 0.0)), 2),
        "position_uncertainty_m": round(float(getattr(track, "position_uncertainty", 0.0)), 3),
        "mature": pred_res is not None,
        "trajectories": trajectories,
        "multi_hypotheses": hyps_out,
        "risk": risk_summary,
    }
