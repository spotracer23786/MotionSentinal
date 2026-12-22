"""Evaluate P7 Stage C, D, and E live traffic closed-loop runs from saved telemetry & SUMO GT."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_p5_scenarios import compute_footprint_ttc
from safety.geometry import obb_distance


def check_collisions_and_road_bounds(frames: list[dict], road_bounds: tuple[float, float] = (1.25, 12.5)) -> dict[str, Any]:
    """Compute ground-truth OBB collisions, road departures, min TTC, and min footprint clearance."""
    collisions = 0
    road_departures = 0
    min_fp_clear = math.inf
    min_ttc = math.inf
    collision_times: list[float] = []

    for f in frames:
        ego = f.get("ego") or {}
        if not ego:
            continue
        ex, ey = float(ego["x"]), float(ego["y"])
        evx, evy = float(ego.get("vx", 0.0)), float(ego.get("vy", 0.0))
        eh = float(ego.get("heading_rad", math.pi))
        el, ew = float(ego.get("length", 4.93)), float(ego.get("width", 1.86))
        if ey < road_bounds[0] or ey > road_bounds[1]:
            road_departures += 1

        step_hit = False
        for gt in f.get("sumo_eval_ground_truth") or ():
            gx, gy = float(gt["x"]), float(gt["y"])
            if gy < 0.0:
                continue  # opposite carriageway across median
            gl, gw = float(gt.get("length", 4.8)), float(gt.get("width", 1.9))
            gh = math.pi
            clr = obb_distance(ex, ey, eh, el, ew, gx, gy, gh, gl, gw)
            min_fp_clear = min(min_fp_clear, clr)
            if clr <= 0.0:
                step_hit = True
            # Note: GT does not include exact velocity per frame in RWM3, use matched track vel if available
            matched_v = None
            for tr in f.get("tracks") or ():
                if tr.get("eval_sumo_id") == gt.get("sumo_id"):
                    matched_v = (float(tr.get("vx", 0.0)), float(tr.get("vy", 0.0)))
                    break
            if matched_v is not None:
                ttc = compute_footprint_ttc(
                    ex, ey, evx, evy, eh, el, ew,
                    gx, gy, matched_v[0], matched_v[1], gh, gl, gw,
                )
                if math.isfinite(ttc):
                    min_ttc = min(min_ttc, ttc)
        if step_hit:
            collisions += 1
            collision_times.append(float(f.get("sim_time_s", 0.0)))

    return {
        "collisions": int(collisions),
        "collision_times": collision_times[:10],
        "road_departures": int(road_departures),
        "min_gt_footprint_clearance_m": round(min_fp_clear, 3) if math.isfinite(min_fp_clear) else None,
        "min_gt_ttc_s": round(min_ttc, 3) if math.isfinite(min_ttc) else None,
    }


def evaluate_traffic_run(run_dir: Path, brake_event_time_s: float | None = None) -> dict[str, Any]:
    df = pd.read_csv(run_dir / "traffic_cl_steps.csv")
    summary = json.loads((run_dir / "traffic_cl_summary.json").read_text(encoding="utf-8"))
    frames = []
    with (run_dir / "shadow_frames.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                frames.append(json.loads(line))

    gt_safety = check_collisions_and_road_bounds(frames)

    # Prediction ADE / FDE (strictly distinguishing paired mature samples vs all-row CV)
    de_path = run_dir / "delayed_eval.csv"
    pred_stats: dict[str, Any] = {
        "completed_forecasts": 0,
        "paired_count": 0,
        "cv_all_ade_m": None,
        "cv_ade_m": None,
        "cv_fde_m": None,
        "gru_v3_count": 0,
        "gru_v3_ade_m": None,
        "gru_v3_fde_m": None,
        "by_class": {},
        "by_horizon_s": {},
    }
    if de_path.is_file() and de_path.stat().st_size > 80:
        ddf = pd.read_csv(de_path)
        if len(ddf):
            paired_df = ddf.dropna(subset=["gru_v3_ade_m"]).copy()
            if len(paired_df):
                paired_df["cv_ade_m"] = pd.to_numeric(paired_df["cv_ade_m"], errors="coerce")
                paired_df["cv_fde_m"] = pd.to_numeric(paired_df["cv_fde_m"], errors="coerce")
                paired_df["gru_v3_ade_m"] = pd.to_numeric(paired_df["gru_v3_ade_m"], errors="coerce")
                paired_df["gru_v3_fde_m"] = pd.to_numeric(paired_df["gru_v3_fde_m"], errors="coerce")
                paired_df = paired_df.dropna(subset=["cv_ade_m", "gru_v3_ade_m"])

            by_cls = {}
            for cls_k, grp in paired_df.groupby("vehicle_class") if len(paired_df) else ():
                by_cls[str(cls_k)] = {
                    "count": int(len(grp)),
                    "cv_ade_m": round(float(grp["cv_ade_m"].mean()), 3),
                    "cv_fde_m": round(float(grp["cv_fde_m"].mean()), 3),
                    "gru_v3_ade_m": round(float(grp["gru_v3_ade_m"].mean()), 3),
                    "gru_v3_fde_m": round(float(grp["gru_v3_fde_m"].mean()), 3),
                }

            by_hz = {}
            for lbl, c_col, g_col in (
                ("0.6s", "cv_06s_m", "gru_v3_06s_m"),
                ("1.0s", "cv_10s_m", "gru_v3_10s_m"),
                ("2.0s", "cv_20s_m", "gru_v3_20s_m"),
                ("3.0s", "cv_fde_m", "gru_v3_fde_m"),
            ):
                if c_col in paired_df and g_col in paired_df and len(paired_df):
                    sub = paired_df[[c_col, g_col]].apply(pd.to_numeric, errors="coerce").dropna()
                    if len(sub):
                        by_hz[lbl] = {
                            "count": int(len(sub)),
                            "cv_m": round(float(sub[c_col].mean()), 3),
                            "gru_v3_m": round(float(sub[g_col].mean()), 3),
                        }

            pred_stats = {
                "completed_forecasts": int(len(ddf)),
                "paired_count": int(len(paired_df)),
                "cv_all_ade_m": round(float(ddf["cv_ade_m"].mean()), 3),
                "cv_ade_m": round(float(paired_df["cv_ade_m"].mean()), 3) if len(paired_df) else None,
                "cv_fde_m": round(float(paired_df["cv_fde_m"].mean()), 3) if len(paired_df) else None,
                "gru_v3_count": int(len(paired_df)),
                "gru_v3_ade_m": round(float(paired_df["gru_v3_ade_m"].mean()), 3) if len(paired_df) else None,
                "gru_v3_fde_m": round(float(paired_df["gru_v3_fde_m"].mean()), 3) if len(paired_df) else None,
                "by_class": by_cls,
                "by_horizon_s": by_hz,
            }

    fdist = pd.to_numeric(df["following_distance_m"], errors="coerce").dropna()
    msep = pd.to_numeric(df["min_separation_m"], errors="coerce").dropna()
    mpred = pd.to_numeric(df["min_pred_horizon_clearance_m"], errors="coerce").dropna() if "min_pred_horizon_clearance_m" in df else pd.Series(dtype=float)
    lspeed = pd.to_numeric(df["lead_speed_mps"], errors="coerce").dropna()
    rspeed = pd.to_numeric(df["relative_speed_mps"], errors="coerce").dropna()
    ttcs = pd.to_numeric(df["ttc_s"], errors="coerce").dropna()

    # Braking response delay if triggered event timestamp specified
    brake_delay_s = None
    if brake_event_time_s is not None:
        after = df[(df["sim_time_s"] >= brake_event_time_s) & ((df["cmd_brake_intensity"] > 0.10) | (df["approved_action"] == "brake"))]
        if len(after):
            brake_delay_s = round(float(after["sim_time_s"].iloc[0]) - float(brake_event_time_s), 3)

    se = summary.get("sumo_track_eval") or {}
    return {
        "tag": summary["tag"],
        "run_dir": run_dir.name,
        "sim_duration_s": round(float(df["sim_time_s"].max()), 2),
        "total_steps": int(len(df)),
        "collisions": gt_safety["collisions"],
        "road_departures": gt_safety["road_departures"],
        "min_gt_footprint_clearance_m": gt_safety["min_gt_footprint_clearance_m"],
        "min_radar_instant_separation_m": round(float(msep.min()), 3) if len(msep) else None,
        "min_pred_horizon_clearance_m": round(float(mpred.min()), 3) if len(mpred) else None,
        "min_radar_following_dist_m": round(float(fdist.min()), 3) if len(fdist) else None,
        "min_radar_ttc_s": round(float(ttcs.min()), 3) if len(ttcs) else gt_safety["min_gt_ttc_s"],
        "ego_speed_mean_mps": round(float(df["ego_speed_mps"].mean()), 3),
        "ego_speed_min_mps": round(float(df["ego_speed_mps"].min()), 3),
        "ego_speed_max_mps": round(float(df["ego_speed_mps"].max()), 3),
        "lead_speed_mean_mps": round(float(lspeed.mean()), 3) if len(lspeed) else None,
        "max_closing_rel_speed_mps": round(float(rspeed.max()), 3) if len(rspeed) else None,
        "braking_response_delay_s": brake_delay_s,
        "supervisor_interventions": int(summary.get("supervisor_interventions", 0)),
        "blind_zone_vetoes": int(summary.get("blind_zone_vetoes", 0)),
        "command_rejections": int(summary.get("command_rejections", 0)),
        "estop_triggers": int(summary.get("estop_triggers", 0)),
        "track_continuity": se.get("same_dir_track_continuity") if se.get("same_dir_track_continuity") is not None else se.get("track_continuity"),
        "detection_rate": se.get("same_dir_detection_rate") if se.get("same_dir_detection_rate") is not None else se.get("detection_rate"),
        "id_switches": se.get("id_switches"),
        "prediction": pred_stats,
        "mean_step_latency_ms": round(float(df["step_latency_ms"].mean()), 3),
        "p95_step_latency_ms": round(float(df["step_latency_ms"].quantile(0.95)), 3),
        "mean_decision_latency_ms": round(float(df.loc[df["decision_latency_ms"] > 0, "decision_latency_ms"].mean()), 3)
        if (df["decision_latency_ms"] > 0).any()
        else 0.0,
    }
