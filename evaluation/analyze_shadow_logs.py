"""Analyze structured ROADWISE shadow-mode logs under experiments/shadow_*."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


def find_latest_shadow_dir(experiments_dir: Path = EXPERIMENTS_DIR) -> Optional[Path]:
    """Return the most recently modified shadow_* directory, or None."""
    if not experiments_dir.is_dir():
        return None
    candidates = sorted(
        (p for p in experiments_dir.iterdir() if p.is_dir() and p.name.startswith("shadow_")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([], dtype=float)
    s = pd.to_numeric(df[col], errors="coerce")
    return s[np.isfinite(s)]


def _parse_bool_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([], dtype=bool)
    return df[col].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def analyze_shadow_logs(log_dir: Path) -> dict:
    """Compute summary statistics from shadow_steps.csv and delayed_eval.csv."""
    log_dir = Path(log_dir)
    step_path = log_dir / "shadow_steps.csv"
    eval_path = log_dir / "delayed_eval.csv"

    if not step_path.is_file():
        raise FileNotFoundError(f"Missing shadow step log: {step_path}")

    steps_df = pd.read_csv(step_path)
    total_steps = int(len(steps_df))

    status_counts = (
        steps_df["status"].fillna("MISSING").astype(str).value_counts().to_dict()
        if "status" in steps_df.columns
        else {}
    )
    invalid_ego_steps = int(status_counts.get("INVALID_EGO", 0))
    planner_error_steps = int(status_counts.get("PLANNER_ERROR", 0))
    valid_ego_steps = total_steps - invalid_ego_steps

    sim_times = _numeric_series(steps_df, "sim_time_s")
    sim_duration_s = (
        float(sim_times.max() - sim_times.min()) if len(sim_times) >= 2 else 0.0
    )

    dets = _numeric_series(steps_df, "num_detections")
    tracks = _numeric_series(steps_df, "num_active_tracks")
    valid_traffic = _numeric_series(steps_df, "num_valid_traffic")

    proposed_dist = (
        steps_df["proposed_action"].fillna("MISSING").astype(str).value_counts().to_dict()
        if "proposed_action" in steps_df.columns
        else {}
    )
    approved_dist = (
        steps_df["approved_action"].fillna("MISSING").astype(str).value_counts().to_dict()
        if "approved_action" in steps_df.columns
        else {}
    )

    interventions = _parse_bool_series(steps_df, "intervention")
    intervention_count = int(interventions.sum())
    intervention_rate = (
        float(intervention_count / valid_ego_steps) if valid_ego_steps > 0 else 0.0
    )

    exp_risk = _numeric_series(steps_df, "expected_risk")
    worst_risk = _numeric_series(steps_df, "worst_case_risk")
    min_sep = _numeric_series(steps_df, "min_separation_m")
    min_fp = _numeric_series(steps_df, "min_footprint_clearance_m")
    coast_tracks = _numeric_series(steps_df, "coasting_tracks")
    impl_vel = _numeric_series(steps_df, "implausible_velocity_rejections")
    trk_created = _numeric_series(steps_df, "tracks_created")
    trk_expired = _numeric_series(steps_df, "tracks_expired")
    latency = _numeric_series(steps_df, "latency_ms")
    pred_latency = _numeric_series(steps_df, "prediction_latency_ms")
    pred_tracks = _numeric_series(steps_df, "predicted_tracks")
    immature_tracks = _numeric_series(steps_df, "immature_tracks")
    invalid_tracks = _numeric_series(steps_df, "invalid_tracks")
    rejected_tracks = _numeric_series(steps_df, "prediction_rejected_tracks")
    mean_unc = _numeric_series(steps_df, "mean_uncertainty")
    frames_path = log_dir / "shadow_frames.jsonl"
    viz_frame_count = 0
    if frames_path.is_file():
        with frames_path.open("r", encoding="utf-8") as fh:
            viz_frame_count = sum(1 for _ in fh)

    # Inspect target speeds and classes across logged targets_json snapshots.
    unique_track_ids = set()
    class_counts: dict[str, int] = {}
    max_target_speed = 0.0
    if "targets_json" in steps_df.columns:
        for raw in steps_df["targets_json"].dropna():
            try:
                items = json.loads(raw)
            except Exception:
                continue
            for item in items:
                tid = item.get("id")
                if tid is not None:
                    unique_track_ids.add(str(tid))
                cls = item.get("cls")
                if cls:
                    class_counts[str(cls)] = class_counts.get(str(cls), 0) + 1
                vx = item.get("vx")
                vy = item.get("vy")
                if vx is not None and vy is not None:
                    spd = math.hypot(float(vx), float(vy))
                    if math.isfinite(spd) and spd > max_target_speed:
                        max_target_speed = spd

    unavailable_pred_steps = (
        int((steps_df["pred_behavior"].fillna("unavailable") == "unavailable").sum())
        if "pred_behavior" in steps_df.columns
        else total_steps
    )
    missing_sep_steps = int(total_steps - len(min_sep))

    sumo_track_eval: dict = {}
    if "sumo_eval_json" in steps_df.columns:
        non_empty = steps_df["sumo_eval_json"].dropna().astype(str)
        non_empty = non_empty[non_empty.str.len() > 2]
        if len(non_empty) > 0:
            try:
                sumo_track_eval = json.loads(non_empty.iloc[-1])
            except Exception:
                sumo_track_eval = {}

    def _eval_group_metrics(grp: pd.DataFrame) -> dict:
        g_ade = _numeric_series(grp, "ade_m")
        g_fde = _numeric_series(grp, "fde_m")
        g_cv_ade = _numeric_series(grp, "cv_ade_m")
        g_cv_fde = _numeric_series(grp, "cv_fde_m")
        g_lstm_ade = _numeric_series(grp, "lstm_ade_m")
        g_lstm_fde = _numeric_series(grp, "lstm_fde_m")
        g_v3_ade = _numeric_series(grp, "gru_v3_ade_m")
        g_v3_fde = _numeric_series(grp, "gru_v3_fde_m")
        g_av3_ade = _numeric_series(grp, "adaptive_v3_ade_m")
        g_av3_fde = _numeric_series(grp, "adaptive_v3_fde_m")
        return {
            "count": int(len(grp)),
            "ade_m": float(g_ade.mean()) if len(g_ade) else None,
            "fde_m": float(g_fde.mean()) if len(g_fde) else None,
            "cv_ade_m": float(g_cv_ade.mean()) if len(g_cv_ade) else None,
            "cv_fde_m": float(g_cv_fde.mean()) if len(g_cv_fde) else None,
            "lstm_ade_m": float(g_lstm_ade.mean()) if len(g_lstm_ade) else None,
            "lstm_fde_m": float(g_lstm_fde.mean()) if len(g_lstm_fde) else None,
            "gru_v3_ade_m": float(g_v3_ade.mean()) if len(g_v3_ade) else None,
            "gru_v3_fde_m": float(g_v3_fde.mean()) if len(g_v3_fde) else None,
            "adaptive_v3_ade_m": float(g_av3_ade.mean()) if len(g_av3_ade) else None,
            "adaptive_v3_fde_m": float(g_av3_fde.mean()) if len(g_av3_fde) else None,
        }

    def _stratify(df: pd.DataFrame, col: str) -> dict:
        if col not in df.columns:
            return {}
        out = {}
        for key, grp in df.groupby(df[col].fillna("unknown").astype(str)):
            out[str(key)] = _eval_group_metrics(grp)
        return out

    delayed_summary: dict = {"completed_forecasts": 0}
    if eval_path.is_file() and eval_path.stat().st_size > 0:
        try:
            eval_df = pd.read_csv(eval_path)
        except pd.errors.EmptyDataError:
            eval_df = pd.DataFrame()
        if len(eval_df) > 0:
            overall = _eval_group_metrics(eval_df)
            v3_cov90 = _parse_bool_series(eval_df, "v3_covered_90")
            v3_cov95 = _parse_bool_series(eval_df, "v3_covered_95")
            v3_sig = _numeric_series(eval_df, "v3_mean_sigma_m")
            delayed_summary = {
                "completed_forecasts": int(len(eval_df)),
                "ade_m_mean": overall["ade_m"],
                "fde_m_mean": overall["fde_m"],
                "cv_ade_m_mean": overall["cv_ade_m"],
                "cv_fde_m_mean": overall["cv_fde_m"],
                "lstm_ade_m_mean": overall["lstm_ade_m"],
                "lstm_fde_m_mean": overall["lstm_fde_m"],
                "gru_v3_ade_m_mean": overall["gru_v3_ade_m"],
                "gru_v3_fde_m_mean": overall["gru_v3_fde_m"],
                "adaptive_v3_ade_m_mean": overall["adaptive_v3_ade_m"],
                "adaptive_v3_fde_m_mean": overall["adaptive_v3_fde_m"],
                "v3_mean_sigma_m": float(v3_sig.mean()) if len(v3_sig) else None,
                "v3_final_cov90": float(v3_cov90.mean()) if len(v3_cov90) else None,
                "v3_final_cov95": float(v3_cov95.mean()) if len(v3_cov95) else None,
                "adaptive_beats_cv_ade_wins": int(
                    (eval_df["ade_m"] < eval_df["cv_ade_m"]).sum()
                )
                if {"ade_m", "cv_ade_m"}.issubset(eval_df.columns)
                else 0,
                "lstm_beats_cv_ade_wins": int(
                    (
                        pd.to_numeric(eval_df["lstm_ade_m"], errors="coerce")
                        < pd.to_numeric(eval_df["cv_ade_m"], errors="coerce")
                    ).sum()
                )
                if {"lstm_ade_m", "cv_ade_m"}.issubset(eval_df.columns)
                else 0,
                "gru_v3_beats_cv_ade_wins": int(
                    (
                        pd.to_numeric(eval_df["gru_v3_ade_m"], errors="coerce")
                        < pd.to_numeric(eval_df["cv_ade_m"], errors="coerce")
                    ).sum()
                )
                if {"gru_v3_ade_m", "cv_ade_m"}.issubset(eval_df.columns)
                else 0,
                "by_behavior": _stratify(eval_df, "behavior"),
                "by_vehicle_class": _stratify(eval_df, "vehicle_class"),
                "by_track_quality": _stratify(eval_df, "track_quality"),
                "by_occlusion": _stratify(eval_df, "had_coasting"),
                "by_reacquisition": _stratify(eval_df, "reacquired"),
            }

    summary = {
        "log_dir": str(log_dir),
        "steps": {
            "total": total_steps,
            "valid_ego": valid_ego_steps,
            "invalid_ego": invalid_ego_steps,
            "planner_errors": planner_error_steps,
            "sim_duration_s": round(sim_duration_s, 3),
            "status_counts": status_counts,
        },
        "detections_and_tracking": {
            "detections_mean": float(dets.mean()) if len(dets) else 0.0,
            "detections_max": int(dets.max()) if len(dets) else 0,
            "zero_detection_steps": int((dets == 0).sum()) if len(dets) else 0,
            "active_tracks_mean": float(tracks.mean()) if len(tracks) else 0.0,
            "active_tracks_max": int(tracks.max()) if len(tracks) else 0,
            "valid_traffic_mean": float(valid_traffic.mean()) if len(valid_traffic) else 0.0,
            "zero_valid_traffic_steps": int((valid_traffic == 0).sum())
            if len(valid_traffic)
            else 0,
            "coasting_tracks_mean": float(coast_tracks.mean()) if len(coast_tracks) else 0.0,
            "coasting_tracks_max": int(coast_tracks.max()) if len(coast_tracks) else 0,
            "steps_with_coasting": int((coast_tracks > 0).sum()) if len(coast_tracks) else 0,
            "implausible_velocity_rejections": int(impl_vel.iloc[-1]) if len(impl_vel) else 0,
            "tracks_created": int(trk_created.iloc[-1]) if len(trk_created) else len(unique_track_ids),
            "tracks_expired": int(trk_expired.iloc[-1]) if len(trk_expired) else 0,
            "unique_logged_track_ids": len(unique_track_ids),
            "max_logged_target_speed_mps": round(max_target_speed, 2),
            "logged_class_observations": class_counts,
        },
        "planner_and_supervisor": {
            "proposed_action_distribution": proposed_dist,
            "approved_action_distribution": approved_dist,
            "intervention_count": intervention_count,
            "intervention_rate": intervention_rate,
        },
        "risk_and_separation": {
            "expected_risk_mean": float(exp_risk.mean()) if len(exp_risk) else 0.0,
            "expected_risk_max": float(exp_risk.max()) if len(exp_risk) else 0.0,
            "worst_case_risk_mean": float(worst_risk.mean()) if len(worst_risk) else 0.0,
            "worst_case_risk_max": float(worst_risk.max()) if len(worst_risk) else 0.0,
            "mean_uncertainty_mean": float(mean_unc.mean()) if len(mean_unc) else 0.0,
            "mean_uncertainty_max": float(mean_unc.max()) if len(mean_unc) else 0.0,
            "min_separation_m_min": float(min_sep.min()) if len(min_sep) else None,
            "min_separation_m_mean": float(min_sep.mean()) if len(min_sep) else None,
            "min_footprint_clearance_m_min": float(min_fp.min()) if len(min_fp) else None,
            "min_footprint_clearance_m_mean": float(min_fp.mean()) if len(min_fp) else None,
            "steps_below_4m_separation": int((min_sep < 4.0).sum()) if len(min_sep) else 0,
            "steps_below_5m_separation": int((min_sep < 5.0).sum()) if len(min_sep) else 0,
            "steps_below_1_5m_footprint": int((min_fp < 1.5).sum()) if len(min_fp) else 0,
        },
        "latency_ms": {
            "mean": float(latency.mean()) if len(latency) else 0.0,
            "median": float(np.median(latency)) if len(latency) else 0.0,
            "p95": float(np.percentile(latency, 95)) if len(latency) else 0.0,
            "max": float(latency.max()) if len(latency) else 0.0,
            "prediction_mean": float(pred_latency.mean()) if len(pred_latency) else 0.0,
            "prediction_p95": float(np.percentile(pred_latency, 95)) if len(pred_latency) else 0.0,
            "prediction_max": float(pred_latency.max()) if len(pred_latency) else 0.0,
        },
        "prediction_pipeline": {
            "predicted_tracks_mean": float(pred_tracks.mean()) if len(pred_tracks) else 0.0,
            "predicted_tracks_max": int(pred_tracks.max()) if len(pred_tracks) else 0,
            "immature_tracks_mean": float(immature_tracks.mean()) if len(immature_tracks) else 0.0,
            "invalid_tracks_max": int(invalid_tracks.max()) if len(invalid_tracks) else 0,
            "rejected_tracks_max": int(rejected_tracks.max()) if len(rejected_tracks) else 0,
            "viz_frames_logged": viz_frame_count,
        },
        "data_quality": {
            "invalid_ego_steps": invalid_ego_steps,
            "unavailable_prediction_steps": unavailable_pred_steps,
            "missing_separation_steps": missing_sep_steps,
        },
        "delayed_prediction_eval": delayed_summary,
        "sumo_track_eval": sumo_track_eval,
    }
    return summary


def print_summary(summary: dict) -> None:
    s = summary["steps"]
    dt = summary["detections_and_tracking"]
    ps = summary["planner_and_supervisor"]
    rs = summary["risk_and_separation"]
    lat = summary["latency_ms"]
    dq = summary["data_quality"]
    de = summary["delayed_prediction_eval"]

    print("\n========== ROADWISE SHADOW-MODE LOG ANALYSIS ==========")
    print(f"Log directory: {summary['log_dir']}")
    print(
        f"Steps: {s['total']} (valid ego={s['valid_ego']}, "
        f"invalid ego={s['invalid_ego']}, errors={s['planner_errors']}) | "
        f"Sim span: {s['sim_duration_s']:.2f} s"
    )
    print(
        f"Radar detections: mean={dt['detections_mean']:.2f}, max={dt['detections_max']} | "
        f"Active tracks: mean={dt['active_tracks_mean']:.2f}, max={dt['active_tracks_max']} | "
        f"Coasting steps={dt['steps_with_coasting']} | Vel rej={dt['implausible_velocity_rejections']}"
    )
    print(
        f"Track lifecycle  : created={dt['tracks_created']}, expired={dt['tracks_expired']}, "
        f"max_target_speed={dt['max_logged_target_speed_mps']:.2f} m/s | "
        f"classes={dt['logged_class_observations']}"
    )
    print(f"Proposed actions : {ps['proposed_action_distribution']}")
    print(f"Approved actions : {ps['approved_action_distribution']}")
    print(
        f"Supervisor interventions: {ps['intervention_count']}/{s['valid_ego']} "
        f"({100.0 * ps['intervention_rate']:.2f}%)"
    )
    print(
        f"Expected risk    : mean={rs['expected_risk_mean']:.4f}, max={rs['expected_risk_max']:.4f}"
    )
    print(
        f"Worst-case risk  : mean={rs['worst_case_risk_mean']:.4f}, max={rs['worst_case_risk_max']:.4f}"
    )
    if rs["min_separation_m_min"] is not None:
        fp_str = (
            f" | Footprint clearance: min={rs['min_footprint_clearance_m_min']:.2f} m, "
            f"mean={rs['min_footprint_clearance_m_mean']:.2f} m"
            if rs["min_footprint_clearance_m_min"] is not None
            else ""
        )
        print(
            f"Min separation   : min={rs['min_separation_m_min']:.2f} m, "
            f"mean={rs['min_separation_m_mean']:.2f} m "
            f"(<4m steps={rs['steps_below_4m_separation']}){fp_str}"
        )
    else:
        print("Min separation   : N/A (no tracked traffic)")
    print(
        f"Shadow latency   : mean={lat['mean']:.3f} ms | "
        f"median={lat['median']:.3f} ms | p95={lat['p95']:.3f} ms | max={lat['max']:.3f} ms"
    )
    print(
        f"Missing/invalid  : invalid_ego={dq['invalid_ego_steps']}, "
        f"no_lstm_pred={dq['unavailable_prediction_steps']}, "
        f"no_separation={dq['missing_separation_steps']}"
    )
    print(f"Delayed forecasts: {de['completed_forecasts']}")
    if de.get("completed_forecasts", 0) > 0 and de.get("ade_m_mean") is not None:
        lstm_str = (
            f" | LSTM=({de['lstm_ade_m_mean']:.3f}, {de['lstm_fde_m_mean']:.3f}) m"
            if de.get("lstm_ade_m_mean") is not None
            else ""
        )
        print(
            f"Delayed ADE/FDE  : Adaptive=({de['ade_m_mean']:.3f}, {de['fde_m_mean']:.3f}) m | "
            f"CV=({de['cv_ade_m_mean']:.3f}, {de['cv_fde_m_mean']:.3f}) m{lstm_str} | "
            f"Adapt<CV wins={de['adaptive_beats_cv_ade_wins']}/{de['completed_forecasts']}"
        )
        for strat_name in ("by_behavior", "by_vehicle_class", "by_track_quality", "by_occlusion", "by_reacquisition"):
            strat = de.get(strat_name) or {}
            if strat:
                parts = []
                for k, v in strat.items():
                    parts.append(
                        f"{k}(n={v['count']} CV={v['cv_ade_m']:.2f} "
                        + (f"LSTM={v['lstm_ade_m']:.2f} " if v.get("lstm_ade_m") is not None else "")
                        + f"Ad={v['ade_m']:.2f})"
                    )
                print(f"  {strat_name:16s}: " + "; ".join(parts))
    se = summary.get("sumo_track_eval") or {}
    if se.get("steps_evaluated", 0) > 0:
        print(
            f"SUMO Track Eval  : tracked_ids={se.get('tracked_sumo_vehicles', 0)} | "
            f"continuity={100.0 * float(se.get('track_continuity', 0.0)):.1f}% "
            f"({se.get('matched_in_fov_obs', 0)}/{se.get('total_in_fov_obs', 0)}) | "
            f"id_switches={se.get('id_switches', 0)} | fragments={se.get('track_fragments', 0)} | "
            f"reacquisitions={se.get('reacquisitions', 0)} | "
            f"missed_det={se.get('missed_detections', 0)} | "
            f"false_track_ids={se.get('false_track_ids', 0)} "
            f"(mature={se.get('mature_false_track_ids', 0)})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze ROADWISE shadow-mode CSV logs.")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Path to shadow_* directory (defaults to latest under experiments/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON summary.",
    )
    args = parser.parse_args()

    log_dir = args.log_dir if args.log_dir is not None else find_latest_shadow_dir()
    if log_dir is None:
        print(
            "No shadow_* log directory found under experiments/. "
            "Run Webots with roadwise_highway.wbt first.",
            file=sys.stderr,
        )
        return 1

    summary = analyze_shadow_logs(log_dir)
    print_summary(summary)

    out_path = args.output if args.output is not None else (Path(log_dir) / "shadow_analysis_summary.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary JSON: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
