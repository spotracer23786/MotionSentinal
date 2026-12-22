"""Phase 6 live Webots + SUMO evaluation, P5-vs-P6 comparison, and calibration audit.

Evaluates all 7 P6 live scenario runs against the immutable P5 baseline
(`experiments/p5_final_results.json`) without mutating P5 manifests or logs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_p5_scenarios import (
    HORIZON_TIME_TOL_S,
    HORIZONS_S,
    _extract_observed_trigger,
    evaluate_p5_run,
    evaluate_safety_and_responsiveness,
    load_shadow_frames,
)

P5_RESULTS_PATH = PROJECT_ROOT / "experiments" / "p5_final_results.json"
_ENV_RUNS = os.environ.get("ROADWISE_P6_RUNS_JSON")
DEFAULT_RUNS_JSON = (
    Path(_ENV_RUNS)
    if _ENV_RUNS
    else PROJECT_ROOT / "experiments" / "run_p6_batch.results.json"
)
OUT_JSON = PROJECT_ROOT / "experiments" / "P6_FINAL_RESULTS.json"
OUT_CSV = PROJECT_ROOT / "experiments" / "P6_SCENARIO_COMPARISON.csv"

SCENARIO_ORDER = [
    "high",
    "moto_cutin",
    "sudden_brake",
    "lane_changes",
    "merging",
    "occlusion",
    "dense_mixed",
]

CHI2_2D_THRESHOLDS = {
    "0.50": 1.38629436,
    "0.80": 3.21887582,
    "0.90": 4.60517019,
    "0.95": 5.99146455,
}


def _safe_float_series(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.array([], dtype=np.float64)
    s = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    return s[np.isfinite(s)]


def _analyze_p6_frame_extras(frames: list[dict]) -> dict[str, Any]:
    max_sid_len = 0
    long_sids: set[str] = set()
    direction_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "exp_risk_sum": 0.0, "worst_risk_sum": 0.0, "nonzero_exp": 0}
    )
    opp_excluded_obs = 0
    opp_nonzero_risk = 0
    traj_key_counts = defaultdict(int)

    for f in frames:
        for gt in f.get("sumo_eval_ground_truth") or ():
            sid = str(gt.get("sumo_id", ""))
            max_sid_len = max(max_sid_len, len(sid))
            if len(sid) > 15:
                long_sids.add(sid)

        for tr in f.get("tracks") or ():
            rk = tr.get("risk") or {}
            direction = str(rk.get("direction", "unfiltered"))
            e_r = float(rk.get("expected_risk", 0.0))
            w_r = float(rk.get("worst_case_risk", 0.0))
            st = direction_stats[direction]
            st["count"] += 1
            st["exp_risk_sum"] += e_r
            st["worst_risk_sum"] += w_r
            if e_r > 0.0:
                st["nonzero_exp"] += 1
            if direction == "opposite" or bool(rk.get("excluded_opposite", False)):
                opp_excluded_obs += 1
                if e_r > 0.0 or w_r > 0.0:
                    opp_nonzero_risk += 1

            trajs = tr.get("trajectories") or {}
            for k in ("cv", "lstm", "adaptive", "v3", "adaptive_v3"):
                if trajs.get(k):
                    traj_key_counts[k] += 1

    dir_summary = {
        d: {
            "count": v["count"],
            "mean_expected_risk": round(v["exp_risk_sum"] / v["count"], 4) if v["count"] else 0.0,
            "mean_worst_risk": round(v["worst_risk_sum"] / v["count"], 4) if v["count"] else 0.0,
            "nonzero_expected_obs": v["nonzero_exp"],
        }
        for d, v in sorted(direction_stats.items())
    }

    return {
        "max_wire_sumo_id_len": max_sid_len,
        "long_sumo_ids_gt15": sorted(long_sids),
        "opposite_track_observations": opp_excluded_obs,
        "opposite_carriageway_nonzero_risk_obs": opp_nonzero_risk,
        "risk_by_direction": dir_summary,
        "trajectory_observations": dict(traj_key_counts),
    }


def _compute_p6_horizon_errors(frames: list[dict]) -> dict[str, dict]:
    if not frames:
        return {}
    frame_times = [float(f.get("sim_time_s", 0.0)) for f in frames]
    times_arr = np.asarray(frame_times, dtype=np.float64)

    obs_sid: list[dict[str, tuple[float, float]]] = []
    obs_tid: list[dict[int, tuple[float, float]]] = []
    for f in frames:
        d_sid: dict[str, tuple[float, float]] = {}
        d_tid: dict[int, tuple[float, float]] = {}
        for gt in f.get("sumo_eval_ground_truth") or ():
            if gt.get("sumo_id") and math.isfinite(float(gt["x"])) and math.isfinite(float(gt["y"])):
                d_sid[str(gt["sumo_id"])] = (float(gt["x"]), float(gt["y"]))
        for tr in f.get("tracks") or ():
            if math.isfinite(float(tr["x"])) and math.isfinite(float(tr["y"])):
                if tr.get("track_id") is not None:
                    d_tid[int(tr["track_id"])] = (float(tr["x"]), float(tr["y"]))
                if tr.get("eval_sumo_id") and str(tr["eval_sumo_id"]) not in d_sid:
                    d_sid[str(tr["eval_sumo_id"])] = (float(tr["x"]), float(tr["y"]))
        obs_sid.append(d_sid)
        obs_tid.append(d_tid)

    models = ("cv", "lstm", "adaptive", "v3", "adaptive_v3")
    acc: dict[float, dict[str, list[float]]] = {
        h: {m: [] for m in models} for h in HORIZONS_S
    }

    for f in frames:
        t0 = float(f.get("sim_time_s", 0.0))
        for tr in f.get("tracks") or ():
            trajs = tr.get("trajectories") or {}
            if not all(trajs.get(m) for m in ("cv", "lstm", "adaptive", "v3", "adaptive_v3")):
                continue
            tid = tr.get("track_id")
            sid = tr.get("eval_sumo_id")
            for h in HORIZONS_S:
                idx = int(round(h / 0.1)) - 1
                if any(idx < 0 or idx >= len(trajs[m]) for m in models):
                    continue
                target_t = t0 + h
                j = int(np.searchsorted(times_arr, target_t))
                best_j = None
                best_dt = HORIZON_TIME_TOL_S + 1e-6
                for cand in (j - 1, j, j + 1):
                    if 0 <= cand < len(frame_times):
                        dte = abs(frame_times[cand] - target_t)
                        if dte < best_dt:
                            best_dt = dte
                            best_j = cand
                if best_j is None:
                    continue
                gt_xy = None
                if sid and str(sid) in obs_sid[best_j]:
                    gt_xy = obs_sid[best_j][str(sid)]
                elif tid is not None and int(tid) in obs_tid[best_j]:
                    gt_xy = obs_tid[best_j][int(tid)]
                if gt_xy is None:
                    continue
                gx, gy = gt_xy
                for m in models:
                    acc[h][m].append(math.hypot(trajs[m][idx][0] - gx, trajs[m][idx][1] - gy))

    out: dict[str, dict] = {}
    for h in HORIZONS_S:
        hk = f"{h:.1f}s"
        n = len(acc[h]["cv"])
        out[hk] = {
            "count": n,
            **{
                f"{m}_error_m": round(float(np.mean(acc[h][m])), 4) if n else None
                for m in models
            },
        }
    return out


def _analyze_steps_extras(log_dir: Path) -> dict[str, Any]:
    steps_csv = log_dir / "shadow_steps.csv"
    if not steps_csv.is_file() or steps_csv.stat().st_size == 0:
        return {}
    df = pd.read_csv(steps_csv)
    if df.empty:
        return {}

    def _mean(col: str) -> Optional[float]:
        arr = _safe_float_series(df, col)
        return round(float(arr.mean()), 4) if len(arr) else None

    def _max_int(col: str) -> int:
        arr = _safe_float_series(df, col)
        return int(arr.max()) if len(arr) else 0

    return {
        "opposing_filtered_tracks_mean": _mean("opposing_filtered_tracks"),
        "opposing_filtered_tracks_max": _max_int("opposing_filtered_tracks"),
        "same_dir_detection_rate_final": (
            round(float(_safe_float_series(df, "same_dir_detection_rate")[-1]), 4)
            if len(_safe_float_series(df, "same_dir_detection_rate")) else None
        ),
        "same_dir_track_continuity_final": (
            round(float(_safe_float_series(df, "same_dir_track_continuity")[-1]), 4)
            if len(_safe_float_series(df, "same_dir_track_continuity")) else None
        ),
        "reid_recoveries": _max_int("reid_recoveries"),
        "duplicates_suppressed": _max_int("duplicates_suppressed"),
        "risk_eval_latency_mean_ms": _mean("risk_eval_latency_ms"),
    }


def _evaluate_live_delayed_and_calibration(log_dirs: list[Path]) -> dict[str, Any]:
    dfs: list[pd.DataFrame] = []
    for d in log_dirs:
        p = Path(d) / "delayed_eval.csv"
        if p.is_file() and p.stat().st_size > 0:
            try:
                df = pd.read_csv(p)
                if len(df) > 0:
                    df = df.copy()
                    df["_scenario"] = Path(d).name
                    dfs.append(df)
            except pd.errors.EmptyDataError:
                continue

    if not dfs:
        return {"completed_forecasts": 0}
    all_df = pd.concat(dfs, ignore_index=True)

    def _stats(grp: pd.DataFrame) -> dict[str, Any]:
        cols = [
            "cv_ade_m", "cv_fde_m",
            "lstm_ade_m", "lstm_fde_m",
            "ade_m", "fde_m",
            "gru_v3_ade_m", "gru_v3_fde_m",
            "adaptive_v3_ade_m", "adaptive_v3_fde_m",
        ]
        res: dict[str, Any] = {"count": int(len(grp))}
        for c in cols:
            arr = _safe_float_series(grp, c)
            res[c if not c.startswith("ade") and not c.startswith("fde") else f"adaptive_{c}"] = (
                round(float(arr.mean()), 4) if len(arr) else None
            )
        cv_a = pd.to_numeric(grp.get("cv_ade_m"), errors="coerce")
        for col_name, key in (
            ("lstm_ade_m", "lstm_v2_beats_cv_wins"),
            ("ade_m", "adaptive_v2_beats_cv_wins"),
            ("gru_v3_ade_m", "gru_v3_beats_cv_wins"),
            ("adaptive_v3_ade_m", "adaptive_v3_beats_cv_wins"),
        ):
            s = pd.to_numeric(grp.get(col_name), errors="coerce")
            res[key] = int((s < cv_a).sum())
        return res

    def _strat(col: str) -> dict[str, Any]:
        if col not in all_df.columns:
            return {}
        return {
            str(k): _stats(g)
            for k, g in all_df.groupby(all_df[col].fillna("unknown").astype(str))
        }

    # Live final-horizon uncertainty calibration from v3_z2_final & v3_mean_sigma_m
    z2 = pd.to_numeric(all_df.get("v3_z2_final"), errors="coerce")
    sig = pd.to_numeric(all_df.get("v3_mean_sigma_m"), errors="coerce")
    fde3 = pd.to_numeric(all_df.get("gru_v3_fde_m"), errors="coerce")
    mask = np.isfinite(z2) & np.isfinite(sig) & np.isfinite(fde3)

    cal: dict[str, Any] = {"count": int(mask.sum())}
    if int(mask.sum()) >= 5:
        z2_v = z2[mask].to_numpy(dtype=np.float64)
        sig_v = sig[mask].to_numpy(dtype=np.float64)
        fde_v = fde3[mask].to_numpy(dtype=np.float64)
        picp = {}
        ece_terms = []
        for nom_s, thresh in CHI2_2D_THRESHOLDS.items():
            emp = float(np.mean(z2_v <= thresh))
            picp[nom_s] = round(emp, 4)
            ece_terms.append(abs(emp - float(nom_s)))
        cal["picp_final_step"] = picp
        cal["ece"] = round(float(np.mean(ece_terms)), 4)
        cal["rms_standardized_residual"] = round(float(np.sqrt(np.mean(z2_v) / 2.0)), 4)
        cal["mean_sigma_rad_m"] = round(float(sig_v.mean()), 4)
        cal["mean_v3_fde_m"] = round(float(fde_v.mean()), 4)
        if np.std(sig_v) > 1e-8 and np.std(fde_v) > 1e-8:
            cal["pearson_r_sigma_vs_fde"] = round(float(np.corrcoef(sig_v, fde_v)[0, 1]), 4)
            sr = pd.Series(sig_v).rank()
            fr = pd.Series(fde_v).rank()
            cal["spearman_rho_sigma_vs_fde"] = round(float(sr.corr(fr)), 4)
        else:
            cal["pearson_r_sigma_vs_fde"] = None
            cal["spearman_rho_sigma_vs_fde"] = None

        # Calibration breakdown by coasting / behavior
        for col_name in ("had_coasting", "behavior", "vehicle_class"):
            if col_name in all_df.columns:
                sub = {}
                for k, g in all_df[mask].groupby(all_df[mask][col_name].fillna("unknown").astype(str)):
                    gz = pd.to_numeric(g["v3_z2_final"], errors="coerce").dropna().to_numpy(dtype=np.float64)
                    if len(gz) >= 3:
                        sub[str(k)] = {
                            "count": int(len(gz)),
                            "picp_90": round(float(np.mean(gz <= CHI2_2D_THRESHOLDS["0.90"])), 4),
                            "picp_95": round(float(np.mean(gz <= CHI2_2D_THRESHOLDS["0.95"])), 4),
                            "rms_z": round(float(np.sqrt(np.mean(gz) / 2.0)), 4),
                        }
                cal[f"by_{col_name}"] = sub

    return {
        "completed_forecasts": int(len(all_df)),
        "overall": _stats(all_df),
        "by_vehicle_class": _strat("vehicle_class"),
        "by_behavior": _strat("behavior"),
        "by_track_quality": _strat("track_quality"),
        "by_occlusion": _strat("had_coasting"),
        "by_reacquisition": _strat("reacquired"),
        "live_v3_calibration": cal,
    }


def evaluate_p6_suite(
    runs_json: Path = DEFAULT_RUNS_JSON,
    p5_json: Path = P5_RESULTS_PATH,
    json_out: Path = OUT_JSON,
    csv_out: Path = OUT_CSV,
) -> dict[str, Any]:
    if not Path(runs_json).is_file():
        raise FileNotFoundError(
            f"P6 batch runs manifest not found: {runs_json}. "
            "Pass --runs-json <path> or set ROADWISE_P6_RUNS_JSON."
        )
    runs_meta = json.loads(Path(runs_json).read_text(encoding="utf-8"))
    p5_data = json.loads(p5_json.read_text(encoding="utf-8"))
    p5_by_name = {s["scenario_name"]: s for s in p5_data["scenarios"]}

    scenario_results: list[dict[str, Any]] = []
    log_dirs: list[Path] = []
    csv_rows: list[dict[str, Any]] = []

    for name in SCENARIO_ORDER:
        if name not in runs_meta or not runs_meta[name].get("log_dir"):
            raise RuntimeError(f"Missing P6 log_dir for scenario '{name}' in {runs_json}")
        log_dir = Path(runs_meta[name]["log_dir"])
        man_path = (
            PROJECT_ROOT / "simulation" / "webots" / "worlds" / "scenarios" / name / "scenario_manifest.json"
        )
        res = evaluate_p5_run(log_dir, man_path)
        frames = load_shadow_frames(log_dir / "shadow_frames.jsonl")
        obs_t, obs_meta = _extract_observed_trigger(name, frames)
        if obs_t is not None:
            res["safety_and_responsiveness"] = evaluate_safety_and_responsiveness(
                frames, trigger_time_s=obs_t
            )
        else:
            obs_t = res["safety_and_responsiveness"].get("trigger_time_s")

        p6_horizons = _compute_p6_horizon_errors(frames)
        frame_extras = _analyze_p6_frame_extras(frames)
        step_extras = _analyze_steps_extras(log_dir)

        delayed_csv = log_dir / "delayed_eval.csv"
        v3_stats: dict[str, Any] = {}
        if delayed_csv.is_file() and delayed_csv.stat().st_size > 0:
            try:
                ddf = pd.read_csv(delayed_csv)
                for c in ("gru_v3_ade_m", "gru_v3_fde_m", "adaptive_v3_ade_m", "adaptive_v3_fde_m", "v3_mean_sigma_m"):
                    arr = _safe_float_series(ddf, c)
                    v3_stats[c] = round(float(arr.mean()), 4) if len(arr) else None
                z2_arr = _safe_float_series(ddf, "v3_z2_final")
                if len(z2_arr):
                    v3_stats["v3_picp_90"] = round(float(np.mean(z2_arr <= CHI2_2D_THRESHOLDS["0.90"])), 4)
                    v3_stats["v3_picp_95"] = round(float(np.mean(z2_arr <= CHI2_2D_THRESHOLDS["0.95"])), 4)
            except pd.errors.EmptyDataError:
                pass

        res["p6_observed_trigger_time_s"] = obs_t
        res["p6_observed_event_metadata"] = obs_meta
        res["p6_horizons"] = p6_horizons
        res["p6_frame_extras"] = frame_extras
        res["p6_step_extras"] = step_extras
        res["p6_v3_delayed_summary"] = v3_stats
        scenario_results.append(res)
        log_dirs.append(log_dir)

        p5_s = p5_by_name[name]
        p5_sum, p6_sum = p5_s["summary"], res["summary"]
        p5_se, p6_se = p5_sum["sumo_track_eval"], p6_sum["sumo_track_eval"]
        p5_dt, p6_dt = p5_sum["detections_and_tracking"], p6_sum["detections_and_tracking"]
        p5_de, p6_de = p5_sum["delayed_prediction_eval"], p6_sum["delayed_prediction_eval"]
        p5_saf, p6_saf = p5_s["safety_and_responsiveness"], res["safety_and_responsiveness"]
        p5_lat, p6_lat = p5_sum["latency_ms"], p6_sum["latency_ms"]

        csv_rows.append(
            {
                "scenario_id": res["scenario_id"],
                "scenario_name": name,
                "p5_log_dir": Path(p5_s["log_dir"]).name,
                "p6_log_dir": log_dir.name,
                "p6_sim_duration_s": p6_sum["steps"]["sim_duration_s"],
                "p5_active_tracks_max": p5_dt["active_tracks_max"],
                "p6_active_tracks_max": p6_dt["active_tracks_max"],
                "p5_detection_rate": p5_se.get("detection_rate"),
                "p6_detection_rate": p6_se.get("detection_rate"),
                "p6_same_dir_detection_rate": step_extras.get("same_dir_detection_rate_final"),
                "p5_track_continuity": p5_se.get("track_continuity"),
                "p6_track_continuity": p6_se.get("track_continuity"),
                "p6_same_dir_track_continuity": step_extras.get("same_dir_track_continuity_final"),
                "p5_id_switches": p5_se.get("id_switches"),
                "p6_id_switches": p6_se.get("id_switches"),
                "p5_track_fragments": p5_se.get("track_fragments"),
                "p6_track_fragments": p6_se.get("track_fragments"),
                "p6_reid_recoveries": step_extras.get("reid_recoveries"),
                "p6_duplicates_suppressed": step_extras.get("duplicates_suppressed"),
                "p6_max_wire_sumo_id_len": frame_extras.get("max_wire_sumo_id_len"),
                "p6_completed_forecasts": p6_de.get("completed_forecasts", 0),
                "p6_cv_ade_m": round(p6_de["cv_ade_m_mean"], 4) if p6_de.get("cv_ade_m_mean") is not None else "",
                "p6_lstm_v2_ade_m": round(p6_de["lstm_ade_m_mean"], 4) if p6_de.get("lstm_ade_m_mean") is not None else "",
                "p6_adaptive_v2_ade_m": round(p6_de["ade_m_mean"], 4) if p6_de.get("ade_m_mean") is not None else "",
                "p6_gru_v3_ade_m": v3_stats.get("gru_v3_ade_m", ""),
                "p6_gru_v3_fde_m": v3_stats.get("gru_v3_fde_m", ""),
                "p6_adaptive_v3_ade_m": v3_stats.get("adaptive_v3_ade_m", ""),
                "p6_adaptive_v3_fde_m": v3_stats.get("adaptive_v3_fde_m", ""),
                "p6_v3_picp_90": v3_stats.get("v3_picp_90", ""),
                "p6_v3_picp_95": v3_stats.get("v3_picp_95", ""),
                "p5_min_ttc_s": p5_saf.get("min_ttc_s"),
                "p6_min_ttc_s": p6_saf.get("min_ttc_s"),
                "p5_min_clearance_m": p5_saf.get("min_footprint_clearance_m"),
                "p6_min_clearance_m": p6_saf.get("min_footprint_clearance_m"),
                "p5_false_alarms": p5_saf.get("false_alarms_before_trigger"),
                "p6_false_alarms": p6_saf.get("false_alarms_before_trigger"),
                "p6_opp_filtered_mean": step_extras.get("opposing_filtered_tracks_mean"),
                "p6_opp_nonzero_risk": frame_extras.get("opposite_carriageway_nonzero_risk_obs"),
                "p6_risk_detection_delay_s": p6_saf.get("risk_detection_delay_s"),
                "p6_brake_response_delay_s": p6_saf.get("brake_response_delay_s"),
                "p6_interventions": p6_sum["planner_and_supervisor"].get("intervention_count"),
                "p5_mean_latency_ms": round(p5_lat["mean"], 2),
                "p6_mean_latency_ms": round(p6_lat["mean"], 2),
                "p5_p95_latency_ms": round(p5_lat["p95"], 2),
                "p6_p95_latency_ms": round(p6_lat["p95"], 2),
                "p6_max_latency_ms": round(p6_lat["max"], 2),
            }
        )

    pooled_pred = _evaluate_live_delayed_and_calibration(log_dirs)

    # Pooled P6 horizons
    pooled_horizons: dict[str, dict] = {}
    for h in HORIZONS_S:
        hk = f"{h:.1f}s"
        tot_n = 0
        sums = defaultdict(float)
        for r in scenario_results:
            hd = (r.get("p6_horizons") or {}).get(hk) or {}
            n = int(hd.get("count", 0))
            if n > 0 and hd.get("cv_error_m") is not None:
                tot_n += n
                for m in ("cv", "lstm", "adaptive", "v3", "adaptive_v3"):
                    sums[m] += n * float(hd[f"{m}_error_m"])
        pooled_horizons[hk] = {
            "count": tot_n,
            **{
                f"{m}_error_m": round(sums[m] / tot_n, 4) if tot_n else None
                for m in ("cv", "lstm", "adaptive", "v3", "adaptive_v3")
            },
        }

    # Global P6 acceptance targets check (exact, honest, never coerced)
    high_r = next(r for r in scenario_results if r["scenario_name"] == "high")
    dense_r = next(r for r in scenario_results if r["scenario_name"] == "dense_mixed")
    p5_high_se = p5_by_name["high"]["summary"]["sumo_track_eval"]
    p6_high_se = high_r["summary"]["sumo_track_eval"]
    p5_dense_se = p5_by_name["dense_mixed"]["summary"]["sumo_track_eval"]
    p6_dense_se = dense_r["summary"]["sumo_track_eval"]
    ov_pred = pooled_pred.get("overall") or {}
    targets = {
        "dense_detection_rate_ge_65pct": {
            "high": p6_high_se.get("detection_rate"),
            "dense_mixed": p6_dense_se.get("detection_rate"),
            "high_same_dir": high_r["p6_step_extras"].get("same_dir_detection_rate_final"),
            "dense_same_dir": dense_r["p6_step_extras"].get("same_dir_detection_rate_final"),
            "met_all_fov": bool(
                (p6_high_se.get("detection_rate") or 0) >= 0.65
                and (p6_dense_se.get("detection_rate") or 0) >= 0.65
            ),
        },
        "dense_track_continuity_ge_70pct": {
            "high": p6_high_se.get("track_continuity"),
            "dense_mixed": p6_dense_se.get("track_continuity"),
            "met_all_fov": bool(
                (p6_high_se.get("track_continuity") or 0) >= 0.70
                and (p6_dense_se.get("track_continuity") or 0) >= 0.70
            ),
        },
        "dense_p95_latency_lt_100ms": {
            "high_p95_ms": round(high_r["summary"]["latency_ms"]["p95"], 2),
            "dense_mixed_p95_ms": round(dense_r["summary"]["latency_ms"]["p95"], 2),
            "met": bool(
                high_r["summary"]["latency_ms"]["p95"] < 100.0
                and dense_r["summary"]["latency_ms"]["p95"] < 100.0
            ),
        },
        "opposite_carriageway_false_risk_zero": {
            "total_nonzero_obs": sum(
                r["p6_frame_extras"]["opposite_carriageway_nonzero_risk_obs"] for r in scenario_results
            ),
            "met": sum(
                r["p6_frame_extras"]["opposite_carriageway_nonzero_risk_obs"] for r in scenario_results
            ) == 0,
        },
        "id_switches_lower_than_p5": {
            "p5_total": sum(p5_by_name[n]["summary"]["sumo_track_eval"]["id_switches"] for n in SCENARIO_ORDER),
            "p6_total": sum(r["summary"]["sumo_track_eval"]["id_switches"] for r in scenario_results),
        },
        "fragments_lower_than_p5": {
            "p5_total": sum(p5_by_name[n]["summary"]["sumo_track_eval"]["track_fragments"] for n in SCENARIO_ORDER),
            "p6_total": sum(r["summary"]["sumo_track_eval"]["track_fragments"] for r in scenario_results),
        },
        "live_prediction_v3_vs_p5_lstm": {
            "p5_pooled_lstm_ade_m": p5_data["pooled_analysis"]["delayed_prediction_pooled"]["overall"]["lstm_ade_m"],
            "p6_pooled_gru_v3_ade_m": ov_pred.get("gru_v3_ade_m"),
            "p6_pooled_adaptive_v3_ade_m": ov_pred.get("adaptive_v3_ade_m"),
            "p6_pooled_cv_ade_m": ov_pred.get("cv_ade_m"),
        },
        "uncertainty_calibration_evaluated": (pooled_pred.get("live_v3_calibration") or {}).get("count", 0) > 0,
    }

    consolidated = {
        "scenarios": scenario_results,
        "pooled_analysis": {
            "delayed_prediction_and_calibration": pooled_pred,
            "horizons_pooled": pooled_horizons,
        },
        "p6_acceptance_targets": targets,
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    if csv_rows:
        with csv_out.open("w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    return consolidated


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate P6 live Webots + SUMO scenarios against P5 baseline.")
    parser.add_argument("--runs-json", type=Path, default=DEFAULT_RUNS_JSON)
    parser.add_argument("--json-out", type=Path, default=OUT_JSON)
    parser.add_argument("--csv-out", type=Path, default=OUT_CSV)
    args = parser.parse_args()
    out = evaluate_p6_suite(runs_json=args.runs_json, json_out=args.json_out, csv_out=args.csv_out)
    print(json.dumps(out["p6_acceptance_targets"], indent=2))
    print(json.dumps(out["pooled_analysis"]["delayed_prediction_and_calibration"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
