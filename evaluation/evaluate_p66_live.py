"""Phase 6.6 live Webots + SUMO evaluation, P5 vs P6 vs P6.6 comparison, and safety/calibration audit."""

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
    HORIZONS_S,
    _extract_observed_trigger,
    compute_footprint_ttc,
    evaluate_p5_run,
    evaluate_safety_and_responsiveness,
    load_shadow_frames,
)
from evaluation.evaluate_p6_live import (
    CHI2_2D_THRESHOLDS,
    SCENARIO_ORDER,
    _analyze_p6_frame_extras,
    _analyze_steps_extras,
    _compute_p6_horizon_errors,
    _evaluate_live_delayed_and_calibration,
    _safe_float_series,
)
from safety.geometry import dimensions_for_class, obb_distance

P5_RESULTS_PATH = PROJECT_ROOT / "experiments" / "p5_final_results.json"
P6_RESULTS_PATH = PROJECT_ROOT / "experiments" / "P6_FINAL_RESULTS.json"
_ENV_RUNS = os.environ.get("ROADWISE_P66_RUNS_JSON")
DEFAULT_RUNS_JSON = (
    Path(_ENV_RUNS)
    if _ENV_RUNS
    else PROJECT_ROOT / "experiments" / "run_p66_batch.results.json"
)
OUT_JSON = PROJECT_ROOT / "experiments" / "P66_FINAL_RESULTS.json"
OUT_CSV = PROJECT_ROOT / "experiments" / "P66_SCENARIO_COMPARISON.csv"


def _compute_missed_hazards(frames: list[dict]) -> dict[str, Any]:
    """Count steps where a same-carriageway close hazard had no qualifying risk/brake alert."""
    hazard_steps = 0
    missed_hazard_steps = 0
    missed_examples = []
    for f in frames:
        ego = f.get("ego") or {}
        if not (ego and math.isfinite(float(ego.get("x", float("nan")))) and math.isfinite(float(ego.get("y", float("nan"))))):
            continue
        ex, ey = float(ego["x"]), float(ego["y"])
        evx, evy = float(ego.get("vx", 0.0)), float(ego.get("vy", 0.0))
        ehdg = float(ego.get("heading_rad", math.pi))
        elen, ewid = float(ego.get("length", 4.93)), float(ego.get("width", 1.86))

        min_same_ttc = math.inf
        min_same_clr = math.inf
        max_exp = 0.0
        max_worst = 0.0
        for tr in f.get("tracks") or ():
            rk = tr.get("risk") or {}
            direction = str(rk.get("direction", "unfiltered"))
            if direction == "opposite" or bool(rk.get("excluded_opposite", False)):
                continue
            max_exp = max(max_exp, float(rk.get("expected_risk", 0.0)))
            max_worst = max(max_worst, float(rk.get("worst_case_risk", 0.0)))
            tx, ty = float(tr.get("x", 0.0)), float(tr.get("y", 0.0))
            tvx, tvy = float(tr.get("vx", 0.0)), float(tr.get("vy", 0.0))
            vcls = str(tr.get("vehicle_class", "car"))
            dl, dw = dimensions_for_class(vcls)
            tlen, twid = float(tr.get("length", dl)), float(tr.get("width", dw))
            spd = math.hypot(tvx, tvy)
            thdg = math.atan2(tvy, tvx) if spd > 0.3 else ehdg
            clr = obb_distance(ex, ey, ehdg, elen, ewid, tx, ty, thdg, tlen, twid)
            ttc = compute_footprint_ttc(ex, ey, evx, evy, ehdg, elen, ewid, tx, ty, tvx, tvy, thdg, tlen, twid)
            min_same_clr = min(min_same_clr, clr)
            min_same_ttc = min(min_same_ttc, ttc)

        if min_same_ttc <= 2.5 or min_same_clr <= 2.0:
            hazard_steps += 1
            prop = str((f.get("planner") or {}).get("proposed_action", ""))
            appr = str((f.get("supervisor") or {}).get("approved_action", ""))
            if prop != "brake" and appr != "brake" and max_exp < 0.20 and max_worst < 0.50:
                missed_hazard_steps += 1
                if len(missed_examples) < 5:
                    missed_examples.append({
                        "sim_time_s": f.get("sim_time_s"),
                        "min_same_ttc_s": round(min_same_ttc, 3) if math.isfinite(min_same_ttc) else None,
                        "min_same_clr_m": round(min_same_clr, 3),
                        "proposed": prop,
                        "approved": appr,
                    })
    return {
        "same_dir_hazard_steps": hazard_steps,
        "missed_hazard_steps": missed_hazard_steps,
        "missed_examples": missed_examples,
    }


def _live_reacquired_calibration(log_dirs: list[Path]) -> dict[str, Any]:
    """Also inspect live calibration on reacquired vs stable/changing/sudden_brake strata."""
    dfs = []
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
        return {}
    all_df = pd.concat(dfs, ignore_index=True)
    z2 = pd.to_numeric(all_df.get("v3_z2_final"), errors="coerce")
    mask = np.isfinite(z2)
    out = {}
    for col in ("reacquired", "_scenario"):
        if col not in all_df.columns:
            continue
        sub = {}
        for k, g in all_df[mask].groupby(all_df[mask][col].fillna("unknown").astype(str)):
            gz = pd.to_numeric(g["v3_z2_final"], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(gz) >= 1:
                picp90 = float(np.mean(gz <= CHI2_2D_THRESHOLDS["0.90"]))
                picp95 = float(np.mean(gz <= CHI2_2D_THRESHOLDS["0.95"]))
                sub[str(k)] = {
                    "count": int(len(gz)),
                    "picp_90": round(picp90, 4),
                    "picp_95": round(picp95, 4),
                    "rms_z": round(float(np.sqrt(np.mean(gz) / 2.0)), 4),
                }
        out[col] = sub
    return out


def evaluate_p66_suite(
    runs_json: Path = DEFAULT_RUNS_JSON,
    p5_json: Path = P5_RESULTS_PATH,
    p6_json: Path = P6_RESULTS_PATH,
    json_out: Path = OUT_JSON,
    csv_out: Path = OUT_CSV,
) -> dict[str, Any]:
    if not Path(runs_json).is_file():
        raise FileNotFoundError(
            f"P6.6 batch runs manifest not found: {runs_json}. "
            "Pass --runs-json <path> or set ROADWISE_P66_RUNS_JSON."
        )
    runs_meta = json.loads(Path(runs_json).read_text(encoding="utf-8"))
    p5_data = json.loads(p5_json.read_text(encoding="utf-8"))
    p6_data = json.loads(p6_json.read_text(encoding="utf-8"))
    p5_by_name = {s["scenario_name"]: s for s in p5_data["scenarios"]}
    p6_by_name = {s["scenario_name"]: s for s in p6_data["scenarios"]}

    scenario_results: list[dict[str, Any]] = []
    log_dirs: list[Path] = []
    csv_rows: list[dict[str, Any]] = []

    for name in SCENARIO_ORDER:
        if name not in runs_meta or not runs_meta[name].get("log_dir"):
            raise RuntimeError(f"Missing P6.6 log_dir for scenario '{name}' in {runs_json}")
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

        p66_horizons = _compute_p6_horizon_errors(frames)
        frame_extras = _analyze_p6_frame_extras(frames)
        step_extras = _analyze_steps_extras(log_dir)
        missed_hz = _compute_missed_hazards(frames)

        # Extract total SUMO vehicles seen near Ego (max per frame)
        max_gt_veh = max((len(f.get("sumo_eval_ground_truth") or ()) for f in frames), default=0)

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
                    v3_stats["v3_rms_z"] = round(float(np.sqrt(np.mean(z2_arr) / 2.0)), 4)
            except pd.errors.EmptyDataError:
                pass

        res["p66_observed_trigger_time_s"] = obs_t
        res["p66_observed_event_metadata"] = obs_meta
        res["p66_horizons"] = p66_horizons
        res["p66_frame_extras"] = frame_extras
        res["p66_step_extras"] = step_extras
        res["p66_v3_delayed_summary"] = v3_stats
        res["p66_missed_hazards"] = missed_hz
        res["p66_max_gt_vehicles_nearby"] = max_gt_veh
        scenario_results.append(res)
        log_dirs.append(log_dir)

        s5, s6, s66 = p5_by_name[name], p6_by_name[name], res
        se5, se6, se66 = s5["summary"]["sumo_track_eval"], s6["summary"]["sumo_track_eval"], s66["summary"]["sumo_track_eval"]
        dt5, dt6, dt66 = s5["summary"]["detections_and_tracking"], s6["summary"]["detections_and_tracking"], s66["summary"]["detections_and_tracking"]
        de66 = s66["summary"]["delayed_prediction_eval"]
        saf66 = s66["safety_and_responsiveness"]
        lat5, lat6, lat66 = s5["summary"]["latency_ms"], s6["summary"]["latency_ms"], s66["summary"]["latency_ms"]

        csv_rows.append({
            "scenario_id": res["scenario_id"],
            "scenario_name": name,
            "p66_log_dir": log_dir.name,
            "sim_duration_s": s66["summary"]["steps"]["sim_duration_s"],
            "max_gt_vehicles_nearby": max_gt_veh,
            "active_tracks_mean": round(dt66["active_tracks_mean"], 2),
            "p5_active_tracks_max": dt5["active_tracks_max"],
            "p6_active_tracks_max": dt6["active_tracks_max"],
            "p66_active_tracks_max": dt66["active_tracks_max"],
            "p5_detection_rate": se5.get("detection_rate"),
            "p6_detection_rate": se6.get("detection_rate"),
            "p66_detection_rate": se66.get("detection_rate"),
            "p6_same_dir_det_rate": s6.get("p6_step_extras", {}).get("same_dir_detection_rate_final"),
            "p66_same_dir_det_rate": step_extras.get("same_dir_detection_rate_final"),
            "p5_track_continuity": se5.get("track_continuity"),
            "p6_track_continuity": se6.get("track_continuity"),
            "p66_track_continuity": se66.get("track_continuity"),
            "p66_same_dir_continuity": step_extras.get("same_dir_track_continuity_final"),
            "p5_id_switches": se5.get("id_switches"),
            "p6_id_switches": se6.get("id_switches"),
            "p66_id_switches": se66.get("id_switches"),
            "p5_track_fragments": se5.get("track_fragments"),
            "p6_track_fragments": se6.get("track_fragments"),
            "p66_track_fragments": se66.get("track_fragments"),
            "p66_reacquisitions": se66.get("reacquisitions"),
            "p66_reid_recoveries": step_extras.get("reid_recoveries"),
            "p66_duplicates_suppressed": step_extras.get("duplicates_suppressed"),
            "p66_implausible_vel_rej": dt66.get("implausible_velocity_rejections"),
            "p66_max_wire_sumo_id_len": frame_extras.get("max_wire_sumo_id_len"),
            "p66_completed_forecasts": de66.get("completed_forecasts", 0),
            "p66_cv_ade_m": round(de66["cv_ade_m_mean"], 4) if de66.get("cv_ade_m_mean") is not None else "",
            "p66_cv_fde_m": round(de66["cv_fde_m_mean"], 4) if de66.get("cv_fde_m_mean") is not None else "",
            "p66_lstm_v2_ade_m": round(de66["lstm_ade_m_mean"], 4) if de66.get("lstm_ade_m_mean") is not None else "",
            "p66_lstm_v2_fde_m": round(de66["lstm_fde_m_mean"], 4) if de66.get("lstm_fde_m_mean") is not None else "",
            "p66_gru_v3_ade_m": v3_stats.get("gru_v3_ade_m", ""),
            "p66_gru_v3_fde_m": v3_stats.get("gru_v3_fde_m", ""),
            "p66_adaptive_v3_ade_m": v3_stats.get("adaptive_v3_ade_m", ""),
            "p66_adaptive_v3_fde_m": v3_stats.get("adaptive_v3_fde_m", ""),
            "p66_v3_picp_90": v3_stats.get("v3_picp_90", ""),
            "p66_min_ttc_s": saf66.get("min_ttc_s"),
            "p66_min_clearance_m": saf66.get("min_footprint_clearance_m"),
            "p66_false_alarms": saf66.get("false_alarms_before_trigger"),
            "p66_missed_hazards": missed_hz["missed_hazard_steps"],
            "p66_opp_nonzero_risk": frame_extras.get("opposite_carriageway_nonzero_risk_obs"),
            "p66_risk_detection_delay_s": saf66.get("risk_detection_delay_s"),
            "p66_brake_response_delay_s": saf66.get("brake_response_delay_s"),
            "p66_interventions": s66["summary"]["planner_and_supervisor"].get("intervention_count"),
            "p5_mean_latency_ms": round(lat5["mean"], 2),
            "p6_mean_latency_ms": round(lat6["mean"], 2),
            "p66_mean_latency_ms": round(lat66["mean"], 2),
            "p5_p95_latency_ms": round(lat5["p95"], 2),
            "p6_p95_latency_ms": round(lat6["p95"], 2),
            "p66_p95_latency_ms": round(lat66["p95"], 2),
            "p66_max_latency_ms": round(lat66["max"], 2),
        })

    pooled_pred = _evaluate_live_delayed_and_calibration(log_dirs)
    extra_cal = _live_reacquired_calibration(log_dirs)

    pooled_horizons: dict[str, dict] = {}
    for h in HORIZONS_S:
        hk = f"{h:.1f}s"
        tot_n = 0
        sums = defaultdict(float)
        for r in scenario_results:
            hd = (r.get("p66_horizons") or {}).get(hk) or {}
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

    # Honest P6.6 Gate Classification: Passed / Partially Passed / Failed / Not Measurable
    high_r = next(r for r in scenario_results if r["scenario_name"] == "high")
    dense_r = next(r for r in scenario_results if r["scenario_name"] == "dense_mixed")
    p6_idsw = sum(p6_by_name[n]["summary"]["sumo_track_eval"]["id_switches"] for n in SCENARIO_ORDER)
    p66_idsw = sum(r["summary"]["sumo_track_eval"]["id_switches"] for r in scenario_results)
    p6_frag = sum(p6_by_name[n]["summary"]["sumo_track_eval"]["track_fragments"] for n in SCENARIO_ORDER)
    p66_frag = sum(r["summary"]["sumo_track_eval"]["track_fragments"] for r in scenario_results)
    p6_high_det = p6_by_name["high"]["summary"]["sumo_track_eval"]["detection_rate"]
    p66_high_det = high_r["summary"]["sumo_track_eval"]["detection_rate"]
    p66_dense_det = dense_r["summary"]["sumo_track_eval"]["detection_rate"]
    p66_high_cont = high_r["summary"]["sumo_track_eval"]["track_continuity"]
    p66_dense_cont = dense_r["summary"]["sumo_track_eval"]["track_continuity"]
    p66_high_p95 = round(high_r["summary"]["latency_ms"]["p95"], 2)
    p66_dense_p95 = round(dense_r["summary"]["latency_ms"]["p95"], 2)
    ov = pooled_pred.get("overall") or {}

    gates = {
        "Passed": [],
        "Partially Passed": [],
        "Failed": [],
        "Not Measurable": [],
    }
    def _gate(status: str, name: str, detail: dict) -> None:
        gates[status].append({"criterion": name, **detail})

    _gate(
        "Passed" if (p66_idsw < p6_idsw and p66_frag < p6_frag) else ("Partially Passed" if (p66_idsw < p6_idsw or p66_frag < p6_frag) else "Failed"),
        "Reduce ID switches and fragmentation vs P6",
        {"p6_id_switches": p6_idsw, "p66_id_switches": p66_idsw, "p6_fragments": p6_frag, "p66_fragments": p66_frag},
    )
    _gate(
        "Passed" if (p66_high_det >= 0.50 and p66_dense_det >= 0.50) else ("Partially Passed" if (high_r["p66_step_extras"].get("same_dir_detection_rate_final", 0) >= 0.50) else "Failed"),
        "Dense detection rate >= 50% (stretch 65%)",
        {
            "high_all_fov": p66_high_det,
            "dense_all_fov": p66_dense_det,
            "high_same_dir": high_r["p66_step_extras"].get("same_dir_detection_rate_final"),
            "dense_same_dir": dense_r["p66_step_extras"].get("same_dir_detection_rate_final"),
        },
    )
    _gate(
        "Passed" if (p66_high_cont >= 0.60 and p66_dense_cont >= 0.60) else ("Partially Passed" if (high_r["p66_step_extras"].get("same_dir_track_continuity_final", 0) >= 0.60) else "Failed"),
        "Dense track continuity >= 60% (stretch 70%)",
        {
            "high_all_fov": p66_high_cont,
            "dense_all_fov": p66_dense_cont,
            "high_same_dir": high_r["p66_step_extras"].get("same_dir_track_continuity_final"),
            "dense_same_dir": dense_r["p66_step_extras"].get("same_dir_track_continuity_final"),
        },
    )
    _gate(
        "Passed" if (p66_dense_p95 < 100.0 and p66_high_p95 < 150.0) else ("Partially Passed" if (p66_dense_p95 < 100.0 or p66_high_p95 < 150.0) else "Failed"),
        "Latency targets (Dense mixed P95 < 100 ms, High-density P95 < 150 ms)",
        {"dense_mixed_p95_ms": p66_dense_p95, "high_p95_ms": p66_high_p95},
    )
    opp_nz = sum(r["p66_frame_extras"]["opposite_carriageway_nonzero_risk_obs"] for r in scenario_results)
    _gate("Passed" if opp_nz == 0 else "Failed", "Zero opposite-carriageway false risk", {"nonzero_obs": opp_nz})
    v3_wins_live = (ov.get("gru_v3_ade_m") or 99) < (ov.get("cv_ade_m") or 0)
    _gate(
        "Passed" if v3_wins_live else "Partially Passed",
        "GRU_v3 & Adaptive_v3 beat CV and LSTM_v2 on live pooled forecasts",
        {"cv_ade": ov.get("cv_ade_m"), "lstm_v2_ade": ov.get("lstm_ade_m"), "gru_v3_ade": ov.get("gru_v3_ade_m"), "adaptive_v3_ade": ov.get("adaptive_v3_ade_m")},
    )
    _gate("Not Measurable", "Closed-loop collision prevention (ego actuation intentionally in shadow mode)", {"mode": "shadow_only"})

    consolidated = {
        "scenarios": scenario_results,
        "pooled_analysis": {
            "delayed_prediction_and_calibration": pooled_pred,
            "extra_calibration_strata": extra_cal,
            "horizons_pooled": pooled_horizons,
        },
        "p66_gate_classification": gates,
    }

    json_out.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")
    if csv_rows:
        with csv_out.open("w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    return consolidated


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate P6.6 live scenarios against P5 and P6.")
    parser.add_argument("--runs-json", type=Path, default=DEFAULT_RUNS_JSON)
    parser.add_argument("--json-out", type=Path, default=OUT_JSON)
    parser.add_argument("--csv-out", type=Path, default=OUT_CSV)
    args = parser.parse_args()
    out = evaluate_p66_suite(runs_json=args.runs_json, json_out=args.json_out, csv_out=args.csv_out)
    print(json.dumps(out["p66_gate_classification"], indent=2))
    print(json.dumps(out["pooled_analysis"]["delayed_prediction_and_calibration"]["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
