"""Evaluate P7 Stage A 7-scenario live shadow runs (operational GRU_v3 + Stage A safety interfaces)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_p5_scenarios import (
    _extract_observed_trigger,
    evaluate_p5_run,
    evaluate_safety_and_responsiveness,
    load_shadow_frames,
)
from evaluation.evaluate_p6_live import SCENARIO_ORDER, _analyze_p6_frame_extras
from evaluation.evaluate_p66_live import _compute_missed_hazards

_ENV_RUNS = os.environ.get("ROADWISE_STAGE_A_RUNS_JSON")
DEFAULT_RUNS_JSON = (
    Path(_ENV_RUNS)
    if _ENV_RUNS
    else PROJECT_ROOT / "experiments" / "p7_stage_a_runs.json"
)
OUT_JSON = PROJECT_ROOT / "experiments" / "p7_stage_a_summary.json"


def evaluate_stage_a(runs_json: Path = DEFAULT_RUNS_JSON, out_json: Path = OUT_JSON) -> dict[str, Any]:
    runs_meta = json.loads(runs_json.read_text(encoding="utf-8"))
    scenarios = []
    all_passed = True

    for name in SCENARIO_ORDER:
        log_dir = Path(runs_meta[name]["log_dir"])
        man_path = PROJECT_ROOT / "simulation" / "webots" / "worlds" / "scenarios" / name / "scenario_manifest.json"
        res = evaluate_p5_run(log_dir, man_path)
        frames = load_shadow_frames(log_dir / "shadow_frames.jsonl")
        obs_t, _ = _extract_observed_trigger(name, frames)
        if obs_t is not None:
            res["safety_and_responsiveness"] = evaluate_safety_and_responsiveness(frames, trigger_time_s=obs_t)

        f_ext = _analyze_p6_frame_extras(frames)
        missed_hz = _compute_missed_hazards(frames)
        df = pd.read_csv(log_dir / "shadow_steps.csv")

        pred_srcs = df["planner_prediction_source"].fillna("missing").value_counts().to_dict() if "planner_prediction_source" in df else {}
        gru_steps = int(pred_srcs.get("gru_v3_calibrated", 0))
        bz_veto_cnt = int(df["blind_zone_vetoed"].astype(str).str.lower().isin(["true", "1"]).sum()) if "blind_zone_vetoed" in df else 0
        bz_left_states = df["blind_zone_left"].fillna("UNKNOWN").value_counts().to_dict() if "blind_zone_left" in df else {}
        bz_right_states = df["blind_zone_right"].fillna("UNKNOWN").value_counts().to_dict() if "blind_zone_right" in df else {}
        wd_estop_cnt = int(df["watchdog_estop"].astype(str).str.lower().isin(["true", "1"]).sum()) if "watchdog_estop" in df else 0
        cmd_valid_series = df["cmd_valid"].astype(str).str.lower().isin(["true", "1"]) if "cmd_valid" in df else pd.Series([True] * len(df))
        wd_estop_series = df["watchdog_estop"].astype(str).str.lower().isin(["true", "1"]) if "watchdog_estop" in df else pd.Series([False] * len(df))
        cmd_invalid_cnt = int((~cmd_valid_series).sum())
        non_estop_cmd_invalid_cnt = int(((~cmd_valid_series) & (~wd_estop_series)).sum())
        missed_closing_hz = int(
            sum(
                1
                for ex in missed_hz.get("missed_examples", [])
                if ex.get("min_same_ttc_s") is not None
            )
        )

        sum_d = res["summary"]
        se = sum_d["sumo_track_eval"]
        lat = sum_d["latency_ms"]
        de = sum_d["delayed_prediction_eval"]
        opp_nz = f_ext["opposite_carriageway_nonzero_risk_obs"]

        stage_a_ok = (
            float(sum_d["steps"]["sim_duration_s"]) >= 20.0
            and int(sum_d["steps"]["invalid_ego"]) == 0
            and opp_nz == 0
            and missed_closing_hz == 0
            and gru_steps > 0
            and non_estop_cmd_invalid_cnt == 0
        )
        all_passed = all_passed and stage_a_ok

        scenarios.append({
            "scenario_name": name,
            "log_dir": log_dir.name,
            "sim_duration_s": sum_d["steps"]["sim_duration_s"],
            "invalid_ego": sum_d["steps"]["invalid_ego"],
            "planner_prediction_sources": pred_srcs,
            "gru_v3_driven_steps": gru_steps,
            "blind_zone_left_states": bz_left_states,
            "blind_zone_right_states": bz_right_states,
            "blind_zone_vetoed_steps": bz_veto_cnt,
            "watchdog_estop_steps": wd_estop_cnt,
            "cmd_invalid_steps": cmd_invalid_cnt,
            "non_estop_cmd_invalid_steps": non_estop_cmd_invalid_cnt,
            "opposite_carriageway_nonzero_risk": opp_nz,
            "missed_hazard_steps": missed_hz["missed_hazard_steps"],
            "missed_closing_hazard_steps": missed_closing_hz,
            "missed_hazard_examples": missed_hz.get("missed_examples", []),
            "id_switches": se.get("id_switches"),
            "detection_rate": se.get("detection_rate"),
            "mean_latency_ms": round(lat["mean"], 2),
            "p95_latency_ms": round(lat["p95"], 2),
            "completed_forecasts": de.get("completed_forecasts", 0),
            "stage_a_scenario_passed": stage_a_ok,
        })

    out = {"stage_a_all_passed": all_passed, "scenarios": scenarios}
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    evaluate_stage_a()
