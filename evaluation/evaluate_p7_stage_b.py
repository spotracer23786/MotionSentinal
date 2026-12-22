"""Evaluate P7 Stage B closed-loop runs and assemble unified experiments/P7_FINAL_RESULTS.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXP_DIR = PROJECT_ROOT / "experiments"
STAGE_A_JSON = EXP_DIR / "p7_stage_a_summary.json"
CONFORMAL_JSON = EXP_DIR / "p7_conformal_test_eval.json"
OUT_JSON = EXP_DIR / "P7_FINAL_RESULTS.json"


def _summarize_stage_b_dir(run_dir: Path) -> dict[str, Any]:
    df = pd.read_csv(run_dir / "closed_loop_steps.csv")
    meta = json.loads((run_dir / "stage_b_run_summary.json").read_text(encoding="utf-8"))
    target_kmh = float(meta["target_speed_kmh"])

    c1 = df[(df["phase"] == "accel_and_cruise_1") & (df["sim_time_s"] >= 6.0)]
    c2 = df[(df["phase"] == "safe_restart_cruise_2") & (df["sim_time_s"] >= 18.0)]
    decel_end = df[df["phase"] == "controlled_decel"].tail(10)
    estop_rows = df[df["phase"] == "live_estop_and_hold"]
    estop_end = estop_rows.tail(10)

    c1_err = (c1["ego_speed_kmh"] - target_kmh) if len(c1) else pd.Series(dtype=float)
    c2_err = (c2["ego_speed_kmh"] - target_kmh) if len(c2) else pd.Series(dtype=float)

    # Travelled distance during E-stop braking (from E-stop start at 20.0s to speed <= 0.1 km/h)
    estop_x0 = float(estop_rows["ego_x"].iloc[0]) if len(estop_rows) else 0.0
    stopped = estop_rows[estop_rows["ego_speed_kmh"] <= 0.1]
    estop_stop_dist = abs(float(stopped["ego_x"].iloc[0]) - estop_x0) if len(stopped) else abs(float(estop_rows["ego_x"].iloc[-1]) - estop_x0)
    estop_stop_time = float(stopped["sim_time_s"].iloc[0]) - float(estop_rows["sim_time_s"].iloc[0]) if len(stopped) else None

    reasons = df["validation_reason"].value_counts().to_dict()
    estop_reasons = df["estop_reason"].value_counts().to_dict()
    all_in_bounds = bool(df["in_road_bounds"].all())
    finite_all = bool(
        np.isfinite(df[["ego_x", "ego_y", "ego_speed_kmh", "cmd_speed_kmh", "cmd_steering_rad"]]).all().all()
    )
    faults_verified = (
        reasons.get("NONFINITE_COMMAND", 0) > 0
        and reasons.get("STALE_COMMAND", 0) > 0
        and reasons.get("SENSOR_TIMEOUT", 0) > 0
        and reasons.get("WATCHDOG_PLANNER_TIMEOUT", 0) > 0
        and reasons.get("EXPLICIT_ESTOP_REQUEST", 0) > 0
    )

    c1_mae = round(float(c1_err.abs().mean()), 4) if len(c1) else None
    c2_mae = round(float(c2_err.abs().mean()), 4) if len(c2) else None
    passed = (
        all_in_bounds
        and finite_all
        and faults_verified
        and bool(df["estop_active"].iloc[-1])
        and float(estop_end["ego_speed_kmh"].mean()) <= 0.05
        and (c1_mae is not None and c1_mae <= 0.5)
        and (c2_mae is not None and c2_mae <= 0.5)
        and float(df["sim_time_s"].max()) >= 24.0
    )

    return {
        "tag": str(meta["tag"]),
        "run_dir": run_dir.name,
        "target_speed_kmh": target_kmh,
        "sim_duration_s": round(float(df["sim_time_s"].max()), 3),
        "total_steps": int(len(df)),
        "all_in_road_bounds": all_in_bounds,
        "all_finite_states": finite_all,
        "y_min_m": round(float(df["ego_y"].min()), 4),
        "y_max_m": round(float(df["ego_y"].max()), 4),
        "max_abs_lateral_err_m": round(float((df["ego_y"] - 6.875).abs().max()), 4),
        "max_abs_steering_rad": round(float(df["cmd_steering_rad"].abs().max()), 4),
        "startup_max_speed_kmh": round(float(df[df["phase"] == "startup_rest"]["ego_speed_kmh"].max()), 4),
        "cruise1_mean_kmh": round(float(c1["ego_speed_kmh"].mean()), 4) if len(c1) else None,
        "cruise1_mae_kmh": c1_mae,
        "cruise1_rmse_kmh": round(float(np.sqrt((c1_err ** 2).mean())), 4) if len(c1) else None,
        "decel_end_kmh": round(float(decel_end["ego_speed_kmh"].mean()), 4) if len(decel_end) else None,
        "cruise2_mean_kmh": round(float(c2["ego_speed_kmh"].mean()), 4) if len(c2) else None,
        "cruise2_mae_kmh": c2_mae,
        "estop_stopping_distance_m": round(float(estop_stop_dist), 3),
        "estop_stopping_time_s": round(float(estop_stop_time), 3) if estop_stop_time is not None else None,
        "estop_end_kmh": round(float(estop_end["ego_speed_kmh"].mean()), 4) if len(estop_end) else None,
        "estop_latched_at_end": bool(df["estop_active"].iloc[-1]),
        "faults_and_watchdog_verified": faults_verified,
        "validation_reason_counts": reasons,
        "estop_reason_counts": estop_reasons,
        "mean_step_latency_ms": round(float(df["step_latency_ms"].mean()), 3),
        "p95_step_latency_ms": round(float(df["step_latency_ms"].quantile(0.95)), 3),
        "stage_b_passed": passed,
    }


def main() -> dict[str, Any]:
    run_dirs = sorted(
        p for p in EXP_DIR.iterdir()
        if p.is_dir() and p.name.startswith("p7b_") and (p / "closed_loop_steps.csv").is_file()
    )
    stage_b_all = [_summarize_stage_b_dir(p) for p in run_dirs]
    # Primary latest validated run per tag (plus preserved earlier failure runs listed separately)
    by_tag_latest: dict[str, dict[str, Any]] = {}
    for rec in stage_b_all:
        by_tag_latest[rec["tag"]] = rec

    latest_list = [by_tag_latest[k] for k in ["5kmh", "10kmh", "10kmh_repeat", "15kmh"] if k in by_tag_latest]
    diagnostic_failures = [r for r in stage_b_all if r["run_dir"] not in {x["run_dir"] for x in latest_list}]

    stage_a = json.loads(STAGE_A_JSON.read_text(encoding="utf-8")) if STAGE_A_JSON.is_file() else {}
    conformal = json.loads(CONFORMAL_JSON.read_text(encoding="utf-8")) if CONFORMAL_JSON.is_file() else {}

    out = {
        "phase": "P7",
        "scope_restriction": "Stage A shadow + Stage B empty-highway closed-loop ONLY (Stages C-E not started)",
        "conformal_calibration_eval": conformal,
        "stage_a_shadow_eval": stage_a,
        "stage_b_closed_loop_validated": latest_list,
        "stage_b_all_passed": bool(latest_list and all(r["stage_b_passed"] for r in latest_list)),
        "stage_b_preserved_diagnostic_runs": diagnostic_failures,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "stage_a_all_passed": stage_a.get("stage_a_all_passed"),
        "stage_b_all_passed": out["stage_b_all_passed"],
        "validated_runs": [(r["tag"], r["run_dir"], r["stage_b_passed"]) for r in latest_list],
        "diagnostic_runs": [(r["tag"], r["run_dir"], r["stage_b_passed"]) for r in diagnostic_failures],
    }, indent=2))
    return out


if __name__ == "__main__":
    main()
