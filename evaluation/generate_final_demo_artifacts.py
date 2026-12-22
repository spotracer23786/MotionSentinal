"""Evaluate all P7 Stage C, D, E traffic closed-loop runs and generate assets/final_demo/ visuals."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_p7_traffic_demo import evaluate_traffic_run
from visualization.data_loader import ShadowExperimentLoader
from visualization.renderer import RenderConfig, render_dashboard_snapshot

EXP_DIR = PROJECT_ROOT / "experiments"
ASSETS_DIR = PROJECT_ROOT / "assets" / "final_demo"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = EXP_DIR / "P7_TRAFFIC_DEMO_RESULTS.json"

# Exact verified run mapping (preserving earlier pre-fix / loose-config runs separately)
VALIDATED_SPECS = [
    ("stage_c", "c1_constant", "p7t_c1_constant_20261221_214431", None),
    ("stage_c", "c2_gradual_decel", "p7t_c2_gradual_decel_20261221_214539", 7.0),
    ("stage_c", "c3_sudden_stop", "p7t_c3_sudden_stop_20261221_214642", 8.5),
    ("stage_c", "c4_restart", "p7t_c4_restart_20261221_214752", 6.0),
    ("stage_d", "d1_cutin", "p7t_d1_cutin_20261221_215310", 5.0),
    ("stage_d", "d1_cutin_repeat", "p7t_d1_cutin_repeat_20261221_215708", 5.0),
    ("stage_d", "d2_sudden_brake", "p7t_d2_sudden_brake_20261221_214948", 7.5),
    ("stage_d", "d3_lane_away", "p7t_d3_lane_away_20261221_215357", None),
    ("stage_d", "d4_merging", "p7t_d4_merging_20261221_215444", 4.5),
    ("stage_e", "e1_mixed", "p7t_e1_mixed_20261221_215547", 7.5),
    ("stage_e", "e1_mixed_repeat", "p7t_e1_mixed_repeat_20261221_215757", 7.5),
]

DIAGNOSTIC_RUNS = [
    ("stage_c_diag", "c1_constant_v0_unrecovered", "p7t_c1_constant_20261221_214143", None),
    ("stage_d_diag", "d1_cutin_early_far", "p7t_d1_cutin_20261221_214900", None),
    ("stage_d_diag", "d3_lane_away_early_pre_switch", "p7t_d3_lane_away_20261221_215049", None),
    ("stage_d_diag", "d4_merging_early_fast", "p7t_d4_merging_20261221_215136", 4.5),
]


def main() -> dict[str, Any]:
    results: dict[str, Any] = {
        "stage_c": [],
        "stage_d": [],
        "stage_e": [],
        "preserved_diagnostic_runs": [],
    }
    dfs: dict[str, pd.DataFrame] = {}

    for stage, key, dname, bt in VALIDATED_SPECS:
        dpath = EXP_DIR / dname
        rec = evaluate_traffic_run(dpath, brake_event_time_s=bt)
        rec["tag"] = key
        rec["passed"] = (
            rec["collisions"] == 0
            and rec["road_departures"] == 0
            and (rec["track_continuity"] is not None and rec["track_continuity"] >= 0.80)
        )
        results[stage].append(rec)
        dfs[key] = pd.read_csv(dpath / "traffic_cl_steps.csv")

    for stage, key, dname, bt in DIAGNOSTIC_RUNS:
        dpath = EXP_DIR / dname
        if dpath.is_dir():
            rec = evaluate_traffic_run(dpath, brake_event_time_s=bt)
            rec["tag"] = key
            results["preserved_diagnostic_runs"].append(rec)

    results["stage_c_passed"] = all(r["passed"] for r in results["stage_c"])
    results["stage_d_passed"] = all(r["passed"] for r in results["stage_d"])
    results["stage_e_passed"] = all(r["passed"] for r in results["stage_e"])

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 1. Stage C chart
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), dpi=180)
    c_meta = [
        ("c1_constant", "C1: Constant Lead Speed (8.0 m/s)", axes[0, 0]),
        ("c2_gradual_decel", "C2: Lead Gradual Deceleration", axes[0, 1]),
        ("c3_sudden_stop", "C3: Lead Sudden Braking & Full Stop", axes[1, 0]),
        ("c4_restart", "C4: Stop, Hold & Safe Restart", axes[1, 1]),
    ]
    for key, title, ax in c_meta:
        df = dfs[key]
        ax.plot(df["sim_time_s"], df["ego_speed_mps"], color="#2563eb", lw=2.0, label="Ego Speed (m/s)")
        ax.plot(df["sim_time_s"], df["lead_speed_mps"], color="#dc2626", ls="--", lw=1.6, label="Radar Lead Speed (m/s)")
        ax2 = ax.twinx()
        ax2.plot(df["sim_time_s"], df["following_distance_m"], color="#16a34a", ls=":", lw=1.6, label="Following Gap (m)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Speed (m/s)")
        ax2.set_ylabel("Gap (m)", color="#16a34a")
        ax.set_ylim(-0.5, 12.0)
        ax2.set_ylim(0, 70)
        ax.grid(alpha=0.25)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5)
    fig.suptitle("Stage C: Autonomous Lead-Vehicle Following (Webots Closed-Loop)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "01_stage_c_following_profiles.png", dpi=180)
    plt.close(fig)

    # 2. Stage D chart
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), dpi=180)
    d_meta = [
        ("d1_cutin", "D1: Cut-In Into Ego Lane", axes[0, 0]),
        ("d2_sudden_brake", "D2: Sudden Braking w/ Side Traffic", axes[0, 1]),
        ("d3_lane_away", "D3: Lead Lane-Change Out -> Downstream", axes[1, 0]),
        ("d4_merging", "D4: Controlled Lane Merge", axes[1, 1]),
    ]
    for key, title, ax in d_meta:
        df = dfs[key]
        ax.plot(df["sim_time_s"], df["ego_speed_mps"], color="#2563eb", lw=2.0, label="Ego Speed (m/s)")
        ax.plot(df["sim_time_s"], df["lead_speed_mps"], color="#dc2626", ls="--", lw=1.6, label="Radar Target Speed")
        ax2 = ax.twinx()
        ax2.plot(df["sim_time_s"], df["following_distance_m"], color="#16a34a", ls=":", lw=1.6, label="Following Gap (m)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Speed (m/s)")
        ax2.set_ylabel("Gap (m)", color="#16a34a")
        ax.set_ylim(-0.5, 13.0)
        ax2.set_ylim(0, 70)
        ax.grid(alpha=0.25)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5)
    fig.suptitle("Stage D: Controlled Traffic Interactions (Zero Collisions / Departures)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "02_stage_d_interactions.png", dpi=180)
    plt.close(fig)

    # 3. Stage E chart
    dfe = dfs["e1_mixed"]
    dfe2 = dfs["e1_mixed_repeat"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), dpi=180)
    axes[0].plot(dfe["sim_time_s"], dfe["ego_speed_mps"], color="#2563eb", lw=2.0, label="Ego Speed Run 1")
    axes[0].plot(dfe2["sim_time_s"], dfe2["ego_speed_mps"], color="#0ea5e9", ls="--", lw=1.5, label="Ego Speed Repeat")
    axes[0].plot(dfe["sim_time_s"], dfe["lead_speed_mps"], color="#dc2626", ls=":", lw=1.8, label="Lead Speed (Radar)")
    axes[0].set_title("Mixed-Traffic Closed-Loop Speed & Braking Recovery")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Speed (m/s)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(dfe["sim_time_s"], dfe["following_distance_m"], color="#16a34a", lw=2.0, label="Following Gap (m)")
    axes[1].plot(dfe["sim_time_s"], dfe["num_active_tracks"] * 4.0, color="#9333ea", ls="--", lw=1.4, label="Active Tracks x4")
    axes[1].set_title("Headway Maintenance & Multi-Class Track Count")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Distance (m) / Scaled Tracks")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Stage E: Limited Mixed-Traffic Demonstration (Car, Truck, Motorcycle, Bus, Opp. Traffic)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "03_stage_e_mixed_traffic.png", dpi=180)
    plt.close(fig)

    # 4-6. Live BEV Dashboard Snapshots using upgraded renderer
    snaps = [
        ("p7t_c4_restart_20261221_214752", 118, "04_bev_c4_braking_dashboard.png"),
        ("p7t_d1_cutin_20261221_215310", 95, "05_bev_d1_cutin_dashboard.png"),
        ("p7t_e1_mixed_20261221_215547", 120, "06_bev_e1_mixed_dashboard.png"),
    ]
    for dname, fidx, out_name in snaps:
        loader = ShadowExperimentLoader(EXP_DIR / dname)
        loader.poll_new_data()
        idx = min(fidx, max(0, len(loader.frames) - 1))
        fr = loader.get_frame(idx)
        tid = None
        if fr and fr.get("closed_loop") and fr["closed_loop"].get("lead_track_id") is not None:
            tid = int(fr["closed_loop"]["lead_track_id"])
        elif fr and fr.get("tracks"):
            tid = int(fr["tracks"][0]["track_id"])
        img = render_dashboard_snapshot(loader, idx, RenderConfig(), selected_track_id=tid)
        img.save(ASSETS_DIR / out_name)

    # 7. Prediction ADE & Latency summary
    all_recs = results["stage_c"] + [r for r in results["stage_d"] if r["tag"] != "d1_cutin_repeat"] + [results["stage_e"][0]]
    tags = [r["tag"] for r in all_recs]
    cv_ade = [r["prediction"]["cv_ade_m"] for r in all_recs]
    v3_ade = [r["prediction"]["gru_v3_ade_m"] for r in all_recs]
    lat_mean = [r["mean_step_latency_ms"] for r in all_recs]
    lat_p95 = [r["p95_step_latency_ms"] for r in all_recs]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), dpi=180)
    x = list(range(len(tags)))
    w = 0.36
    axes[0].bar([i - w / 2 for i in x], cv_ade, width=w, color="#64748b", label="Constant Velocity ADE")
    axes[0].bar([i + w / 2 for i in x], v3_ade, width=w, color="#06b6d4", label="GRU v3 ADE (3.0 s)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tags, rotation=28, ha="right", fontsize=8)
    axes[0].set_ylabel("3.0 s Forecast ADE (m)")
    axes[0].set_title("Delayed Prediction ADE Across Closed-Loop Traffic Runs")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar([i - w / 2 for i in x], lat_mean, width=w, color="#2563eb", label="Mean Step Latency (ms)")
    axes[1].bar([i + w / 2 for i in x], lat_p95, width=w, color="#f59e0b", label="P95 Step Latency (ms)")
    axes[1].axhline(100.0, color="#dc2626", ls="--", lw=1.2, label="100 ms Decision Budget")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tags, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_title("100 Hz Closed-Loop Control & 10 Hz Planning Latency")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Stage C-E Quantitative Prediction & Real-Time Performance", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "07_prediction_and_latency_summary.png", dpi=180)
    plt.close(fig)

    print("Saved:", OUT_JSON)
    print("Stage gates:", results["stage_c_passed"], results["stage_d_passed"], results["stage_e_passed"])
    return results


if __name__ == "__main__":
    main()
