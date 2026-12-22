"""Generate all P6.6 visual evidence & P5/P6/P6.6 comparison charts under assets/p66/."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualization.app import export_headless_screenshot

ASSETS_P66 = PROJECT_ROOT / "assets" / "p66"
P5_JSON = PROJECT_ROOT / "experiments" / "p5_final_results.json"
P6_JSON = PROJECT_ROOT / "experiments" / "P6_FINAL_RESULTS.json"
P66_JSON = PROJECT_ROOT / "experiments" / "P66_FINAL_RESULTS.json"
OFFLINE_AUDIT_JSON = PROJECT_ROOT / "experiments" / "p66_offline_audit.json"
PROFILE_JSON = PROJECT_ROOT / "experiments" / "p66_stage_profile.json"


def _pick_upright_frame(log_dir: Path, name: str) -> tuple[int, int | None]:
    lines = (log_dir / "shadow_frames.jsonl").read_text(encoding="utf-8").splitlines()
    best_score = -1e9
    best_idx = min(60, max(0, len(lines) - 1))
    best_tid = None
    for idx, line in enumerate(lines):
        if idx < 25:
            continue
        fr = json.loads(line)
        t_s = float(fr.get("sim_time_s", 0.0))
        trs = fr.get("tracks") or []
        mature = [t for t in trs if t.get("mature")]
        coast = sum(1 for t in trs if t.get("coasting"))
        proposed = str((fr.get("planner") or {}).get("proposed_action", ""))
        ego_hdg = float((fr.get("ego") or {}).get("heading_rad", math.pi))
        is_upright = abs(abs(ego_hdg) - math.pi) < 0.35
        score = len(mature) * 3.0 + len(trs) + (25.0 if is_upright else -50.0)
        if proposed == "brake":
            score += 4.0
        if name == "occlusion" and coast > 0:
            score += 6.0
        if name == "sudden_brake" and t_s >= 7.0:
            score += 10.0 * len(mature) + (5.0 if proposed == "brake" else 0.0)
        if score > best_score:
            best_score = score
            best_idx = idx
            if mature:
                best_tid = int(mature[0]["track_id"])
            elif trs:
                best_tid = int(trs[0]["track_id"])
    return best_idx, best_tid


def generate_bev(p66_data: dict) -> list[str]:
    map_names = {
        "occlusion": "03_occlusion_recovery_bev.png",
        "dense_mixed": "04_dense_mixed_bev.png",
        "high": "05_high_density_bev.png",
        "moto_cutin": "10_moto_cutin_bev.png",
        "sudden_brake": "11_sudden_braking_bev.png",
        "lane_changes": "12_lane_changes_bev.png",
        "merging": "13_merging_bev.png",
    }
    saved = []
    for sc in p66_data["scenarios"]:
        n = sc["scenario_name"]
        if n not in map_names:
            continue
        ld = Path(sc["log_dir"])
        idx, tid = _pick_upright_frame(ld, n)
        out = ASSETS_P66 / map_names[n]
        export_headless_screenshot(ld, out, step_idx=idx, selected_track_id=tid, view_span_x_m=140.0)
        saved.append(str(out.relative_to(PROJECT_ROOT)))
    return saved


def generate_charts(p5_data: dict, p6_data: dict, p66_data: dict, off_data: dict, prof_data: dict) -> list[str]:
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.3})
    p5_m = {s["scenario_name"]: s for s in p5_data["scenarios"]}
    p6_m = {s["scenario_name"]: s for s in p6_data["scenarios"]}
    p66_l = p66_data["scenarios"]
    names = [s["scenario_name"] for s in p66_l]
    labels = ["S1 High", "S2 Moto", "S3 Brake", "S4 LaneChg", "S5 Merge", "S6 Occl", "S7 Mixed"]
    x = np.arange(len(names))
    w = 0.25
    saved = []

    # 01: Tracking Comparison (P5 vs P6 vs P6.6 Det Rate & Continuity)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    axes[0].bar(x - w, [p5_m[n]["summary"]["sumo_track_eval"]["detection_rate"] * 100 for n in names], w, label="P5 Det (All FOV)", color="#94a3b8")
    axes[0].bar(x, [p6_m[n]["summary"]["sumo_track_eval"]["detection_rate"] * 100 for n in names], w, label="P6 Det (All FOV)", color="#3b82f6")
    axes[0].bar(x + w, [s["summary"]["sumo_track_eval"]["detection_rate"] * 100 for s in p66_l], w, label="P6.6 Det (All FOV)", color="#16a34a")
    axes[0].plot(x + w, [(s["p66_step_extras"].get("same_dir_detection_rate_final") or 0) * 100 for s in p66_l], "ko--", label="P6.6 Same-Dir Det")
    axes[0].axhline(50.0, color="#f97316", linestyle="--", linewidth=1.1, label="50% Min Target")
    axes[0].axhline(65.0, color="#dc2626", linestyle=":", linewidth=1.1, label="65% Stretch")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("Detection Rate (%)")
    axes[0].set_title("Detection Rate Evolution: P5 vs P6 vs P6.6")
    axes[0].legend(fontsize=7.5)

    axes[1].bar(x - w, [p5_m[n]["summary"]["sumo_track_eval"]["track_continuity"] * 100 for n in names], w, label="P5 Cont", color="#94a3b8")
    axes[1].bar(x, [p6_m[n]["summary"]["sumo_track_eval"]["track_continuity"] * 100 for n in names], w, label="P6 Cont", color="#3b82f6")
    axes[1].bar(x + w, [s["summary"]["sumo_track_eval"]["track_continuity"] * 100 for s in p66_l], w, label="P6.6 Cont", color="#16a34a")
    axes[1].plot(x + w, [(s["p66_step_extras"].get("same_dir_track_continuity_final") or 0) * 100 for s in p66_l], "ko--", label="P6.6 Same-Dir Cont")
    axes[1].axhline(60.0, color="#f97316", linestyle="--", linewidth=1.1, label="60% Min Target")
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].set_ylabel("Track Continuity (%)")
    axes[1].set_title("Track Continuity: P5 vs P6 vs P6.6")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    p01 = ASSETS_P66 / "01_p5_p6_p66_tracking.png"
    fig.savefig(p01)
    plt.close(fig)
    saved.append(str(p01.relative_to(PROJECT_ROOT)))

    # 02: ID Switches & Fragmentation P5 -> P6 -> P6.6
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].bar(x - w, [p5_m[n]["summary"]["sumo_track_eval"]["id_switches"] for n in names], w, label="P5", color="#94a3b8")
    axes[0].bar(x, [p6_m[n]["summary"]["sumo_track_eval"]["id_switches"] for n in names], w, label="P6", color="#f97316")
    axes[0].bar(x + w, [s["summary"]["sumo_track_eval"]["id_switches"] for s in p66_l], w, label="P6.6", color="#16a34a")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("ID Switches")
    axes[0].set_title("Track ID Switches Across Scenarios: P5 -> P6 -> P6.6")
    axes[0].legend()

    axes[1].bar(x - w, [p5_m[n]["summary"]["sumo_track_eval"]["track_fragments"] for n in names], w, label="P5", color="#94a3b8")
    axes[1].bar(x, [p6_m[n]["summary"]["sumo_track_eval"]["track_fragments"] for n in names], w, label="P6", color="#f97316")
    axes[1].bar(x + w, [s["summary"]["sumo_track_eval"]["track_fragments"] for s in p66_l], w, label="P6.6", color="#16a34a")
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].set_ylabel("Track Fragments")
    axes[1].set_title("Track Fragmentation Across Scenarios: P5 -> P6 -> P6.6")
    axes[1].legend()
    fig.tight_layout()
    p02 = ASSETS_P66 / "02_id_switch_analysis.png"
    fig.savefig(p02)
    plt.close(fig)
    saved.append(str(p02.relative_to(PROJECT_ROOT)))

    # 06: Latency Distributions (P5/P6/P6.6 Live P95 + 13-stage stacked at N=1..64)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    axes[0].bar(x - w, [p5_m[n]["summary"]["latency_ms"]["p95"] for n in names], w, label="P5 P95", color="#ef4444")
    axes[0].bar(x, [p6_m[n]["summary"]["latency_ms"]["p95"] for n in names], w, label="P6 P95", color="#f59e0b")
    axes[0].bar(x + w, [s["summary"]["latency_ms"]["p95"] for s in p66_l], w, label="P6.6 P95", color="#16a34a")
    axes[0].axhline(100.0, color="#1e293b", linestyle="--", label="100 ms Dense Mixed Target")
    axes[0].axhline(150.0, color="#6366f1", linestyle=":", label="150 ms High-Density Target")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("P95 Latency (ms)")
    axes[0].set_title("Live P95 Shadow Latency: P5 vs P6 vs P6.6")
    axes[0].legend(fontsize=8)

    st = prof_data["stages"]
    nx = [r["tracks"] for r in st]
    axes[1].plot(nx, [r["complete_pipeline"]["mean_ms"] for r in st], "o-", label="Pipeline Mean (ms)", color="#2563eb")
    axes[1].plot(nx, [r["complete_pipeline"]["median_ms"] for r in st], "s--", label="Pipeline Median (ms)", color="#16a34a")
    axes[1].plot(nx, [r["complete_pipeline"]["p95_ms"] for r in st], "^-", label="Pipeline P95 (ms)", color="#ef4444")
    axes[1].plot(nx, [r["risk_evaluation"]["mean_ms"] for r in st], "d:", label="Risk Eval Mean (ms)", color="#9333ea")
    axes[1].axhline(100.0, color="#1e293b", linestyle="--")
    axes[1].set_xlabel("Fresh Mature Forward Tracks (N)")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_title("Controlled 13-Stage Pipeline Latency Scaling (1..64 Tracks)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p06 = ASSETS_P66 / "06_latency_distributions_p5_p6_p66.png"
    fig.savefig(p06)
    plt.close(fig)
    saved.append(str(p06.relative_to(PROJECT_ROOT)))

    # 07: GRU_v3 vs CV & LSTM_v2 (Offline + Live + Vehicle Classes)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    hw = off_data["highway_heldout_test"]["models"]
    ms = ["cv", "lstm_v2", "adaptive_v2", "gru_v3", "adaptive_v3"]
    mlbls = ["CV", "LSTM v2", "Adapt v2", "GRU v3", "Adapt v3"]
    cols = ["#64748b", "#ef4444", "#f97316", "#2563eb", "#16a34a"]
    axes[0].bar(mlbls, [hw[m]["ade_m"] for m in ms], color=cols)
    axes[0].set_title("Offline Highway Test (n=480)\nADE (m)")
    axes[0].set_ylabel("ADE (m)")
    axes[0].tick_params(axis="x", rotation=20)

    ov = p66_data["pooled_analysis"]["delayed_prediction_and_calibration"]["overall"]
    axes[1].bar(mlbls, [ov["cv_ade_m"], ov["lstm_ade_m"], ov["adaptive_ade_m"], ov["gru_v3_ade_m"], ov["adaptive_v3_ade_m"]], color=cols)
    axes[1].set_title(f"P6.6 Live Pooled (n={ov['count']})\nADE (m)")
    axes[1].tick_params(axis="x", rotation=20)

    by_c = p66_data["pooled_analysis"]["delayed_prediction_and_calibration"]["by_vehicle_class"]
    cnames = sorted(by_c.keys())
    cx = np.arange(len(cnames))
    axes[2].bar(cx - 0.2, [by_c[c]["cv_ade_m"] for c in cnames], 0.4, label="CV", color="#64748b")
    axes[2].bar(cx + 0.2, [by_c[c]["gru_v3_ade_m"] for c in cnames], 0.4, label="GRU v3", color="#2563eb")
    axes[2].set_xticks(cx, cnames, rotation=20)
    axes[2].set_title("Live ADE by Vehicle Class (CV vs GRU_v3)")
    axes[2].legend()
    fig.tight_layout()
    p07 = ASSETS_P66 / "07_gru_v3_vs_cv_prediction.png"
    fig.savefig(p07)
    plt.close(fig)
    saved.append(str(p07.relative_to(PROJECT_ROOT)))

    # 08: Uncertainty Calibration (Horizon Offline + Live Reliability + Coasting)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    noms = [0.50, 0.80, 0.90, 0.95]
    ok = ["50%", "80%", "90%", "95%"]
    lk = ["0.50", "0.80", "0.90", "0.95"]
    hw_c = off_data["highway_heldout_test"]["calibration_overall"]["final_step_picp"]
    av_c = off_data["argoverse2_heldout_test"]["calibration_overall"]["final_step_picp"]
    lv_c = p66_data["pooled_analysis"]["delayed_prediction_and_calibration"]["live_v3_calibration"]["picp_final_step"]
    axes[0].plot([0.45, 1.0], [0.45, 1.0], "k--", label="Ideal")
    axes[0].plot(noms, [hw_c[k] for k in ok], "o-", label="Highway Test t=3s (n=480)", color="#2563eb")
    axes[0].plot(noms, [av_c[k] for k in ok], "s-", label="AV2 Test t=3s (n=300)", color="#16a34a")
    axes[0].plot(noms, [lv_c[k] for k in lk], "^-", label=f"P6.6 Live Pooled (n={ov['count']})", color="#f97316")
    axes[0].set_xlabel("Nominal 2D Confidence Level")
    axes[0].set_ylabel("Empirical Coverage (PICP)")
    axes[0].set_title("RoadwiseGRU_v3 2D Uncertainty Calibration")
    axes[0].legend(fontsize=8)

    hz_c = off_data["highway_heldout_test"]["calibration_by_horizon"]
    hs = ["0.5s", "1.0s", "2.0s", "3.0s"]
    axes[1].plot(hs, [hz_c[h]["picp"]["90%"]["empirical_coverage"] * 100 for h in hs], "o-", label="Highway 90% PICP (%)", color="#2563eb")
    axes[1].axhline(90.0, color="#1e293b", linestyle="--", label="Nominal 90%")
    av_hz = off_data["argoverse2_heldout_test"]["calibration_by_horizon"]
    axes[1].plot(hs, [av_hz[h]["picp"]["90%"]["empirical_coverage"] * 100 for h in hs], "s-", label="AV2 90% PICP (%)", color="#16a34a")
    axes[1].set_ylim(75, 100)
    axes[1].set_xlabel("Forecast Horizon")
    axes[1].set_ylabel("90% Empirical Coverage (%)")
    axes[1].set_title("Calibration Stability Across Forecast Horizons")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p08 = ASSETS_P66 / "08_uncertainty_calibration_p66.png"
    fig.savefig(p08)
    plt.close(fig)
    saved.append(str(p08.relative_to(PROJECT_ROOT)))

    # 09: Safety False Alarms & Opposite Risk
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].bar(x - w, [p5_m[n]["safety_and_responsiveness"]["false_alarms_before_trigger"] for n in names], w, label="P5 False Alarms", color="#ef4444")
    axes[0].bar(x, [p6_m[n]["safety_and_responsiveness"]["false_alarms_before_trigger"] for n in names], w, label="P6 False Alarms", color="#f59e0b")
    axes[0].bar(x + w, [s["safety_and_responsiveness"]["false_alarms_before_trigger"] for s in p66_l], w, label="P6.6 False Alarms", color="#2563eb")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("Pre-Trigger Count")
    axes[0].set_title("Pre-Trigger Risk False Alarms: P5 vs P6 vs P6.6")
    axes[0].legend()

    opp_cnt = [s["p66_frame_extras"]["opposite_track_observations"] for s in p66_l]
    opp_nz = [s["p66_frame_extras"]["opposite_carriageway_nonzero_risk_obs"] for s in p66_l]
    missed_h = [s["p66_missed_hazards"]["missed_hazard_steps"] for s in p66_l]
    axes[1].bar(x - w / 2, opp_cnt, w, label="Opposite-Dir Obs Filtered", color="#94a3b8")
    axes[1].bar(x + w / 2, opp_nz, w, label="Opposite-Dir Risk Leak (P6.6)", color="#16a34a")
    axes[1].plot(x, missed_h, "ro--", label="Same-Dir Missed Hazard Steps")
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Carriageway Isolation & Same-Dir Hazard Audit")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p09 = ASSETS_P66 / "09_safety_false_alarms_and_risk.png"
    fig.savefig(p09)
    plt.close(fig)
    saved.append(str(p09.relative_to(PROJECT_ROOT)))

    return saved


def main() -> int:
    ASSETS_P66.mkdir(parents=True, exist_ok=True)
    p5_d = json.loads(P5_JSON.read_text(encoding="utf-8"))
    p6_d = json.loads(P6_JSON.read_text(encoding="utf-8"))
    p66_d = json.loads(P66_JSON.read_text(encoding="utf-8"))
    off_d = json.loads(OFFLINE_AUDIT_JSON.read_text(encoding="utf-8"))
    prof_d = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))

    bev = generate_bev(p66_d)
    charts = generate_charts(p5_d, p6_d, p66_d, off_d, prof_d)
    print(json.dumps({"bev": bev, "charts": charts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
