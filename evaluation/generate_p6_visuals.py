"""Generate all 12 Phase 6 visual assets under assets/p6/ from real simulation & benchmark outputs."""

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

ASSETS_P6 = PROJECT_ROOT / "assets" / "p6"
P6_RESULTS_JSON = PROJECT_ROOT / "experiments" / "P6_FINAL_RESULTS.json"
P5_RESULTS_JSON = PROJECT_ROOT / "experiments" / "p5_final_results.json"
OFFLINE_JSON = PROJECT_ROOT / "experiments" / "p6_offline_prediction_and_calibration.json"
BENCH_JSON = PROJECT_ROOT / "experiments" / "p6_runtime_benchmark.json"


def _pick_best_frame(log_dir: Path, name: str) -> tuple[int, int | None]:
    lines = (log_dir / "shadow_frames.jsonl").read_text(encoding="utf-8").splitlines()
    best_score = -1.0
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
        is_upright = abs(abs(ego_hdg) - 3.14159265) < 0.35
        score = len(mature) * 3.0 + len(trs) + (25.0 if is_upright else -50.0)
        if proposed == "brake":
            score += 4.0
        if name == "occlusion" and coast > 0:
            score += 6.0
        if name == "sudden_brake" and t_s >= 7.0:
            score += 10.0 * len(mature) + (5.0 if proposed == "brake" else 0.0)
        if name == "moto_cutin" and any("moto" in str(t.get("eval_sumo_id", "")) or t.get("vehicle_class") == "motorcycle" for t in trs):
            score += 6.0
        if score > best_score:
            best_score = score
            best_idx = idx
            if name == "moto_cutin":
                motos = [t for t in trs if t.get("vehicle_class") == "motorcycle" and t.get("mature")]
                if motos:
                    best_tid = int(motos[0]["track_id"])
                    continue
            if mature:
                best_tid = int(mature[0]["track_id"])
            elif trs:
                best_tid = int(trs[0]["track_id"])
    return best_idx, best_tid


def generate_bev_screenshots(p6_data: dict) -> list[str]:
    map_names = {
        "high": "01_dense_tracking_improved.png",
        "occlusion": "02_occlusion_reid.png",
        "moto_cutin": "03_motorcycle_cutin.png",
        "sudden_brake": "04_sudden_braking.png",
        "lane_changes": "05_multi_lane_changes.png",
        "merging": "06_vehicle_merging.png",
        "dense_mixed": "07_dense_mixed_traffic.png",
    }
    saved = []
    for sc in p6_data["scenarios"]:
        name = sc["scenario_name"]
        if name not in map_names:
            continue
        ld = Path(sc["log_dir"])
        idx, tid = _pick_best_frame(ld, name)
        out = ASSETS_P6 / map_names[name]
        export_headless_screenshot(ld, out, step_idx=idx, selected_track_id=tid, view_span_x_m=140.0)
        saved.append(str(out.relative_to(PROJECT_ROOT)))
    return saved


def generate_charts(p5_data: dict, p6_data: dict, offline_data: dict, bench_data: dict) -> list[str]:
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.3})
    p5_map = {s["scenario_name"]: s for s in p5_data["scenarios"]}
    p6_list = p6_data["scenarios"]
    names = [s["scenario_name"] for s in p6_list]
    labels = ["S1 High", "S2 Moto", "S3 Brake", "S4 LaneChg", "S5 Merge", "S6 Occl", "S7 Mixed"]
    x = np.arange(len(names))
    saved = []

    # 08: P5 vs P6 Tracking Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    w = 0.27
    p5_det = [p5_map[n]["summary"]["sumo_track_eval"]["detection_rate"] * 100 for n in names]
    p6_det = [s["summary"]["sumo_track_eval"]["detection_rate"] * 100 for s in p6_list]
    p6_sd = [(s["p6_step_extras"].get("same_dir_detection_rate_final") or 0) * 100 for s in p6_list]
    axes[0].bar(x - w, p5_det, w, label="P5 Detection Rate (All FOV)", color="#64748b")
    axes[0].bar(x, p6_det, w, label="P6 Detection Rate (All FOV)", color="#2563eb")
    axes[0].bar(x + w, p6_sd, w, label="P6 Same-Carriageway Det Rate", color="#16a34a")
    axes[0].axhline(65.0, color="#dc2626", linestyle="--", linewidth=1.2, label="65% Dense Target")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("Detection Rate (%)")
    axes[0].set_title("Detection Rate: P5 vs P6 (All-FOV & Same-Carriageway)")
    axes[0].legend(fontsize=8)

    p5_cont = [p5_map[n]["summary"]["sumo_track_eval"]["track_continuity"] * 100 for n in names]
    p6_cont = [s["summary"]["sumo_track_eval"]["track_continuity"] * 100 for s in p6_list]
    p6_sc = [(s["p6_step_extras"].get("same_dir_track_continuity_final") or 0) * 100 for s in p6_list]
    axes[1].bar(x - w, p5_cont, w, label="P5 Continuity (All FOV)", color="#94a3b8")
    axes[1].bar(x, p6_cont, w, label="P6 Continuity (All FOV)", color="#0284c7")
    axes[1].bar(x + w, p6_sc, w, label="P6 Same-Carriageway Continuity", color="#059669")
    axes[1].axhline(70.0, color="#dc2626", linestyle="--", linewidth=1.2, label="70% Target")
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].set_ylabel("Track Continuity (%)")
    axes[1].set_title("Track Continuity: P5 vs P6")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p08 = ASSETS_P6 / "08_p5_vs_p6_tracking.png"
    fig.savefig(p08)
    plt.close(fig)
    saved.append(str(p08.relative_to(PROJECT_ROOT)))

    # 09: P5 vs P6 Latency + Track Scaling
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    w = 0.36
    p5_p95 = [p5_map[n]["summary"]["latency_ms"]["p95"] for n in names]
    p6_p95 = [s["summary"]["latency_ms"]["p95"] for s in p6_list]
    axes[0].bar(x - w / 2, p5_p95, w, label="P5 P95 Latency (ms)", color="#ef4444")
    axes[0].bar(x + w / 2, p6_p95, w, label="P6 P95 Latency (ms)", color="#22c55e")
    axes[0].axhline(100.0, color="#1e293b", linestyle="--", linewidth=1.2, label="100 ms Target")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("P95 End-to-End Latency (ms)")
    axes[0].set_title("Live Webots Shadow Pipeline P95 Latency: P5 vs P6")
    axes[0].legend(fontsize=8)

    b_rows = bench_data["benchmarks"]
    tc = [r["tracks"] for r in b_rows]
    axes[1].plot(tc, [r["geometry_scalar_equiv_est_ms"] for r in b_rows], "o--", color="#dc2626", label="P5 Scalar OBB Est (ms)")
    axes[1].plot(tc, [r["geometry_vectorized"]["mean_ms"] for r in b_rows], "s-", color="#16a34a", label="P6 Vectorized OBB Mean (ms)")
    axes[1].plot(tc, [r["planner_and_supervisor"]["mean_ms"] for r in b_rows], "^-", color="#2563eb", label="Planner + Supervisor (ms)")
    axes[1].plot(tc, [r["prediction_v2_v3"]["mean_ms"] for r in b_rows], "d-", color="#9333ea", label="Dual Batched CUDA v2+v3 (ms)")
    axes[1].set_xlabel("Concurrent Tracks")
    axes[1].set_ylabel("Mean Stage Latency (ms)")
    axes[1].set_title("Microbenchmark Scaling Across Track Counts (1..64)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p09 = ASSETS_P6 / "09_p5_vs_p6_latency.png"
    fig.savefig(p09)
    plt.close(fig)
    saved.append(str(p09.relative_to(PROJECT_ROOT)))

    # 10: Prediction Comparison Across Models (Offline + Live Pooled + Horizons)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    models = ["cv", "lstm_v2", "adaptive_v2", "gru_v3", "adaptive_v3"]
    mlbls = ["CV", "LSTM v2", "Adapt v2", "GRU v3", "Adapt v3"]
    colors = ["#64748b", "#ef4444", "#f97316", "#2563eb", "#16a34a"]

    hw_root = offline_data["highway_heldout_test"]
    hw = hw_root["models"]
    hw_ade = [hw[m]["ade_m"] for m in models]
    axes[0].bar(mlbls, hw_ade, color=colors)
    axes[0].set_title(f"Held-Out Highway Test (n={hw_root['count']})\nADE (m)")
    axes[0].set_ylabel("ADE (m)")
    axes[0].tick_params(axis="x", rotation=20)

    lv = p6_data["pooled_analysis"]["delayed_prediction_and_calibration"]["overall"]
    lv_ade = [lv["cv_ade_m"], lv["lstm_ade_m"], lv["adaptive_ade_m"], lv["gru_v3_ade_m"], lv["adaptive_v3_ade_m"]]
    axes[1].bar(mlbls, lv_ade, color=colors)
    axes[1].set_title(f"Live Webots Pooled (n={lv['count']})\nADE (m)")
    axes[1].tick_params(axis="x", rotation=20)

    hz = p6_data["pooled_analysis"]["horizons_pooled"]
    hs = ["0.5s", "1.0s", "2.0s", "3.0s"]
    for key, lbl, col in [
        ("cv_error_m", "CV", "#64748b"),
        ("lstm_error_m", "LSTM v2", "#ef4444"),
        ("adaptive_error_m", "Adapt v2", "#f97316"),
        ("v3_error_m", "GRU v3", "#2563eb"),
        ("adaptive_v3_error_m", "Adapt v3", "#16a34a"),
    ]:
        axes[2].plot(hs, [hz[h][key] for h in hs], "o-", label=lbl, color=col)
    axes[2].set_title("Live Error vs Forecast Horizon")
    axes[2].set_xlabel("Forecast Horizon")
    axes[2].set_ylabel("Mean Error (m)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    p10 = ASSETS_P6 / "10_prediction_comparison_all_models.png"
    fig.savefig(p10)
    plt.close(fig)
    saved.append(str(p10.relative_to(PROJECT_ROOT)))

    # 11: Uncertainty Calibration Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    noms = [0.50, 0.80, 0.90, 0.95]
    off_keys = ["50%", "80%", "90%", "95%"]
    nom_keys = ["0.50", "0.80", "0.90", "0.95"]
    hw_cal = offline_data["highway_heldout_test"]["calibration_v3"]["final_step_picp"]
    av_cal = offline_data["argoverse2_heldout_test"]["calibration_v3"]["final_step_picp"]
    lv_cal = p6_data["pooled_analysis"]["delayed_prediction_and_calibration"]["live_v3_calibration"]["picp_final_step"]
    axes[0].plot([0.45, 1.0], [0.45, 1.0], "k--", label="Ideal Calibration")
    axes[0].plot(noms, [hw_cal[k] for k in off_keys], "o-", label="Highway Test (n=480)", color="#2563eb")
    axes[0].plot(noms, [av_cal[k] for k in off_keys], "s-", label="AV2 Test (n=300)", color="#16a34a")
    axes[0].plot(noms, [lv_cal[k] for k in nom_keys], "^-", label="Live Pooled (n=1,641)", color="#f97316")
    axes[0].set_xlabel("Nominal 2D Gaussian Confidence Level")
    axes[0].set_ylabel("Empirical Coverage (PICP at t=3.0s)")
    axes[0].set_title("RoadwiseGRU_v3 2D Uncertainty Reliability Diagram")
    axes[0].legend(fontsize=8)

    lv_c = p6_data["pooled_analysis"]["delayed_prediction_and_calibration"]["live_v3_calibration"]
    sub_lbls = ["Non-Coasting\n(n=490)", "Coasting\n(n=1,151)", "Stable\n(n=572)", "Chg Speed\n(n=1,069)"]
    picp90_vals = [
        lv_c["by_had_coasting"]["False"]["picp_90"] * 100,
        lv_c["by_had_coasting"]["True"]["picp_90"] * 100,
        lv_c["by_behavior"]["stable"]["picp_90"] * 100,
        lv_c["by_behavior"]["changing_speed"]["picp_90"] * 100,
    ]
    bars = axes[1].bar(sub_lbls, picp90_vals, color=["#16a34a", "#f97316", "#2563eb", "#ef4444"])
    axes[1].axhline(90.0, color="#1e293b", linestyle="--", linewidth=1.2, label="90% Target")
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Empirical 90% PICP (%)")
    axes[1].set_title("Live Calibration Breakdown by Coasting & Behavior")
    axes[1].legend(fontsize=8)
    for b, v in zip(bars, picp90_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    p11 = ASSETS_P6 / "11_uncertainty_calibration_v3.png"
    fig.savefig(p11)
    plt.close(fig)
    saved.append(str(p11.relative_to(PROJECT_ROOT)))

    # 12: Safety & Opposite-Carriageway False Risk Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    p5_fa = [p5_map[n]["safety_and_responsiveness"]["false_alarms_before_trigger"] for n in names]
    p6_fa = [s["safety_and_responsiveness"]["false_alarms_before_trigger"] for s in p6_list]
    axes[0].bar(x - w / 2, p5_fa, w, label="P5 Pre-Trigger False Alarms", color="#f97316")
    axes[0].bar(x + w / 2, p6_fa, w, label="P6 Pre-Trigger False Alarms", color="#2563eb")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Pre-Trigger Risk False Alarms: P5 vs P6")
    axes[0].legend(fontsize=8)

    opp_tracks = [s["p6_frame_extras"]["opposite_track_observations"] for s in p6_list]
    opp_nonzero = [s["p6_frame_extras"]["opposite_carriageway_nonzero_risk_obs"] for s in p6_list]
    axes[1].bar(x - w / 2, opp_tracks, w, label="Opposite-Carriageway Track Obs Detected", color="#94a3b8")
    axes[1].bar(x + w / 2, opp_nonzero, w, label="Opposite-Carriageway Nonzero Risk Obs (P6)", color="#16a34a")
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].set_ylabel("Track-Frame Observations")
    axes[1].set_title("Opposite-Carriageway Filtering Verification (Zero Risk Leak)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p12 = ASSETS_P6 / "12_safety_false_alarm_comparison.png"
    fig.savefig(p12)
    plt.close(fig)
    saved.append(str(p12.relative_to(PROJECT_ROOT)))

    return saved


def main() -> int:
    ASSETS_P6.mkdir(parents=True, exist_ok=True)
    p6_data = json.loads(P6_RESULTS_JSON.read_text(encoding="utf-8"))
    p5_data = json.loads(P5_RESULTS_JSON.read_text(encoding="utf-8"))
    off_data = json.loads(OFFLINE_JSON.read_text(encoding="utf-8"))
    bench_data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))

    bev = generate_bev_screenshots(p6_data)
    charts = generate_charts(p5_data, p6_data, off_data, bench_data)
    print(json.dumps({"bev": bev, "charts": charts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
