"""Generate Phase 5 visualization screenshots and real-data metric figures under assets/p5/."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_p5_scenarios import DEFAULT_P5_RUNS, load_shadow_frames
from visualization.app import export_headless_screenshot

ASSETS_P5_DIR = PROJECT_ROOT / "assets" / "p5"
RESULTS_JSON = PROJECT_ROOT / "experiments" / "p5_final_results.json"


def _pick_frame_and_track(frames: list[dict], scenario_name: str) -> tuple[int, Optional[int]]:
    if not frames:
        return 0, None

    def _find_best(min_t: float, max_t: float, prefer_sids: tuple[str, ...] = ()) -> tuple[int, Optional[int]]:
        best_score = -1.0
        best_idx = len(frames) // 2
        best_tid = None
        for idx, f in enumerate(frames):
            t = float(f.get("sim_time_s", 0.0))
            if t < min_t or t > max_t:
                continue
            tracks = f.get("tracks") or []
            chosen_tid = None
            bonus = 0.0
            for sid in prefer_sids:
                wire = {sid, sid[:15]}
                tr = next((x for x in tracks if str(x.get("eval_sumo_id", "")) in wire), None)
                if tr is not None:
                    chosen_tid = int(tr["track_id"])
                    bonus += 20.0 + (15.0 if tr.get("mature") else 0.0)
                    if scenario_name == "occlusion" and tr.get("coasting"):
                        bonus += 25.0
                    break
            mature_cnt = sum(1 for tr in tracks if tr.get("mature"))
            score = bonus + mature_cnt * 2.0 + len(tracks)
            if score > best_score:
                best_score = score
                best_idx = idx
                best_tid = chosen_tid or (int(tracks[0]["track_id"]) if tracks else None)
        return best_idx, best_tid

    if scenario_name == "high":
        return _find_best(8.0, 22.0)
    if scenario_name == "moto_cutin":
        return _find_best(6.5, 13.0, ("p5_moto_cutin", "p5_slow_truck_1"))
    if scenario_name == "sudden_brake":
        return _find_best(7.8, 12.5, ("p5_lead_brake",))
    if scenario_name == "lane_changes":
        return _find_best(5.8, 12.5, ("p5_car_left_1", "p5_car_right_1"))
    if scenario_name == "merging":
        return _find_best(7.0, 14.0, ("p5_merge_car", "p5_merge_truck", "p5_merge_moto"))
    if scenario_name == "occlusion":
        return _find_best(6.9, 9.5, ("p5_occluded_car", "p5_blocker_trailer"))
    return _find_best(8.0, 22.0)


def generate_bev_snapshots() -> list[Path]:
    out_names = {
        "high": "01_high_density_traffic.png",
        "moto_cutin": "02_motorcycle_cutin.png",
        "sudden_brake": "03_sudden_braking.png",
        "lane_changes": "04_multi_lane_changes.png",
        "merging": "05_vehicle_merging.png",
        "occlusion": "06_radar_occlusion.png",
        "dense_mixed": "07_dense_mixed_traffic.png",
    }
    saved: list[Path] = []
    for name, rel_log in DEFAULT_P5_RUNS:
        log_dir = PROJECT_ROOT / rel_log
        frames = load_shadow_frames(log_dir / "shadow_frames.jsonl")
        step_idx, tid = _pick_frame_and_track(frames, name)
        out_path = ASSETS_P5_DIR / out_names[name]
        export_headless_screenshot(
            log_dir=log_dir,
            output_path=out_path,
            step_idx=step_idx,
            selected_track_id=tid,
            view_span_x_m=140.0,
        )
        t_sel = frames[step_idx].get("sim_time_s") if frames else 0.0
        print(f"Exported {out_path.name} (step={step_idx}, t={t_sel}s, track_id={tid})")
        saved.append(out_path)
    return saved


def generate_comparison_figures() -> list[Path]:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    scenarios = data["scenarios"]
    pooled = data["pooled_analysis"]
    saved: list[Path] = []

    plt.rcParams.update({"figure.dpi": 150, "font.size": 9})

    # ------------------------------------------------------------------
    # Figure 8: CV vs LSTM vs Adaptive Prediction Comparison
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Per-Scenario ADE
    short_labels = {
        "S1_high_density": "S1\nHigh",
        "S2_moto_cutin": "S2\nMoto",
        "S3_sudden_braking": "S3\nBrake",
        "S4_multi_lane_changes": "S4\nLane",
        "S5_vehicle_merging": "S5\nMerge",
        "S6_radar_occlusion": "S6\nOccl",
        "S7_dense_mixed": "S7\nMixed",
    }
    names = [short_labels.get(s["scenario_id"], s["scenario_id"]) for s in scenarios]
    x = np.arange(len(names))
    w = 0.25
    cv_ades = [s["summary"]["delayed_prediction_eval"]["cv_ade_m_mean"] for s in scenarios]
    ls_ades = [s["summary"]["delayed_prediction_eval"]["lstm_ade_m_mean"] for s in scenarios]
    ad_ades = [s["summary"]["delayed_prediction_eval"]["ade_m_mean"] for s in scenarios]
    axes[0].bar(x - w, cv_ades, width=w, label="Constant Velocity", color="#2b6cb0")
    axes[0].bar(x, ls_ades, width=w, label="Raw RoadwiseLSTM", color="#dd6b20")
    axes[0].bar(x + w, ad_ades, width=w, label="Adaptive Fusion", color="#2f855a")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=7)
    axes[0].set_ylabel("Mean ADE (m)")
    axes[0].set_title("Per-Scenario Delayed ADE (3.0 s)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Forecast Horizon Error (Pooled 0.5s - 3.0s)
    horiz_dict = pooled["prediction_by_horizon_pooled"]
    h_keys = ["0.5s", "1.0s", "2.0s", "3.0s"]
    h_vals = [0.5, 1.0, 2.0, 3.0]
    axes[1].plot(h_vals, [horiz_dict[k]["cv_error_m"] for k in h_keys], "o-", label="CV", color="#2b6cb0", lw=2)
    axes[1].plot(h_vals, [horiz_dict[k]["lstm_error_m"] for k in h_keys], "s-", label="LSTM", color="#dd6b20", lw=2)
    axes[1].plot(h_vals, [horiz_dict[k]["adaptive_error_m"] for k in h_keys], "^-", label="Adaptive", color="#2f855a", lw=2)
    axes[1].set_xlabel("Forecast Horizon (s)")
    axes[1].set_ylabel("Mean Displacement Error (m)")
    axes[1].set_title("Pooled Horizon Error (n=1,606–1,800)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # Panel C: By Vehicle Class (Pooled n=1,445)
    cls_dict = pooled["delayed_prediction_pooled"]["by_vehicle_class"]
    cls_keys = ["car", "motorcycle", "truck", "trailer", "bus"]
    cx = np.arange(len(cls_keys))
    axes[2].bar(cx - w, [cls_dict[c]["cv_ade_m"] for c in cls_keys], width=w, label="CV", color="#2b6cb0")
    axes[2].bar(cx, [cls_dict[c]["lstm_ade_m"] for c in cls_keys], width=w, label="LSTM", color="#dd6b20")
    axes[2].bar(cx + w, [cls_dict[c]["adaptive_ade_m"] for c in cls_keys], width=w, label="Adaptive", color="#2f855a")
    axes[2].set_xticks(cx)
    axes[2].set_xticklabels([f"{c}\n(n={cls_dict[c]['count']})" for c in cls_keys], fontsize=8)
    axes[2].set_ylabel("Mean ADE (m)")
    axes[2].set_title("Pooled ADE by Vehicle Class")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("ROADWISE Phase 5 Live Evaluation: CV vs Raw LSTM vs Adaptive Prediction", fontweight="bold")
    fig.tight_layout()
    p8 = ASSETS_P5_DIR / "08_prediction_comparison_cv_lstm_adaptive.png"
    fig.savefig(p8)
    plt.close(fig)
    saved.append(p8)

    # ------------------------------------------------------------------
    # Figure 9: Tracking Identity, Detection Rate, & S6 Occlusion Trace
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    det_rates = [s["summary"]["sumo_track_eval"]["detection_rate"] for s in scenarios]
    conts = [s["summary"]["sumo_track_eval"]["track_continuity"] for s in scenarios]
    axes[0].bar(x - 0.18, det_rates, width=0.36, label="Detection Rate", color="#3182ce")
    axes[0].bar(x + 0.18, conts, width=0.36, label="Track Continuity", color="#38a169")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=7)
    axes[0].set_ylabel("Ratio")
    axes[0].set_title("Detection Rate & Track Continuity")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    id_sw = [s["summary"]["sumo_track_eval"]["id_switches"] for s in scenarios]
    frags = [s["summary"]["sumo_track_eval"]["track_fragments"] for s in scenarios]
    axes[1].bar(x - 0.18, id_sw, width=0.36, label="ID Switches", color="#e53e3e")
    axes[1].bar(x + 0.18, frags, width=0.36, label="Track Fragments", color="#d69e2e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=7)
    axes[1].set_ylabel("Count")
    axes[1].set_title("ID Switches & Track Fragmentation")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel C: Actual S6 p5_occluded_car timeline (uncertainty & coasting vs sim_time_s)
    s6_frames = load_shadow_frames(PROJECT_ROOT / "experiments" / "shadow_20261221_003259" / "shadow_frames.jsonl")
    t_vals, unc_vals, coast_flags = [], [], []
    for f in s6_frames:
        t = float(f.get("sim_time_s", 0.0))
        tr = next((k for k in (f.get("tracks") or []) if k.get("eval_sumo_id") == "p5_occluded_car"), None)
        if tr is not None:
            t_vals.append(t)
            unc_vals.append(float(tr.get("position_uncertainty_m", 0.0)))
            coast_flags.append(bool(tr.get("coasting", False)))
    axes[2].axvspan(6.81, 10.51, color="#fed7d7", alpha=0.65, label="Radar Occlusion Gap (3.7 s)")
    axes[2].plot(t_vals, unc_vals, color="#2d3748", lw=1.6, label="Track Pos. Uncertainty (m)")
    ct = [t for t, c in zip(t_vals, coast_flags) if c]
    cu = [u for u, c in zip(unc_vals, coast_flags) if c]
    axes[2].scatter(ct, cu, color="#e53e3e", s=16, zorder=4, label="Coasting State")
    axes[2].set_xlabel("Simulation Time (s)")
    axes[2].set_ylabel("Track Position Uncertainty (m)")
    axes[2].set_title("S6 Occlusion & Reacquisition (p5_occluded_car)")
    axes[2].legend(fontsize=7.5)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("ROADWISE Phase 5 Multi-Object Tracking & Physical Occlusion Validation", fontweight="bold")
    fig.tight_layout()
    p9 = ASSETS_P5_DIR / "09_tracking_identity_and_occlusion.png"
    fig.savefig(p9)
    plt.close(fig)
    saved.append(p9)

    # ------------------------------------------------------------------
    # Figure 10: Runtime Latency & Safety Metrics
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    lat_med = [s["summary"]["latency_ms"]["median"] for s in scenarios]
    lat_p95 = [s["summary"]["latency_ms"]["p95"] for s in scenarios]
    lat_pred = [s["summary"]["latency_ms"]["prediction_mean"] for s in scenarios]
    axes[0].bar(x - 0.25, lat_pred, width=0.25, label="GPU Pred Mean (ms)", color="#805ad5")
    axes[0].bar(x, lat_med, width=0.25, label="Total Step Median (ms)", color="#3182ce")
    axes[0].bar(x + 0.25, lat_p95, width=0.25, label="Total Step P95 (ms)", color="#e53e3e")
    axes[0].axhline(100.0, color="black", linestyle="--", lw=1.3, label="100 ms (10 Hz) Budget")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=7.5)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("End-to-End vs GPU Inference Latency (RTX 3050 4GB)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    exp_r = [s["summary"]["risk_and_separation"]["expected_risk_mean"] for s in scenarios]
    wr_r = [s["summary"]["risk_and_separation"]["worst_case_risk_mean"] for s in scenarios]
    brake_pct = [
        100.0 * s["summary"]["planner_and_supervisor"]["proposed_action_distribution"].get("brake", 0)
        / max(1, s["summary"]["steps"]["valid_ego"])
        for s in scenarios
    ]
    ax_r = axes[1]
    ax_r.bar(x - 0.18, exp_r, width=0.36, label="Mean Expected Risk", color="#ed8936")
    ax_r.bar(x + 0.18, wr_r, width=0.36, label="Mean Worst-Case Risk", color="#c53030")
    ax_r.set_ylim(0, 1.05)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(names, fontsize=7.5)
    ax_r.set_ylabel("Normalized Risk [0–1]")
    ax2 = ax_r.twinx()
    ax2.plot(x, brake_pct, "ko--", lw=1.5, label="Brake Proposal Share (%)")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Shadow Brake Proposal Share (%)")
    ax_r.set_title("Shadow Risk Levels & Planner Brake Proposal Rate")
    lines1, labels1 = ax_r.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax_r.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.5)
    ax_r.grid(axis="y", alpha=0.3)

    fig.suptitle("ROADWISE Phase 5 Runtime Decomposition & Shadow-Mode Safety Profile", fontweight="bold")
    fig.tight_layout()
    p10 = ASSETS_P5_DIR / "10_runtime_and_safety_metrics.png"
    fig.savefig(p10)
    plt.close(fig)
    saved.append(p10)

    return saved


def main() -> int:
    ASSETS_P5_DIR.mkdir(parents=True, exist_ok=True)
    generate_bev_snapshots()
    generate_comparison_figures()
    print(f"All 10 Phase 5 visual assets saved under {ASSETS_P5_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
