"""Generate P7 demonstration & research visual assets under assets/p7/."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets" / "p7"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
EXP_DIR = PROJECT_ROOT / "experiments"
FINAL_JSON = EXP_DIR / "P7_FINAL_RESULTS.json"


def _load_runs() -> tuple[dict, dict[str, pd.DataFrame], pd.DataFrame | None]:
    data = json.loads(FINAL_JSON.read_text(encoding="utf-8"))
    dfs = {}
    for rec in data["stage_b_closed_loop_validated"]:
        dfs[rec["tag"]] = pd.read_csv(EXP_DIR / rec["run_dir"] / "closed_loop_steps.csv")
    diag_df = None
    for rec in data.get("stage_b_preserved_diagnostic_runs", []):
        if rec["tag"] == "15kmh":
            diag_df = pd.read_csv(EXP_DIR / rec["run_dir"] / "closed_loop_steps.csv")
    return data, dfs, diag_df


def make_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=180)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.5, 5.75, "ROADWISE P7 Operational Decision & Safe Closed-Loop Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a")
    ax.text(6.5, 5.38, "Stage A: 7-Scenario Shadow Pipeline (Baseline Control Preserved)   |   Stage B: Controlled Empty-Highway Closed-Loop Validation",
            ha="center", va="center", fontsize=9.5, color="#475569")

    boxes = [
        (0.4, 3.6, 2.0, 1.1, "1. Perception\nGPS + Radar + Dist", "#dbeafe", "#1d4ed8"),
        (2.8, 3.6, 2.0, 1.1, "2. Tracking\nWorldRadarTracker", "#dbeafe", "#1d4ed8"),
        (5.2, 3.6, 2.2, 1.1, "3. Prediction\nGRU v3 + Conformal\n(CV Fallback Guard)", "#ede9fe", "#6d28d9"),
        (7.8, 3.6, 2.2, 1.1, "4. Risk & Planning\nIntegrated Risk + OBB\n5-Hypothesis Planner", "#fef3c7", "#b45309"),
        (10.4, 3.6, 2.2, 1.1, "5. Supervisor\nIndependent CV Check\n& Blind-Zone Gate", "#fee2e2", "#b91c1c"),
        (10.4, 1.3, 2.2, 1.2, "6. Command Limiter\nSpeed/Accel/Jerk/Slew\nStale & NaN Reject", "#dcfce7", "#15803d"),
        (7.5, 1.3, 2.4, 1.2, "7. Watchdog (Indep.)\nPlanner/Sensor HB\nProximity E-Stop", "#fee2e2", "#991b1b"),
        (4.3, 1.3, 2.7, 1.2, "8. Stage B Vehicle Ctrl\nClosedLoopSafetyCtrl\n(Separate from Baseline)", "#e0f2fe", "#0369a1"),
        (0.8, 1.3, 2.9, 1.2, "9. Webots Actuators\nCruisingSpeed, Brake,\nSteeringAngle", "#f1f5f9", "#334155"),
    ]
    for x, y, w, h, lbl, fc, ec in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                      facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", fontsize=8.7, fontweight="bold", color="#0f172a")

    arrows = [
        ((2.4, 4.15), (2.8, 4.15)),
        ((4.8, 4.15), (5.2, 4.15)),
        ((7.4, 4.15), (7.8, 4.15)),
        ((10.0, 4.15), (10.4, 4.15)),
        ((11.5, 3.6), (11.5, 2.5)),
        ((10.4, 1.9), (9.9, 1.9)),
        ((7.5, 1.9), (7.0, 1.9)),
        ((4.3, 1.9), (3.7, 1.9)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.8))

    ax.text(6.5, 0.45,
            "Note: roadwise_controller.py runs Stages 1-7 in SHADOW MODE ONLY. Stages 8-9 actuate ONLY in Stage B dedicated empty world (roadwise_p7_closed_loop_empty.wbt).",
            ha="center", va="center", fontsize=8.5, style="italic", color="#475569")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "01_architecture_diagram.png", dpi=180)
    plt.close(fig)


def make_bev_figures(dfs: dict[str, pd.DataFrame]) -> None:
    df15 = dfs["15kmh"]

    # 02: Full 15 km/h closed-loop BEV corridor
    fig, ax = plt.subplots(figsize=(12, 4.0), dpi=180)
    ax.axhspan(1.25, 12.5, color="#e2e8f0", alpha=0.55, label="Drivable Forward Carriageway [1.25, 12.5] m")
    ax.axhline(1.25, color="#b91c1c", lw=2.0, ls="--", label="Road Divider / Guardrail")
    ax.axhline(12.5, color="#b91c1c", lw=2.0, ls="--")
    ax.axhline(6.875, color="#64748b", lw=1.2, ls=":", label="Target Lane Center (Y = 6.875 m)")

    sc = ax.scatter(df15["ego_x"], df15["ego_y"], c=df15["ego_speed_kmh"], cmap="viridis", s=10, label="Actual Ego Trajectory")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Actual Speed (km/h)")

    estop_rows = df15[df15["phase"] == "live_estop_and_hold"]
    if len(estop_rows):
        ax.scatter([estop_rows["ego_x"].iloc[0]], [estop_rows["ego_y"].iloc[0]],
                   color="#dc2626", s=90, marker="X", zorder=5, label="Moving E-Stop Trigger (t = 20.0 s)")

    ax.invert_xaxis()
    ax.set_xlabel("World X (m)  [Ego travels toward -X]")
    ax.set_ylabel("World Y (m)")
    ax.set_title("P7 Stage B Closed-Loop BEV Trajectory — 15 km/h Empty Highway (24.3 s, All In Bounds)")
    ax.set_ylim(0.5, 13.5)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "02_stage_b_15kmh_bev.png", dpi=180)
    plt.close(fig)

    # 03: E-Stop zoom BEV across 5, 10, 15 km/h
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), dpi=180)
    colors = {"5kmh": "#2563eb", "10kmh": "#16a34a", "15kmh": "#dc2626"}
    for tag in ("5kmh", "10kmh", "15kmh"):
        sub = dfs[tag]
        es = sub[sub["sim_time_s"] >= 19.5]
        t_rel = es["sim_time_s"] - 20.0
        axes[0].plot(t_rel, es["ego_speed_kmh"], lw=2.0, color=colors[tag], label=f"Target {tag}")
        dist_rel = np.abs(es["ego_x"] - float(es[es["sim_time_s"] >= 20.0]["ego_x"].iloc[0]))
        axes[1].plot(t_rel, np.where(t_rel >= 0, dist_rel, -dist_rel), lw=2.0, color=colors[tag], label=f"Target {tag}")

    axes[0].axvline(0.0, color="#0f172a", ls="--", lw=1.4, label="E-Stop Latch (t=20.0 s)")
    axes[0].set_title("Moving E-Stop Speed Collapse")
    axes[0].set_xlabel("Time Relative to E-Stop Trigger (s)")
    axes[0].set_ylabel("Ego Speed (km/h)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].axvline(0.0, color="#0f172a", ls="--", lw=1.4)
    axes[1].set_title("E-Stop Braking Travel Distance After Trigger")
    axes[1].set_xlabel("Time Relative to E-Stop Trigger (s)")
    axes[1].set_ylabel("Longitudinal Travel from Trigger (m)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.suptitle("P7 Stage B Independent Watchdog E-Stop Demonstration (Live Webots)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "03_stage_b_estop_bev.png", dpi=180)
    plt.close(fig)


def make_speed_steering_trajectory_watchdog(data: dict, dfs: dict[str, pd.DataFrame], diag_df: pd.DataFrame | None) -> None:
    # 04: Speed tracking across 5, 10, 10_repeat, 15 km/h
    fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=180)
    styles = [
        ("5kmh", "#2563eb", "-"),
        ("10kmh", "#16a34a", "-"),
        ("10kmh_repeat", "#059669", "--"),
        ("15kmh", "#dc2626", "-"),
    ]
    for tag, col, ls in styles:
        df = dfs[tag]
        if tag != "10kmh_repeat":
            ax.plot(df["sim_time_s"], df["target_speed_kmh"], color=col, ls=":", alpha=0.55, lw=1.2)
        ax.plot(df["sim_time_s"], df["ego_speed_kmh"], color=col, ls=ls, lw=1.9, label=f"Actual {tag}")

    ax.axvspan(13.0, 14.7, color="#fef3c7", alpha=0.6, label="Standstill Faults + Watchdog Recovery Window")
    ax.axvspan(20.0, 24.3, color="#fee2e2", alpha=0.45, label="Live Moving E-Stop Hold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title("P7 Stage B Speed Tracking Progression & Reproducibility (5 / 10 / 10-Repeat / 15 km/h)")
    ax.legend(loc="upper right", fontsize=8.5, ncol=3)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "04_speed_tracking_5_10_15.png", dpi=180)
    plt.close(fig)

    # 05: Steering & lateral stability + preserved 15kmh diagnostic comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), dpi=180)
    for tag, col in (("5kmh", "#2563eb"), ("10kmh", "#16a34a"), ("15kmh", "#dc2626")):
        df = dfs[tag]
        axes[0].plot(df["sim_time_s"], df["ego_y"], color=col, lw=1.8, label=f"Validated {tag}")
        axes[1].plot(df["sim_time_s"], df["cmd_steering_rad"], color=col, lw=1.6, label=f"Validated {tag}")
    if diag_df is not None:
        axes[0].plot(diag_df["sim_time_s"], diag_df["ego_y"], color="#f59e0b", ls="--", lw=1.4, label="Pre-fix 15kmh (yaw spike)")
        axes[1].plot(diag_df["sim_time_s"], diag_df["cmd_steering_rad"], color="#f59e0b", ls="--", lw=1.4, label="Pre-fix 15kmh")

    axes[0].axhline(1.25, color="#991b1b", ls=":", lw=1.3, label="Road Bounds [1.25, 12.5]")
    axes[0].axhline(12.5, color="#991b1b", ls=":", lw=1.3)
    axes[0].axhline(6.875, color="#475569", ls="-.", lw=1.0)
    axes[0].set_title("Lateral Position Within Highway Bounds")
    axes[0].set_xlabel("Simulation Time (s)")
    axes[0].set_ylabel("World Y (m)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.25)

    axes[1].set_title("Bounded Steering Command Slew")
    axes[1].set_xlabel("Simulation Time (s)")
    axes[1].set_ylabel("Steering Angle Command (rad)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.25)
    fig.suptitle("P7 Stage B Steering & Lateral Stability (Including Pre-Fix 100 Hz Derivative Spike)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "05_steering_and_lateral_stability.png", dpi=180)
    plt.close(fig)

    # 06: Longitudinal travel & cross-track error actual vs target
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), dpi=180)
    for tag, col in (("5kmh", "#2563eb"), ("10kmh", "#16a34a"), ("15kmh", "#dc2626")):
        df = dfs[tag]
        axes[0].plot(df["sim_time_s"], -120.0 - df["ego_x"], color=col, lw=1.9, label=f"Actual X Travel ({tag})")
        dt = 0.01
        target_travel = np.cumsum(df["target_speed_kmh"].to_numpy() / 3.6 * dt)
        axes[0].plot(df["sim_time_s"], target_travel, color=col, ls=":", lw=1.3, label=f"Ideal Ramp Target ({tag})")
        axes[1].plot(df["sim_time_s"], df["ego_y"] - 6.875, color=col, lw=1.8, label=f"Cross-track err ({tag})")

    axes[0].set_title("Longitudinal Progress: Actual vs Target Profile")
    axes[0].set_xlabel("Simulation Time (s)")
    axes[0].set_ylabel("Distance Travelled Along -X (m)")
    axes[0].legend(fontsize=7.5, ncol=2)
    axes[0].grid(alpha=0.25)

    axes[1].axhline(0.0, color="#0f172a", lw=1.0, ls=":")
    axes[1].set_title("Cross-Track Error Relative to Target Lane Y = 6.875 m")
    axes[1].set_xlabel("Simulation Time (s)")
    axes[1].set_ylabel("Lateral Error (m)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "06_trajectory_actual_vs_target.png", dpi=180)
    plt.close(fig)

    # 07: Watchdog & fault rejection timeline (15 km/h)
    df = dfs["15kmh"]
    win = df[(df["sim_time_s"] >= 12.8) & (df["sim_time_s"] <= 22.0)]
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 5.8), sharex=True, dpi=180)
    axes[0].plot(win["sim_time_s"], win["ego_speed_kmh"], color="#2563eb", lw=1.9, label="Actual Ego Speed (km/h)")
    axes[0].plot(win["sim_time_s"], win["cmd_speed_kmh"], color="#0f172a", ls="--", lw=1.4, label="Validated Cmd Speed (km/h)")
    axes[0].set_ylabel("Speed (km/h)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].step(win["sim_time_s"], win["command_accepted"].astype(int), where="post", color="#16a34a", lw=1.8, label="Command Accepted (1=OK, 0=Rejected)")
    axes[1].step(win["sim_time_s"], win["estop_active"].astype(int), where="post", color="#dc2626", lw=1.8, label="Watchdog E-Stop Active (1=Latched)")
    axes[1].set_yticks([0, 1])
    axes[1].set_ylabel("Safety Gate")
    axes[1].legend(loc="center right", fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].plot(win["sim_time_s"], win["cmd_brake_intensity"], color="#b45309", lw=1.8, label="Actuator Brake Intensity [0..1]")
    axes[2].set_ylabel("Brake")
    axes[2].set_xlabel("Simulation Time (s)")
    axes[2].legend(loc="upper left", fontsize=8)
    axes[2].grid(alpha=0.25)

    annotations = [
        (13.20, 0.80, "NaN Cmd"),
        (13.45, 0.25, "Stale Cmd"),
        (13.78, 0.78, "Sensor TO"),
        (14.32, 0.25, "Watchdog TO"),
        (14.65, 0.78, "Safe Restart"),
        (20.05, 0.45, "Moving E-Stop"),
    ]
    for xt, yt, txt in annotations:
        axes[1].axvline(xt, color="#64748b", ls=":", lw=1.0)
        axes[1].text(xt + 0.03, yt, txt, fontsize=7.5, color="#0f172a", va="center",
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    fig.suptitle("P7 Stage B Fault Injection, Watchdog Timeout, Safe Recovery & Moving E-Stop (15 km/h Live)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "07_watchdog_and_estop_timeline.png", dpi=180)
    plt.close(fig)


def make_conformal_plot(data: dict) -> None:
    cc = data["conformal_calibration_eval"]
    hw = cc["highway_test"]
    av2 = cc["av2_test"]
    levels = ["50%", "80%", "90%", "95%"]
    nom = [0.50, 0.80, 0.90, 0.95]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    for ax, split_d, title in (
        (axes[0], hw, "Untouched Highway v3 Test (n=480)"),
        (axes[1], av2, "Untouched Argoverse 2 Test (n=300)"),
    ):
        raw = [split_d["raw_sigma_calibration"]["final_step_picp"][lv] for lv in levels]
        cal = [split_d["conformal_calibration"]["final_step_picp"][lv] for lv in levels]
        ax.plot(nom, nom, "k--", lw=1.4, label="Ideal Calibration")
        ax.plot(nom, raw, "o-", color="#ef4444", lw=2.0, label="Raw GRU v3 Final-Step PICP")
        ax.plot(nom, cal, "s-", color="#16a34a", lw=2.0, label="Conformal P7 Final-Step PICP")
        ax.set_xlabel("Nominal Coverage Level")
        ax.set_ylabel("Empirical Coverage (3.0 s Horizon)")
        ax.set_title(title)
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(0.45, 1.02)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("P7 Conformal Uncertainty Calibration (Fitted Exclusively on Validation Split)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "08_conformal_calibration_p7.png", dpi=180)
    plt.close(fig)


def main() -> None:
    data, dfs, diag_df = _load_runs()
    make_architecture_diagram()
    make_bev_figures(dfs)
    make_speed_steering_trajectory_watchdog(data, dfs, diag_df)
    make_conformal_plot(data)
    files = sorted(p.name for p in ASSETS_DIR.glob("*.png"))
    print("Generated P7 visual assets:", files)


if __name__ == "__main__":
    main()
