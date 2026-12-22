"""Run live Webots + SUMO P8 overtaking scenarios, evaluate GT safety, and record 1080p 30 FPS footage."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_p7_traffic_demo import check_collisions_and_road_bounds
from evaluation.record_webots_3d_demos import _kill_leftovers, _probe_video

WEBOTS_EXE = r"C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe"
def _resolve_ffmpeg() -> str:
    env_ff = os.environ.get("FFMPEG_EXE", "").strip()
    if env_ff:
        if Path(env_ff).is_file():
            return env_ff
        found_env = shutil.which(env_ff)
        if found_env:
            return found_env
        raise FileNotFoundError(f"FFMPEG_EXE is set to {env_ff!r}, but no executable was found.")
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError(
        "FFmpeg executable not found on PATH. Install FFmpeg and ensure 'ffmpeg' is on PATH "
        "(or set FFMPEG_EXE)."
    )


EXP_DIR = PROJECT_ROOT / "experiments"
OUT_DIR = PROJECT_ROOT / "assets" / "p8_demo" / "webots_footage"


def evaluate_p8_run(run_dir: Path) -> dict:
    df = pd.read_csv(run_dir / "p8_steps.csv")
    summary = json.loads((run_dir / "p8_summary.json").read_text(encoding="utf-8"))
    frames = []
    with (run_dir / "shadow_frames.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                frames.append(json.loads(line))
    gt = check_collisions_and_road_bounds(frames)

    states_seq = []
    for st in df["fsm_state"].astype(str):
        if not states_seq or states_seq[-1] != st:
            states_seq.append(st)

    se = summary.get("sumo_track_eval") or {}
    front_gaps = pd.to_numeric(df["front_gap_m"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    rear_gaps = pd.to_numeric(df["rear_passing_gap_m"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()

    # Exact SUMO ground-truth longitudinal bumper gaps to same-direction traffic in shared lane corridor
    import math
    gt_front_min = float("inf")
    gt_rear_min = float("inf")
    for fr in frames:
        ego_d = fr.get("ego") or {}
        ex = float(ego_d.get("x", float("nan")))
        ey = float(ego_d.get("y", float("nan")))
        eh = float(ego_d.get("heading_rad", math.pi))
        el = float(ego_d.get("length", 4.93))
        if not (math.isfinite(ex) and math.isfinite(ey)):
            continue
        ch, sh = math.cos(eh), math.sin(eh)
        for act in fr.get("sumo_eval_ground_truth") or ():
            ay = float(act.get("y", float("nan")))
            if not math.isfinite(ay) or ay < 0.0:
                continue  # skip opposite carriageway
            ax = float(act.get("x", float("nan")))
            al = float(act.get("length", 4.8))
            aw = float(act.get("width", 1.9))
            if abs(ay - ey) > (0.5 * float(ego_d.get("width", 1.86)) + 0.5 * aw + 0.25):
                continue
            long_s = (ax - ex) * ch + (ay - ey) * sh
            bumper_gap = max(0.0, abs(long_s) - 0.5 * el - 0.5 * al)
            if long_s >= 0.0:
                gt_front_min = min(gt_front_min, bumper_gap)
            else:
                gt_rear_min = min(gt_rear_min, bumper_gap)

    return {
        "tag": summary["tag"],
        "run_dir": run_dir.name,
        "sim_duration_s": round(float(df["sim_time_s"].max()), 2),
        "total_steps": int(len(df)),
        "collisions": gt["collisions"],
        "road_departures": gt["road_departures"],
        "min_gt_footprint_clearance_m": gt["min_gt_footprint_clearance_m"],
        "min_gt_ttc_s": gt["min_gt_ttc_s"],
        "min_gt_front_gap_m": round(gt_front_min, 3) if math.isfinite(gt_front_min) else None,
        "min_gt_rear_gap_m": round(gt_rear_min, 3) if math.isfinite(gt_rear_min) else None,
        "min_front_gap_m": round(float(front_gaps.min()), 3) if len(front_gaps) else None,
        "min_rear_gap_m": round(float(rear_gaps.min()), 3) if len(rear_gaps) else None,
        "lane_change_completed": ("COMPLETE" in states_seq),
        "ego_x_start": round(float(df["ego_x"].iloc[0]), 2),
        "ego_x_end": round(float(df["ego_x"].iloc[-1]), 2),
        "ego_y_start": round(float(df["ego_y"].iloc[0]), 3),
        "ego_y_min": round(float(df["ego_y"].min()), 3),
        "ego_y_max": round(float(df["ego_y"].max()), 3),
        "ego_y_end": round(float(df["ego_y"].iloc[-1]), 3),
        "ego_speed_min_mps": round(float(df["ego_speed_mps"].min()), 2),
        "ego_speed_max_mps": round(float(df["ego_speed_mps"].max()), 2),
        "fsm_sequence": states_seq,
        "overtake_attempts": summary.get("overtake_attempts", 0),
        "overtake_successes": summary.get("overtake_successes", 0),
        "abort_count": summary.get("abort_count", 0),
        "supervisor_rejections": summary.get("supervisor_rejections", 0),
        "supervisor_aborts": summary.get("supervisor_aborts", 0),
        "max_lat_accel_mps2": round(float(pd.to_numeric(df["lateral_accel_mps2"], errors="coerce").max()), 3),
        "max_lat_jerk_mps3": round(float(pd.to_numeric(df["lateral_jerk_mps3"], errors="coerce").max()), 3),
        "detection_rate": se.get("same_dir_detection_rate") if se.get("same_dir_detection_rate") is not None else se.get("detection_rate"),
        "track_continuity": se.get("same_dir_track_continuity") if se.get("same_dir_track_continuity") is not None else se.get("track_continuity"),
        "id_switches": se.get("id_switches"),
        "mean_plan_latency_ms": round(float(pd.to_numeric(df["planning_latency_ms"], errors="coerce").mean()), 3),
        "mean_ctrl_latency_ms": round(float(pd.to_numeric(df["control_latency_ms"], errors="coerce").mean()), 3),
        "p95_step_latency_ms": round(float(pd.to_numeric(df["step_latency_ms"], errors="coerce").quantile(0.95)), 3),
    }


import re


def _apply_seed(world_path: Path, seed: int) -> None:
    """Apply deterministic Webots randomSeed and SUMO RNG seed for a scenario run."""
    wtxt = world_path.read_text(encoding="utf-8")
    if "randomSeed " in wtxt:
        wtxt = re.sub(r"randomSeed \d+", f"randomSeed {int(seed)}", wtxt, count=1)
    else:
        wtxt = wtxt.replace("  basicTimeStep 10\n", f"  basicTimeStep 10\n  randomSeed {int(seed)}\n", 1)
    world_path.write_text(wtxt, encoding="utf-8")

    cfg_path = world_path.parent / f"{world_path.stem}_net" / "sumo.sumocfg"
    if cfg_path.is_file():
        ctxt = cfg_path.read_text(encoding="utf-8")
        seed_block = f"  <random_number>\n    <seed value=\"{int(seed)}\"/>\n  </random_number>\n"
        if "<random_number>" in ctxt:
            ctxt = re.sub(r"\s*<random_number>.*?</random_number>\s*", "\n" + seed_block, ctxt, flags=re.DOTALL)
        else:
            ctxt = ctxt.replace("</configuration>", seed_block + "</configuration>")
        cfg_path.write_text(ctxt, encoding="utf-8")


def run_p8_case(
    world_name: str,
    tag: str,
    cam_preset: str,
    mp4_name: str,
    duration_s: float = 19.0,
    cruise_kmh: float = 46.8,
    timeout_wall_s: float = 360.0,
    seed: int = 42,
    record_video: bool = True,
) -> dict:
    _kill_leftovers()
    world_path = PROJECT_ROOT / "simulation" / "webots" / "worlds" / world_name
    out_mp4 = OUT_DIR / mp4_name
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = OUT_DIR / "keyframes" / tag

    if record_video:
        done_flag = Path(str(out_mp4) + ".done")
        for p in (out_mp4, done_flag):
            if p.is_file():
                p.unlink()
        if frames_dir.is_dir():
            for old_f in frames_dir.iterdir():
                if old_f.is_file():
                    old_f.unlink()
        frames_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"p8_{tag}_"
    before = {p.name for p in EXP_DIR.iterdir() if p.is_dir() and p.name.startswith(prefix)}

    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["ROADWISE_P8_TAG"] = tag
    env["ROADWISE_P8_CRUISE_KMH"] = str(cruise_kmh)
    env["ROADWISE_P8_DURATION_S"] = str(duration_s + 2.0)
    env["ROADWISE_DEMO_CAMERA"] = cam_preset
    env["ROADWISE_DEMO_MOVIE_OUT"] = ""
    env["ROADWISE_DEMO_FRAMES_DIR"] = str(frames_dir) if record_video else ""
    env["ROADWISE_DEMO_FRAME_EXT"] = "jpg"
    env["ROADWISE_DEMO_DURATION_S"] = str(duration_s)
    env["ROADWISE_DEMO_FPS"] = "16"  # capture every 6 steps (60 ms = 16.67 Hz) via fast JPEG exportImage

    _apply_seed(world_path, seed)
    t0 = time.time()
    try:
        proc = subprocess.Popen(
            [WEBOTS_EXE, "--mode=fast", "--batch", "--fullscreen", str(world_path)],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        exp_path = None
        while True:
            if exp_path is None:
                new_dirs = sorted(p for p in EXP_DIR.iterdir() if p.is_dir() and p.name.startswith(prefix) and p.name not in before)
                if new_dirs:
                    exp_path = new_dirs[-1]
            if proc.poll() is not None:
                break
            if time.time() - t0 > timeout_wall_s:
                break
            time.sleep(0.5)

        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _kill_leftovers()
    finally:
        if seed != 42:
            _apply_seed(world_path, 42)

    if record_video:
        # Compile captured Webots 3D sequence directly into crisp 1920x1080 @ 30.0 FPS H.264 MP4
        jpgs = sorted(frames_dir.glob("frame_*.jpg"))
        if len(jpgs) >= 30:
            rc = subprocess.run(
                [
                    _resolve_ffmpeg(), "-y", "-framerate", "16.6667",
                    "-i", str(frames_dir / "frame_%05d.jpg"),
                    "-vf", "fps=30,scale=1920:1080:flags=lanczos",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            if rc == 0:
                keep_set = {jpgs[0], jpgs[len(jpgs) // 2], jpgs[-1]}
                for f_j in jpgs:
                    if f_j not in keep_set:
                        f_j.unlink()

    vid = _probe_video(out_mp4) if out_mp4.is_file() else {"ok": False, "error": "mp4 missing"}
    if exp_path is None or not (exp_path / "p8_summary.json").is_file():
        return {"tag": tag, "seed": seed, "error": "incomplete", "video": vid, "wall_s": round(time.time() - t0, 2)}

    res = evaluate_p8_run(exp_path)
    res["seed"] = int(seed)
    res["mp4"] = str(out_mp4.relative_to(PROJECT_ROOT)) if out_mp4.is_file() else None
    res["video"] = vid
    res["wall_s"] = round(time.time() - t0, 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("slow_overtake", "stationary_avoid", "unsafe_reject", "dense_overtake", "all"), default="slow_overtake")
    ap.add_argument("--seeds", type=str, default="42")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--manifest", type=str, default="p8_results_manifest.json")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    specs = {
        "slow_overtake": ("roadwise_p8_slow_overtake.wbt", "slow_overtake", "chase", "01_p8_slow_overtake_1080p.mp4", 19.0),
        "stationary_avoid": ("roadwise_p8_stationary_avoid.wbt", "stationary_avoid", "chase", "02_p8_stationary_avoid_1080p.mp4", 20.0),
        "unsafe_reject": ("roadwise_p8_unsafe_reject.wbt", "unsafe_reject", "rear_side", "03_p8_unsafe_reject_1080p.mp4", 23.0),
        "dense_overtake": ("roadwise_p8_dense_overtake.wbt", "dense_overtake", "rear_side", "04_p8_dense_overtake_1080p.mp4", 28.0),
    }

    keys = ["slow_overtake", "stationary_avoid", "unsafe_reject", "dense_overtake"] if args.scene == "all" else [args.scene]
    out = []
    for k in keys:
        w, t, cam, mp4, dur = specs[k]
        for sd in seeds:
            r = run_p8_case(w, t, cam, mp4, duration_s=dur, seed=sd, record_video=(not args.no_video and sd == seeds[0]))
            out.append(r)
            print(json.dumps(r, indent=2), flush=True)

    manifest = OUT_DIR / args.manifest
    if manifest.is_file() and args.scene != "all" and len(seeds) == 1:
        try:
            prev = [item for item in json.loads(manifest.read_text(encoding="utf-8")) if item.get("tag") != out[0].get("tag")]
            out = prev + out
        except Exception:
            pass
    manifest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
