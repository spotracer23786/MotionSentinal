"""Record actual 3D Webots simulation footage (1920x1080 @ 30 FPS) with SUMO traffic.

Uses non-destructive `roadwise_demo_*_3d.wbt` worlds and `roadwise_demo_director`
(Webots Supervisor movieStartRecording + smooth camera presets + exportImage keyframes)
while `roadwise_traffic_cl_controller` drives the Lincoln MKZ ego vehicle.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

WEBOTS_EXE = r"C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe"
EXP_DIR = PROJECT_ROOT / "experiments"
OUT_ROOT = PROJECT_ROOT / "assets" / "final_demo" / "webots_footage"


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


def _kill_leftovers() -> None:
    for img in ("webots.exe", "webots-bin.exe", "sumo.exe", "sumo-gui.exe"):
        subprocess.run(["taskkill", "/F", "/T", "/IM", img], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.2)


def _probe_video(mp4_path: Path) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return {"ok": False, "error": "cannot open mp4"}
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Sample first and middle frame luminance/motion difference
    ret1, f1 = cap.read()
    mid_idx = max(1, cnt // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
    ret2, f2 = cap.read()
    cap.release()
    motion_mad = float(abs(f2.astype("float32") - f1.astype("float32")).mean()) if (ret1 and ret2) else 0.0
    return {
        "ok": True,
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "frames": cnt,
        "duration_s": round(cnt / fps, 2) if fps > 0 else 0.0,
        "frame_motion_mad": round(motion_mad, 2),
    }


def record_scene(
    world_name: str,
    tag: str,
    cam_preset: str,
    out_mp4: Path,
    duration_s: float = 16.0,
    cruise_kmh: float = 39.6,
    timeout_wall_s: float = 180.0,
) -> dict:
    _kill_leftovers()
    world_path = PROJECT_ROOT / "simulation" / "webots" / "worlds" / world_name
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    done_flag = Path(str(out_mp4) + ".done")
    if out_mp4.is_file():
        out_mp4.unlink()
    if done_flag.is_file():
        done_flag.unlink()
    frames_dir = out_mp4.parent / "keyframes" / tag
    if frames_dir.is_dir():
        for old_f in frames_dir.iterdir():
            if old_f.is_file():
                old_f.unlink()
    frames_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"p7t_{tag}_"
    before = {p.name for p in EXP_DIR.iterdir() if p.is_dir() and p.name.startswith(prefix)}

    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["ROADWISE_P7_TRAFFIC_TAG"] = tag
    env["ROADWISE_P7_CRUISE_KMH"] = str(cruise_kmh)
    env["ROADWISE_P7_DURATION_S"] = str(duration_s + 5.0)
    env["ROADWISE_DEMO_CAMERA"] = cam_preset
    env["ROADWISE_DEMO_MOVIE_OUT"] = str(out_mp4)
    env["ROADWISE_DEMO_FRAMES_DIR"] = str(frames_dir)
    env["ROADWISE_DEMO_DURATION_S"] = str(duration_s)
    env["ROADWISE_DEMO_FPS"] = "1"  # export 1 PNG/s keyframe while native movie captures full-rate MP4

    t0 = time.time()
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
        if done_flag.is_file() and out_mp4.is_file() and out_mp4.stat().st_size > 100_000:
            time.sleep(0.5)
            break
        if proc.poll() is not None:
            break
        if time.time() - t0 > timeout_wall_s:
            break
        time.sleep(0.5)

    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _kill_leftovers()
    if done_flag.is_file():
        done_flag.unlink()
    wall_s = round(time.time() - t0, 2)

    # Conform native Webots MP4 (default 25 FPS) to exact 1920x1080 @ 30.0 FPS H.264 if valid
    if out_mp4.is_file() and out_mp4.stat().st_size > 100_000:
        ffmpeg = _resolve_ffmpeg()
        tmp_mp4 = out_mp4.with_suffix(".tmp30.mp4")
        rc = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(out_mp4),
                "-vf", "fps=30", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        if rc == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 100_000:
            tmp_mp4.replace(out_mp4)
        elif tmp_mp4.is_file():
            tmp_mp4.unlink()

    info = _probe_video(out_mp4) if out_mp4.is_file() else {"ok": False, "error": "mp4 missing"}
    # Also verify ego motion from CSV
    ego_motion = {}
    if exp_path and (exp_path / "traffic_cl_steps.csv").is_file():
        import pandas as pd
        df = pd.read_csv(exp_path / "traffic_cl_steps.csv")
        if len(df):
            ego_motion = {
                "run_dir": exp_path.name,
                "ego_x_start": round(float(df["ego_x"].iloc[0]), 2),
                "ego_x_end": round(float(df["ego_x"].iloc[-1]), 2),
                "ego_speed_min_mps": round(float(df["ego_speed_mps"].min()), 2),
                "ego_speed_max_mps": round(float(df["ego_speed_mps"].max()), 2),
                "commands_accepted": int((df["command_accepted"] == True).sum()) if "command_accepted" in df else len(df),
            }
    return {
        "world": world_name,
        "tag": tag,
        "camera": cam_preset,
        "mp4": str(out_mp4.relative_to(PROJECT_ROOT)),
        "wall_s": wall_s,
        "video": info,
        "ego": ego_motion,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=("all", "mixed", "following", "braking", "wide"), default="all")
    args = ap.parse_args()

    scenes = {
        "mixed": ("roadwise_demo_mixed_3d.wbt", "demo_3d_mixed", "chase", OUT_ROOT / "01_webots_mixed_traffic_1080p.mp4", 16.5),
        "following": ("roadwise_demo_following_3d.wbt", "demo_3d_following", "chase", OUT_ROOT / "02_webots_adaptive_following_1080p.mp4", 22.0),
        "braking": ("roadwise_demo_braking_3d.wbt", "demo_3d_braking", "rear_side", OUT_ROOT / "03_webots_sudden_braking_1080p.mp4", 18.5),
        "wide": ("roadwise_demo_wide_3d.wbt", "demo_3d_wide", "wide", OUT_ROOT / "04_webots_wide_traffic_1080p.mp4", 17.0),
    }

    keys = ["mixed", "following", "braking", "wide"] if args.scene == "all" else [args.scene]
    results = []
    for k in keys:
        w, tag, cam, mp4, dur = scenes[k]
        r = record_scene(w, tag, cam, mp4, duration_s=dur)
        results.append(r)
        print(json.dumps(r, indent=2), flush=True)

    (OUT_ROOT / "webots_footage_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
