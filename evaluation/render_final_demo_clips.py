"""Render 1920x1080 30 FPS visualizer demo clips and keyframes from validated ROADWISE runs.

Reads recorded shadow_frames.jsonl telemetry without modifying model outputs or
controller telemetry. Outputs genuine 1:1 simulation-time clips synchronized
to logged timestamps alongside crisp 1080p keyframes for inspection.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualization.app import export_headless_screenshot
from visualization.data_loader import ShadowExperimentLoader
from visualization.renderer import RenderConfig, render_dashboard_snapshot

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


def _pick_featured_track(frame: dict) -> int | None:
    tracks = frame.get("tracks") or []
    cl = frame.get("closed_loop") or {}
    if isinstance(cl, dict) and cl.get("lead_track_id") is not None:
        return int(cl["lead_track_id"])
    mature_same = [
        t for t in tracks
        if t.get("mature") and not (t.get("risk") or {}).get("excluded_opposite", False)
    ]
    pool = mature_same or [t for t in tracks if t.get("mature")] or tracks
    if not pool:
        return None
    best = max(
        pool,
        key=lambda t: (
            float((t.get("risk") or {}).get("worst_case_risk", 0.0)),
            1 if (t.get("trajectories") or {}).get("v3") else 0,
            float(t.get("hits", 0)),
        ),
    )
    return int(best["track_id"])


def render_clip_1080p(
    log_dir: Path,
    output_mp4: Path,
    keyframe_png: Path,
    t_start_s: float,
    t_end_s: float,
    keyframe_t_s: float,
    view_span_x_m: float = 140.0,
    fps: int = 30,
) -> dict:
    loader = ShadowExperimentLoader(log_dir)
    loader.poll_new_data()
    if not loader.frames:
        raise RuntimeError(f"No frames in {log_dir}")

    cfg = RenderConfig(width=1540, height=1080, view_span_x_m=view_span_x_m)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    keyframe_png.parent.mkdir(parents=True, exist_ok=True)

    # Collect frame indices matching [t_start_s, t_end_s] cleanly at 10 Hz -> repeat 3x = 30 FPS
    indices = [
        i for i, fr in enumerate(loader.frames)
        if t_start_s - 1e-6 <= float(fr.get("sim_time_s", -1.0)) <= t_end_s + 1e-6
    ]
    if not indices:
        raise RuntimeError(f"No frames in time window [{t_start_s}, {t_end_s}] for {log_dir}")

    # Save exact keyframe PNG
    kf_idx = min(indices, key=lambda i: abs(float(loader.frames[i].get("sim_time_s", 0.0)) - keyframe_t_s))
    kf_tid = _pick_featured_track(loader.frames[kf_idx])
    export_headless_screenshot(
        log_dir=log_dir,
        output_path=keyframe_png,
        step_idx=kf_idx,
        selected_track_id=kf_tid,
        view_span_x_m=view_span_x_m,
        resolution="1080p",
    )

    ffmpeg_exe = _resolve_ffmpeg()
    repeat_factor = max(1, int(round(fps * 0.1)))  # 0.1 s logged telemetry cadence
    ffmpeg_cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", "1920x1080",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    written_video_frames = 0
    for i in indices:
        tid = _pick_featured_track(loader.frames[i])
        img = render_dashboard_snapshot(loader, i, cfg, selected_track_id=tid, panel_width=380)
        raw = img.tobytes()
        for _ in range(repeat_factor):
            proc.stdin.write(raw)
            written_video_frames += 1

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {stderr_out[-400:]}")

    return {
        "log_dir": log_dir.name,
        "output_mp4": str(output_mp4.relative_to(PROJECT_ROOT)),
        "keyframe_png": str(keyframe_png.relative_to(PROJECT_ROOT)),
        "sim_frames_used": len(indices),
        "video_frames": written_video_frames,
        "duration_s": round(written_video_frames / fps, 2),
        "resolution": "1920x1080",
        "fps": fps,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Render ROADWISE 1920x1080 30 FPS demo clips & keyframes")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "assets" / "final_demo")
    ap.add_argument("--shadow-high", type=Path, default=PROJECT_ROOT / "experiments" / "shadow_20261221_111837")
    ap.add_argument("--sudden-brake", type=Path, default=PROJECT_ROOT / "experiments" / "p7t_d2_sudden_brake_20261222_104431")
    ap.add_argument("--mixed-cl", type=Path, default=PROJECT_ROOT / "experiments" / "p7t_e1_mixed_20261222_104247")
    args = ap.parse_args()

    clips_dir = args.out_dir / "clips"
    frames_dir = args.out_dir / "keyframes"

    specs = [
        ("clip_a_high_density_shadow_1080p.mp4", "keyframe_a_high_density_shadow.png", args.shadow_high, 8.0, 18.0, 15.0, 145.0),
        ("clip_d_prediction_uncertainty_1080p.mp4", "keyframe_d_prediction_uncertainty.png", args.shadow_high, 11.0, 21.0, 16.0, 95.0),
        ("clip_b_sudden_braking_1080p.mp4", "keyframe_b_sudden_braking.png", args.sudden_brake, 7.0, 20.0, 12.5, 115.0),
        ("clip_c_mixed_closed_loop_1080p.mp4", "keyframe_c_mixed_closed_loop.png", args.mixed_cl, 6.0, 20.0, 9.4, 135.0),
    ]

    import json
    results = []
    for mp4_name, png_name, src, ts, te, tkf, span in specs:
        res = render_clip_1080p(
            log_dir=src,
            output_mp4=clips_dir / mp4_name,
            keyframe_png=frames_dir / png_name,
            t_start_s=ts,
            t_end_s=te,
            keyframe_t_s=tkf,
            view_span_x_m=span,
            fps=30,
        )
        results.append(res)
        print(json.dumps(res))

    manifest_p = args.out_dir / "demo_clips_manifest.json"
    manifest_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
