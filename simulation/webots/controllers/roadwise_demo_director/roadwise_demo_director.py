"""Non-invasive Webots 3D Demo Camera & Recording Supervisor controller.

Drives ONLY the Webots `Viewpoint` node (`follow`, `position`, `orientation`) and
native Webots `movieStartRecording` / `exportImage` during demonstration runs.
Never touches ego actuators, sensors, SUMO traffic trajectories, or planner state.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time

try:
    from controller import Supervisor
except ImportError:
    Supervisor = None  # type: ignore


def _axis_angle_look_flu(
    cam_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
) -> list[float]:
    """Compute Webots R2027a Viewpoint orientation [ax, ay, az, angle] (FLU: +X fwd, +Y left, +Z up)."""
    fx = target_pos[0] - cam_pos[0]
    fy = target_pos[1] - cam_pos[1]
    fz = target_pos[2] - cam_pos[2]
    norm = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
    fx, fy, fz = fx / norm, fy / norm, fz / norm

    # Camera +Y (left) = world_up (0, 0, 1) x cam_x
    yx, yy, yz = -fy, fx, 0.0
    yn = math.sqrt(yx * yx + yy * yy + yz * yz)
    if yn < 1e-6:
        yx, yy, yz = 0.0, 1.0, 0.0
    else:
        yx, yy, yz = yx / yn, yy / yn, yz / yn

    # Camera +Z (up) = cam_x x cam_y
    zx = fy * yz - fz * yy
    zy = fz * yx - fx * yz
    zz = fx * yy - fy * yx

    # Rotation matrix R with columns [cam_x, cam_y, cam_z]
    r00, r01, r02 = fx, yx, zx
    r10, r11, r12 = fy, yy, zy
    r20, r21, r22 = fz, yz, zz

    trace = r00 + r11 + r22
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    angle = math.acos(cos_theta)
    if angle < 1e-6:
        return [0.0, 0.0, 1.0, 0.0]
    if abs(angle - math.pi) < 1e-4:
        xx = max(0.0, 0.5 * (1.0 + r00))
        yy_d = max(0.0, 0.5 * (1.0 + r11))
        zz_d = max(0.0, 0.5 * (1.0 + r22))
        ax, ay, az = math.sqrt(xx), math.sqrt(yy_d), math.sqrt(zz_d)
        an = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
        return [ax / an, ay / an, az / an, math.pi]

    denom = 2.0 * math.sin(angle)
    ax = (r21 - r12) / denom
    ay = (r02 - r20) / denom
    az = (r10 - r01) / denom
    an = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
    return [ax / an, ay / an, az / an, angle]


def main() -> None:
    if Supervisor is None:
        return
    sup = Supervisor()
    dt_ms = int(sup.getBasicTimeStep())

    custom_preset = (sup.getCustomData() or "").strip() if hasattr(sup, "getCustomData") else ""
    preset = os.environ.get("ROADWISE_DEMO_CAMERA", "").strip() or custom_preset or "chase"
    frames_dir_env = os.environ.get("ROADWISE_DEMO_FRAMES_DIR", "").strip()
    frame_ext = os.environ.get("ROADWISE_DEMO_FRAME_EXT", "png").strip().lstrip(".") or "png"
    movie_out_env = os.environ.get("ROADWISE_DEMO_MOVIE_OUT", "").strip()
    duration_s = float(os.environ.get("ROADWISE_DEMO_DURATION_S", "18.0"))
    fps = int(os.environ.get("ROADWISE_DEMO_FPS", "1"))
    capture_every_n = max(1, int(round(1000.0 / (dt_ms * fps)))) if (dt_ms > 0 and fps > 0) else 100

    root_children = sup.getRoot().getField("children")
    vp_node = None
    for i in range(root_children.getCount()):
        node = root_children.getMFNode(i)
        if node is not None and node.getTypeName() == "Viewpoint":
            vp_node = node
            break
    ego_node = sup.getFromDef("WEBOTS_VEHICLE0")

    pos_field = vp_node.getField("position") if vp_node is not None else None
    ori_field = vp_node.getField("orientation") if vp_node is not None else None
    follow_field = vp_node.getField("follow") if vp_node is not None else None
    if follow_field is not None:
        follow_field.setSFString("")

    # World-frame offsets around Ego (Ego moves -X: +X is behind, -X is ahead, +Y is left, +Z is up)
    presets = {
        "chase": ((+12.5, +1.8, +3.6), (-26.0, 0.0, +0.9)),
        "rear_side": ((+14.0, +7.6, +5.8), (-24.0, -0.5, +0.8)),
        "wide": ((+21.5, +13.5, +10.5), (-32.0, -1.0, +0.6)),
    }
    cam_off, look_off = presets.get(preset, presets["chase"])

    frames_dir = Path(frames_dir_env) if frames_dir_env else None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    movie_started = False
    if movie_out_env:
        Path(movie_out_env).parent.mkdir(parents=True, exist_ok=True)

    sm_cam = None
    step_idx = 0
    saved_idx = 0
    while sup.step(dt_ms) != -1:
        t_s = sup.getTime()
        if ego_node is not None and pos_field is not None and ori_field is not None:
            ep = ego_node.getPosition()
            raw_cam = (ep[0] + cam_off[0], ep[1] + cam_off[1], ep[2] + cam_off[2])
            if sm_cam is None:
                sm_cam = list(raw_cam)
            else:
                alpha = 0.16
                sm_cam[0] += alpha * (raw_cam[0] - sm_cam[0])
                sm_cam[1] += alpha * (raw_cam[1] - sm_cam[1])
                sm_cam[2] += alpha * (raw_cam[2] - sm_cam[2])
            tgt = (ep[0] + look_off[0], ep[1] + look_off[1], ep[2] + look_off[2])
            pos_field.setSFVec3f(sm_cam)
            ori_field.setSFRotation(_axis_angle_look_flu(tuple(sm_cam), tgt))

        if movie_out_env and not movie_started and step_idx == 25:
            sup.movieStartRecording(movie_out_env, 1920, 1080, 0, 100, 1, False)
            movie_started = True

        if frames_dir is not None and step_idx >= 10 and (step_idx % capture_every_n == 0):
            sup.exportImage(str(frames_dir / f"frame_{saved_idx:05d}.{frame_ext}"), 92 if frame_ext == "jpg" else 100)
            saved_idx += 1

        step_idx += 1
        if t_s >= duration_s:
            if movie_started:
                sup.movieStopRecording()
                t0 = time.time()
                while not sup.movieIsReady() and (time.time() - t0) < 45.0:
                    sup.step(dt_ms)
                done_flag = Path(movie_out_env + ".done")
                done_flag.write_text("ok\n", encoding="utf-8")
            sup.simulationQuit(0)
            break


if __name__ == "__main__":
    main()
