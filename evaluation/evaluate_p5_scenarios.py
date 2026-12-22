"""Phase 5 quantitative scenario evaluator for ROADWISE.

Evaluates Webots + SUMO shadow-mode runs against deterministic scenario manifests
(tracking attribution, 2D footprint-aware TTC, CV vs LSTM vs Adaptive accuracy
across horizons/classes/behaviors/occlusion, risk & brake response delays,
runtime latency, and quantitative acceptance gates).

SUMO ground-truth records (``sumo_eval_ground_truth``) are used strictly for
offline evaluation and actor attribution, never as operational inputs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.analyze_shadow_logs import analyze_shadow_logs
from perception.frames import (
    DEFAULT_EXTRINSICS,
    body_to_world_point,
    radar_local_to_body,
    wrap_angle,
)
from safety.geometry import dimensions_for_class, obb_distance

# Fixed evaluation thresholds (never tuned per scenario).
RISK_ESCALATION_EXPECTED_THRESHOLD = 0.20
RISK_ESCALATION_WORST_THRESHOLD = 0.50
RISK_ESCALATION_TTC_S = 3.5
PRE_TRIGGER_ANTICIPATION_WINDOW_S = 1.5
PRE_TRIGGER_FALSE_ALARM_TTC_S = 5.0
PRE_TRIGGER_FALSE_ALARM_CLEARANCE_M = 6.0
HORIZONS_S = (0.5, 1.0, 2.0, 3.0)
HORIZON_TIME_TOL_S = 0.06
RADAR_MIN_RANGE_M = 1.5
RADAR_MAX_RANGE_M = 100.0
RADAR_HALF_FOV_RAD = 0.70


def _finite(val: Any) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def compute_footprint_ttc(
    ego_x: float,
    ego_y: float,
    ego_vx: float,
    ego_vy: float,
    ego_heading: float,
    ego_length: float,
    ego_width: float,
    target_x: float,
    target_y: float,
    target_vx: float,
    target_vy: float,
    target_heading: float,
    target_length: float,
    target_width: float,
    horizon_s: float = 10.0,
    dt: float = 0.05,
) -> float:
    """Compute 2D oriented-footprint Time-To-Collision (seconds).

    Mathematical method & assumptions:
      1. Both vehicles are propagated under constant-velocity 2D kinematics
         ``p(t) = p0 + v * t`` with fixed orientations ``ego_heading`` and
         ``target_heading`` over ``t in [0, horizon_s]``.
      2. If any kinematic input is non-finite, returns ``math.inf``.
      3. If the t=0 OBB surface clearance ``obb_distance(...) <= 1e-6``, returns ``0.0``.
      4. Conservative bounding-circle pruning: if the closest center-to-center
         approach over ``[0, horizon_s]`` exceeds ``r_ego + r_target`` (half-diagonals),
         no OBB contact can occur, so ``math.inf`` is returned without scanning.
      5. Otherwise samples ``obb_distance`` every ``dt`` seconds and refines the
         first contact interval ``[t_{k-1}, t_k]`` by bisection (16 iterations)
         to ~0.001 ms resolution. Non-closing / laterally passing trajectories
         return ``math.inf``.
    """
    vals = (
        ego_x,
        ego_y,
        ego_vx,
        ego_vy,
        ego_heading,
        ego_length,
        ego_width,
        target_x,
        target_y,
        target_vx,
        target_vy,
        target_heading,
        target_length,
        target_width,
    )
    if not all(_finite(v) for v in vals) or horizon_s <= 0.0 or dt <= 0.0:
        return math.inf

    el = max(0.2, float(ego_length))
    ew = max(0.2, float(ego_width))
    tl = max(0.2, float(target_length))
    tw = max(0.2, float(target_width))

    d0 = obb_distance(
        ego_x, ego_y, ego_heading, el, ew, target_x, target_y, target_heading, tl, tw
    )
    if d0 <= 1e-6:
        return 0.0

    dx0 = target_x - ego_x
    dy0 = target_y - ego_y
    dvx = target_vx - ego_vx
    dvy = target_vy - ego_vy
    dv_sq = dvx * dvx + dvy * dvy

    r_sum = 0.5 * (math.hypot(el, ew) + math.hypot(tl, tw))
    if dv_sq <= 1e-12:
        return math.inf

    t_cpa = max(0.0, min(horizon_s, -(dx0 * dvx + dy0 * dvy) / dv_sq))
    min_center_dist = math.hypot(dx0 + dvx * t_cpa, dy0 + dvy * t_cpa)
    if min_center_dist > r_sum + 0.05:
        return math.inf

    steps = max(1, int(math.ceil(horizon_s / dt)))
    prev_t = 0.0
    for k in range(1, steps + 1):
        t = min(horizon_s, k * dt)
        d = obb_distance(
            ego_x + ego_vx * t,
            ego_y + ego_vy * t,
            ego_heading,
            el,
            ew,
            target_x + target_vx * t,
            target_y + target_vy * t,
            target_heading,
            tl,
            tw,
        )
        if d <= 1e-6:
            lo, hi = prev_t, t
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                dm = obb_distance(
                    ego_x + ego_vx * mid,
                    ego_y + ego_vy * mid,
                    ego_heading,
                    el,
                    ew,
                    target_x + target_vx * mid,
                    target_y + target_vy * mid,
                    target_heading,
                    tl,
                    tw,
                )
                if dm <= 1e-6:
                    hi = mid
                else:
                    lo = mid
            return round(float(hi), 4)
        prev_t = t

    return math.inf


def _infer_heading(vx: float, vy: float, fallback: float) -> float:
    if _finite(vx) and _finite(vy) and math.hypot(vx, vy) > 0.5:
        return math.atan2(vy, vx)
    return float(fallback) if _finite(fallback) else 0.0


def load_shadow_frames(jsonl_path: Path) -> list[dict]:
    frames: list[dict] = []
    if not jsonl_path.is_file():
        return frames
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                frames.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return frames


def compute_horizon_prediction_errors(
    frames: list[dict],
    horizons_s: tuple[float, ...] = HORIZONS_S,
) -> dict[str, dict]:
    """Evaluate CV, LSTM, and Adaptive ADE/FDE at discrete horizons from logged frames.

    Uses future observed positions of the same ``track_id`` (or matching
    ``eval_sumo_id``) recorded in ``shadow_frames.jsonl`` so all three models
    are scored on identical ground-truth track continuations.
    """
    if not frames:
        return {}

    # Build quick time-ordered lookup by track_id and eval_sumo_id
    frame_times = [float(f.get("sim_time_s", 0.0)) for f in frames]
    obs_by_frame_tid: list[dict[int, tuple[float, float]]] = []
    obs_by_frame_sid: list[dict[str, tuple[float, float]]] = []
    for f in frames:
        t_map: dict[int, tuple[float, float]] = {}
        s_map: dict[str, tuple[float, float]] = {}
        for tr in f.get("tracks") or ():
            if _finite(tr.get("x")) and _finite(tr.get("y")):
                px, py = float(tr["x"]), float(tr["y"])
                if tr.get("track_id") is not None:
                    t_map[int(tr["track_id"])] = (px, py)
                sid = tr.get("eval_sumo_id")
                if sid:
                    s_map[str(sid)] = (px, py)
        # Prefer SUMO ground-truth xy for eval_sumo_id when present
        for gt in f.get("sumo_eval_ground_truth") or ():
            if gt.get("sumo_id") and _finite(gt.get("x")) and _finite(gt.get("y")):
                s_map[str(gt["sumo_id"])] = (float(gt["x"]), float(gt["y"]))
        obs_by_frame_tid.append(t_map)
        obs_by_frame_sid.append(s_map)

    acc: dict[float, dict[str, list[float]]] = {
        h: {"cv": [], "lstm": [], "adaptive": []} for h in horizons_s
    }

    times_arr = np.asarray(frame_times, dtype=float)
    for i, f in enumerate(frames):
        t0 = frame_times[i]
        for tr in f.get("tracks") or ():
            if not tr.get("mature"):
                continue
            trajs = tr.get("trajectories") or {}
            cv_pts = trajs.get("cv")
            lstm_pts = trajs.get("lstm")
            adap_pts = trajs.get("adaptive")
            if not (cv_pts and lstm_pts and adap_pts):
                continue
            tid = tr.get("track_id")
            sid = tr.get("eval_sumo_id")

            for h in horizons_s:
                traj_idx = int(round(h / 0.1)) - 1
                if (
                    traj_idx < 0
                    or traj_idx >= len(cv_pts)
                    or traj_idx >= len(lstm_pts)
                    or traj_idx >= len(adap_pts)
                ):
                    continue
                target_t = t0 + h
                j = int(np.searchsorted(times_arr, target_t))
                best_j = None
                best_dt = HORIZON_TIME_TOL_S + 1e-6
                for cand in (j - 1, j, j + 1):
                    if 0 <= cand < len(frame_times):
                        dt_err = abs(frame_times[cand] - target_t)
                        if dt_err < best_dt:
                            best_dt = dt_err
                            best_j = cand
                if best_j is None:
                    continue

                gt_xy = None
                if sid and str(sid) in obs_by_frame_sid[best_j]:
                    gt_xy = obs_by_frame_sid[best_j][str(sid)]
                elif tid is not None and int(tid) in obs_by_frame_tid[best_j]:
                    gt_xy = obs_by_frame_tid[best_j][int(tid)]
                if gt_xy is None:
                    continue

                gx, gy = gt_xy
                acc[h]["cv"].append(math.hypot(cv_pts[traj_idx][0] - gx, cv_pts[traj_idx][1] - gy))
                acc[h]["lstm"].append(math.hypot(lstm_pts[traj_idx][0] - gx, lstm_pts[traj_idx][1] - gy))
                acc[h]["adaptive"].append(math.hypot(adap_pts[traj_idx][0] - gx, adap_pts[traj_idx][1] - gy))

    out: dict[str, dict] = {}
    for h in horizons_s:
        key = f"{h:.1f}s"
        n = len(acc[h]["cv"])
        out[key] = {
            "count": n,
            "cv_error_m": round(float(np.mean(acc[h]["cv"])), 4) if n else None,
            "lstm_error_m": round(float(np.mean(acc[h]["lstm"])), 4) if n else None,
            "adaptive_error_m": round(float(np.mean(acc[h]["adaptive"])), 4) if n else None,
        }
    return out


def evaluate_safety_and_responsiveness(
    frames: list[dict],
    trigger_time_s: Optional[float] = None,
) -> dict[str, Any]:
    """Compute per-run 2D footprint TTC, clearance, risk escalation, and delays."""
    min_ttc_s = math.inf
    min_ttc_frame: Optional[dict] = None
    min_clearance_m = math.inf
    min_sep_m = math.inf

    qualifying_risk_times: list[float] = []
    qualifying_brake_times: list[float] = []
    false_alarm_before_trigger = 0
    per_step_ttc: list[float] = []

    for f in frames:
        t_s = float(f.get("sim_time_s", 0.0))
        ego = f.get("ego") or {}
        if not (_finite(ego.get("x")) and _finite(ego.get("y"))):
            continue
        ex = float(ego["x"])
        ey = float(ego["y"])
        evx = float(ego.get("vx", 0.0))
        evy = float(ego.get("vy", 0.0))
        ehead = float(ego.get("heading_rad", math.pi))
        elen = float(ego.get("length", 4.93))
        ewid = float(ego.get("width", 1.86))

        frame_min_ttc = math.inf
        frame_min_clear = math.inf
        frame_max_exp_risk = 0.0
        frame_max_worst_risk = 0.0

        for tr in f.get("tracks") or ():
            if not (_finite(tr.get("x")) and _finite(tr.get("y"))):
                continue
            tx = float(tr["x"])
            ty = float(tr["y"])
            tvx = float(tr.get("vx", 0.0))
            tvy = float(tr.get("vy", 0.0))
            vcls = str(tr.get("vehicle_class", "car"))
            dflt_l, dflt_w = dimensions_for_class(vcls)
            tlen = float(tr.get("length", dflt_l))
            twid = float(tr.get("width", dflt_w))
            thead = _infer_heading(tvx, tvy, ehead)

            ttc = compute_footprint_ttc(
                ex, ey, evx, evy, ehead, elen, ewid,
                tx, ty, tvx, tvy, thead, tlen, twid,
            )
            if ttc < frame_min_ttc:
                frame_min_ttc = ttc
                if ttc < min_ttc_s:
                    min_ttc_s = ttc
                    min_ttc_frame = {
                        "sim_time_s": t_s,
                        "track_id": tr.get("track_id"),
                        "eval_sumo_id": tr.get("eval_sumo_id"),
                        "ttc_s": ttc,
                    }

            fp_clear = obb_distance(ex, ey, ehead, elen, ewid, tx, ty, thead, tlen, twid)
            if fp_clear < frame_min_clear:
                frame_min_clear = fp_clear
            min_clearance_m = min(min_clearance_m, fp_clear)
            min_sep_m = min(min_sep_m, math.hypot(tx - ex, ty - ey))

            risk = tr.get("risk") or {}
            frame_max_exp_risk = max(frame_max_exp_risk, float(risk.get("expected_risk", 0.0)))
            frame_max_worst_risk = max(frame_max_worst_risk, float(risk.get("worst_case_risk", 0.0)))

        # Also respect planner action_scores expected/worst-case risk when available
        planner = f.get("planner") or {}
        proposed = str(planner.get("proposed_action", ""))
        sup = f.get("supervisor") or {}
        approved = str(sup.get("approved_action", ""))
        maintain_score = (planner.get("action_scores") or {}).get("maintain") or {}
        frame_max_exp_risk = max(frame_max_exp_risk, float(maintain_score.get("expected_risk", 0.0)))
        frame_max_worst_risk = max(frame_max_worst_risk, float(maintain_score.get("worst_case_risk", 0.0)))

        if math.isfinite(frame_min_ttc):
            per_step_ttc.append(frame_min_ttc)

        is_qualifying_risk = (
            (frame_max_exp_risk >= RISK_ESCALATION_EXPECTED_THRESHOLD)
            or (frame_max_worst_risk >= RISK_ESCALATION_WORST_THRESHOLD)
            or (frame_min_ttc <= RISK_ESCALATION_TTC_S)
        )
        if is_qualifying_risk:
            qualifying_risk_times.append(t_s)
            if (
                trigger_time_s is not None
                and t_s < trigger_time_s - PRE_TRIGGER_ANTICIPATION_WINDOW_S
                and frame_min_ttc > PRE_TRIGGER_FALSE_ALARM_TTC_S
                and frame_min_clear > PRE_TRIGGER_FALSE_ALARM_CLEARANCE_M
            ):
                false_alarm_before_trigger += 1

        if proposed == "brake" or approved == "brake":
            qualifying_brake_times.append(t_s)

    risk_detection_delay_s: Optional[float] = None
    risk_detection_status = "not_applicable"
    brake_response_delay_s: Optional[float] = None
    brake_response_status = "not_applicable"

    if trigger_time_s is not None:
        win_start = float(trigger_time_s) - PRE_TRIGGER_ANTICIPATION_WINDOW_S
        in_win_risk = [t for t in qualifying_risk_times if t >= win_start]
        if in_win_risk:
            delay = round(float(in_win_risk[0] - float(trigger_time_s)), 3)
            risk_detection_delay_s = delay
            risk_detection_status = "negative_early" if delay < 0.0 else "positive"
        else:
            risk_detection_status = "no_detection"

        in_win_brake = [t for t in qualifying_brake_times if t >= win_start]
        if in_win_brake:
            b_delay = round(float(in_win_brake[0] - float(trigger_time_s)), 3)
            brake_response_delay_s = b_delay
            brake_response_status = "negative_early" if b_delay < 0.0 else "positive"
        else:
            brake_response_status = "no_brake_response"

    return {
        "min_ttc_s": round(float(min_ttc_s), 4) if math.isfinite(min_ttc_s) else None,
        "min_ttc_event": min_ttc_frame,
        "min_footprint_clearance_m": round(float(min_clearance_m), 3) if math.isfinite(min_clearance_m) else None,
        "min_separation_m": round(float(min_sep_m), 3) if math.isfinite(min_sep_m) else None,
        "closing_ttc_steps": len(per_step_ttc),
        "qualifying_risk_steps": len(qualifying_risk_times),
        "qualifying_brake_steps": len(qualifying_brake_times),
        "trigger_time_s": trigger_time_s,
        "risk_detection_delay_s": risk_detection_delay_s,
        "risk_detection_status": risk_detection_status,
        "false_alarms_before_trigger": int(false_alarm_before_trigger),
        "brake_response_delay_s": brake_response_delay_s,
        "brake_response_status": brake_response_status,
    }


def evaluate_key_actors_and_occlusion(
    frames: list[dict],
    key_actors: list[dict],
) -> dict[str, Any]:
    """Audit scripted SUMO actors, radar visibility gaps (occlusion), coasting, and reacquisition."""
    if not frames or not key_actors:
        return {}

    results: dict[str, Any] = {}
    for actor in key_actors:
        sid = str(actor.get("sumo_id", ""))
        if not sid:
            continue
        wire_sids = {sid, sid[:15]}
        in_fov_steps = 0
        raw_detected_steps = 0
        matched_track_steps = 0
        coasting_steps = 0
        mature_steps = 0
        mature_resets = 0
        prev_mature = False
        track_ids_seen: list[int] = []
        id_switches = 0
        prev_tid: Optional[int] = None

        # Contiguous gap tracking while actor is physically inside radar FOV
        raw_gaps: list[dict] = []
        cur_gap_start: Optional[float] = None
        cur_gap_steps = 0
        uncertainties_coasting: list[float] = []
        uncertainties_active: list[float] = []

        for f in frames:
            t_s = float(f.get("sim_time_s", 0.0))
            ego = f.get("ego") or {}
            ex = float(ego.get("x", 0.0))
            ey = float(ego.get("y", 0.0))
            ehead = float(ego.get("heading_rad", math.pi))

            gt_rec = None
            for rec in f.get("sumo_eval_ground_truth") or ():
                if str(rec.get("sumo_id", "")) in wire_sids:
                    gt_rec = rec
                    break

            matched_tr = None
            for tr in f.get("tracks") or ():
                if str(tr.get("eval_sumo_id", "")) in wire_sids:
                    matched_tr = tr
                    break

            in_fov = False
            has_raw_det = False
            if gt_rec is not None:
                rx_b, ry_b = radar_local_to_body(0.0, 0.0, DEFAULT_EXTRINSICS)
                rx_w, ry_w = body_to_world_point(rx_b, ry_b, ex, ey, ehead)
                los_yaw = ehead + DEFAULT_EXTRINSICS.radar_yaw_offset
                gx, gy = float(gt_rec["x"]), float(gt_rec["y"])
                dist = math.hypot(gx - rx_w, gy - ry_w)
                az = wrap_angle(math.atan2(gy - ry_w, gx - rx_w) - los_yaw)
                if RADAR_MIN_RANGE_M <= dist <= RADAR_MAX_RANGE_M and abs(az) <= RADAR_HALF_FOV_RAD:
                    in_fov = True
                    in_fov_steps += 1
                    gate = 0.5 * float(gt_rec.get("length", 4.8)) + 3.5
                    for det in f.get("radar_detections") or ():
                        dx, dy = det.get("x_world"), det.get("y_world")
                        if _finite(dx) and _finite(dy) and math.hypot(float(dx) - gx, float(dy) - gy) <= gate:
                            has_raw_det = True
                            break
                    if has_raw_det:
                        raw_detected_steps += 1
                        if cur_gap_start is not None:
                            raw_gaps.append(
                                {
                                    "start_s": round(cur_gap_start, 3),
                                    "end_s": round(t_s, 3),
                                    "duration_s": round(t_s - cur_gap_start, 3),
                                    "missed_steps": cur_gap_steps,
                                }
                            )
                            cur_gap_start = None
                            cur_gap_steps = 0
                    else:
                        if cur_gap_start is None:
                            cur_gap_start = t_s
                        cur_gap_steps += 1

            if matched_tr is not None:
                matched_track_steps += 1
                tid = int(matched_tr["track_id"])
                if not track_ids_seen or track_ids_seen[-1] != tid:
                    track_ids_seen.append(tid)
                if prev_tid is not None and prev_tid != tid:
                    id_switches += 1
                prev_tid = tid

                is_coast = bool(matched_tr.get("coasting", False))
                unc = float(matched_tr.get("position_uncertainty_m", 0.0))
                if is_coast:
                    coasting_steps += 1
                    uncertainties_coasting.append(unc)
                else:
                    uncertainties_active.append(unc)

                is_mat = bool(matched_tr.get("mature", False))
                if is_mat:
                    mature_steps += 1
                if prev_mature and not is_mat:
                    mature_resets += 1
                prev_mature = is_mat

        if cur_gap_start is not None and frames:
            end_t = float(frames[-1].get("sim_time_s", cur_gap_start))
            raw_gaps.append(
                {
                    "start_s": round(cur_gap_start, 3),
                    "end_s": round(end_t, 3),
                    "duration_s": round(max(0.0, end_t - cur_gap_start), 3),
                    "missed_steps": cur_gap_steps,
                }
            )

        longest_gap = max(raw_gaps, key=lambda g: g["missed_steps"]) if raw_gaps else None
        results[sid] = {
            "role": str(actor.get("role", "")),
            "vehicle_class": str(actor.get("vehicle_class", "unknown")),
            "in_fov_steps": in_fov_steps,
            "raw_detected_steps": raw_detected_steps,
            "raw_detection_rate": round(raw_detected_steps / in_fov_steps, 4) if in_fov_steps else 0.0,
            "matched_track_steps": matched_track_steps,
            "track_continuity": round(matched_track_steps / in_fov_steps, 4) if in_fov_steps else 0.0,
            "coasting_steps": coasting_steps,
            "mature_steps": mature_steps,
            "mature_history_resets": mature_resets,
            "unique_track_ids": sorted(set(track_ids_seen)),
            "id_switches": id_switches,
            "raw_radar_gaps_count": len(raw_gaps),
            "longest_raw_radar_gap": longest_gap,
            "mean_unc_active_m": round(float(np.mean(uncertainties_active)), 3) if uncertainties_active else None,
            "mean_unc_coasting_m": round(float(np.mean(uncertainties_coasting)), 3) if uncertainties_coasting else None,
        }

    return results


def _check_acceptance_gates(
    summary: dict,
    safety: dict,
    actor_eval: dict,
    manifest: dict,
) -> dict[str, Any]:
    criteria = manifest.get("acceptance_criteria") or {}
    failed: list[str] = []
    checks: dict[str, bool] = {}

    steps = summary.get("steps") or {}
    dt = summary.get("detections_and_tracking") or {}
    se = summary.get("sumo_track_eval") or {}
    lat = summary.get("latency_ms") or {}

    min_dur = float(criteria.get("min_sim_duration_s", 20.0))
    ok_dur = float(steps.get("sim_duration_s", 0.0)) >= min_dur
    checks["min_sim_duration_s"] = ok_dur
    if not ok_dur:
        failed.append(f"sim_duration_s={steps.get('sim_duration_s')} < {min_dur}")

    ok_ego = int(steps.get("invalid_ego", 0)) == 0
    checks["zero_invalid_ego"] = ok_ego
    if not ok_ego:
        failed.append(f"invalid_ego={steps.get('invalid_ego')} != 0")

    max_p95 = float(criteria.get("max_p95_latency_ms", 100.0))
    ok_lat = float(lat.get("p95", 0.0)) <= max_p95
    checks["max_p95_latency_ms"] = ok_lat
    if not ok_lat:
        failed.append(f"p95_latency_ms={lat.get('p95', 0.0):.2f} > {max_p95}")

    if "min_detection_rate" in criteria:
        tot = int(se.get("total_in_fov_obs", 0))
        missed = int(se.get("missed_detections", 0))
        det_rate = (tot - missed) / tot if tot > 0 else 0.0
        ok_det = det_rate >= float(criteria["min_detection_rate"])
        checks["min_detection_rate"] = ok_det
        if not ok_det:
            failed.append(f"detection_rate={det_rate:.3f} < {criteria['min_detection_rate']}")

    if "min_track_continuity" in criteria:
        cont = float(se.get("track_continuity", 0.0))
        ok_cont = cont >= float(criteria["min_track_continuity"])
        checks["min_track_continuity"] = ok_cont
        if not ok_cont:
            failed.append(f"track_continuity={cont:.3f} < {criteria['min_track_continuity']}")

    if "min_active_tracks_max" in criteria:
        ok_trk = int(dt.get("active_tracks_max", 0)) >= int(criteria["min_active_tracks_max"])
        checks["min_active_tracks_max"] = ok_trk
        if not ok_trk:
            failed.append(
                f"active_tracks_max={dt.get('active_tracks_max', 0)} < {criteria['min_active_tracks_max']}"
            )

    if criteria.get("require_key_actors_detected", False):
        missing_actors = [
            sid
            for sid, info in actor_eval.items()
            if info.get("raw_detected_steps", 0) == 0 and info.get("matched_track_steps", 0) == 0
        ]
        ok_act = len(missing_actors) == 0 and len(actor_eval) > 0
        checks["require_key_actors_detected"] = ok_act
        if not ok_act:
            failed.append(f"missing_key_actors={missing_actors}")

    if criteria.get("require_risk_detection", False):
        ok_risk = safety.get("risk_detection_status") in ("negative_early", "positive")
        checks["require_risk_detection"] = ok_risk
        if not ok_risk:
            failed.append(f"risk_detection_status={safety.get('risk_detection_status')}")

    if criteria.get("require_occlusion_observed", False):
        occl_sid = criteria.get("occluded_actor_id")
        a_info = actor_eval.get(str(occl_sid), {}) if occl_sid else {}
        gap = a_info.get("longest_raw_radar_gap") or {}
        ok_occ = int(gap.get("missed_steps", 0)) >= int(criteria.get("min_occlusion_steps", 2))
        checks["require_occlusion_observed"] = ok_occ
        if not ok_occ:
            failed.append(f"occlusion_missed_steps={gap.get('missed_steps', 0)}")

    return {
        "passed": len(failed) == 0,
        "checks": checks,
        "failed_gates": failed,
    }


def evaluate_p5_run(log_dir: Path, manifest_path: Path) -> dict[str, Any]:
    """Evaluate a single live/recorded shadow-mode experiment against its P5 manifest."""
    log_dir = Path(log_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    summary = analyze_shadow_logs(log_dir)
    frames = load_shadow_frames(log_dir / "shadow_frames.jsonl")

    # Compute explicit detection_rate if not yet cached in historical sumo_eval_json
    se = summary.setdefault("sumo_track_eval", {})
    tot_fov = int(se.get("total_in_fov_obs", 0))
    missed = int(se.get("missed_detections", 0))
    if "detection_rate" not in se:
        se["detection_rate"] = round((tot_fov - missed) / tot_fov, 4) if tot_fov > 0 else 0.0
    se["detection_rate_denominator"] = "total_in_fov_obs"

    trigger_t = manifest.get("actual_trigger_time_s")
    if trigger_t is None:
        trigger_t = manifest.get("expected_trigger_time_s")

    safety = evaluate_safety_and_responsiveness(frames, trigger_time_s=trigger_t)
    horizons = compute_horizon_prediction_errors(frames)
    actor_eval = evaluate_key_actors_and_occlusion(
        frames, manifest.get("key_actors") or []
    )
    gates = _check_acceptance_gates(summary, safety, actor_eval, manifest)

    return {
        "scenario_id": manifest.get("scenario_id"),
        "scenario_name": manifest.get("scenario_name"),
        "seed": manifest.get("seed"),
        "log_dir": str(log_dir),
        "manifest_path": str(manifest_path),
        "summary": summary,
        "safety_and_responsiveness": safety,
        "prediction_by_horizon": horizons,
        "key_actor_evaluation": actor_eval,
        "acceptance_gates": gates,
    }


DEFAULT_P5_RUNS = [
    ("high", "experiments/shadow_20261221_003527"),
    ("moto_cutin", "experiments/shadow_20261221_002521"),
    ("sudden_brake", "experiments/shadow_20261221_002655"),
    ("lane_changes", "experiments/shadow_20261221_002928"),
    ("merging", "experiments/shadow_20261221_003123"),
    ("occlusion", "experiments/shadow_20261221_003259"),
    ("dense_mixed", "experiments/shadow_20261221_003928"),
]


def _extract_observed_trigger(
    scenario_name: str, frames: list[dict]
) -> tuple[Optional[float], dict]:
    """Derive actual SUMO ground-truth trigger timestamp from logged frames."""
    def _gt_trace(sid: str) -> list[tuple[float, float, float]]:
        pts: list[tuple[float, float, float]] = []
        wire = {sid, sid[:15]}
        for f in frames:
            t = float(f.get("sim_time_s", 0.0))
            for gt in f.get("sumo_eval_ground_truth") or ():
                if str(gt.get("sumo_id", "")) in wire:
                    pts.append((t, float(gt["x"]), float(gt["y"])))
                    break
        return pts

    if scenario_name == "moto_cutin":
        pts = _gt_trace("p5_moto_cutin")
        for t, _x, y in pts:
            if y < 10.65:
                return round(t, 2), {"actor": "p5_moto_cutin", "event": "lane_0_1_to_0_2_cutin_onset", "y_m": round(y, 2)}
    elif scenario_name == "sudden_brake":
        pts = _gt_trace("p5_lead_brake")
        for i in range(1, len(pts)):
            dt = pts[i][0] - pts[i - 1][0]
            if dt > 0.05 and pts[i][0] >= 5.0:
                spd = abs(pts[i][1] - pts[i - 1][1]) / dt
                if spd < 15.8:
                    return round(pts[i][0], 2), {"actor": "p5_lead_brake", "event": "vss_decel_onset", "observed_speed_mps": round(spd, 2)}
    elif scenario_name == "lane_changes":
        onsets = {}
        for sid, cond in (("p5_car_right_1", lambda y: y > 3.4), ("p5_car_left_1", lambda y: y < 9.0)):
            for t, _x, y in _gt_trace(sid):
                if t >= 4.0 and cond(y):
                    onsets[sid] = round(t, 2)
                    break
        if onsets:
            return min(onsets.values()), {"event": "bidirectional_lane_change_onsets", "actor_onsets_s": onsets}
    elif scenario_name == "merging":
        onsets = {}
        for sid in ("p5_merge_moto", "p5_merge_car", "p5_merge_truck"):
            for t, _x, y in _gt_trace(sid):
                if t >= 5.0 and y > 3.4:
                    onsets[sid] = round(t, 2)
                    break
        if onsets:
            return min(onsets.values()), {"event": "lane_0_3_to_0_2_merge_onsets", "actor_onsets_s": onsets}
    elif scenario_name == "occlusion":
        pts = _gt_trace("p5_occluded_car")
        for t, _x, y in pts:
            if t >= 5.0 and y > 3.35:
                return round(t, 2), {"actor": "p5_occluded_car", "event": "lane_0_3_to_0_2_behind_trailer_onset", "y_m": round(y, 2)}

    return None, {}


def _pool_delayed_eval(log_dirs: list[Path]) -> dict[str, Any]:
    frames_df: list[pd.DataFrame] = []
    for d in log_dirs:
        p = Path(d) / "delayed_eval.csv"
        if p.is_file() and p.stat().st_size > 0:
            try:
                df = pd.read_csv(p)
                if len(df) > 0:
                    df = df.copy()
                    df["_run_dir"] = Path(d).name
                    frames_df.append(df)
            except pd.errors.EmptyDataError:
                continue

    if not frames_df:
        return {"completed_forecasts": 0}

    all_df = pd.concat(frames_df, ignore_index=True)

    def _stats(grp: pd.DataFrame) -> dict[str, Any]:
        def _m(col: str) -> Optional[float]:
            if col not in grp.columns:
                return None
            s = pd.to_numeric(grp[col], errors="coerce")
            s = s[np.isfinite(s)]
            return round(float(s.mean()), 4) if len(s) else None

        cv_a = pd.to_numeric(grp.get("cv_ade_m"), errors="coerce")
        ad_a = pd.to_numeric(grp.get("ade_m"), errors="coerce")
        ls_a = pd.to_numeric(grp.get("lstm_ade_m"), errors="coerce")
        return {
            "count": int(len(grp)),
            "cv_ade_m": _m("cv_ade_m"),
            "cv_fde_m": _m("cv_fde_m"),
            "lstm_ade_m": _m("lstm_ade_m"),
            "lstm_fde_m": _m("lstm_fde_m"),
            "adaptive_ade_m": _m("ade_m"),
            "adaptive_fde_m": _m("fde_m"),
            "lstm_beats_cv_wins": int((ls_a < cv_a).sum()),
            "adaptive_beats_cv_wins": int((ad_a < cv_a).sum()),
        }

    def _strat(col: str) -> dict[str, Any]:
        if col not in all_df.columns:
            return {}
        return {
            str(k): _stats(g)
            for k, g in all_df.groupby(all_df[col].fillna("unknown").astype(str))
        }

    return {
        "overall": _stats(all_df),
        "by_vehicle_class": _strat("vehicle_class"),
        "by_behavior": _strat("behavior"),
        "by_track_quality": _strat("track_quality"),
        "by_occlusion": _strat("had_coasting"),
        "by_reacquisition": _strat("reacquired"),
    }


def _pool_horizons(scenario_results: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for h in HORIZONS_S:
        hk = f"{h:.1f}s"
        tot_n = 0
        cv_sum = lstm_sum = adap_sum = 0.0
        for res in scenario_results:
            hd = (res.get("prediction_by_horizon") or {}).get(hk) or {}
            n = int(hd.get("count", 0))
            if n > 0 and hd.get("cv_error_m") is not None:
                tot_n += n
                cv_sum += n * float(hd["cv_error_m"])
                lstm_sum += n * float(hd["lstm_error_m"])
                adap_sum += n * float(hd["adaptive_error_m"])
        out[hk] = {
            "count": tot_n,
            "cv_error_m": round(cv_sum / tot_n, 4) if tot_n else None,
            "lstm_error_m": round(lstm_sum / tot_n, 4) if tot_n else None,
            "adaptive_error_m": round(adap_sum / tot_n, 4) if tot_n else None,
        }
    return out


def _collect_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda_available": False}
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["total_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception as exc:
        info["error"] = str(exc)
    return info


def evaluate_p5_suite(
    runs: Optional[list[tuple[str, str]]] = None,
    update_manifests: bool = False,
    json_out: Optional[Path] = PROJECT_ROOT / "experiments" / "p5_final_results.json",
    csv_out: Optional[Path] = PROJECT_ROOT / "experiments" / "p5_scenario_comparison.csv",
) -> dict[str, Any]:
    """Evaluate all 7 P5 scenarios and write consolidated JSON + CSV artifacts."""
    run_list = runs or DEFAULT_P5_RUNS
    scenario_results: list[dict[str, Any]] = []
    log_dirs: list[Path] = []

    for name, rel_log in run_list:
        log_dir = PROJECT_ROOT / rel_log
        man_path = PROJECT_ROOT / "simulation" / "webots" / "worlds" / "scenarios" / name / "scenario_manifest.json"
        if update_manifests:
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
            frames = load_shadow_frames(log_dir / "shadow_frames.jsonl")
            obs_t, obs_meta = _extract_observed_trigger(name, frames)
            if obs_t is not None:
                manifest["actual_trigger_time_s"] = obs_t
            manifest["observed_event_metadata"] = obs_meta
            manifest["latest_run_dir"] = str(log_dir.relative_to(PROJECT_ROOT)).replace("\\", "/")
            man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        res = evaluate_p5_run(log_dir, man_path)
        scenario_results.append(res)
        log_dirs.append(log_dir)

    pooled = {
        "delayed_prediction_pooled": _pool_delayed_eval(log_dirs),
        "prediction_by_horizon_pooled": _pool_horizons(scenario_results),
        "hardware": _collect_hardware_info(),
    }
    consolidated = {
        "scenarios": scenario_results,
        "pooled_analysis": pooled,
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")

    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "scenario_id", "scenario_name", "seed", "log_dir", "sim_duration_s",
            "active_tracks_mean", "active_tracks_max", "detection_rate",
            "track_continuity", "id_switches", "track_fragments", "reacquisitions",
            "missed_detections", "false_track_ids", "completed_forecasts",
            "cv_ade_m", "cv_fde_m", "lstm_ade_m", "lstm_fde_m",
            "adaptive_ade_m", "adaptive_fde_m", "min_ttc_s",
            "min_footprint_clearance_m", "min_separation_m",
            "risk_detection_delay_s", "risk_detection_status",
            "brake_response_delay_s", "brake_response_status",
            "false_alarms_before_trigger", "intervention_count",
            "mean_latency_ms", "median_latency_ms", "p95_latency_ms",
            "max_latency_ms", "prediction_latency_mean_ms", "passed", "failed_gates",
        ]
        with csv_out.open("w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=cols)
            writer.writeheader()
            for r in scenario_results:
                s = r["summary"]
                dt = s["detections_and_tracking"]
                se = s["sumo_track_eval"]
                de = s["delayed_prediction_eval"]
                saf = r["safety_and_responsiveness"]
                ps = s["planner_and_supervisor"]
                lat = s["latency_ms"]
                g = r["acceptance_gates"]
                writer.writerow(
                    {
                        "scenario_id": r["scenario_id"],
                        "scenario_name": r["scenario_name"],
                        "seed": r["seed"],
                        "log_dir": Path(r["log_dir"]).name,
                        "sim_duration_s": s["steps"]["sim_duration_s"],
                        "active_tracks_mean": round(dt["active_tracks_mean"], 2),
                        "active_tracks_max": dt["active_tracks_max"],
                        "detection_rate": se.get("detection_rate"),
                        "track_continuity": se.get("track_continuity"),
                        "id_switches": se.get("id_switches"),
                        "track_fragments": se.get("track_fragments"),
                        "reacquisitions": se.get("reacquisitions"),
                        "missed_detections": se.get("missed_detections"),
                        "false_track_ids": se.get("false_track_ids"),
                        "completed_forecasts": de.get("completed_forecasts", 0),
                        "cv_ade_m": round(de["cv_ade_m_mean"], 4) if de.get("cv_ade_m_mean") is not None else "",
                        "cv_fde_m": round(de["cv_fde_m_mean"], 4) if de.get("cv_fde_m_mean") is not None else "",
                        "lstm_ade_m": round(de["lstm_ade_m_mean"], 4) if de.get("lstm_ade_m_mean") is not None else "",
                        "lstm_fde_m": round(de["lstm_fde_m_mean"], 4) if de.get("lstm_fde_m_mean") is not None else "",
                        "adaptive_ade_m": round(de["ade_m_mean"], 4) if de.get("ade_m_mean") is not None else "",
                        "adaptive_fde_m": round(de["fde_m_mean"], 4) if de.get("fde_m_mean") is not None else "",
                        "min_ttc_s": saf.get("min_ttc_s") if saf.get("min_ttc_s") is not None else "inf",
                        "min_footprint_clearance_m": saf.get("min_footprint_clearance_m"),
                        "min_separation_m": saf.get("min_separation_m"),
                        "risk_detection_delay_s": saf.get("risk_detection_delay_s") if saf.get("risk_detection_delay_s") is not None else "N/A",
                        "risk_detection_status": saf.get("risk_detection_status"),
                        "brake_response_delay_s": saf.get("brake_response_delay_s") if saf.get("brake_response_delay_s") is not None else "N/A",
                        "brake_response_status": saf.get("brake_response_status"),
                        "false_alarms_before_trigger": saf.get("false_alarms_before_trigger"),
                        "intervention_count": ps.get("intervention_count"),
                        "mean_latency_ms": round(lat["mean"], 2),
                        "median_latency_ms": round(lat["median"], 2),
                        "p95_latency_ms": round(lat["p95"], 2),
                        "max_latency_ms": round(lat["max"], 2),
                        "prediction_latency_mean_ms": round(lat["prediction_mean"], 2),
                        "passed": g["passed"],
                        "failed_gates": "; ".join(g["failed_gates"]),
                    }
                )
    return consolidated


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate P5 ROADWISE scenario log(s) against manifest(s).")
    parser.add_argument("--all", action="store_true", help="Evaluate all 7 P5 scenarios and write consolidated JSON + CSV.")
    parser.add_argument("--update-manifests", action="store_true", help="Record actual observed triggers and run dirs in scenario_manifest.json files.")
    parser.add_argument("--log-dir", type=Path, default=None, help="Path to shadow_* directory (single-run mode).")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to scenario_manifest.json (single-run mode).")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report path.")
    args = parser.parse_args()

    if args.all:
        consolidated = evaluate_p5_suite(update_manifests=args.update_manifests)
        for result in consolidated["scenarios"]:
            gates = result["acceptance_gates"]
            se = result["summary"]["sumo_track_eval"]
            lat = result["summary"]["latency_ms"]
            saf = result["safety_and_responsiveness"]
            de = result["summary"]["delayed_prediction_eval"]
            print(
                f"[{result['scenario_id']}] passed={gates['passed']} | "
                f"dur={result['summary']['steps']['sim_duration_s']}s | "
                f"det_rate={se.get('detection_rate')} | cont={se.get('track_continuity')} | "
                f"id_sw={se.get('id_switches')} | min_ttc={saf.get('min_ttc_s')}s | "
                f"risk_delay={saf.get('risk_detection_delay_s')}s ({saf.get('risk_detection_status')}) | "
                f"brake_delay={saf.get('brake_response_delay_s')}s ({saf.get('brake_response_status')}) | "
                f"p95_lat={lat.get('p95', 0.0):.2f}ms | completed_fc={de.get('completed_forecasts', 0)}"
            )
            if gates["failed_gates"]:
                print(f"  FAILED GATES: {gates['failed_gates']}")
        print("Pooled delayed prediction:", json.dumps(consolidated["pooled_analysis"]["delayed_prediction_pooled"], indent=2))
        print("Pooled horizons:", json.dumps(consolidated["pooled_analysis"]["prediction_by_horizon_pooled"], indent=2))
        print("Hardware:", consolidated["pooled_analysis"]["hardware"])
        return 0

    if args.log_dir is None or args.manifest is None:
        parser.error("Either pass --all or both --log-dir and --manifest.")

    result = evaluate_p5_run(args.log_dir, args.manifest)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    gates = result["acceptance_gates"]
    se = result["summary"]["sumo_track_eval"]
    lat = result["summary"]["latency_ms"]
    saf = result["safety_and_responsiveness"]
    de = result["summary"]["delayed_prediction_eval"]
    print(
        f"[{result['scenario_id']}] passed={gates['passed']} | "
        f"dur={result['summary']['steps']['sim_duration_s']}s | "
        f"det_rate={se.get('detection_rate')} | cont={se.get('track_continuity')} | "
        f"id_sw={se.get('id_switches')} | min_ttc={saf.get('min_ttc_s')}s | "
        f"risk_delay={saf.get('risk_detection_delay_s')}s ({saf.get('risk_detection_status')}) | "
        f"brake_delay={saf.get('brake_response_delay_s')}s ({saf.get('brake_response_status')}) | "
        f"p95_lat={lat.get('p95', 0.0):.2f}ms | completed_fc={de.get('completed_forecasts', 0)}"
    )
    if gates["failed_gates"]:
        print(f"  FAILED GATES: {gates['failed_gates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
