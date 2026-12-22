"""Independent simulation-only SUMO-ID-to-track evaluation attribution.

Strictly isolated from radar detection, association, prediction, planning, and
safety supervision so SUMO ground-truth IDs are used only for offline/shadow metrics.
"""

from collections import defaultdict
import math
from typing import Any, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.frames import (
    DEFAULT_EXTRINSICS,
    SensorExtrinsics,
    body_to_world_point,
    radar_detection_to_world,
    radar_local_to_body,
    wrap_angle,
)
from vehicle.state import VehicleState


class SumoTrackEvaluator:
    """Measure ID switches, fragmentation, continuity, reacquisition, false tracks, and misses."""

    BIG_COST = 1e6

    def __init__(
        self,
        max_range_m: float = 100.0,
        min_range_m: float = 1.5,
        half_fov_rad: float = 0.70,
        max_match_margin_m: float = 2.5,
        extrinsics: SensorExtrinsics = DEFAULT_EXTRINSICS,
    ) -> None:
        self.max_range_m = float(max_range_m)
        self.min_range_m = float(min_range_m)
        self.half_fov_rad = float(half_fov_rad)
        self.max_match_margin_m = float(max_match_margin_m)
        self.extrinsics = extrinsics

        # Cumulative evaluation statistics
        self.steps_evaluated = 0
        self.total_in_fov_obs = 0
        self.matched_in_fov_obs = 0
        self.missed_detections = 0
        self.same_dir_in_fov_obs = 0
        self.same_dir_matched_obs = 0
        self.same_dir_missed_detections = 0
        self.id_switches = 0
        self.reacquisitions = 0
        self.false_track_obs = 0
        self.total_track_obs = 0

        self.last_tid_for_sumo: dict[str, int] = {}
        self.last_sumo_for_tid: dict[int, str] = {}
        self.sumo_to_track_ids: dict[str, set[int]] = defaultdict(set)
        self.was_coasting: dict[int, bool] = {}
        self.false_track_ids: set[int] = set()
        self.mature_false_track_ids: set[int] = set()
        self.continuous_segment_steps: dict[tuple[str, int], int] = defaultdict(int)

    def _radar_origin_world(self, ego_state: VehicleState) -> tuple[float, float, float]:
        rx_b, ry_b = radar_local_to_body(0.0, 0.0, self.extrinsics)
        rx_w, ry_w = body_to_world_point(
            rx_b, ry_b, ego_state.x, ego_state.y, ego_state.heading
        )
        los_yaw = ego_state.heading + self.extrinsics.radar_yaw_offset
        return rx_w, ry_w, los_yaw

    def _is_in_radar_fov(
        self, rec: dict, rx_w: float, ry_w: float, los_yaw: float
    ) -> bool:
        dx = float(rec["x"]) - rx_w
        dy = float(rec["y"]) - ry_w
        dist = math.hypot(dx, dy)
        if dist < self.min_range_m or dist > self.max_range_m:
            return False
        bearing = wrap_angle(math.atan2(dy, dx) - los_yaw)
        return abs(bearing) <= self.half_fov_rad

    @staticmethod
    def _assign_pairs(cost_matrix: np.ndarray, big_cost: float) -> list[tuple[int, int]]:
        if cost_matrix.size == 0:
            return []
        rows, cols = linear_sum_assignment(cost_matrix)
        return [
            (int(r), int(c))
            for r, c in zip(rows, cols)
            if cost_matrix[r, c] < big_cost * 0.5
        ]

    def step(
        self,
        timestamp: float,
        ego_state: VehicleState,
        active_tracks: Sequence[Any],
        sumo_metadata: Optional[Sequence[dict]],
        detections: Optional[Sequence[dict]] = None,
    ) -> dict:
        """Attribute radar tracks to ground-truth SUMO IDs strictly for evaluation."""
        _ = timestamp
        if not sumo_metadata:
            return self.summary(step_in_fov=0, step_matched=0)

        recs = [
            rec
            for rec in sumo_metadata
            if str(rec.get("sumo_id", "")).strip()
            and math.isfinite(float(rec.get("x", float("nan"))))
            and math.isfinite(float(rec.get("y", float("nan"))))
        ]
        if not recs:
            return self.summary(step_in_fov=0, step_matched=0)

        self.steps_evaluated += 1
        rx_w, ry_w, los_yaw = self._radar_origin_world(ego_state)
        in_fov_recs = [r for r in recs if self._is_in_radar_fov(r, rx_w, ry_w, los_yaw)]
        in_fov_ids = {str(r["sumo_id"]).strip() for r in in_fov_recs}
        same_dir_fov_ids = {
            str(r["sumo_id"]).strip()
            for r in in_fov_recs
            if (float(r["y"]) >= 0.0) == (float(ego_state.y) >= 0.0)
        }
        self.total_in_fov_obs += len(in_fov_recs)
        self.same_dir_in_fov_obs += len(same_dir_fov_ids)

        tracks = [t for t in active_tracks if hasattr(t, "track_id")]
        self.total_track_obs += len(tracks)

        matched_tids: set[int] = set()
        active_matched_sids: set[str] = set()
        step_matched_in_fov = 0

        if tracks and recs:
            cost_matrix = np.full((len(tracks), len(recs)), self.BIG_COST, dtype=np.float64)
            for row_idx, tr in enumerate(tracks):
                unc = float(getattr(tr, "position_uncertainty", 0.0))
                extra_gate = min(1.5, 0.3 * unc) if math.isfinite(unc) else 0.0
                for col_idx, rec in enumerate(recs):
                    d = math.hypot(float(tr.x) - float(rec["x"]), float(tr.y) - float(rec["y"]))
                    gate = 0.5 * float(rec.get("length", 4.8)) + self.max_match_margin_m + extra_gate
                    if d <= gate:
                        cost_matrix[row_idx, col_idx] = d

            for row_idx, col_idx in self._assign_pairs(cost_matrix, self.BIG_COST):
                tr = tracks[row_idx]
                rec = recs[col_idx]
                tid = int(tr.track_id)
                sid = str(rec["sumo_id"]).strip()
                is_coasting = bool(getattr(tr, "coasting", False))

                matched_tids.add(tid)
                prev_tid = self.last_tid_for_sumo.get(sid)
                if prev_tid is not None and prev_tid != tid:
                    self.id_switches += 1
                self.last_tid_for_sumo[sid] = tid
                self.sumo_to_track_ids[sid].add(tid)
                self.continuous_segment_steps[(sid, tid)] += 1

                if self.was_coasting.get(tid, False) and not is_coasting:
                    if self.last_sumo_for_tid.get(tid) == sid:
                        self.reacquisitions += 1
                self.was_coasting[tid] = is_coasting
                self.last_sumo_for_tid[tid] = sid

                if sid in in_fov_ids:
                    step_matched_in_fov += 1
                    self.matched_in_fov_obs += 1
                if sid in same_dir_fov_ids:
                    self.same_dir_matched_obs += 1
                if not is_coasting:
                    active_matched_sids.add(sid)

        for tr in tracks:
            tid = int(tr.track_id)
            if tid in matched_tids:
                continue
            self.false_track_obs += 1
            self.false_track_ids.add(tid)
            if int(getattr(tr, "hits", 0)) >= 3:
                self.mature_false_track_ids.add(tid)
            self.was_coasting[tid] = bool(getattr(tr, "coasting", False))

        # Check missed detections among SUMO vehicles physically inside radar FOV
        det_world: list[tuple[float, float]] = []
        if detections:
            for det in detections:
                try:
                    wx, wy, _, _ = radar_detection_to_world(
                        float(det["distance"]),
                        float(det["azimuth"]),
                        ego_state.x,
                        ego_state.y,
                        ego_state.heading,
                        self.extrinsics,
                    )
                    if math.isfinite(wx) and math.isfinite(wy):
                        det_world.append((wx, wy))
                except (KeyError, TypeError, ValueError):
                    continue

        for rec in in_fov_recs:
            sid = str(rec["sumo_id"]).strip()
            if sid in active_matched_sids:
                continue
            gate = 0.5 * float(rec.get("length", 4.8)) + self.max_match_margin_m
            has_raw_det = any(
                math.hypot(wx - float(rec["x"]), wy - float(rec["y"])) <= gate
                for wx, wy in det_world
            )
            if not has_raw_det:
                self.missed_detections += 1
                if sid in same_dir_fov_ids:
                    self.same_dir_missed_detections += 1

        return self.summary(
            step_in_fov=len(in_fov_recs),
            step_matched=step_matched_in_fov,
        )

    def summary(self, step_in_fov: int = 0, step_matched: int = 0) -> dict:
        tracked_sumo_vehicles = len(self.sumo_to_track_ids)
        fragmented_vehicles = sum(
            1 for tids in self.sumo_to_track_ids.values() if len(tids) > 1
        )
        total_fragments = sum(
            max(0, len(tids) - 1) for tids in self.sumo_to_track_ids.values()
        )
        continuity = (
            self.matched_in_fov_obs / self.total_in_fov_obs
            if self.total_in_fov_obs > 0
            else 0.0
        )
        detection_rate = (
            (self.total_in_fov_obs - self.missed_detections) / self.total_in_fov_obs
            if self.total_in_fov_obs > 0
            else 0.0
        )
        same_dir_det_rate = (
            (self.same_dir_in_fov_obs - self.same_dir_missed_detections)
            / self.same_dir_in_fov_obs
            if self.same_dir_in_fov_obs > 0
            else 0.0
        )
        same_dir_cont = (
            self.same_dir_matched_obs / self.same_dir_in_fov_obs
            if self.same_dir_in_fov_obs > 0
            else 0.0
        )
        seg_lengths = list(self.continuous_segment_steps.values())
        return {
            "steps_evaluated": self.steps_evaluated,
            "step_in_fov_sumo": int(step_in_fov),
            "step_matched_sumo": int(step_matched),
            "total_in_fov_obs": self.total_in_fov_obs,
            "matched_in_fov_obs": self.matched_in_fov_obs,
            "detection_rate": round(float(detection_rate), 4),
            "detection_rate_denominator": "total_in_fov_obs",
            "track_continuity": round(float(continuity), 4),
            "same_dir_in_fov_obs": self.same_dir_in_fov_obs,
            "same_dir_detection_rate": round(float(same_dir_det_rate), 4),
            "same_dir_track_continuity": round(float(same_dir_cont), 4),
            "tracked_sumo_vehicles": tracked_sumo_vehicles,
            "id_switches": self.id_switches,
            "fragmented_vehicles": fragmented_vehicles,
            "track_fragments": total_fragments,
            "reacquisitions": self.reacquisitions,
            "missed_detections": self.missed_detections,
            "false_track_obs": self.false_track_obs,
            "false_track_ids": len(self.false_track_ids),
            "mature_false_track_ids": len(self.mature_false_track_ids),
            "mean_segment_steps": (
                round(sum(seg_lengths) / len(seg_lengths), 2) if seg_lengths else 0.0
            ),
            "max_segment_steps": max(seg_lengths) if seg_lengths else 0,
        }
