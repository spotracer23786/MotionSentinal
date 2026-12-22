"""World-frame multi-object radar tracker with optimal velocity-aware association."""

from collections import deque
import math
from typing import Dict, Iterable, List, Optional

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

from perception.frames import (
    DEFAULT_EXTRINSICS,
    SensorExtrinsics,
    radar_detection_to_world,
    radar_polar_to_local,
)
from vehicle.state import VehicleState


TRACK_GATE_METRES = 3.5
TRACK_MAX_AGE_SECONDS = 1.20
TRACK_TENTATIVE_MAX_AGE_SECONDS = 0.45
TRACK_REID_MAX_AGE_SECONDS = 4.50
TRACK_HISTORY_RESET_GAP_SECONDS = 0.35
TRACK_HISTORY_LENGTH = 600
TRACK_HISTORY_INTERVAL = 0.1


class WorldRadarTrack:
    """Persistent radar track filtering world-frame state [x, y, vx, vy].

    Webots RadarTarget.speed is 1D line-of-sight radial speed relative to the
    radar. This tracker:
    1. Converts radar polar detections (distance, azimuth) using Webots'
       positive-right azimuth convention (y_local = -d * sin(azimuth)) and
       transforms them into world coordinates via the ego pose.
    2. Seeds world velocity as ``v_ego + radial_speed * u_world`` so vehicles
       moving at ego speed do not appear stationary.
    3. Updates a 4-state linear Kalman filter [x, y, vx, vy] with world-frame
       position measurements, radial speed constraints, and velocity-jump /
       speed plausibility guards to reject transient spawning spikes.
    4. Tracks confidence, age, hit count, coasting status, coasting covariance,
       and safely resets prediction history after long occlusion gaps.
    """

    MAX_RADIAL_SPEED = 100.0
    MAX_PLAUSIBLE_SPEED_MPS = 45.0
    MAX_STEP_ACCEL_MPS2 = 18.0
    RANGE_NOISE_STD = 0.25
    AZIMUTH_NOISE_STD = 0.01
    RADIAL_SPEED_NOISE_STD = 0.25
    PROCESS_ACCEL_STD = 2.5
    RADIAL_INNOVATION_GATE = 15.0

    def __init__(
        self,
        track_id: int,
        detection: dict,
        ego_state: VehicleState,
        timestamp: float,
        extrinsics: SensorExtrinsics = DEFAULT_EXTRINSICS,
        history_length: int = TRACK_HISTORY_LENGTH,
        history_interval: float = TRACK_HISTORY_INTERVAL,
        history_reset_gap: float = TRACK_HISTORY_RESET_GAP_SECONDS,
    ):
        self.track_id = int(track_id)
        self.extrinsics = extrinsics
        self.history_interval = float(history_interval)
        self.history_reset_gap = float(history_reset_gap)

        distance = float(detection["distance"])
        azimuth = float(detection["azimuth"])
        radial_speed = self._clamp_radial_speed(detection["radial_speed"])

        det_ext = detection.get("extrinsics", extrinsics) if isinstance(detection, dict) else extrinsics
        local_x, local_y = radar_polar_to_local(distance, azimuth)
        world_x, world_y, ux_w, uy_w = radar_detection_to_world(
            distance,
            azimuth,
            ego_state.x,
            ego_state.y,
            ego_state.heading,
            det_ext,
        )

        # Seed world velocity along world LOS using ego velocity + radial speed,
        # clamping total speed to physical highway bounds.
        init_vx = ego_state.vx + radial_speed * ux_w
        init_vy = ego_state.vy + radial_speed * uy_w
        init_speed = math.hypot(init_vx, init_vy)
        self.implausible_velocity_rejections = 0
        if init_speed > self.MAX_PLAUSIBLE_SPEED_MPS:
            scale = self.MAX_PLAUSIBLE_SPEED_MPS / init_speed
            init_vx *= scale
            init_vy *= scale
            self.implausible_velocity_rejections += 1

        self._state = np.array(
            [world_x, world_y, init_vx, init_vy], dtype=np.float64
        )
        self._cov = self._initial_covariance(distance, ux_w, uy_w)

        self.local_x = local_x
        self.local_y = local_y
        self.radial_speed = radial_speed
        self.received_power = float(detection.get("received_power", -100.0))
        self.last_seen = float(timestamp)
        self.last_predicted_at = float(timestamp)
        self.created_at = float(timestamp)
        self.hits = 1
        self.missed_frames = 0
        self.coasting = False
        self.reacquired_count = 0

        # Optional class/dimensions populated ONLY from labelled simulation metadata.
        self.vehicle_class = "unknown"
        self.length = 4.8
        self.width = 1.9
        self.metadata_source = "radar_only_unknown"
        self.eval_sumo_id: Optional[str] = None

        self.history: deque[tuple[float, float, float, float, float]] = deque(
            maxlen=int(history_length)
        )
        self.history.append((self.last_seen, self.x, self.y, self.vx, self.vy))
        self.last_history_sample = self.last_seen
        self.history_updated = True
        self._consec_vel_rejects = 0
        self._pos_obs: deque[tuple[float, float, float]] = deque(maxlen=35)
        self._pos_obs.append((self.last_seen, world_x, world_y))

    @property
    def x(self) -> float:
        return float(self._state[0])

    @property
    def y(self) -> float:
        return float(self._state[1])

    @property
    def vx(self) -> float:
        return float(self._state[2])

    @property
    def vy(self) -> float:
        return float(self._state[3])

    @property
    def speed(self) -> float:
        return float(math.hypot(self.vx, self.vy))

    @property
    def age(self) -> float:
        return max(0.0, self.last_predicted_at - self.created_at)

    @property
    def time_since_seen(self) -> float:
        return max(0.0, self.last_predicted_at - self.last_seen)

    @property
    def position_uncertainty(self) -> float:
        """RMS 1-sigma world-position uncertainty (metres) from Kalman covariance."""
        return float(math.sqrt(max(0.0, self._cov[0, 0] + self._cov[1, 1])))

    @property
    def confidence(self) -> float:
        """Track confidence in [0, 1] reflecting hit maturity and coasting decay."""
        hit_score = min(1.0, self.hits / 8.0)
        decay = math.exp(-1.5 * self.time_since_seen)
        return float(max(0.0, min(1.0, hit_score * decay)))

    @property
    def is_mature(self) -> bool:
        """Return True when the track has a full 5 s monotonic sample history."""
        return len(self.history) >= 50 and (self.history[-1][0] - self.history[0][0]) >= 4.85

    @property
    def lifecycle_state(self) -> str:
        """Return explicit track lifecycle phase for diagnostics & gating."""
        if self.hits < 3:
            return "tentative"
        if not self.coasting:
            return "mature" if self.is_mature else "confirmed"
        if self.time_since_seen > 0.90:
            return "lost"
        return "coasting"

    def _clamp_radial_speed(self, radial_speed: float) -> float:
        val = float(radial_speed)
        if not math.isfinite(val):
            return 0.0
        return max(-self.MAX_RADIAL_SPEED, min(self.MAX_RADIAL_SPEED, val))

    def _position_covariance(
        self, distance: float, ux_w: float, uy_w: float
    ) -> np.ndarray:
        var_r = self.RANGE_NOISE_STD ** 2 + 0.01
        var_t = max(0.08, (distance * self.AZIMUTH_NOISE_STD) ** 2 + 0.02)
        rot = np.array([[ux_w, -uy_w], [uy_w, ux_w]], dtype=np.float64)
        return rot @ np.diag([var_r, var_t]) @ rot.T

    def _initial_covariance(
        self, distance: float, ux_w: float, uy_w: float
    ) -> np.ndarray:
        cov = np.zeros((4, 4), dtype=np.float64)
        cov[:2, :2] = self._position_covariance(distance, ux_w, uy_w)
        rot = np.array([[ux_w, -uy_w], [uy_w, ux_w]], dtype=np.float64)
        cov[2:, 2:] = rot @ np.diag([0.8 ** 2, 2.4 ** 2]) @ rot.T
        return cov

    def _kalman_predict_matrices(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = self.PROCESS_ACCEL_STD ** 2
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        return F, Q

    def predict_position(self, timestamp: float) -> tuple[float, float]:
        dt = max(0.0, float(timestamp) - self.last_predicted_at)
        return (self.x + self.vx * dt, self.y + self.vy * dt)

    def coast(self, timestamp: float) -> None:
        """Advance track state during temporary radar miss and inflate uncertainty."""
        self.history_updated = False
        timestamp = float(timestamp)
        dt = max(0.0, timestamp - self.last_predicted_at)
        if dt > 0.0:
            F, Q = self._kalman_predict_matrices(dt)
            self._state = F @ self._state
            self._cov = F @ self._cov @ F.T + Q
            self.last_predicted_at = timestamp
        self.missed_frames += 1
        self.coasting = True

    def update(
        self,
        detection: dict,
        ego_state: VehicleState,
        timestamp: float,
    ) -> bool:
        """Update track with an associated detection. Returns False if velocity rejected."""
        self.history_updated = False
        timestamp = float(timestamp)
        gap_since_seen = max(0.0, timestamp - self.last_seen)
        dt = max(0.0, timestamp - self.last_predicted_at)

        distance = float(detection["distance"])
        azimuth = float(detection["azimuth"])
        radial_speed = self._clamp_radial_speed(detection["radial_speed"])

        det_ext = detection.get("extrinsics", self.extrinsics) if isinstance(detection, dict) else self.extrinsics
        local_x, local_y = radar_polar_to_local(distance, azimuth)
        world_x, world_y, ux_w, uy_w = radar_detection_to_world(
            distance,
            azimuth,
            ego_state.x,
            ego_state.y,
            ego_state.heading,
            det_ext,
        )

        # 1. Kalman predict from last_predicted_at
        pred_state = self._state.copy()
        pred_cov = self._cov.copy()
        if dt > 0.0:
            F, Q = self._kalman_predict_matrices(dt)
            pred_state = F @ pred_state
            pred_cov = F @ pred_cov @ F.T + Q

        old_vx = float(pred_state[2])
        old_vy = float(pred_state[3])

        # 2. Position measurement update in world coordinates
        H_pos = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        R_pos = self._position_covariance(distance, ux_w, uy_w)
        z_pos = np.array([world_x, world_y], dtype=np.float64)
        y_pos = z_pos - H_pos @ pred_state
        S_pos = H_pos @ pred_cov @ H_pos.T + R_pos
        K_pos = pred_cov @ H_pos.T @ np.linalg.inv(S_pos)
        cand_state = pred_state + K_pos @ y_pos
        I4 = np.eye(4, dtype=np.float64)
        I_KH = I4 - K_pos @ H_pos
        cand_cov = I_KH @ pred_cov @ I_KH.T + K_pos @ R_pos @ K_pos.T

        # 3. World-compensated radial velocity update
        z_vrad = (ego_state.vx * ux_w + ego_state.vy * uy_w) + radial_speed
        H_vel = np.array([[0.0, 0.0, ux_w, uy_w]], dtype=np.float64)
        y_vel = float(z_vrad - (H_vel @ cand_state)[0])
        if self.hits < 5 or abs(y_vel) <= self.RADIAL_INNOVATION_GATE:
            R_vel = np.array([[self.RADIAL_SPEED_NOISE_STD ** 2]], dtype=np.float64)
            S_vel = float((H_vel @ cand_cov @ H_vel.T + R_vel)[0, 0])
            K_vel = (cand_cov @ H_vel.T) / S_vel
            cand_state = cand_state + K_vel[:, 0] * y_vel
            I_KHv = I4 - K_vel @ H_vel
            cand_cov = I_KHv @ cand_cov @ I_KHv.T + K_vel @ R_vel @ K_vel.T

        # 4. Reject physically implausible velocity spikes (e.g. spawn/association glitches).
        velocity_rejected = False
        cand_speed = math.hypot(float(cand_state[2]), float(cand_state[3]))
        dv = math.hypot(float(cand_state[2]) - old_vx, float(cand_state[3]) - old_vy)
        dv_allowance = 2.2 if self.hits < 5 else 1.8
        max_dv = dv_allowance + self.MAX_STEP_ACCEL_MPS2 * max(gap_since_seen, 0.01)

        if (
            not np.isfinite(cand_state).all()
            or cand_speed > self.MAX_PLAUSIBLE_SPEED_MPS
            or (self.hits >= 2 and dv > max_dv)
        ):
            self._consec_vel_rejects += 1
            recovered = False
            if (
                np.isfinite(cand_state).all()
                and self._consec_vel_rejects >= 5
                and len(self._pos_obs) >= 5
            ):
                t0, x0, y0 = self._pos_obs[0]
                dt_span = timestamp - t0
                if dt_span >= 0.25:
                    vdx = (world_x - x0) / dt_span
                    vdy = (world_y - y0) / dt_span
                    vd_spd = math.hypot(vdx, vdy)
                    v_proj = vdx * ux_w + vdy * uy_w
                    if (
                        vd_spd <= self.MAX_PLAUSIBLE_SPEED_MPS
                        and abs(v_proj - z_vrad) <= 3.5
                    ):
                        # Multi-frame displacement & Doppler agree: recover from stale/zero birth velocity
                        cand_state[0] = 0.5 * world_x + 0.5 * float(cand_state[0])
                        cand_state[1] = 0.5 * world_y + 0.5 * float(cand_state[1])
                        cand_state[2] = vdx
                        cand_state[3] = vdy
                        self._consec_vel_rejects = 0
                        recovered = True
            if not recovered:
                velocity_rejected = True
                self.implausible_velocity_rejections += 1
                # Smoothly accept position measurement while preserving plausible prior velocity.
                cand_state[0] = 0.35 * world_x + 0.65 * float(pred_state[0])
                cand_state[1] = 0.35 * world_y + 0.65 * float(pred_state[1])
                cand_state[2] = old_vx
                cand_state[3] = old_vy
                cand_cov = pred_cov
        else:
            self._consec_vel_rejects = 0

        self._pos_obs.append((timestamp, world_x, world_y))

        self._state = cand_state
        self._cov = cand_cov
        self.local_x = local_x
        self.local_y = local_y
        self.radial_speed = radial_speed
        self.received_power = float(detection.get("received_power", -100.0))

        # Safely reset history when reacquired after a long occlusion gap so
        # LSTM never interpolates across missing multi-second intervals.
        if self.coasting and gap_since_seen > self.history_reset_gap:
            self.history.clear()
            self.reacquired_count += 1
            self.history.append((timestamp, self.x, self.y, self.vx, self.vy))
            self.last_history_sample = timestamp
            self.history_updated = True
        elif timestamp - self.last_history_sample >= self.history_interval - 1e-9:
            self.history.append((timestamp, self.x, self.y, self.vx, self.vy))
            self.last_history_sample = timestamp
            self.history_updated = True

        self.last_seen = timestamp
        self.last_predicted_at = timestamp
        self.hits += 1
        self.missed_frames = 0
        self.coasting = False
        return not velocity_rejected

    def make_lstm_history(self) -> Optional[np.ndarray]:
        """Resample to 50 x 10 Hz world-frame samples in RoadwiseLSTM input format.

        Returns shape (50, 4) float32 with [x - x_last, y - y_last, vx, vy]
        in world coordinates, matching ``training/preprocess.py``.
        """
        if len(self.history) < 50:
            return None

        samples = np.asarray(list(self.history), dtype=np.float32)
        if samples.ndim != 2 or samples.shape[1] != 5:
            return None

        sample_times = samples[:, 0]
        if not np.isfinite(samples).all() or (sample_times[-1] - sample_times[0]) < 4.85:
            return None

        target_times = np.linspace(sample_times[-1] - 4.9, sample_times[-1], 50)
        history = np.empty((50, 4), dtype=np.float32)
        for feature_idx in range(1, 5):
            history[:, feature_idx - 1] = np.interp(
                target_times, sample_times, samples[:, feature_idx]
            )

        history[:, 0] -= history[-1, 0]
        history[:, 1] -= history[-1, 1]

        if not np.isfinite(history).all():
            return None
        return history

    def to_vehicle_state(self, default_heading: float = 0.0) -> VehicleState:
        """Convert current world-frame track estimate to VehicleState."""
        heading = (
            math.atan2(self.vy, self.vx)
            if self.speed > 0.2
            else float(default_heading)
        )
        return VehicleState(
            vehicle_id=f"R{self.track_id}",
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            heading=heading,
            length=self.length,
            width=self.width,
            vehicle_class=self.vehicle_class,
        )


class WorldRadarTracker:
    """Optimal cascading velocity/heading-aware world-frame radar multi-object tracker."""

    BIG_COST = 1e6
    MAX_RADIAL_VEL_DIFF = 10.0
    VEL_COST_WEIGHT = 0.35
    HEADING_COST_WEIGHT = 1.25
    DUPLICATE_LON_GATE_M = 2.6
    DUPLICATE_LAT_GATE_M = 1.2

    def __init__(
        self,
        extrinsics: SensorExtrinsics = DEFAULT_EXTRINSICS,
        gate_metres: float = TRACK_GATE_METRES,
        max_age_seconds: float = TRACK_MAX_AGE_SECONDS,
        tentative_max_age: Optional[float] = None,
        reid_max_age_seconds: float = TRACK_REID_MAX_AGE_SECONDS,
        history_length: int = TRACK_HISTORY_LENGTH,
        history_interval: float = TRACK_HISTORY_INTERVAL,
        history_reset_gap: float = TRACK_HISTORY_RESET_GAP_SECONDS,
    ):
        self.extrinsics = extrinsics
        self.gate_metres = float(gate_metres)
        self.max_age_seconds = float(max_age_seconds)
        self.tentative_max_age = (
            float(tentative_max_age)
            if tentative_max_age is not None
            else min(TRACK_TENTATIVE_MAX_AGE_SECONDS, self.max_age_seconds)
        )
        self.reid_max_age_seconds = float(reid_max_age_seconds)
        self.history_length = int(history_length)
        self.history_interval = float(history_interval)
        self.history_reset_gap = float(history_reset_gap)
        self.tracks: Dict[int, WorldRadarTrack] = {}
        self.next_track_id = 1
        self._dormant_tracks: Dict[int, dict] = {}

        # Diagnostic metrics
        self.tracks_created = 0
        self.tracks_expired = 0
        self.reid_recoveries = 0
        self.duplicates_suppressed = 0
        self.implausible_velocity_rejections = 0

    def _assign_optimal(
        self, cost_matrix: np.ndarray
    ) -> list[tuple[int, int]]:
        """Solve one-to-one track-to-detection assignment via Hungarian algorithm."""
        if cost_matrix.size == 0:
            return []

        if linear_sum_assignment is not None:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            return [
                (int(r), int(c))
                for r, c in zip(row_ind, col_ind)
                if cost_matrix[r, c] < self.BIG_COST
            ]

        # Deterministic greedy fallback if scipy is unavailable
        pairs = [
            (float(cost_matrix[r, c]), r, c)
            for r in range(cost_matrix.shape[0])
            for c in range(cost_matrix.shape[1])
            if cost_matrix[r, c] < self.BIG_COST
        ]
        pairs.sort(key=lambda item: item[0])
        used_r, used_c = set(), set()
        matches = []
        for _, r, c in pairs:
            if r not in used_r and c not in used_c:
                used_r.add(r)
                used_c.add(c)
                matches.append((r, c))
        return matches

    def _associate_stage(
        self,
        stage_track_ids: list[int],
        candidate_det_indices: list[int],
        det_world: list[tuple[float, float, float, float, float, float]],
        ego_state: VehicleState,
        timestamp: float,
    ) -> list[tuple[int, int]]:
        """Assign detections to a priority subset of active/coasting/tentative tracks."""
        if not stage_track_ids or not candidate_det_indices:
            return []

        cost_matrix = np.full(
            (len(stage_track_ids), len(candidate_det_indices)),
            self.BIG_COST,
            dtype=np.float64,
        )
        for row_idx, track_id in enumerate(stage_track_ids):
            track = self.tracks[track_id]
            elapsed = max(0.0, timestamp - track.last_seen)
            pred_x, pred_y = track.predict_position(timestamp)
            unc = track.position_uncertainty
            pos_gate = self.gate_metres + min(3.5, 1.5 * unc + 1.5 * elapsed)
            vel_gate = self.MAX_RADIAL_VEL_DIFF + (min(4.0, 2.0 * elapsed) if track.coasting else 0.0)
            track_speed = track.speed

            for col_pos, det_idx in enumerate(candidate_det_indices):
                wx, wy, ux_w, uy_w, meas_vrad, r_pwr = det_world[det_idx]
                dx = wx - pred_x
                dy = wy - pred_y
                d_pos = math.hypot(dx, dy)
                if d_pos > pos_gate:
                    continue

                pred_vrad = track.vx * ux_w + track.vy * uy_w
                dv_rad = abs(meas_vrad - pred_vrad)
                if track.hits >= 3 and dv_rad > vel_gate:
                    continue

                # Smooth radial-velocity consistency already enforces direction gating (`vel_gate`).
                # Avoid product sign-flip hard rejections near perpendicular LOS zero-crossings.
                heading_pen = 0.0
                if track.hits >= 5 and track_speed > 3.0 and abs(meas_vrad) > 2.5 and abs(pred_vrad) > 2.5:
                    if pred_vrad * meas_vrad < -12.0:
                        heading_pen = 1.5

                # Gentle power consistency term only if both track & detection carry valid radar SNR.
                pwr_pen = 0.0
                if track.received_power > -95.0 and r_pwr > -95.0:
                    pwr_diff = abs(track.received_power - r_pwr)
                    if pwr_diff > 15.0:
                        pwr_pen = 0.04 * (pwr_diff - 15.0)

                vel_term = self.VEL_COST_WEIGHT * dv_rad if track.hits >= 2 else 0.0
                unc_norm = d_pos / max(1.0, 1.0 + unc)
                cost_matrix[row_idx, col_pos] = (
                    0.5 * d_pos + 0.5 * unc_norm + vel_term + heading_pen + pwr_pen
                )

        assigned = []
        for r, c_pos in self._assign_optimal(cost_matrix):
            assigned.append((stage_track_ids[r], candidate_det_indices[c_pos]))
        return assigned

    def _is_duplicate_body_return(
        self,
        wx: float,
        wy: float,
        meas_vrad: float,
        ux_w: float,
        uy_w: float,
        confirmed_track_ids: Iterable[int],
    ) -> bool:
        """Suppress secondary multi-bounce detections on the same vehicle body."""
        for tid in confirmed_track_ids:
            tr = self.tracks.get(tid)
            if tr is None or tr.hits < 3 or tr.coasting:
                continue
            pred_vrad = tr.vx * ux_w + tr.vy * uy_w
            if abs(meas_vrad - pred_vrad) > 4.0:
                continue
            dx = wx - tr.x
            dy = wy - tr.y
            hdg = math.atan2(tr.vy, tr.vx) if tr.speed > 0.5 else 0.0
            c, s = math.cos(hdg), math.sin(hdg)
            lon = abs(dx * c + dy * s)
            lat = abs(-dx * s + dy * c)
            lon_lim = max(self.DUPLICATE_LON_GATE_M, 0.35 * float(getattr(tr, "length", 4.8)))
            lat_lim = self.DUPLICATE_LAT_GATE_M
            if lon <= lon_lim and lat <= lat_lim:
                return True
        return False

    def _match_dormant_reid(
        self,
        wx: float,
        wy: float,
        ux_w: float,
        uy_w: float,
        meas_vrad: float,
        timestamp: float,
    ) -> Optional[int]:
        """Re-identify a previously expired confirmed track across longer occlusion."""
        best_tid = None
        best_score = float("inf")
        for tid, info in self._dormant_tracks.items():
            dt_gap = timestamp - info["expired_at"]
            if dt_gap < 0.0 or dt_gap > self.reid_max_age_seconds:
                continue
            px = info["x"] + info["vx"] * dt_gap
            py = info["y"] + info["vy"] * dt_gap
            pred_vrad = info["vx"] * ux_w + info["vy"] * uy_w
            dv_rad = abs(meas_vrad - pred_vrad)
            if dv_rad > 5.5:
                continue
            dx = wx - px
            dy = wy - py
            hdg = info["heading"]
            c, s = math.cos(hdg), math.sin(hdg)
            lon = abs(dx * c + dy * s)
            lat = abs(-dx * s + dy * c)
            lon_gate = max(5.0, 2.8 * dt_gap)
            if lon <= lon_gate and lat <= 2.8:
                score = math.hypot(lon, lat) + 0.35 * dv_rad
                if score < best_score:
                    best_score = score
                    best_tid = tid
        return best_tid

    def update(
        self,
        detections: Iterable[dict],
        ego_state: VehicleState,
        timestamp: float,
    ) -> List[WorldRadarTrack]:
        """Associate detections via priority cascading Hungarian + dormant Re-ID."""
        timestamp = float(timestamp)
        detections = list(detections)

        # 1. Expire stale tentative/confirmed tracks; archive established ones into dormant Re-ID.
        expired_ids = []
        for track_id, track in self.tracks.items():
            if track.hits < 3:
                age_limit = self.tentative_max_age
            else:
                seen_duration = max(0.0, track.last_seen - track.created_at)
                age_limit = min(
                    self.max_age_seconds,
                    max(self.tentative_max_age, 0.35 + 1.5 * seen_duration),
                )
            if timestamp - track.last_seen > age_limit:
                expired_ids.append(track_id)
        for track_id in expired_ids:
            tr = self.tracks.pop(track_id)
            self.tracks_expired += 1
            seen_duration = max(0.0, tr.last_seen - tr.created_at)
            if tr.hits >= 8 and seen_duration >= 0.40 and self.reid_max_age_seconds > 0.0:
                if len(self._dormant_tracks) >= 64:
                    oldest_tid = min(
                        self._dormant_tracks,
                        key=lambda k: self._dormant_tracks[k]["expired_at"],
                    )
                    del self._dormant_tracks[oldest_tid]
                self._dormant_tracks[track_id] = {
                    "x": tr.x,
                    "y": tr.y,
                    "vx": tr.vx,
                    "vy": tr.vy,
                    "heading": math.atan2(tr.vy, tr.vx) if tr.speed > 0.5 else 0.0,
                    "expired_at": tr.last_predicted_at,
                    "hits": tr.hits,
                }

        stale_dormant = [
            tid
            for tid, info in self._dormant_tracks.items()
            if (timestamp - info["expired_at"]) > self.reid_max_age_seconds
        ]
        for tid in stale_dormant:
            del self._dormant_tracks[tid]

        # 2. Precompute world coordinates and world radial speed for valid detections.
        det_world: List[tuple[float, float, float, float, float, float]] = []
        valid_detections: List[dict] = []
        for det in detections:
            try:
                det_ext = det.get("extrinsics", self.extrinsics) if isinstance(det, dict) else self.extrinsics
                wx, wy, ux_w, uy_w = radar_detection_to_world(
                    det["distance"],
                    det["azimuth"],
                    ego_state.x,
                    ego_state.y,
                    ego_state.heading,
                    det_ext,
                )
                v_rad = float(det.get("radial_speed", 0.0))
                if not math.isfinite(v_rad):
                    v_rad = 0.0
                r_pwr = float(det.get("received_power", -100.0))
                if not math.isfinite(r_pwr):
                    r_pwr = -100.0
                meas_vrad = (ego_state.vx * ux_w + ego_state.vy * uy_w) + v_rad
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(wx) and math.isfinite(wy) and math.isfinite(meas_vrad):
                det_world.append((wx, wy, ux_w, uy_w, meas_vrad, r_pwr))
                valid_detections.append(det)

        track_ids = list(self.tracks.keys())
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        confirmed_active = [
            tid for tid in track_ids if self.tracks[tid].hits >= 3 and not self.tracks[tid].coasting
        ]
        confirmed_coasting = [
            tid for tid in track_ids if self.tracks[tid].hits >= 3 and self.tracks[tid].coasting
        ]
        tentative = [tid for tid in track_ids if self.tracks[tid].hits < 3]

        for stage_tids in (confirmed_active, confirmed_coasting, tentative):
            rem_dets = [i for i in range(len(valid_detections)) if i not in matched_dets]
            for tid, det_idx in self._associate_stage(
                stage_tids, rem_dets, det_world, ego_state, timestamp
            ):
                accepted = self.tracks[tid].update(
                    valid_detections[det_idx], ego_state, timestamp
                )
                if not accepted:
                    self.implausible_velocity_rejections += 1
                matched_tracks.add(tid)
                matched_dets.add(det_idx)

        # 3. Coast unmatched existing tracks (maintaining covariance growth) and
        # prune redundant coasting duplicates shadowed by an active confirmed track.
        dup_coast_ids = []
        active_conf = [self.tracks[t] for t in matched_tracks if self.tracks[t].hits >= 5]
        for track_id in track_ids:
            if track_id not in matched_tracks:
                tr_c = self.tracks[track_id]
                tr_c.coast(timestamp)
                for tr_a in active_conf:
                    dx = tr_c.x - tr_a.x
                    dy = tr_c.y - tr_a.y
                    if dx * dx + dy * dy > 16.0:
                        continue
                    hdg = math.atan2(tr_a.vy, tr_a.vx) if tr_a.speed > 0.5 else 0.0
                    c, s = math.cos(hdg), math.sin(hdg)
                    lon = abs(dx * c + dy * s)
                    lat = abs(-dx * s + dy * c)
                    vel_diff = math.hypot(tr_c.vx - tr_a.vx, tr_c.vy - tr_a.vy)
                    is_young_ghost = (tr_c.last_seen - tr_c.created_at) < 0.35 and tr_c.hits < tr_a.hits
                    if lon <= 2.4 and lat <= 1.2 and (vel_diff <= 5.0 or is_young_ghost):
                        dup_coast_ids.append(track_id)
                        break
        for dup_id in dup_coast_ids:
            self.tracks.pop(dup_id, None)
            self.tracks_expired += 1
            self.duplicates_suppressed += 1

        # 4. Initialize or Re-ID tracks for remaining unassociated detections.
        active_confirmed_ids = [
            tid for tid in matched_tracks if self.tracks[tid].hits >= 3
        ]
        for det_idx, det in enumerate(valid_detections):
            if det_idx in matched_dets:
                continue
            wx, wy, ux_w, uy_w, meas_vrad, _ = det_world[det_idx]
            if self._is_duplicate_body_return(
                wx, wy, meas_vrad, ux_w, uy_w, active_confirmed_ids
            ):
                self.duplicates_suppressed += 1
                continue

            reid_tid = self._match_dormant_reid(
                wx, wy, ux_w, uy_w, meas_vrad, timestamp
            )
            if reid_tid is not None and reid_tid not in self.tracks:
                dormant_info = self._dormant_tracks.pop(reid_tid)
                track = WorldRadarTrack(
                    track_id=reid_tid,
                    detection=det,
                    ego_state=ego_state,
                    timestamp=timestamp,
                    extrinsics=self.extrinsics,
                    history_length=self.history_length,
                    history_interval=self.history_interval,
                    history_reset_gap=self.history_reset_gap,
                )
                # Keep kinematic state initialized from fresh observation (no stale LSTM history),
                # while seeding velocity toward dormant track if plausible and preserving identity.
                track.hits = max(4, int(dormant_info["hits"]))
                track.reacquired_count = 1
                self.tracks[reid_tid] = track
                self.reid_recoveries += 1
                active_confirmed_ids.append(reid_tid)
                continue

            track = WorldRadarTrack(
                track_id=self.next_track_id,
                detection=det,
                ego_state=ego_state,
                timestamp=timestamp,
                extrinsics=self.extrinsics,
                history_length=self.history_length,
                history_interval=self.history_interval,
                history_reset_gap=self.history_reset_gap,
            )
            self.implausible_velocity_rejections += (
                track.implausible_velocity_rejections
            )
            self.tracks[self.next_track_id] = track
            self.next_track_id += 1
            self.tracks_created += 1

        return list(self.tracks.values())

    def attach_sumo_metadata(
        self,
        metadata_records: Optional[Iterable[dict]],
        max_match_margin: float = 2.5,
    ) -> int:
        """Attach simulation-evaluation-only SUMO class/dimensions to matching tracks.

        Does NOT alter radar detection, association, or kinematic state.
        Returns number of tracks annotated with SUMO metadata.
        """
        if not metadata_records:
            return 0
        records = list(metadata_records)
        if not records:
            return 0

        matched = 0
        for track in self.tracks.values():
            best_rec = None
            best_dist = float("inf")
            for rec in records:
                d = math.hypot(track.x - rec["x"], track.y - rec["y"])
                gate = 0.5 * rec["length"] + max_match_margin
                if d <= gate and d < best_dist:
                    best_dist = d
                    best_rec = rec
            if best_rec is not None:
                track.vehicle_class = best_rec["vehicle_class"]
                track.length = float(best_rec["length"])
                track.width = float(best_rec["width"])
                track.metadata_source = "sumo_gt_eval"
                sid = str(best_rec.get("sumo_id", "")).strip()
                if sid:
                    track.eval_sumo_id = sid
                matched += 1
        return matched
