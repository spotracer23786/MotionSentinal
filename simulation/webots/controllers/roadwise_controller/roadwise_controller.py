# Copyright 1996-2026 Cyberbotics Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ROADWISE Webots controller: radar tracking, shadow-mode decision pipeline, and lane control."""

import csv
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import importlib.util
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

try:
    from vehicle import Driver
except ImportError:
    Driver = None


# ---------------------------------------------------------------------
# OPTIONAL ROADWISE LSTM INFERENCE
# ---------------------------------------------------------------------
# Webots may use a Python interpreter that does not have PyTorch installed.
# The simulator, tracker, planner, and safety supervisor still run if ML
# dependencies are absent.
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _bridge_webots_and_roadwise_vehicle_package() -> None:
    """Resolve `vehicle.state` from ROADWISE when Webots provides `vehicle.Driver`."""
    webots_vehicle = sys.modules.get("vehicle")
    if webots_vehicle is None or hasattr(webots_vehicle, "state"):
        return
    if hasattr(webots_vehicle, "__path__"):
        roadwise_vehicle_dir = str(PROJECT_ROOT / "vehicle")
        if roadwise_vehicle_dir not in webots_vehicle.__path__:
            webots_vehicle.__path__.append(roadwise_vehicle_dir)
    if "vehicle.state" not in sys.modules:
        state_path = PROJECT_ROOT / "vehicle" / "state.py"
        spec = importlib.util.spec_from_file_location("vehicle.state", state_path)
        if spec is not None and spec.loader is not None:
            state_mod = importlib.util.module_from_spec(spec)
            sys.modules["vehicle.state"] = state_mod
            spec.loader.exec_module(state_mod)
            setattr(webots_vehicle, "state", state_mod)


_bridge_webots_and_roadwise_vehicle_package()

from perception.ego_estimator import EgoStateEstimator
from perception.eval_attribution import SumoTrackEvaluator
from perception.frames import (
    DEFAULT_EXTRINSICS,
    MAX_RADAR_TARGETS,
    RADAR_PACKET_SIZE,
    SUMO_METADATA_MAGIC,
    SUMO_METADATA_MAGIC_V2,
    SUMO_METADATA_MAGIC_V3,
    decode_radar_packet,
    decode_sumo_metadata_packet,
    radar_detection_to_world,
)
from perception.radar_tracker import (
    TRACK_GATE_METRES,
    TRACK_HISTORY_INTERVAL,
    TRACK_HISTORY_LENGTH,
    TRACK_MAX_AGE_SECONDS,
    WorldRadarTracker,
)
from planning.risk_aware_planner import ACTIONS, choose_action
from prediction.adaptive_predictor import predict_constant_velocity
from prediction.forecast_interface import (
    build_traffic_forecasts,
    load_conformal_calibration,
)
from control.safety_interfaces import (
    BlindZoneMonitor,
    CommandSafetyLimiter,
    ControlCommand,
    EmergencyStopWatchdog,
    LaneChangeHysteresis,
    SideSensorEvidence,
)
from safety.geometry import VEHICLE_CLASS_DIMENSIONS, obb_clearance, obb_distance_batch
from safety.integrated_risk import evaluate_traffic_risk, evaluate_traffic_risk_batch
from safety.road_geometry import (
    DEFAULT_HIGHWAY_GEOMETRY,
    DividedCarriagewayGeometry,
)
from safety.supervisor import safety_check
from vehicle.state import VehicleState
from visualization.frame_schema import build_shadow_frame, format_track_viz_entry

try:
    import numpy as np
    from prediction.adaptive_inference import (
        CHECKPOINT_PATH as ADAPTIVE_CHECKPOINT_PATH,
        DEVICE as ML_DEVICE,
        load_adaptive_model,
        predict_with_adaptive_model,
        predict_with_adaptive_model_batch,
    )

    ML_IMPORT_ERROR = None
except Exception as exc:
    np = None
    ADAPTIVE_CHECKPOINT_PATH = None
    ML_DEVICE = None
    load_adaptive_model = None
    predict_with_adaptive_model = None
    predict_with_adaptive_model_batch = None
    ML_IMPORT_ERROR = exc

try:
    from prediction.predictor_v3 import (
        CHECKPOINT_V3_PATH,
        load_v3_model,
        predict_with_v3_model_batch,
    )
except Exception:
    CHECKPOINT_V3_PATH = None
    load_v3_model = None
    predict_with_v3_model_batch = None


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

TIME_STEP = 10
TRACK_PRINT_INTERVAL = 100
MIN_EXTERNAL_RADAR_RANGE_METRES = 1.5
HIGHWAY_ROAD_BOUNDS = (1.25, 12.5)
SHADOW_INTERVAL_SECONDS = 0.1
SHADOW_MAX_TRACKS_TO_PREDICT = 32
SHADOW_MAX_LOG_ROWS = 50000
SHADOW_MAX_LOG_BYTES = 50 * 1024 * 1024
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

sensorsNames = [
    "front",
    "front right 0",
    "front right 1",
    "front right 2",
    "front left 0",
    "front left 1",
    "front left 2",
    "rear",
    "rear left",
    "rear right",
    "right",
    "left",
]

sensors = {}
lanePositions = [10.6, 6.875, 3.2]
currentLane = 1
overtakingSide = None
maxSpeed = 80
safeOvertake = False
invalidPositionReported = False


# ---------------------------------------------------------------------
# PID STEERING
# ---------------------------------------------------------------------

def apply_PID(position, targetPosition):
    """Apply the PID controller and return the steering angle."""
    p_coefficient = 0.05
    i_coefficient = 0.000015
    d_coefficient = 25

    diff = position - targetPosition

    if apply_PID.previousDiff is None:
        apply_PID.previousDiff = diff

    # Anti-windup mechanism.
    if diff > 0 and apply_PID.previousDiff < 0:
        apply_PID.integral = 0
    if diff < 0 and apply_PID.previousDiff > 0:
        apply_PID.integral = 0

    apply_PID.integral += diff

    angle = (
        p_coefficient * diff
        + i_coefficient * apply_PID.integral
        + d_coefficient * (diff - apply_PID.previousDiff)
    )

    apply_PID.previousDiff = diff
    return angle


apply_PID.integral = 0
apply_PID.previousDiff = None


# ---------------------------------------------------------------------
# SPEED FILTER
# ---------------------------------------------------------------------

def get_filtered_speed(speed):
    """Filter speed commands to avoid abrupt changes."""
    get_filtered_speed.previousSpeeds.append(speed)

    if len(get_filtered_speed.previousSpeeds) > 100:
        get_filtered_speed.previousSpeeds.pop(0)

    return sum(get_filtered_speed.previousSpeeds) / len(
        get_filtered_speed.previousSpeeds
    )


get_filtered_speed.previousSpeeds = []


# ---------------------------------------------------------------------
# DISTANCE SENSOR HELPERS
# ---------------------------------------------------------------------

def is_vehicle_on_side(side):
    """Check whether a vehicle is detected by the three front-side sensors."""
    for i in range(3):
        name = "front " + side + " " + str(i)
        if sensors[name].getValue() > 0.8 * sensors[name].getMaxValue():
            return True
    return False


def reduce_speed_if_vehicle_on_side(speed, side):
    """Reduce speed when another vehicle is alongside."""
    min_ratio = 1.0

    for i in range(3):
        name = "front " + side + " " + str(i)
        sensor_range = sensors[name].getMaxValue()

        if sensor_range <= 0:
            continue

        ratio = sensors[name].getValue() / sensor_range
        min_ratio = min(min_ratio, ratio)

    return min_ratio * speed


# ---------------------------------------------------------------------
# MULTI-FRAME WORLD-FRAME RADAR TRACKER & EGO ESTIMATION (FROM perception/)
# ---------------------------------------------------------------------
# decode_radar_packet, EgoStateEstimator, and WorldRadarTracker are imported
# from perception.* so Webots and offline unit tests share the exact transforms.


# ---------------------------------------------------------------------
# LSTM INFERENCE & SHADOW-MODE PIPELINE HELPERS
# ---------------------------------------------------------------------

def load_roadwise_lstm():
    """Warm-load and cache the trained ROADWISE LSTM once via adaptive_inference."""
    if ML_IMPORT_ERROR is not None or load_adaptive_model is None:
        print(
            "ROADWISE ML DISABLED | Could not import PyTorch/adaptive_inference: "
            + str(ML_IMPORT_ERROR),
            flush=True,
        )
        return None

    if ADAPTIVE_CHECKPOINT_PATH is None or not ADAPTIVE_CHECKPOINT_PATH.is_file():
        print(
            "ROADWISE ML DISABLED | Checkpoint not found: "
            + str(ADAPTIVE_CHECKPOINT_PATH),
            flush=True,
        )
        return None

    try:
        model, normalization = load_adaptive_model(
            ADAPTIVE_CHECKPOINT_PATH, use_cache=True
        )
        print(
            f"ROADWISE LSTM READY | Device: {ML_DEVICE} | "
            f"Checkpoint: {ADAPTIVE_CHECKPOINT_PATH.name}",
            flush=True,
        )
        return (model, normalization, ML_DEVICE)
    except Exception as exc:
        print("ROADWISE ML DISABLED | Model load failed: " + str(exc), flush=True)
        return None


def make_lstm_history(track):
    """Return 50 x 10 Hz world-frame samples compatible with RoadwiseLSTM."""
    if hasattr(track, "make_lstm_history"):
        return track.make_lstm_history()
    return None


def _anchor_prediction_result(track, history, result: dict) -> Optional[dict]:
    """Project relative CV, LSTM, and adaptive predictions back to world coordinates."""
    if not isinstance(result, dict):
        return None
    pred = result.get("prediction")
    if pred is None:
        return None
    pred_arr = [[float(p[0]), float(p[1])] for p in pred]
    if len(pred_arr) != 30 or not all(
        math.isfinite(x) and math.isfinite(y) for x, y in pred_arr
    ):
        return None

    anchor_x = float(track.history[-1][1]) if getattr(track, "history", None) else float(track.x)
    anchor_y = float(track.history[-1][2]) if getattr(track, "history", None) else float(track.y)
    world_pred = [(anchor_x + dx, anchor_y + dy) for dx, dy in pred_arr]

    lstm_rel = result.get("lstm_prediction")
    world_lstm = None
    if lstm_rel is not None and len(lstm_rel) == 30:
        lstm_arr = [[float(p[0]), float(p[1])] for p in lstm_rel]
        if all(math.isfinite(x) and math.isfinite(y) for x, y in lstm_arr):
            world_lstm = [(anchor_x + dx, anchor_y + dy) for dx, dy in lstm_arr]

    cv_rel = result.get("baseline_prediction")
    if cv_rel is None or len(cv_rel) != 30:
        cv_rel = predict_constant_velocity(history, horizon=30, dt=0.1)
    world_cv = [
        (anchor_x + float(dx), anchor_y + float(dy))
        for dx, dy in cv_rel
    ]

    out = dict(result)
    out["world_prediction"] = world_pred
    out["world_lstm_prediction"] = world_lstm
    out["world_cv_prediction"] = world_cv
    out["anchor_xy"] = (anchor_x, anchor_y)
    return out


def predict_track(track, ml_bundle=None, predictor_fn=None):
    """Run adaptive prediction for a single mature track; return None on failure."""
    fn = predictor_fn if predictor_fn is not None else predict_with_adaptive_model
    if fn is None:
        return None
    if predictor_fn is None and ml_bundle is None:
        return None

    history = make_lstm_history(track)
    if history is None:
        return None

    try:
        result = fn(history)
        return _anchor_prediction_result(track, history, result)
    except Exception as exc:
        print(
            f"ROADWISE LSTM ERROR | Track {getattr(track, 'track_id', '?')}: {exc}",
            flush=True,
        )
        return None


def predict_tracks_batch(
    tracks: Sequence[Any],
    ml_bundle=None,
    predictor_fn=None,
    batch_predictor_fn=None,
    hist_out: Optional[dict[int, Any]] = None,
) -> tuple[dict[int, dict], dict[str, int]]:
    """Run batched adaptive CUDA prediction across multiple mature tracks.

    Returns ``(predictions_by_track_index, stats)`` preserving track mapping and
    reporting predicted, immature, invalid, and failed track counts.
    """
    stats = {"predicted": 0, "immature": 0, "invalid": 0, "failed": 0}
    predictions: dict[int, dict] = {}
    if not tracks:
        return predictions, stats

    has_ml = (
        predictor_fn is not None
        or batch_predictor_fn is not None
        or (ml_bundle is not None and predict_with_adaptive_model_batch is not None)
    )
    if not has_ml:
        stats["immature"] = len(tracks)
        return predictions, stats

    valid_items: list[tuple[int, Any, Any]] = []
    for idx, track in enumerate(tracks):
        if not hasattr(track, "make_lstm_history"):
            stats["immature"] += 1
            continue
        hist = make_lstm_history(track)
        if hist is None:
            stats["immature"] += 1
            continue
        if np is not None:
            arr = np.asarray(hist, dtype=np.float32)
            if arr.shape != (50, 4) or not np.isfinite(arr).all():
                stats["invalid"] += 1
                continue
        valid_items.append((idx, track, hist))
        if hist_out is not None:
            hist_out[idx] = hist

    if not valid_items:
        return predictions, stats

    if predictor_fn is not None:
        for idx, track, hist in valid_items:
            try:
                raw_res = predictor_fn(hist)
                anchored = _anchor_prediction_result(track, hist, raw_res)
                if anchored is None:
                    stats["failed"] += 1
                else:
                    predictions[idx] = anchored
                    stats["predicted"] += 1
            except Exception as exc:
                stats["failed"] += 1
                print(
                    f"ROADWISE LSTM ERROR | Track {getattr(track, 'track_id', '?')}: {exc}",
                    flush=True,
                )
        return predictions, stats

    bfn = batch_predictor_fn if batch_predictor_fn is not None else predict_with_adaptive_model_batch
    try:
        raw_results = bfn([item[2] for item in valid_items])
    except Exception as exc:
        stats["failed"] += len(valid_items)
        print(f"ROADWISE BATCH LSTM ERROR: {exc}", flush=True)
        return predictions, stats

    for (idx, track, hist), raw_res in zip(valid_items, raw_results):
        anchored = _anchor_prediction_result(track, hist, raw_res) if raw_res is not None else None
        if anchored is None:
            stats["failed"] += 1
        else:
            predictions[idx] = anchored
            stats["predicted"] += 1

    return predictions, stats


def _is_valid_vehicle_state(state: Optional[VehicleState]) -> bool:
    """Return True if VehicleState has finite pose, velocity, and heading."""
    if state is None:
        return False
    try:
        return all(
            math.isfinite(float(v))
            for v in (state.x, state.y, state.vx, state.vy, state.heading)
        )
    except (TypeError, ValueError, AttributeError):
        return False


def _classify_track_quality(track: Any) -> str:
    hits = int(getattr(track, "hits", 1))
    conf = float(getattr(track, "confidence", 1.0))
    coasting = bool(getattr(track, "coasting", False))
    if not coasting and hits >= 10 and conf >= 0.7:
        return "high"
    if hits >= 3 and conf >= 0.4:
        return "medium"
    return "low"


@dataclass
class _PendingForecast:
    track_id: int
    t_pred: float
    behavior: str
    lstm_weight: float
    pred_world: list
    cv_world: list
    lstm_world: Optional[list] = None
    gru_v3_world: Optional[list] = None
    adaptive_v3_world: Optional[list] = None
    v3_sigma: Optional[list] = None
    vehicle_class: str = "unknown"
    track_confidence: float = 1.0
    hits: int = 1
    track_quality: str = "medium"
    had_coasting: bool = False
    reacquired: bool = False
    matched_errors: dict = field(default_factory=dict)
    matched_cv_errors: dict = field(default_factory=dict)
    matched_lstm_errors: dict = field(default_factory=dict)
    matched_v3_errors: dict = field(default_factory=dict)
    matched_adapt_v3_errors: dict = field(default_factory=dict)
    matched_v3_z2: dict = field(default_factory=dict)
    matched_v3_sigma_rad: dict = field(default_factory=dict)


class DelayedPredictionEvaluator:
    """Evaluate 0.1-3.0s CV, LSTM, and adaptive forecasts once future observations arrive."""

    def __init__(
        self,
        dt: float = 0.1,
        horizon_steps: int = 30,
        tolerance_s: float = 0.06,
        max_pending: int = 500,
        min_eval_steps: int = 5,
    ):
        self.dt = float(dt)
        self.horizon_steps = int(horizon_steps)
        self.tolerance_s = float(tolerance_s)
        self.min_eval_steps = int(min_eval_steps)
        self._pending: deque[_PendingForecast] = deque(maxlen=int(max_pending))

    def register(
        self,
        track_id: int,
        timestamp: float,
        prediction_result: dict,
        track: Any = None,
    ) -> None:
        world_pred = prediction_result.get("world_prediction")
        world_cv = prediction_result.get("world_cv_prediction")
        world_lstm = prediction_result.get("world_lstm_prediction")
        if world_pred is None or world_cv is None:
            return
        if len(world_pred) < self.horizon_steps or len(world_cv) < self.horizon_steps:
            return
        lstm_slice = (
            list(world_lstm[: self.horizon_steps])
            if world_lstm is not None and len(world_lstm) >= self.horizon_steps
            else None
        )
        world_v3 = prediction_result.get("world_gru_v3_prediction")
        world_adapt_v3 = prediction_result.get("world_adaptive_v3_prediction")
        v3_sig = prediction_result.get("v3_sigma")
        v3_slice = (
            list(world_v3[: self.horizon_steps])
            if world_v3 is not None and len(world_v3) >= self.horizon_steps
            else None
        )
        av3_slice = (
            list(world_adapt_v3[: self.horizon_steps])
            if world_adapt_v3 is not None and len(world_adapt_v3) >= self.horizon_steps
            else None
        )
        sig_slice = (
            [[float(s[0]), float(s[1])] for s in v3_sig[: self.horizon_steps]]
            if v3_sig is not None and len(v3_sig) >= self.horizon_steps
            else None
        )
        v_cls = str(getattr(track, "vehicle_class", "unknown")) if track is not None else "unknown"
        t_conf = float(getattr(track, "confidence", 1.0)) if track is not None else 1.0
        t_hits = int(getattr(track, "hits", 1)) if track is not None else 1
        t_quality = _classify_track_quality(track) if track is not None else "medium"
        is_coast = bool(getattr(track, "coasting", False)) if track is not None else False
        reacq = (int(getattr(track, "reacquired_count", 0)) > 0) if track is not None else False

        self._pending.append(
            _PendingForecast(
                track_id=int(track_id),
                t_pred=float(timestamp),
                behavior=str(prediction_result.get("behavior", "unknown")),
                lstm_weight=float(prediction_result.get("lstm_weight", 0.0)),
                pred_world=list(world_pred[: self.horizon_steps]),
                cv_world=list(world_cv[: self.horizon_steps]),
                lstm_world=lstm_slice,
                gru_v3_world=v3_slice,
                adaptive_v3_world=av3_slice,
                v3_sigma=sig_slice,
                vehicle_class=v_cls,
                track_confidence=round(t_conf, 3),
                hits=t_hits,
                track_quality=t_quality,
                had_coasting=is_coast,
                reacquired=reacq,
            )
        )

    def update(
        self,
        tracks_by_id: dict[int, Any],
        timestamp: float,
    ) -> list[dict]:
        """Match active reliable tracks against pending forecasts; return completed metrics."""
        timestamp = float(timestamp)
        completed: list[dict] = []
        still_pending: deque[_PendingForecast] = deque(maxlen=self._pending.maxlen)

        for forecast in self._pending:
            elapsed = timestamp - forecast.t_pred
            track = tracks_by_id.get(forecast.track_id)
            if track is not None and bool(getattr(track, "coasting", False)):
                forecast.had_coasting = True
            elif track is not None and forecast.had_coasting and not bool(getattr(track, "coasting", False)):
                forecast.reacquired = True

            if (
                track is not None
                and abs(timestamp - float(track.last_seen)) <= 0.15
                and math.isfinite(float(track.x))
                and math.isfinite(float(track.y))
                and elapsed > 0.0
            ):
                step_float = elapsed / self.dt
                step_idx = int(round(step_float)) - 1
                if (
                    0 <= step_idx < self.horizon_steps
                    and abs(elapsed - (step_idx + 1) * self.dt) <= self.tolerance_s
                    and step_idx not in forecast.matched_errors
                ):
                    px, py = forecast.pred_world[step_idx]
                    cx, cy = forecast.cv_world[step_idx]
                    if all(math.isfinite(v) for v in (px, py, cx, cy)):
                        forecast.matched_errors[step_idx] = math.hypot(
                            float(track.x) - float(px), float(track.y) - float(py)
                        )
                        forecast.matched_cv_errors[step_idx] = math.hypot(
                            float(track.x) - float(cx), float(track.y) - float(cy)
                        )
                        if forecast.lstm_world is not None:
                            lx, ly = forecast.lstm_world[step_idx]
                            if math.isfinite(lx) and math.isfinite(ly):
                                forecast.matched_lstm_errors[step_idx] = math.hypot(
                                    float(track.x) - float(lx), float(track.y) - float(ly)
                                )
                        if forecast.gru_v3_world is not None:
                            vx3, vy3 = forecast.gru_v3_world[step_idx]
                            if math.isfinite(vx3) and math.isfinite(vy3):
                                dx3 = float(track.x) - float(vx3)
                                dy3 = float(track.y) - float(vy3)
                                forecast.matched_v3_errors[step_idx] = math.hypot(dx3, dy3)
                                if forecast.v3_sigma is not None:
                                    sx, sy = forecast.v3_sigma[step_idx]
                                    sx = max(1e-3, float(sx))
                                    sy = max(1e-3, float(sy))
                                    forecast.matched_v3_z2[step_idx] = (dx3 / sx) ** 2 + (dy3 / sy) ** 2
                                    forecast.matched_v3_sigma_rad[step_idx] = math.hypot(sx, sy)
                        if forecast.adaptive_v3_world is not None:
                            ax3, ay3 = forecast.adaptive_v3_world[step_idx]
                            if math.isfinite(ax3) and math.isfinite(ay3):
                                forecast.matched_adapt_v3_errors[step_idx] = math.hypot(
                                    float(track.x) - float(ax3), float(track.y) - float(ay3)
                                )

            max_horizon_s = self.horizon_steps * self.dt
            if elapsed >= max_horizon_s + self.tolerance_s:
                if len(forecast.matched_errors) >= self.min_eval_steps:
                    sorted_steps = sorted(forecast.matched_errors.keys())
                    errs = [forecast.matched_errors[k] for k in sorted_steps]
                    cv_errs = [forecast.matched_cv_errors[k] for k in sorted_steps]
                    last_k = sorted_steps[-1]
                    lstm_ade = ""
                    lstm_fde = ""
                    if (
                        len(forecast.matched_lstm_errors) == len(sorted_steps)
                        and last_k in forecast.matched_lstm_errors
                    ):
                        lstm_errs = [forecast.matched_lstm_errors[k] for k in sorted_steps]
                        lstm_ade = sum(lstm_errs) / len(lstm_errs)
                        lstm_fde = forecast.matched_lstm_errors[last_k]
                    v3_ade = ""
                    v3_fde = ""
                    if (
                        len(forecast.matched_v3_errors) == len(sorted_steps)
                        and last_k in forecast.matched_v3_errors
                    ):
                        v3_errs = [forecast.matched_v3_errors[k] for k in sorted_steps]
                        v3_ade = sum(v3_errs) / len(v3_errs)
                        v3_fde = forecast.matched_v3_errors[last_k]
                    av3_ade = ""
                    av3_fde = ""
                    if (
                        len(forecast.matched_adapt_v3_errors) == len(sorted_steps)
                        and last_k in forecast.matched_adapt_v3_errors
                    ):
                        av3_errs = [forecast.matched_adapt_v3_errors[k] for k in sorted_steps]
                        av3_ade = sum(av3_errs) / len(av3_errs)
                        av3_fde = forecast.matched_adapt_v3_errors[last_k]
                    v3_mean_sig = ""
                    v3_z2_final = ""
                    v3_cov90 = ""
                    v3_cov95 = ""
                    if len(forecast.matched_v3_z2) >= len(sorted_steps) and last_k in forecast.matched_v3_z2:
                        v3_mean_sig = sum(forecast.matched_v3_sigma_rad[k] for k in sorted_steps) / len(sorted_steps)
                        v3_z2_final = round(forecast.matched_v3_z2[last_k], 4)
                        v3_cov90 = bool(v3_z2_final <= 4.60517)
                        v3_cov95 = bool(v3_z2_final <= 5.99146)
                    completed.append(
                        {
                            "track_id": forecast.track_id,
                            "t_pred_s": round(forecast.t_pred, 3),
                            "t_eval_s": round(timestamp, 3),
                            "behavior": forecast.behavior,
                            "vehicle_class": forecast.vehicle_class,
                            "track_confidence": forecast.track_confidence,
                            "hits": forecast.hits,
                            "track_quality": forecast.track_quality,
                            "had_coasting": bool(forecast.had_coasting),
                            "reacquired": bool(forecast.reacquired),
                            "lstm_weight": forecast.lstm_weight,
                            "matched_steps": len(sorted_steps),
                            "final_horizon_s": round((last_k + 1) * self.dt, 2),
                            "ade_m": sum(errs) / len(errs),
                            "fde_m": forecast.matched_errors[last_k],
                            "cv_ade_m": sum(cv_errs) / len(cv_errs),
                            "cv_fde_m": forecast.matched_cv_errors[last_k],
                            "lstm_ade_m": lstm_ade,
                            "lstm_fde_m": lstm_fde,
                            "gru_v3_ade_m": v3_ade,
                            "gru_v3_fde_m": v3_fde,
                            "adaptive_v3_ade_m": av3_ade,
                            "adaptive_v3_fde_m": av3_fde,
                            "v3_mean_sigma_m": v3_mean_sig,
                            "v3_z2_final": v3_z2_final,
                            "v3_covered_90": v3_cov90,
                            "v3_covered_95": v3_cov95,
                        }
                    )
            else:
                still_pending.append(forecast)

        self._pending = still_pending
        return completed


class ShadowModeLogger:
    """Bounded, fault-tolerant CSV logger for ROADWISE shadow-mode telemetry."""

    STEP_COLUMNS = [
        "sim_time_s",
        "sim_step",
        "status",
        "ego_x",
        "ego_y",
        "ego_vx",
        "ego_vy",
        "ego_speed_mps",
        "ego_heading_rad",
        "num_detections",
        "num_active_tracks",
        "num_valid_traffic",
        "predicted_tracks",
        "immature_tracks",
        "invalid_tracks",
        "prediction_rejected_tracks",
        "targets_json",
        "pred_behavior",
        "pred_lstm_weight",
        "pred_cv_weight",
        "mean_uncertainty",
        "max_uncertainty",
        "expected_risk",
        "worst_case_risk",
        "min_separation_m",
        "min_footprint_clearance_m",
        "planner_min_distance_m",
        "coasting_tracks",
        "implausible_velocity_rejections",
        "tracks_created",
        "tracks_expired",
        "in_fov_sumo_count",
        "matched_sumo_count",
        "sumo_id_switches",
        "sumo_reacquisitions",
        "sumo_missed_detections",
        "sumo_false_track_ids",
        "sumo_eval_json",
        "proposed_action",
        "approved_action",
        "intervention",
        "prediction_latency_ms",
        "latency_ms",
        "opposing_filtered_tracks",
        "same_dir_detection_rate",
        "same_dir_track_continuity",
        "reid_recoveries",
        "duplicates_suppressed",
        "risk_eval_latency_ms",
        "planner_prediction_source",
        "blind_zone_left",
        "blind_zone_right",
        "blind_zone_vetoed",
        "watchdog_estop",
        "cmd_valid",
    ]

    EVAL_COLUMNS = [
        "track_id",
        "t_pred_s",
        "t_eval_s",
        "behavior",
        "vehicle_class",
        "track_confidence",
        "hits",
        "track_quality",
        "had_coasting",
        "reacquired",
        "lstm_weight",
        "matched_steps",
        "final_horizon_s",
        "ade_m",
        "fde_m",
        "cv_ade_m",
        "cv_fde_m",
        "lstm_ade_m",
        "lstm_fde_m",
        "gru_v3_ade_m",
        "gru_v3_fde_m",
        "adaptive_v3_ade_m",
        "adaptive_v3_fde_m",
        "v3_mean_sigma_m",
        "v3_z2_final",
        "v3_covered_90",
        "v3_covered_95",
    ]

    def __init__(
        self,
        log_dir: Optional[Path] = None,
        max_rows: int = SHADOW_MAX_LOG_ROWS,
        max_bytes: int = SHADOW_MAX_LOG_BYTES,
        flush_every: int = 10,
        enable_frame_log: bool = True,
    ):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = (
            Path(log_dir) if log_dir is not None else EXPERIMENTS_DIR / f"shadow_{stamp}"
        )
        self.max_rows = int(max_rows)
        self.max_bytes = int(max_bytes)
        self.flush_every = max(1, int(flush_every))
        self.enable_frame_log = bool(enable_frame_log)

        self.step_path = self.log_dir / "shadow_steps.csv"
        self.eval_path = self.log_dir / "delayed_eval.csv"
        self.frames_path = self.log_dir / "shadow_frames.jsonl"

        self.rows_written = 0
        self.eval_rows_written = 0
        self.frame_rows_written = 0
        self.disabled = False
        self.last_error: Optional[str] = None

        self._step_file = None
        self._eval_file = None
        self._frame_file = None
        self._step_writer = None
        self._eval_writer = None
        self._frame_queue: Optional[queue.Queue] = None
        self._frame_thread: Optional[threading.Thread] = None
        self._open_files()

    def _open_files(self) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._step_file = self.step_path.open("w", newline="", encoding="utf-8")
            self._step_writer = csv.DictWriter(
                self._step_file, fieldnames=self.STEP_COLUMNS
            )
            self._step_writer.writeheader()
            self._step_file.flush()

            self._eval_file = self.eval_path.open("w", newline="", encoding="utf-8")
            self._eval_writer = csv.DictWriter(
                self._eval_file, fieldnames=self.EVAL_COLUMNS
            )
            self._eval_writer.writeheader()
            self._eval_file.flush()

            if self.enable_frame_log:
                self._frame_file = self.frames_path.open("w", encoding="utf-8")
                self._frame_queue = queue.Queue(maxsize=256)
                self._frame_thread = threading.Thread(
                    target=self._frame_writer_loop, daemon=True
                )
                self._frame_thread.start()
        except OSError as exc:
            self._disable(f"Failed to initialize shadow logs: {exc}")

    def _frame_writer_loop(self) -> None:
        assert self._frame_queue is not None
        while True:
            item = self._frame_queue.get()
            if item is None:
                self._frame_queue.task_done()
                break
            try:
                if self._frame_file is not None and not self.disabled:
                    self._frame_file.write(
                        json.dumps(item, separators=(",", ":")) + "\n"
                    )
                    if self.frame_rows_written % self.flush_every == 0:
                        self._frame_file.flush()
            except OSError as exc:
                self.disabled = True
                self.last_error = f"Frame log write failed: {exc}"
            finally:
                self._frame_queue.task_done()

    def _disable(self, reason: str) -> None:
        self.disabled = True
        self.last_error = reason
        print(f"ROADWISE SHADOW LOGGING DISABLED | {reason}", flush=True)
        self.close()

    def _within_limits(self, path: Path, rows: int) -> bool:
        if rows >= self.max_rows:
            return False
        try:
            if path.exists() and path.stat().st_size >= self.max_bytes:
                return False
        except OSError:
            return False
        return True

    def log_step(self, record: dict) -> bool:
        if self.disabled or self._step_writer is None or self._step_file is None:
            return False
        if not self._within_limits(self.step_path, self.rows_written):
            return False
        try:
            row = {col: record.get(col, "") for col in self.STEP_COLUMNS}
            self._step_writer.writerow(row)
            self.rows_written += 1
            if self.rows_written % self.flush_every == 0:
                self._step_file.flush()
            return True
        except OSError as exc:
            self._disable(f"Step log write failed: {exc}")
            return False

    def log_eval(self, eval_record: dict) -> bool:
        if self.disabled or self._eval_writer is None or self._eval_file is None:
            return False
        if not self._within_limits(self.eval_path, self.eval_rows_written):
            return False
        try:
            row = {col: eval_record.get(col, "") for col in self.EVAL_COLUMNS}
            self._eval_writer.writerow(row)
            self.eval_rows_written += 1
            if self.eval_rows_written % self.flush_every == 0:
                self._eval_file.flush()
            return True
        except OSError as exc:
            self._disable(f"Eval log write failed: {exc}")
            return False

    def log_frame(self, frame_record: dict) -> bool:
        if self.disabled or self._frame_file is None:
            return False
        if not self._within_limits(self.frames_path, self.frame_rows_written):
            return False
        if self._frame_queue is not None:
            self.frame_rows_written += 1
            try:
                self._frame_queue.put(frame_record, timeout=1.0)
                return True
            except queue.Full:
                self.frame_rows_written -= 1
                return False
        try:
            self._frame_file.write(json.dumps(frame_record, separators=(",", ":")) + "\n")
            self.frame_rows_written += 1
            if self.frame_rows_written % self.flush_every == 0:
                self._frame_file.flush()
            return True
        except OSError as exc:
            self._disable(f"Frame log write failed: {exc}")
            return False

    def close(self) -> None:
        if self._frame_thread is not None and self._frame_queue is not None:
            try:
                self._frame_queue.put(None, timeout=1.0)
                self._frame_thread.join(timeout=5.0)
            except Exception:
                pass
            self._frame_thread = None
            self._frame_queue = None
        for handle_name in ("_step_file", "_eval_file", "_frame_file"):
            handle = getattr(self, handle_name, None)
            if handle is not None:
                try:
                    handle.flush()
                    handle.close()
                except OSError:
                    pass
                setattr(self, handle_name, None)
        self._step_writer = None
        self._eval_writer = None


class ShadowModePipeline:
    """Coordinate P0 tracking + P1/P4.3 batched prediction/risk/planner/supervisor in shadow mode."""

    def __init__(
        self,
        ml_bundle: Any = None,
        predictor_fn: Optional[Callable[[Any], dict]] = None,
        batch_predictor_fn: Optional[Callable[[Any], list[Optional[dict]]]] = None,
        logger: Optional[ShadowModeLogger] = None,
        max_track_age: float = TRACK_MAX_AGE_SECONDS,
        max_tracks_to_predict: int = SHADOW_MAX_TRACKS_TO_PREDICT,
        safe_distance: float = 3.0,
        road_bounds: Optional[tuple[float, float]] = None,
        sumo_evaluator: Optional[SumoTrackEvaluator] = None,
        road_geometry: Optional[DividedCarriagewayGeometry] = None,
        v3_batch_predictor_fn: Optional[Callable[[Any], list[Optional[dict]]]] = None,
    ):
        self.ml_bundle = ml_bundle
        self.predictor_fn = predictor_fn
        self.batch_predictor_fn = batch_predictor_fn
        self.v3_batch_predictor_fn = v3_batch_predictor_fn
        self.logger = logger
        self.max_track_age = float(max_track_age)
        self.max_tracks_to_predict = int(max_tracks_to_predict)
        self.safe_distance = float(safe_distance)
        self.road_bounds = road_bounds
        self.road_geometry = road_geometry
        self.evaluator = DelayedPredictionEvaluator()
        self.sumo_evaluator = sumo_evaluator or SumoTrackEvaluator()
        self.cal_params = load_conformal_calibration()
        self.blind_zone_monitor = BlindZoneMonitor()
        self.lane_hysteresis = LaneChangeHysteresis()
        self.command_limiter = CommandSafetyLimiter()
        self.watchdog = EmergencyStopWatchdog()
        self.prediction_failures = 0
        self.step_count = 0

    def _filter_valid_tracks(
        self, active_tracks: Sequence[Any], timestamp: float
    ) -> tuple[list[Any], list[VehicleState], int]:
        valid_tracks: list[Any] = []
        traffic_states: list[VehicleState] = []
        invalid_state_count = 0

        for track in active_tracks:
            try:
                last_seen = float(track.last_seen)
                if not math.isfinite(last_seen) or (timestamp - last_seen) > self.max_track_age:
                    continue
                if getattr(track, "hits", 2) < 2 and bool(getattr(track, "coasting", False)):
                    continue
                if hasattr(track, "to_vehicle_state"):
                    tv = track.to_vehicle_state()
                else:
                    tv = track
                if not _is_valid_vehicle_state(tv):
                    invalid_state_count += 1
                    continue
            except Exception:
                invalid_state_count += 1
                continue

            valid_tracks.append(track)
            traffic_states.append(tv)

        return valid_tracks, traffic_states, invalid_state_count

    def step(
        self,
        timestamp: float,
        ego_state: Optional[VehicleState],
        active_tracks: Sequence[Any],
        num_detections: int = 0,
        tracker: Any = None,
        sumo_metadata: Optional[Sequence[dict]] = None,
        detections: Optional[Sequence[dict]] = None,
        sim_step: Optional[int] = None,
        side_sensor_evidence: Optional[SideSensorEvidence] = None,
        front_clearance_m: Optional[float] = None,
    ) -> dict:
        """Run one shadow-mode evaluation cycle without commanding vehicle actuators."""
        t0 = time.perf_counter()
        self.step_count += 1
        cur_step = int(sim_step) if sim_step is not None else self.step_count
        timestamp = float(timestamp)
        implausible_rej = int(getattr(tracker, "implausible_velocity_rejections", 0)) if tracker is not None else 0
        tracks_created = int(getattr(tracker, "tracks_created", 0)) if tracker is not None else 0
        tracks_expired = int(getattr(tracker, "tracks_expired", 0)) if tracker is not None else 0

        if not math.isfinite(timestamp) or not _is_valid_vehicle_state(ego_state):
            latency_ms = (time.perf_counter() - t0) * 1000.0
            record = {
                "sim_time_s": round(timestamp, 3) if math.isfinite(timestamp) else "",
                "sim_step": cur_step,
                "status": "INVALID_EGO",
                "ego_x": "",
                "ego_y": "",
                "ego_vx": "",
                "ego_vy": "",
                "ego_speed_mps": "",
                "ego_heading_rad": "",
                "num_detections": int(num_detections),
                "num_active_tracks": len(active_tracks),
                "num_valid_traffic": 0,
                "predicted_tracks": 0,
                "immature_tracks": 0,
                "invalid_tracks": len(active_tracks),
                "prediction_rejected_tracks": implausible_rej,
                "targets_json": "[]",
                "pred_behavior": "none",
                "pred_lstm_weight": 0.0,
                "pred_cv_weight": 0.0,
                "mean_uncertainty": 0.0,
                "max_uncertainty": 0.0,
                "expected_risk": 0.0,
                "worst_case_risk": 0.0,
                "min_separation_m": "",
                "min_footprint_clearance_m": "",
                "planner_min_distance_m": "",
                "coasting_tracks": 0,
                "implausible_velocity_rejections": implausible_rej,
                "tracks_created": tracks_created,
                "tracks_expired": tracks_expired,
                "in_fov_sumo_count": 0,
                "matched_sumo_count": 0,
                "sumo_id_switches": self.sumo_evaluator.id_switches,
                "sumo_reacquisitions": self.sumo_evaluator.reacquisitions,
                "sumo_missed_detections": self.sumo_evaluator.missed_detections,
                "sumo_false_track_ids": len(self.sumo_evaluator.false_track_ids),
                "sumo_eval_json": "",
                "proposed_action": "none",
                "approved_action": "none",
                "intervention": False,
                "prediction_latency_ms": 0.0,
                "latency_ms": round(latency_ms, 3),
                "opposing_filtered_tracks": 0,
                "same_dir_detection_rate": "",
                "same_dir_track_continuity": "",
                "reid_recoveries": int(getattr(tracker, "reid_recoveries", 0)) if tracker is not None else 0,
                "duplicates_suppressed": int(getattr(tracker, "duplicates_suppressed", 0)) if tracker is not None else 0,
                "risk_eval_latency_ms": 0.0,
                "delayed_evals": [],
            }
            if self.logger is not None:
                self.logger.log_step(record)
            return record

        valid_tracks, traffic_states, invalid_state_count = self._filter_valid_tracks(
            active_tracks, timestamp
        )
        coasting_tracks = sum(
            1 for t in valid_tracks if bool(getattr(t, "coasting", False))
        )
        sumo_eval_summary = self.sumo_evaluator.step(
            timestamp=timestamp,
            ego_state=ego_state,
            active_tracks=valid_tracks,
            sumo_metadata=sumo_metadata,
            detections=detections,
        )

        # Evaluate delayed ground-truth errors on active tracks first.
        tracks_by_id = {
            int(t.track_id): t
            for t in valid_tracks
            if hasattr(t, "track_id")
        }
        delayed_evals = self.evaluator.update(tracks_by_id, timestamp)
        if self.logger is not None:
            for ev in delayed_evals:
                self.logger.log_eval(ev)

        # 1. Batched GPU adaptive prediction for closest mature tracks (up to 32).
        pred_t0 = time.perf_counter()
        pred_behavior = "unavailable"
        pred_lstm_weight = 0.0
        pred_cv_weight = 0.0
        track_pairs = sorted(
            zip(valid_tracks, traffic_states),
            key=lambda pair: math.hypot(
                pair[1].x - ego_state.x, pair[1].y - ego_state.y
            ),
        )
        pred_target_tracks = [track for track, _ in track_pairs[: self.max_tracks_to_predict]]
        cached_hists: dict[int, Any] = {}
        batch_preds, batch_stats = predict_tracks_batch(
            pred_target_tracks,
            ml_bundle=self.ml_bundle,
            predictor_fn=self.predictor_fn,
            batch_predictor_fn=self.batch_predictor_fn,
            hist_out=cached_hists,
        )
        self.prediction_failures += batch_stats["failed"]

        # Optional P6/P7 v3 batched inference (RoadwiseGRU_v3 + calibrated uncertainty)
        # Runs cleanly even if LSTM v2 batch_preds had partial/empty entries.
        v3_preds_by_slot: dict[int, dict] = {}
        if self.v3_batch_predictor_fn is not None and pred_target_tracks:
            try:
                v3_slots = []
                v3_hists = []
                for slot_idx in range(len(pred_target_tracks)):
                    h = cached_hists.get(slot_idx)
                    if h is None:
                        h = make_lstm_history(pred_target_tracks[slot_idx])
                    if h is not None:
                        v3_slots.append(slot_idx)
                        v3_hists.append(h)
                if v3_hists:
                    v3_outs = self.v3_batch_predictor_fn(v3_hists)
                    for s_idx, v3_res in zip(v3_slots, v3_outs):
                        if v3_res is not None:
                            tr = pred_target_tracks[s_idx]
                            ax0 = float(tr.history[-1][1]) if getattr(tr, "history", None) else float(tr.x)
                            ay0 = float(tr.history[-1][2]) if getattr(tr, "history", None) else float(tr.y)
                            v3_preds_by_slot[s_idx] = {
                                "world_gru_v3_prediction": [(ax0 + float(p[0]), ay0 + float(p[1])) for p in v3_res["v3_prediction"]],
                                "world_adaptive_v3_prediction": [(ax0 + float(p[0]), ay0 + float(p[1])) for p in v3_res["prediction"]],
                                "v3_sigma": v3_res["sigma"],
                                "v3_radial_sigma": v3_res["radial_sigma"],
                            }
            except Exception:
                pass

        preds_by_track_key: dict[int, dict] = {}

        for slot_idx, track in enumerate(pred_target_tracks):
            pred_res = batch_preds.get(slot_idx)
            v3_res = v3_preds_by_slot.get(slot_idx)
            if pred_res is None and v3_res is None:
                continue
            if pred_res is None:
                pred_res = {
                    "behavior": str(v3_res.get("behavior", "stable")),
                    "lstm_weight": 0.0,
                    "baseline_weight": 1.0,
                    "world_prediction": v3_res["world_adaptive_v3_prediction"],
                    "world_cv_prediction": v3_res["world_gru_v3_prediction"],
                    "world_lstm_prediction": None,
                }
            if v3_res is not None:
                pred_res = {**pred_res, **v3_res}
            preds_by_track_key[id(track)] = pred_res
            if pred_behavior == "unavailable":
                pred_behavior = str(pred_res.get("behavior", "unknown"))
                pred_lstm_weight = float(pred_res.get("lstm_weight", 0.0))
                pred_cv_weight = float(pred_res.get("baseline_weight", 1.0))
            if hasattr(track, "track_id"):
                self.evaluator.register(track.track_id, timestamp, pred_res, track=track)

        prediction_latency_ms = (time.perf_counter() - pred_t0) * 1000.0
        predicted_tracks = batch_stats["predicted"]
        immature_tracks = batch_stats["immature"] + max(
            0, len(track_pairs) - len(pred_target_tracks)
        )
        invalid_tracks = invalid_state_count + batch_stats["invalid"]
        rejected_tracks = batch_stats["failed"] + implausible_rej

        # 2. Explicit GRU_v3 + Calibrated Uncertainty -> Planner & Supervisor + Stage A Safety Interfaces
        risk_t0 = time.perf_counter()
        status = "NORMAL"
        ordered_tracks = [track for track, _ in track_pairs]
        ordered_tvs = [tv for _, tv in track_pairs]

        if ordered_tvs:
            track_metas = [
                {
                    "kalman_unc_m": float(getattr(tr, "position_uncertainty", 0.0)),
                    "track_quality": _classify_track_quality(tr),
                    "coasting": bool(getattr(tr, "coasting", False)),
                    "coasting_duration_s": float(getattr(tr, "time_since_seen", 0.0)),
                    "reacquired": int(getattr(tr, "reacquired_count", 0)) > 0,
                }
                for tr in ordered_tracks
            ]
            planner_forecasts = build_traffic_forecasts(
                ordered_tvs,
                horizon=15,
                dt=0.2,
                v3_predictions=[preds_by_track_key.get(id(tr)) for tr in ordered_tracks],
                calibration_params=self.cal_params,
                track_metadata=track_metas,
            )
            planner_pred_source = (
                "gru_v3_calibrated"
                if any(fc.prediction_source == "gru_v3_calibrated" for fc in planner_forecasts)
                else "cv_fallback"
            )
        else:
            planner_forecasts = []
            planner_pred_source = "no_traffic"

        bz_status = self.blind_zone_monitor.evaluate(timestamp, side_sensor_evidence)
        plan_kwargs = {}
        if self.road_bounds is not None:
            plan_kwargs["road_bounds"] = self.road_bounds
        if self.road_geometry is not None:
            plan_kwargs["road_geometry"] = self.road_geometry
        try:
            try:
                proposed_action, action_results = choose_action(
                    ego_state,
                    traffic_states,
                    traffic_forecasts=planner_forecasts if planner_forecasts else None,
                    blind_zone_status=bz_status if side_sensor_evidence is not None else None,
                    **plan_kwargs,
                )
            except TypeError:
                proposed_action, action_results = choose_action(ego_state, traffic_states)
            approved_action = safety_check(
                ego_state,
                traffic_states,
                proposed_action,
                **plan_kwargs,
            )
        except Exception:
            status = "PLANNER_ERROR"
            proposed_action = "brake"
            approved_action = "brake"
            action_results = {}

        # Diagnostic blind-zone veto + hysteresis + command validation + watchdog (shadow-only telemetry)
        bz_vetoed = False
        if side_sensor_evidence is not None:
            self.watchdog.kick_sensors(timestamp)
            vetoed_act, bz_status, bz_vetoed = self.blind_zone_monitor.veto_action(
                approved_action, timestamp, side_sensor_evidence, fallback_action="maintain"
            )
            if vetoed_act != approved_action:
                approved_action = vetoed_act
            self.watchdog.kick_planner(timestamp)
            estop_active, _ = self.watchdog.check(
                timestamp, ego_state, front_clearance_m=front_clearance_m, require_planner_hb=True
            )
        else:
            self.watchdog.kick_planner(timestamp)
            estop_active = False

        filtered_act, _ = self.lane_hysteresis.filter_action(
            approved_action, timestamp, allow_lateral=not estop_active
        )
        a_cmd_lon, a_cmd_lat = ACTIONS.get(filtered_act, ACTIONS["brake"])
        tgt_v = max(0.0, ego_state.speed + a_cmd_lon * 0.2)
        shadow_cmd = ControlCommand(
            target_speed_mps=tgt_v,
            longitudinal_accel_mps2=a_cmd_lon,
            steering_angle_rad=max(-0.35, min(0.35, a_cmd_lat * 0.1)),
            timestamp_s=timestamp,
            validity_duration_s=0.25,
            safety_status=status,
            estop_active=estop_active,
            action_name=filtered_act,
        )
        _, cmd_valid, _ = self.command_limiter.validate_and_limit(
            shadow_cmd,
            now_s=timestamp,
            ego_valid=True,
            sensor_fresh=True,
            estop_active=estop_active,
        )

        intervention = approved_action != proposed_action
        if intervention and status == "NORMAL":
            status = "INTERVENTION"

        # 3. Vectorized Integrated Traffic Risk Assessment, Multi-Hypotheses, and Viz Telemetry
        a_lon, a_lat = ACTIONS.get(proposed_action, ACTIONS["brake"])
        ego_len = float(getattr(ego_state, "length", 4.93))
        ego_wid = float(getattr(ego_state, "width", 1.86))
        mean_uncertainty = 0.0
        max_uncertainty = 0.0
        survival_prob = 1.0
        worst_case_risk = 0.0
        min_separation = float("inf")
        min_footprint_clearance = float("inf")
        viz_track_entries: list[dict] = []
        cv_times = [0.1 * k for k in range(1, 31)]
        opposing_filtered_tracks = 0

        coasting_uncs = [
            float(getattr(track, "position_uncertainty", 0.0))
            if bool(getattr(track, "coasting", False))
            else 0.0
            for track in ordered_tracks
        ]
        risk_batch: list[Optional[dict]] = [None] * len(ordered_tvs)
        if ordered_tvs:
            try:
                risk_batch = evaluate_traffic_risk_batch(
                    ordered_tvs,
                    ego_x=ego_state.x,
                    ego_y=ego_state.y,
                    ego_vx=ego_state.vx,
                    ego_vy=ego_state.vy,
                    ego_ax=a_lon,
                    ego_ay=a_lat,
                    ego_heading=ego_state.heading,
                    horizon=15,
                    dt=0.2,
                    safe_distance=self.safe_distance,
                    ego_length=ego_len,
                    ego_width=ego_wid,
                    coasting_uncertainties=coasting_uncs,
                    road_geometry=self.road_geometry,
                    ego_state_for_geo=ego_state,
                    build_hypotheses=bool(self.logger is not None and self.logger.enable_frame_log),
                    include_details=False,
                    traffic_forecasts=planner_forecasts if planner_forecasts else None,
                )
            except Exception:
                pass

        # Precompute current center distances & footprint clearances in batch
        if ordered_tvs and obb_distance_batch is not None and np is not None:
            _tx_now = np.array([float(v.x) for v in ordered_tvs], dtype=np.float64)
            _ty_now = np.array([float(v.y) for v in ordered_tvs], dtype=np.float64)
            _th_now = np.array([float(v.heading) for v in ordered_tvs], dtype=np.float64)
            _tl_now = np.array([float(getattr(v, "length", 4.8)) for v in ordered_tvs], dtype=np.float64)
            _tw_now = np.array([float(getattr(v, "width", 1.9)) for v in ordered_tvs], dtype=np.float64)
            _dist_now_arr = np.hypot(_tx_now - float(ego_state.x), _ty_now - float(ego_state.y))
            _fp_now_arr = obb_distance_batch(
                float(ego_state.x), float(ego_state.y), float(ego_state.heading), ego_len, ego_wid,
                _tx_now, _ty_now, _th_now, _tl_now, _tw_now,
            )
            dist_now_list = _dist_now_arr.tolist()
            fp_now_list = _fp_now_arr.tolist()
        else:
            dist_now_list = [math.hypot(tv.x - ego_state.x, tv.y - ego_state.y) for tv in ordered_tvs]
            fp_now_list = [obb_clearance(ego_state, tv) for tv in ordered_tvs]

        for idx_pair, (track, tv) in enumerate(track_pairs):
            dist_now = float(dist_now_list[idx_pair])
            fp_now = float(fp_now_list[idx_pair])
            min_separation = min(min_separation, dist_now)
            min_footprint_clearance = min(min_footprint_clearance, fp_now)
            pred_res = preds_by_track_key.get(id(track))
            cv_world = (
                pred_res["world_cv_prediction"]
                if pred_res is not None
                else [(tv.x + tv.vx * dt_s, tv.y + tv.vy * dt_s) for dt_s in cv_times]
            )

            track_risk_summary = {
                "expected_risk": 0.0,
                "worst_case_risk": 0.0,
                "minimum_distance_m": round(dist_now, 3),
                "min_footprint_clearance_m": round(fp_now, 3),
                "mean_uncertainty": 0.0,
                "max_uncertainty": 0.0,
            }
            track_hyps = None
            risk_res = risk_batch[idx_pair] if idx_pair < len(risk_batch) else None
            if risk_res is not None:
                geo = risk_res.get("carriageway") or {}
                excluded = bool(risk_res["risk"].get("excluded_opposite_carriageway", False))
                if excluded:
                    opposing_filtered_tracks += 1
                t_mean_unc = float(risk_res["uncertainty"]["mean_uncertainty"])
                t_max_unc = float(risk_res["uncertainty"]["maximum_uncertainty"])
                if not excluded:
                    mean_uncertainty = max(mean_uncertainty, t_mean_unc)
                    max_uncertainty = max(max_uncertainty, t_max_unc)
                v_exp = float(risk_res["risk"]["expected_risk"])
                v_worst = float(risk_res["risk"]["worst_case_risk"])
                v_min_d = float(risk_res["risk"]["minimum_distance"])
                if not excluded:
                    survival_prob *= (1.0 - min(1.0, max(0.0, v_exp)))
                    worst_case_risk = max(worst_case_risk, v_worst)
                track_hyps = risk_res.get("predictions")
                track_risk_summary = {
                    "expected_risk": round(v_exp, 4),
                    "worst_case_risk": round(v_worst, 4),
                    "minimum_distance_m": round(v_min_d, 3) if math.isfinite(v_min_d) else None,
                    "min_footprint_clearance_m": round(fp_now, 3),
                    "mean_uncertainty": round(t_mean_unc, 4),
                    "max_uncertainty": round(t_max_unc, 4),
                    "direction": str(geo.get("direction", "unfiltered")),
                    "lane": str(geo.get("lane", "unknown")),
                    "excluded_opposite": excluded,
                }

            if self.logger is not None and self.logger.enable_frame_log:
                entry = format_track_viz_entry(
                    track=track,
                    tv=tv,
                    pred_res=pred_res,
                    cv_world=cv_world,
                    multi_hypotheses=track_hyps,
                    risk_summary=track_risk_summary,
                )
                if pred_res is not None and "world_gru_v3_prediction" in pred_res:
                    entry["trajectories"]["v3"] = np.round(
                        np.asarray(pred_res["world_gru_v3_prediction"], dtype=np.float64), 2
                    ).tolist()
                    entry["trajectories"]["adaptive_v3"] = np.round(
                        np.asarray(pred_res["world_adaptive_v3_prediction"], dtype=np.float64), 2
                    ).tolist()
                    entry["trajectories"]["v3_sigma_r"] = np.round(
                        np.asarray(pred_res["v3_radial_sigma"], dtype=np.float64), 3
                    ).tolist()
                viz_track_entries.append(entry)

        risk_and_planning_ms = (time.perf_counter() - risk_t0) * 1000.0
        expected_risk = 1.0 - survival_prob if traffic_states else 0.0
        planner_min_dist = (
            action_results[proposed_action]["minimum_distance"]
            if proposed_action in action_results
            else float("inf")
        )

        targets_snapshot = [
            {
                "id": tv.vehicle_id,
                "sumo_id": getattr(track, "eval_sumo_id", None),
                "cls": tv.vehicle_class,
                "l": round(tv.length, 2),
                "w": round(tv.width, 2),
                "x": round(tv.x, 3),
                "y": round(tv.y, 3),
                "vx": round(tv.vx, 3),
                "vy": round(tv.vy, 3),
                "conf": round(float(getattr(track, "confidence", 1.0)), 2),
                "coast": bool(getattr(track, "coasting", False)),
                "hits": int(getattr(track, "hits", 1)),
            }
            for track, tv in track_pairs[: self.max_tracks_to_predict]
        ]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        record = {
            "sim_time_s": round(timestamp, 3),
            "sim_step": cur_step,
            "status": status,
            "ego_x": round(ego_state.x, 3),
            "ego_y": round(ego_state.y, 3),
            "ego_vx": round(ego_state.vx, 3),
            "ego_vy": round(ego_state.vy, 3),
            "ego_speed_mps": round(ego_state.speed, 3),
            "ego_heading_rad": round(ego_state.heading, 4),
            "num_detections": int(num_detections),
            "num_active_tracks": len(active_tracks),
            "num_valid_traffic": len(traffic_states),
            "predicted_tracks": predicted_tracks,
            "immature_tracks": immature_tracks,
            "invalid_tracks": invalid_tracks,
            "prediction_rejected_tracks": rejected_tracks,
            "targets_json": json.dumps(targets_snapshot, separators=(",", ":")),
            "pred_behavior": pred_behavior,
            "pred_lstm_weight": round(pred_lstm_weight, 3),
            "pred_cv_weight": round(pred_cv_weight, 3),
            "mean_uncertainty": round(mean_uncertainty, 4),
            "max_uncertainty": round(max_uncertainty, 4),
            "expected_risk": round(expected_risk, 4),
            "worst_case_risk": round(worst_case_risk, 4),
            "min_separation_m": round(min_separation, 3) if math.isfinite(min_separation) else "",
            "min_footprint_clearance_m": (
                round(min_footprint_clearance, 3)
                if math.isfinite(min_footprint_clearance)
                else ""
            ),
            "planner_min_distance_m": (
                round(planner_min_dist, 3) if math.isfinite(planner_min_dist) else ""
            ),
            "coasting_tracks": coasting_tracks,
            "implausible_velocity_rejections": implausible_rej,
            "tracks_created": tracks_created,
            "tracks_expired": tracks_expired,
            "in_fov_sumo_count": sumo_eval_summary["step_in_fov_sumo"],
            "matched_sumo_count": sumo_eval_summary["step_matched_sumo"],
            "sumo_id_switches": sumo_eval_summary["id_switches"],
            "sumo_reacquisitions": sumo_eval_summary["reacquisitions"],
            "sumo_missed_detections": sumo_eval_summary["missed_detections"],
            "sumo_false_track_ids": sumo_eval_summary["false_track_ids"],
            "sumo_eval_json": (
                json.dumps(sumo_eval_summary, separators=(",", ":"))
                if sumo_eval_summary["steps_evaluated"] > 0
                else ""
            ),
            "proposed_action": proposed_action,
            "approved_action": approved_action,
            "intervention": bool(intervention),
            "prediction_latency_ms": round(prediction_latency_ms, 3),
            "latency_ms": round(latency_ms, 3),
            "opposing_filtered_tracks": opposing_filtered_tracks,
            "same_dir_detection_rate": sumo_eval_summary.get("same_dir_detection_rate", ""),
            "same_dir_track_continuity": sumo_eval_summary.get("same_dir_track_continuity", ""),
            "reid_recoveries": int(getattr(tracker, "reid_recoveries", 0)) if tracker is not None else 0,
            "duplicates_suppressed": int(getattr(tracker, "duplicates_suppressed", 0)) if tracker is not None else 0,
            "risk_eval_latency_ms": round(risk_and_planning_ms, 3),
            "planner_prediction_source": planner_pred_source,
            "blind_zone_left": bz_status.get("left", "UNKNOWN"),
            "blind_zone_right": bz_status.get("right", "UNKNOWN"),
            "blind_zone_vetoed": bool(bz_vetoed),
            "watchdog_estop": bool(estop_active),
            "cmd_valid": bool(cmd_valid),
            "delayed_evals": delayed_evals,
        }

        if self.logger is not None:
            self.logger.log_step(record)
            if self.logger.enable_frame_log:
                dets_world = []
                for det in detections or ():
                    try:
                        wx, wy, _, _ = radar_detection_to_world(
                            float(det["distance"]),
                            float(det["azimuth"]),
                            ego_state.x,
                            ego_state.y,
                            ego_state.heading,
                        )
                        dets_world.append(
                            {
                                "distance": round(float(det["distance"]), 3),
                                "azimuth": round(float(det["azimuth"]), 4),
                                "radial_speed": round(float(det["radial_speed"]), 3),
                                "received_power": round(float(det.get("received_power", -100.0)), 2),
                                "x_local": round(float(det.get("x", 0.0)), 3),
                                "y_local": round(float(det.get("y", 0.0)), 3),
                                "x_world": round(wx, 3),
                                "y_world": round(wy, 3),
                            }
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
                frame = build_shadow_frame(
                    sim_time_s=timestamp,
                    sim_step=cur_step,
                    ego_state=ego_state,
                    road_bounds=self.road_bounds,
                    radar_detections_world=dets_world,
                    sumo_ground_truth=sumo_metadata or (),
                    track_entries=viz_track_entries,
                    proposed_action=proposed_action,
                    action_results=action_results,
                    approved_action=approved_action,
                    intervention=bool(intervention),
                    status=status,
                    pipeline_counts={
                        "detections": int(num_detections),
                        "active_tracks": len(active_tracks),
                        "valid_traffic": len(traffic_states),
                        "predicted_tracks": predicted_tracks,
                        "immature_tracks": immature_tracks,
                        "invalid_tracks": invalid_tracks,
                        "rejected_tracks": rejected_tracks,
                    },
                    latency_ms={
                        "total": latency_ms,
                        "prediction": prediction_latency_ms,
                        "risk_and_planning": risk_and_planning_ms,
                    },
                )
                self.logger.log_frame(frame)

        return record


# ---------------------------------------------------------------------
# WEBOTS MAIN LOOP (BASELINE ACTUATORS UNTOUCHED; ROADWISE IN SHADOW MODE)
# ---------------------------------------------------------------------

def run_webots_controller():
    """Run the Webots vehicle driver with ROADWISE shadow-mode decision & logging."""
    global currentLane, overtakingSide, invalidPositionReported

    if Driver is None:
        raise RuntimeError("Webots 'vehicle.Driver' module is not available.")

    driver = Driver()

    for name in sensorsNames:
        device = driver.getDevice("distance sensor " + name)
        if device is None:
            raise RuntimeError("Missing Webots distance sensor: " + name)
        device.enable(TIME_STEP)
        sensors[name] = device

    gps = driver.getDevice("gps")
    if gps is None:
        raise RuntimeError("Webots GPS device not found.")
    gps.enable(TIME_STEP)

    receiver = driver.getDevice("roadwise_receiver")
    if receiver is None:
        raise RuntimeError("Webots receiver 'roadwise_receiver' not found.")
    receiver.enable(TIME_STEP)
    # Listen on all channels: ch 0 = radar detections, ch 1 = eval-only SUMO metadata.
    receiver.setChannel(-1)

    print("ROADWISE: Radar receiver initialized.", flush=True)
    print("ROADWISE PYTHON | Executable: " + sys.executable, flush=True)

    # Camera remains disabled.
    driver.getDevice("camera")

    ego_len, ego_wid = VEHICLE_CLASS_DIMENSIONS["ego"]
    ego_estimator = EgoStateEstimator(
        initial_heading=math.pi,
        extrinsics=DEFAULT_EXTRINSICS,
    )
    radar_tracker = WorldRadarTracker(
        extrinsics=DEFAULT_EXTRINSICS,
        gate_metres=TRACK_GATE_METRES,
        max_age_seconds=TRACK_MAX_AGE_SECONDS,
        history_length=TRACK_HISTORY_LENGTH,
        history_interval=TRACK_HISTORY_INTERVAL,
    )
    ml_bundle = load_roadwise_lstm()
    v3_fn = None
    if (
        CHECKPOINT_V3_PATH is not None
        and CHECKPOINT_V3_PATH.is_file()
        and load_v3_model is not None
        and predict_with_v3_model_batch is not None
    ):
        try:
            load_v3_model(CHECKPOINT_V3_PATH, use_cache=True)
            v3_fn = predict_with_v3_model_batch
            print(
                f"ROADWISE GRU_V3 READY | Device: {ML_DEVICE} | Checkpoint: {CHECKPOINT_V3_PATH.name}",
                flush=True,
            )
        except Exception as exc:
            print(f"ROADWISE GRU_V3 DISABLED | {exc}", flush=True)

    shadow_logger = ShadowModeLogger(flush_every=10)
    shadow_pipeline = ShadowModePipeline(
        ml_bundle=ml_bundle,
        logger=shadow_logger,
        max_track_age=TRACK_MAX_AGE_SECONDS,
        road_bounds=HIGHWAY_ROAD_BOUNDS,
        road_geometry=DEFAULT_HIGHWAY_GEOMETRY,
        v3_batch_predictor_fn=v3_fn,
    )

    simulation_time = 0.0
    radar_packet_counter = 0
    radar_invalid_packets = 0
    last_shadow_time = -SHADOW_INTERVAL_SECONDS
    last_shadow_print_time = -1.0
    latest_sumo_metadata = []

    try:
        while driver.step() != -1:
            simulation_time += TIME_STEP / 1000.0

            # 0. Estimate world-frame ego state (m, m/s, rad) from GPS + vehicle speed.
            gps_values = gps.getValues()
            ego_state = ego_estimator.update(
                gps_values=gps_values,
                timestamp=simulation_time,
                speed_kmh=driver.getCurrentSpeed(),
            )
            if ego_state is not None:
                ego_state = VehicleState(
                    vehicle_id=ego_state.vehicle_id,
                    x=ego_state.x,
                    y=ego_state.y,
                    vx=ego_state.vx,
                    vy=ego_state.vy,
                    heading=ego_state.heading,
                    length=ego_len,
                    width=ego_wid,
                    vehicle_class="ego",
                )

            # 1. Receive and decode queued radar packets (ch 0) & SUMO eval metadata (ch 1).
            latest_detections = []

            while receiver.getQueueLength() > 0:
                data = receiver.getBytes()
                if len(data) >= 8 and data[:4] in (
                    SUMO_METADATA_MAGIC,
                    SUMO_METADATA_MAGIC_V2,
                    SUMO_METADATA_MAGIC_V3,
                ):
                    meta = decode_sumo_metadata_packet(data)
                    if meta is not None:
                        latest_sumo_metadata = meta
                else:
                    detections = decode_radar_packet(data)
                    if detections is None:
                        radar_invalid_packets += 1
                        if radar_invalid_packets <= 5:
                            print(
                                "ROADWISE: Invalid radar packet size:",
                                len(data),
                                flush=True,
                            )
                    else:
                        radar_packet_counter += 1
                        latest_detections = detections

                receiver.nextPacket()

            # 2. Filter ego self-reflections (<= 1.5 m from front radar) and
            # update persistent world-frame tracks once per simulation frame.
            external_detections = [
                d
                for d in latest_detections
                if d["distance"] > MIN_EXTERNAL_RADAR_RANGE_METRES
            ]
            if ego_state is not None:
                active_tracks = radar_tracker.update(
                    external_detections,
                    ego_state,
                    simulation_time,
                )
                radar_tracker.attach_sumo_metadata(latest_sumo_metadata)
            else:
                active_tracks = []

            if radar_packet_counter == 1 or (
                radar_packet_counter > 0
                and radar_packet_counter % TRACK_PRINT_INTERVAL == 0
            ):
                ego_desc = (
                    f"EGO=({ego_state.x:.2f}, {ego_state.y:.2f}) m "
                    f"V=({ego_state.vx:.2f}, {ego_state.vy:.2f}) m/s "
                    f"hdg={math.degrees(ego_state.heading):.1f} deg"
                    if ego_state is not None
                    else "EGO=unavailable"
                )
                print(
                    f"ROADWISE TRACKING | Packets: {radar_packet_counter} | "
                    f"{ego_desc} | Current detections: {len(latest_detections)} | "
                    f"Active tracks: {len(active_tracks)}",
                    flush=True,
                )

                for track in active_tracks[:5]:
                    print(
                        f"  Track {track.track_id} | "
                        f"World XY=({track.x:.2f}, {track.y:.2f}) m | "
                        f"World V=({track.vx:.2f}, {track.vy:.2f}) m/s | "
                        f"Hits={track.hits}",
                        flush=True,
                    )

            # 3. Run complete ROADWISE shadow pipeline at 10 Hz (diagnostic/logging only).
            # Does NOT modify steering, speed, or braking commands.
            if simulation_time - last_shadow_time >= SHADOW_INTERVAL_SECONDS - 1e-9:
                last_shadow_time = simulation_time
                side_ev = SideSensorEvidence(
                    timestamp_s=simulation_time,
                    left_clear_m=float(sensors["left"].getValue()) if "left" in sensors else None,
                    right_clear_m=float(sensors["right"].getValue()) if "right" in sensors else None,
                    rear_left_clear_m=float(sensors["rear left"].getValue()) if "rear left" in sensors else None,
                    rear_right_clear_m=float(sensors["rear right"].getValue()) if "rear right" in sensors else None,
                )
                front_clr_now = float(sensors["front"].getValue()) if "front" in sensors else None
                shadow_record = shadow_pipeline.step(
                    timestamp=simulation_time,
                    ego_state=ego_state,
                    active_tracks=active_tracks,
                    num_detections=len(external_detections),
                    tracker=radar_tracker,
                    sumo_metadata=latest_sumo_metadata,
                    detections=external_detections,
                    side_sensor_evidence=side_ev,
                    front_clearance_m=front_clr_now,
                )
                if simulation_time - last_shadow_print_time >= 1.0:
                    last_shadow_print_time = simulation_time
                    print(
                        f"ROADWISE SHADOW | t={shadow_record['sim_time_s']}s | "
                        f"tracks={shadow_record['num_valid_traffic']} | "
                        f"prop={shadow_record['proposed_action']} | "
                        f"sup={shadow_record['approved_action']} | "
                        f"risk=({shadow_record['expected_risk']:.3f}/"
                        f"{shadow_record['worst_case_risk']:.3f}) | "
                        f"unc={shadow_record['mean_uncertainty']:.3f} | "
                        f"lat={shadow_record['latency_ms']:.2f}ms",
                        flush=True,
                    )

            # 4. Existing baseline lane/speed controller (UNTOUCHED).
            front_distance = sensors["front"].getValue()
            front_range = sensors["front"].getMaxValue()

            if front_range > 0:
                speed = maxSpeed * front_distance / front_range
            else:
                speed = 0.0

            # Emergency braking when another vehicle is changing lanes ahead.
            if (
                sensors["front right 0"].getValue() < 8.0
                or sensors["front left 0"].getValue() < 8.0
            ):
                speed = min(0.5 * maxSpeed, speed)

            # 4. Overtaking control.
            if overtakingSide is not None:
                if (
                    overtakingSide == "right"
                    and sensors["left"].getValue()
                    < 0.8 * sensors["left"].getMaxValue()
                ):
                    overtakingSide = None
                    currentLane = max(0, currentLane - 1)

                elif (
                    overtakingSide == "left"
                    and sensors["right"].getValue()
                    < 0.8 * sensors["right"].getMaxValue()
                ):
                    overtakingSide = None
                    currentLane = min(2, currentLane + 1)

                else:
                    speed2 = reduce_speed_if_vehicle_on_side(
                        speed,
                        overtakingSide,
                    )
                    if speed2 < speed:
                        speed = speed2

            # 5. Speed control.
            speed = get_filtered_speed(speed)
            driver.setCruisingSpeed(speed)

            speed_diff = driver.getCurrentSpeed() - speed
            if speed_diff > 0:
                braking_ratio = speed_diff / max(speed, 0.001)
                driver.setBrakeIntensity(min(braking_ratio, 1.0))
            else:
                driver.setBrakeIntensity(0.0)

            # 6. Decide whether to overtake.
            if (
                front_distance < 0.8 * front_range
                and overtakingSide is None
            ):
                if (
                    is_vehicle_on_side("left")
                    and (
                        not safeOvertake
                        or sensors["rear left"].getValue()
                        > 0.8 * sensors["rear left"].getMaxValue()
                    )
                    and sensors["left"].getValue()
                    > 0.8 * sensors["left"].getMaxValue()
                    and currentLane < 2
                ):
                    currentLane += 1
                    overtakingSide = "right"

                elif (
                    is_vehicle_on_side("right")
                    and (
                        not safeOvertake
                        or sensors["rear right"].getValue()
                        > 0.8 * sensors["rear right"].getMaxValue()
                    )
                    and sensors["right"].getValue()
                    > 0.8 * sensors["right"].getMaxValue()
                    and currentLane > 0
                ):
                    currentLane -= 1
                    overtakingSide = "left"

            # 7. GPS-based lane keeping.
            position = gps.getValues()[1]

            if math.isfinite(position):
                angle = max(
                    min(
                        apply_PID(
                            position,
                            lanePositions[currentLane],
                        ),
                        0.5,
                    ),
                    -0.5,
                )
                driver.setSteeringAngle(-angle)

                if abs(position - lanePositions[currentLane]) < 1.5:
                    overtakingSide = None

            elif not invalidPositionReported:
                sys.stderr.write(
                    "Invalid GPS position (%s), steering is not updated.\n"
                    % position
                )
                invalidPositionReported = True
    finally:
        shadow_logger.close()


if __name__ == "__main__":
    run_webots_controller()
