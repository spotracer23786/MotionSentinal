"""Runtime benchmark comparing P5 sequential scalar vs P6 vectorized pipeline latency (1..64 tracks)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from perception.radar_tracker import WorldRadarTracker
from planning.risk_aware_planner import ACTIONS, choose_action
from prediction.adaptive_inference import (
    DEVICE,
    load_adaptive_model,
    predict_with_adaptive_model_batch,
)
from prediction.predictor_v3 import load_v3_model, predict_with_v3_model_batch
from safety.geometry import obb_distance, obb_distance_batch
from safety.integrated_risk import evaluate_traffic_risk_batch
from safety.road_geometry import DEFAULT_HIGHWAY_GEOMETRY
from safety.supervisor import safety_check
from simulation.webots.controllers.roadwise_controller.roadwise_controller import (
    ShadowModeLogger,
    ShadowModePipeline,
)
from vehicle.state import VehicleState

OUT_JSON = PROJECT_ROOT / "experiments" / "p6_runtime_benchmark.json"


def _stats_ms(samples_s: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_s, dtype=np.float64) * 1000.0
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def _build_tracks(n: int):
    tracker = WorldRadarTracker()
    dets = [
        {
            "distance": 12.0 + i * 1.4,
            "azimuth": 0.015 * ((i % 5) - 2),
            "radial_speed": 0.5 - 0.1 * (i % 5),
            "received_power": -48.0,
        }
        for i in range(n)
    ]
    ego = VehicleState("EGO", -120.0, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
    tracks = []
    for k in range(52):
        t = (k + 1) * 0.1
        ego = VehicleState("EGO", -120.0 - 20.0 * t, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
        tracks = tracker.update(dets, ego, t)
    return tracker, tracks[:n], ego, dets[:n], 5.2


def run_p6_benchmark(track_counts=(1, 5, 10, 20, 32, 64), iterations: int = 30) -> dict:
    ml_v2 = load_adaptive_model(use_cache=True)
    load_v3_model(use_cache=True)
    dummy = np.zeros((50, 4), dtype=np.float32)
    dummy[:, 2] = -20.0
    predict_with_adaptive_model_batch([dummy, dummy])
    predict_with_v3_model_batch([dummy, dummy])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    benchmarks = []
    for n in track_counts:
        tracker, tracks, ego, dets, last_t = _build_tracks(n)
        tvs = [t.to_vehicle_state() for t in tracks]
        hists = [t.make_lstm_history() for t in tracks]
        hists = [h if h is not None else dummy for h in hists]

        # 1. Prediction latency (v2 + v3)
        pred_t = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            predict_with_adaptive_model_batch(hists)
            predict_with_v3_model_batch(hists)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            pred_t.append(time.perf_counter() - t0)

        # 2. Vectorized vs scalar OBB geometry (matching choose_action workload: 5*n*5*15 calls)
        ex = np.linspace(ego.x, ego.x - 60.0, 5 * n * 5 * 15)
        ey = np.full_like(ex, ego.y)
        tx = ex - 8.0
        ty = ey + 1.5
        geom_vec_t = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = obb_distance_batch(ex, ey, math.pi, 4.93, 1.86, tx, ty, math.pi + 0.1, 4.8, 1.9)
            geom_vec_t.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        sample_k = min(2500, len(ex))
        for j in range(sample_k):
            obb_distance(ex[j], ey[j], math.pi, 4.93, 1.86, tx[j], ty[j], math.pi + 0.1, 4.8, 1.9)
        scalar_est_ms = (time.perf_counter() - t0) * 1000.0 * (len(ex) / sample_k)

        # 3. Planner + Supervisor + Risk eval (scalar vs vectorized risk)
        plan_t, risk_t = [], []
        for _ in range(iterations):
            t0 = time.perf_counter()
            prop, _ = choose_action(ego, tvs, road_geometry=DEFAULT_HIGHWAY_GEOMETRY)
            safety_check(ego, tvs, prop, road_geometry=DEFAULT_HIGHWAY_GEOMETRY)
            plan_t.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            evaluate_traffic_risk_batch(
                tvs, ego.x, ego.y, ego_vx=ego.vx, ego_vy=ego.vy,
                ego_heading=ego.heading, ego_length=ego.length, ego_width=ego.width,
                road_geometry=DEFAULT_HIGHWAY_GEOMETRY,
            )
            risk_t.append(time.perf_counter() - t1)

        pipe_t = []
        last_rec = {}
        with tempfile.TemporaryDirectory() as td:
            logger = ShadowModeLogger(log_dir=Path(td), flush_every=10, enable_frame_log=True)
            pipe = ShadowModePipeline(
                ml_bundle=(*ml_v2, DEVICE),
                logger=logger,
                road_bounds=(1.25, 12.5),
                road_geometry=DEFAULT_HIGHWAY_GEOMETRY,
                v3_batch_predictor_fn=predict_with_v3_model_batch,
                max_tracks_to_predict=max(32, n),
            )
            try:
                for idx in range(iterations):
                    sim_t = last_t + (idx + 1) * 0.1
                    cur_ego = VehicleState("EGO", -120.0 - 20.0 * sim_t, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
                    t0 = time.perf_counter()
                    cur_tracks = tracker.update(dets, cur_ego, sim_t)
                    last_rec = pipe.step(sim_t, cur_ego, cur_tracks, num_detections=n, tracker=tracker, detections=dets)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    pipe_t.append(time.perf_counter() - t0)
            finally:
                logger.close()

        benchmarks.append(
            {
                "tracks": n,
                "active_tracks_in_pipe": int(last_rec.get("active_tracks", 0)),
                "predicted_tracks_in_pipe": int(last_rec.get("predicted_tracks", 0)),
                "prediction_v2_v3": _stats_ms(pred_t),
                "geometry_vectorized": _stats_ms(geom_vec_t),
                "geometry_scalar_equiv_est_ms": round(scalar_est_ms, 3),
                "planner_and_supervisor": _stats_ms(plan_t),
                "risk_eval_batch": _stats_ms(risk_t),
                "pipeline_total": _stats_ms(pipe_t),
            }
        )

    out = {"device": str(DEVICE), "iterations": iterations, "benchmarks": benchmarks}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_p6_benchmark()
