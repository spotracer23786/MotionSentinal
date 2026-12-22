"""Controlled 13-stage latency profiler across 1, 5, 10, 20, 32, and 64 fresh mature tracks (P6.6.2)."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from perception.frames import MAX_RADAR_TARGETS, RADAR_PACKET_SIZE, decode_radar_packet
from perception.radar_tracker import WorldRadarTracker
from planning.risk_aware_planner import choose_action
from prediction.adaptive_inference import (
    DEVICE,
    load_adaptive_model,
    predict_with_adaptive_model_batch,
)
from prediction.adaptive_predictor import predict_constant_velocity
from prediction.multi_hypothesis import predict_multiple_batch
from prediction.predictor_v3 import load_v3_model, predict_with_v3_model_batch
from safety.geometry import obb_distance_batch
from safety.integrated_risk import evaluate_traffic_risk_batch
from safety.road_geometry import DEFAULT_HIGHWAY_GEOMETRY
from safety.supervisor import safety_check
from simulation.webots.controllers.roadwise_controller.roadwise_controller import (
    ShadowModeLogger,
    ShadowModePipeline,
    make_lstm_history,
)
from vehicle.state import VehicleState

OUT_JSON = PROJECT_ROOT / "experiments" / "p66_stage_profile.json"


def _stats(samples_s: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_s, dtype=np.float64) * 1000.0
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def _make_packet(dets: list[dict]) -> bytes:
    buf = bytearray(RADAR_PACKET_SIZE)
    struct.pack_into("<I", buf, 0, min(MAX_RADAR_TARGETS, len(dets)))
    for i, d in enumerate(dets[:MAX_RADAR_TARGETS]):
        struct.pack_into(
            "<ffff", buf, 4 + i * 16,
            float(d["distance"]), float(d["azimuth"]),
            float(d["radial_speed"]), float(d["received_power"]),
        )
    return bytes(buf)


def _build_fresh_scenario(n: int):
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
    for k in range(52):
        t = (k + 1) * 0.1
        ego = VehicleState("EGO", -120.0 - 20.0 * t, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
        tracks = tracker.update(dets, ego, t)
    return tracker, tracks[:n], ego, dets[:n], _make_packet(dets), 5.2


def profile_stages(track_counts=(1, 5, 10, 20, 32, 64), iterations: int = 30) -> dict:
    ml_v2 = load_adaptive_model(use_cache=True)
    load_v3_model(use_cache=True)
    dummy = np.zeros((50, 4), dtype=np.float32)
    dummy[:, 2] = -20.0
    predict_with_adaptive_model_batch([dummy, dummy])
    predict_with_v3_model_batch([dummy, dummy])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    rows = []
    for n in track_counts:
        tracker, tracks, ego, dets, pkt, last_t = _build_fresh_scenario(n)
        tvs = [t.to_vehicle_state() for t in tracks]
        hists = [h if h is not None else dummy for h in (t.make_lstm_history() for t in tracks)]

        t_dec, t_assoc, t_hist, t_cv, t_v2, t_v3 = [], [], [], [], [], []
        t_obb, t_mhyp, t_risk, t_plan, t_sup, t_log, t_pipe = [], [], [], [], [], [], []

        ex = np.linspace(ego.x, ego.x - 60.0, 5 * n * 5 * 15)
        ey = np.full_like(ex, ego.y)
        tx = ex - 8.0
        ty = ey + 1.5

        with tempfile.TemporaryDirectory() as td:
            logger = ShadowModeLogger(log_dir=Path(td), flush_every=1, enable_frame_log=True)
            pipe = ShadowModePipeline(
                ml_bundle=(*ml_v2, DEVICE),
                logger=logger,
                road_bounds=(1.25, 12.5),
                road_geometry=DEFAULT_HIGHWAY_GEOMETRY,
                v3_batch_predictor_fn=predict_with_v3_model_batch,
                max_tracks_to_predict=max(32, n),
            )
            try:
                for it in range(iterations):
                    sim_t = last_t + (it + 1) * 0.1
                    cur_ego = VehicleState("EGO", -120.0 - 20.0 * sim_t, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")

                    s0 = time.perf_counter()
                    _ = decode_radar_packet(pkt)
                    t_dec.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    cur_tracks = tracker.update(dets, cur_ego, sim_t)
                    t_assoc.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    cur_hists = [h if h is not None else dummy for h in (make_lstm_history(tr) for tr in cur_tracks[:n])]
                    t_hist.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    for h in cur_hists:
                        predict_constant_velocity(h, horizon=30, dt=0.1)
                    t_cv.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    predict_with_adaptive_model_batch(cur_hists)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_v2.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    predict_with_v3_model_batch(cur_hists)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_v3.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    _ = obb_distance_batch(ex, ey, math.pi, 4.93, 1.86, tx, ty, math.pi, 4.8, 1.9)
                    t_obb.append(time.perf_counter() - s0)

                    cur_tvs = [tr.to_vehicle_state() for tr in cur_tracks[:n]]
                    s0 = time.perf_counter()
                    _ = predict_multiple_batch(cur_tvs, dt=0.2, horizon=15)
                    t_mhyp.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    evaluate_traffic_risk_batch(
                        cur_tvs, cur_ego.x, cur_ego.y, ego_vx=cur_ego.vx, ego_vy=cur_ego.vy,
                        ego_heading=cur_ego.heading, ego_length=cur_ego.length, ego_width=cur_ego.width,
                        road_geometry=DEFAULT_HIGHWAY_GEOMETRY,
                    )
                    t_risk.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    prop, _ = choose_action(cur_ego, cur_tvs, road_bounds=(1.25, 12.5), road_geometry=DEFAULT_HIGHWAY_GEOMETRY)
                    t_plan.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    safety_check(cur_ego, cur_tvs, prop, road_bounds=(1.25, 12.5), road_geometry=DEFAULT_HIGHWAY_GEOMETRY)
                    t_sup.append(time.perf_counter() - s0)

                    s0 = time.perf_counter()
                    rec = pipe.step(sim_t, cur_ego, cur_tracks, num_detections=n, tracker=tracker, detections=dets)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    tot = time.perf_counter() - s0
                    t_pipe.append(tot)
                    t_log.append(max(0.0, tot - (rec["prediction_latency_ms"] + rec["risk_eval_latency_ms"]) / 1000.0))
            finally:
                logger.close()
        gc.collect()

        rows.append({
            "tracks": n,
            "radar_decode": _stats(t_dec),
            "track_association": _stats(t_assoc),
            "history_extraction": _stats(t_hist),
            "cv_prediction": _stats(t_cv),
            "lstm_v2_inference": _stats(t_v2),
            "gru_v3_inference": _stats(t_v3),
            "obb_geometry_batch": _stats(t_obb),
            "multi_hypothesis_batch": _stats(t_mhyp),
            "risk_evaluation": _stats(t_risk),
            "planner": _stats(t_plan),
            "supervisor": _stats(t_sup),
            "logging_and_misc": _stats(t_log),
            "complete_pipeline": _stats(t_pipe),
        })

    out = {"device": str(DEVICE), "iterations": iterations, "stages": rows}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in rows:
        print(
            f"N={r['tracks']:2d} | dec={r['radar_decode']['mean_ms']:4.2f} "
            f"trk={r['track_association']['mean_ms']:5.2f} hist={r['history_extraction']['mean_ms']:4.2f} "
            f"cv={r['cv_prediction']['mean_ms']:4.2f} v2={r['lstm_v2_inference']['mean_ms']:5.2f} "
            f"v3={r['gru_v3_inference']['mean_ms']:5.2f} obb={r['obb_geometry_batch']['mean_ms']:5.2f} "
            f"mh={r['multi_hypothesis_batch']['mean_ms']:4.2f} risk={r['risk_evaluation']['mean_ms']:5.2f} "
            f"plan={r['planner']['mean_ms']:5.2f} sup={r['supervisor']['mean_ms']:5.2f} "
            f"log={r['logging_and_misc']['mean_ms']:5.2f} | PIPE mean={r['complete_pipeline']['mean_ms']:6.2f} "
            f"p95={r['complete_pipeline']['p95_ms']:6.2f} max={r['complete_pipeline']['max_ms']:6.2f}"
        )
    return out


if __name__ == "__main__":
    profile_stages()
