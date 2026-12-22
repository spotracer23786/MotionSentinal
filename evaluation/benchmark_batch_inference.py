"""Benchmark ROADWISE batched GPU inference and full ShadowModePipeline latency.

Evaluates 1, 5, 10, 20, and 32 mature tracks and reports:
- Mean, median, and p95 batched inference latency
- Sequential baseline comparison
- CUDA memory allocated / peak consumption
- Process CPU utilization
- End-to-end ShadowModePipeline latency (including logging and viz frame schema)
"""

import argparse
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
from prediction.adaptive_inference import (
    DEVICE,
    load_adaptive_model,
    predict_with_adaptive_model,
    predict_with_adaptive_model_batch,
)
from simulation.webots.controllers.roadwise_controller.roadwise_controller import (
    ShadowModeLogger,
    ShadowModePipeline,
)
from vehicle.state import VehicleState


def _build_mature_scenario(num_tracks: int):
    tracker = WorldRadarTracker()
    dets = [
        {
            "distance": 15.0 + i * 2.5,
            "azimuth": 0.03 * ((i % 7) - 3),
            "radial_speed": 0.5 - 0.1 * (i % 5),
            "received_power": -48.0,
        }
        for i in range(num_tracks)
    ]
    ego = VehicleState("EGO", -120.0, 6.875, -18.0, 0.0, math.pi, 4.93, 1.86, "ego")
    for k in range(52):
        t = (k + 1) * 0.1
        ego = VehicleState("EGO", -120.0 - 18.0 * t, 6.875, -18.0, 0.0, math.pi, 4.93, 1.86, "ego")
        tracks = tracker.update(dets, ego, t)
    histories = [tr.make_lstm_history() for tr in tracks]
    return tracker, tracks, ego, dets, histories


def _stats_ms(samples_s: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_s, dtype=np.float64) * 1000.0
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def run_benchmark(track_counts=(1, 5, 10, 20, 32), iterations: int = 30) -> dict:
    load_adaptive_model(use_cache=True)
    # Warm up CUDA allocator and kernels before timing.
    dummy = np.zeros((50, 4), dtype=np.float32)
    dummy[:, 2] = -18.0
    predict_with_adaptive_model_batch([dummy, dummy])
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    results = []
    for n in track_counts:
        tracker, tracks, ego, dets, histories = _build_mature_scenario(n)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        batch_times: list[float] = []
        seq_times: list[float] = []
        pipe_times: list[float] = []

        cpu_t0 = time.process_time()
        wall_t0 = time.perf_counter()
        for _ in range(iterations):
            t0 = time.perf_counter()
            out = predict_with_adaptive_model_batch(histories)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            batch_times.append(time.perf_counter() - t0)
            assert len(out) == n and all(x is not None for x in out)
        batch_cpu_pct = 100.0 * (time.process_time() - cpu_t0) / max(1e-9, time.perf_counter() - wall_t0)

        for _ in range(min(10, iterations)):
            t0 = time.perf_counter()
            for h in histories:
                predict_with_adaptive_model(h)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            seq_times.append(time.perf_counter() - t0)

        peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 3)
            if torch.cuda.is_available()
            else 0.0
        )
        peak_res_mb = (
            round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 3)
            if torch.cuda.is_available()
            else 0.0
        )

        with tempfile.TemporaryDirectory() as td:
            logger = ShadowModeLogger(log_dir=Path(td), flush_every=10)
            pipeline = ShadowModePipeline(
                ml_bundle=load_adaptive_model(use_cache=True),
                logger=logger,
                road_bounds=(1.25, 12.5),
            )
            t_sim = 5.3
            cpu_p0 = time.process_time()
            wall_p0 = time.perf_counter()
            for _ in range(iterations):
                t_sim += 0.1
                ego_step = VehicleState("EGO", ego.x - 1.8, 6.875, -18.0, 0.0, math.pi, 4.93, 1.86, "ego")
                cur_tracks = tracker.update(dets, ego_step, t_sim)
                t0 = time.perf_counter()
                rec = pipeline.step(
                    timestamp=t_sim,
                    ego_state=ego_step,
                    active_tracks=cur_tracks,
                    num_detections=n,
                    tracker=tracker,
                    detections=dets,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                pipe_times.append(time.perf_counter() - t0)
                ego = ego_step
            pipe_cpu_pct = 100.0 * (time.process_time() - cpu_p0) / max(1e-9, time.perf_counter() - wall_p0)
            logger.close()

        row = {
            "tracks": n,
            "batch_inference": _stats_ms(batch_times),
            "sequential_inference": _stats_ms(seq_times),
            "pipeline_total": _stats_ms(pipe_times),
            "predicted_tracks": rec["predicted_tracks"],
            "cuda_peak_allocated_mb": peak_alloc_mb,
            "cuda_peak_reserved_mb": peak_res_mb,
            "batch_process_cpu_pct": round(batch_cpu_pct, 1),
            "pipeline_process_cpu_pct": round(pipe_cpu_pct, 1),
        }
        results.append(row)

    return {"device": str(DEVICE), "iterations": iterations, "benchmarks": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark ROADWISE batched GPU inference.")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run_benchmark(iterations=args.iterations)
    print(f"\nROADWISE P4.3 BATCH BENCHMARK (device={report['device']}, iters={report['iterations']})")
    print("Tracks | Batch Mean/P50/P95 (ms) | Seq Mean (ms) | Pipeline Mean/P50/P95 (ms) | CUDA Peak MB | Pipe CPU%")
    for row in report["benchmarks"]:
        b = row["batch_inference"]
        s = row["sequential_inference"]
        p = row["pipeline_total"]
        print(
            f"{row['tracks']:6d} | "
            f"{b['mean_ms']:6.2f} / {b['median_ms']:6.2f} / {b['p95_ms']:6.2f}    | "
            f"{s['mean_ms']:13.2f} | "
            f"{p['mean_ms']:6.2f} / {p['median_ms']:6.2f} / {p['p95_ms']:6.2f}       | "
            f"{row['cuda_peak_allocated_mb']:12.3f} | "
            f"{row['pipeline_process_cpu_pct']:8.1f}%"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
