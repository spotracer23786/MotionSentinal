"""Unit tests for Phase 6 upgrades: tracking Re-ID, RWM3, vectorized OBB/risk, road geometry, GRU_v3, and calibration."""

import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate_p5_scenarios import compute_footprint_ttc
from perception.frames import (
    MAX_RADAR_TARGETS,
    SUMO_METADATA_MAGIC,
    SUMO_METADATA_MAGIC_V2,
    SUMO_METADATA_MAGIC_V3,
    decode_sumo_metadata_packet,
)
from perception.radar_tracker import WorldRadarTracker
from planning.risk_aware_planner import choose_action, evaluate_action
from prediction.multi_hypothesis import predict_multiple, predict_multiple_batch
from prediction.predictor_v3 import CHECKPOINT_V3_PATH, predict_with_v3_model_batch
from prediction.uncertainty_calibration import evaluate_2d_uncertainty_calibration
from safety.geometry import obb_distance, obb_distance_batch
from safety.integrated_risk import evaluate_traffic_risk, evaluate_traffic_risk_batch
from safety.road_geometry import DEFAULT_HIGHWAY_GEOMETRY, filter_traffic_by_carriageway
from safety.supervisor import safety_check
from simulation.webots.controllers.roadwise_controller.roadwise_controller import ShadowModePipeline
from training.model_v3 import RoadwiseGRU_v3
from vehicle.state import VehicleState


def test_rwm1_rwm2_rwm3_long_sumo_id_compatibility():
    # RWM3 supports long 25+ char IDs cleanly up to 31 ASCII chars
    long_id = "p5_blocker_trailer_unit_001"
    pkt3 = bytearray(8 + 52)
    struct.pack_into("<4sI", pkt3, 0, SUMO_METADATA_MAGIC_V3, 1)
    struct.pack_into("<ffffB3x32s", pkt3, 8, -210.5, 7.03, 14.0, 2.5, 5, long_id.encode("ascii"))
    recs3 = decode_sumo_metadata_packet(bytes(pkt3))
    assert recs3 is not None and len(recs3) == 1
    assert recs3[0]["sumo_id"] == long_id
    assert recs3[0]["vehicle_class"] == "trailer"

    # RWM2 legacy 16-byte ID remains backward compatible
    pkt2 = bytearray(8 + 36)
    struct.pack_into("<4sI", pkt2, 0, SUMO_METADATA_MAGIC_V2, 1)
    struct.pack_into("<ffffB3x16s", pkt2, 8, -180.0, 3.18, 2.8, 0.9, 2, b"p5_moto_cutin")
    recs2 = decode_sumo_metadata_packet(bytes(pkt2))
    assert recs2 is not None and recs2[0]["sumo_id"] == "p5_moto_cutin"

    # RWM1 legacy 20B format remains backward compatible
    pkt1 = bytearray(8 + 20)
    struct.pack_into("<4sI", pkt1, 0, SUMO_METADATA_MAGIC, 1)
    struct.pack_into("<ffffB3x", pkt1, 8, -150.0, 10.87, 10.0, 2.5, 3)
    recs1 = decode_sumo_metadata_packet(bytes(pkt1))
    assert recs1 is not None and recs1[0]["vehicle_class"] == "bus" and recs1[0]["sumo_id"] == ""


def test_tracker_lifecycle_spike_rejection_duplicate_suppression_and_dormant_reid():
    tracker = WorldRadarTracker(max_age_seconds=1.2, reid_max_age_seconds=3.5)
    ego = VehicleState("EGO", -120.0, 6.875, -20.0, 0.0, math.pi)

    # Initial detections over 15 steps at 10 Hz (hits >= 8 so eligible for dormant Re-ID)
    for k in range(15):
        t = (k + 1) * 0.1
        ego = VehicleState("EGO", -120.0 - 20.0 * t, 6.875, -20.0, 0.0, math.pi)
        # Target at 25m ahead moving at -18 m/s (radial_speed = +2 m/s relative to -20 ego)
        det_main = {"distance": 25.0 + 2.0 * t, "azimuth": 0.0, "radial_speed": 2.0, "received_power": -40.0}
        tracks = tracker.update([det_main], ego, t)
    assert len(tracks) == 1
    orig_id = tracks[0].track_id
    assert tracks[0].lifecycle_state == "confirmed"

    # Inject duplicate multi-bounce detection right beside target (within 1.0 m) -> suppressed
    t_dup = 1.6
    ego = VehicleState("EGO", -120.0 - 20.0 * t_dup, 6.875, -20.0, 0.0, math.pi)
    det_main = {"distance": 25.0 + 2.0 * t_dup, "azimuth": 0.0, "radial_speed": 2.0, "received_power": -40.0}
    det_dup = {"distance": 25.0 + 2.0 * t_dup + 0.9, "azimuth": 0.01, "radial_speed": 2.0, "received_power": -55.0}
    tracks = tracker.update([det_main, det_dup], ego, t_dup)
    assert len(tracks) == 1
    assert tracker.duplicates_suppressed >= 1

    # Simulate 2.2s occlusion (> max_age 1.2s, < reid 3.5s) -> expires to dormant, then reacquires same ID!
    for step in range(1, 23):
        t_miss = t_dup + step * 0.1
        ego = VehicleState("EGO", -120.0 - 20.0 * t_miss, 6.875, -20.0, 0.0, math.pi)
        tracks = tracker.update([], ego, t_miss)
    assert len(tracks) == 0

    t_reacq = t_dup + 2.3
    ego = VehicleState("EGO", -120.0 - 20.0 * t_reacq, 6.875, -20.0, 0.0, math.pi)
    det_re = {"distance": 25.0 + 2.0 * t_reacq, "azimuth": 0.0, "radial_speed": 2.0, "received_power": -40.0}
    tracks = tracker.update([det_re], ego, t_reacq)
    assert len(tracks) == 1
    assert tracks[0].track_id == orig_id
    assert tracker.reid_recoveries == 1
    # Stale pre-occlusion history must NOT be reused
    assert len(tracks[0].history) == 1


def test_vectorized_obb_distance_numerical_equivalence():
    rng = np.random.default_rng(123)
    n = 300
    x1 = rng.uniform(-50, 50, n)
    y1 = rng.uniform(-15, 15, n)
    h1 = rng.choice([0.0, math.pi, 0.35, -1.2], n)
    l1 = rng.uniform(2.5, 14.0, n)
    w1 = rng.uniform(0.9, 2.5, n)

    x2 = x1 + rng.uniform(-12, 12, n)
    y2 = y1 + rng.uniform(-10, 10, n)
    h2 = rng.choice([0.0, math.pi, 0.35, 0.8, -0.5], n)
    l2 = rng.uniform(2.5, 14.0, n)
    w2 = rng.uniform(0.9, 2.5, n)

    vec = obb_distance_batch(x1, y1, h1, l1, w1, x2, y2, h2, l2, w2)
    scalar = np.array(
        [obb_distance(x1[i], y1[i], h1[i], l1[i], w1[i], x2[i], y2[i], h2[i], l2[i], w2[i]) for i in range(n)],
        dtype=np.float64,
    )
    assert np.allclose(vec, scalar, atol=1e-11, rtol=1e-11)


def test_vectorized_multi_hyp_planner_and_risk_equivalence():
    ego = VehicleState("EGO", -120.0, 6.875, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
    traffic = [
        VehicleState("T1", -150.0, 6.9, -15.0, 0.1, math.pi, 4.8, 1.9, "car"),
        VehicleState("T2", -165.0, 3.2, -18.0, 0.0, math.pi, 10.0, 2.5, "bus"),
    ]
    pos_b, vel_b, probs_b = predict_multiple_batch(traffic, horizon=15, dt=0.2)
    for vi, veh in enumerate(traffic):
        hyps = predict_multiple(veh, horizon=15, dt=0.2)
        for hi, h in enumerate(hyps):
            assert math.isclose(h.probability, probs_b[hi])
            assert np.allclose(pos_b[vi, hi], np.asarray(h.positions), atol=1e-11)
            assert np.allclose(vel_b[vi, hi], np.asarray(h.velocities), atol=1e-11)

    batch_r = evaluate_traffic_risk_batch(
        traffic, ego.x, ego.y, ego_vx=ego.vx, ego_vy=ego.vy, ego_heading=ego.heading,
        ego_length=ego.length, ego_width=ego.width, coasting_uncertainties=[0.2, 0.0],
    )
    for vi, veh in enumerate(traffic):
        sc = evaluate_traffic_risk(
            veh, ego.x, ego.y, ego_vx=ego.vx, ego_vy=ego.vy, ego_heading=ego.heading,
            ego_length=ego.length, ego_width=ego.width, coasting_uncertainty=[0.2, 0.0][vi],
        )
        assert math.isclose(batch_r[vi]["risk"]["expected_risk"], sc["risk"]["expected_risk"], abs_tol=1e-10)
        assert math.isclose(batch_r[vi]["risk"]["minimum_distance"], sc["risk"]["minimum_distance"], abs_tol=1e-10)


def test_road_geometry_filters_opposing_highway_traffic_safely():
    ego = VehicleState("EGO", -200.0, 6.875, -22.0, 0.0, math.pi, 4.93, 1.86, "ego")
    opp_car = VehicleState("OPP", -235.0, -3.18, 25.0, 0.0, 0.0, 4.8, 1.9, "car")
    same_lead = VehicleState("SAME", -222.0, 7.03, -8.0, 0.0, math.pi, 4.8, 1.9, "car")
    barrier_breach = VehicleState("BREACH", -230.0, -3.18, 15.0, 4.5, 0.3, 4.8, 1.9, "car")

    # Normal opposing traffic is excluded on divided carriageway
    rel, opp, _ = filter_traffic_by_carriageway(ego, [opp_car], DEFAULT_HIGHWAY_GEOMETRY)
    assert len(rel) == 0 and len(opp) == 1

    # Planner sees zero false collision risk from opposing carriageway traffic alone
    act, res = choose_action(ego, [opp_car], road_geometry=DEFAULT_HIGHWAY_GEOMETRY)
    assert res["accelerate"]["expected_risk"] == 0.0
    assert act == "accelerate"
    assert safety_check(ego, [opp_car], "accelerate", road_geometry=DEFAULT_HIGHWAY_GEOMETRY) == "accelerate"

    # Lead slow vehicle on same carriageway still triggers brake/lane-change risk
    act2, res2 = choose_action(ego, [opp_car, same_lead], road_geometry=DEFAULT_HIGHWAY_GEOMETRY)
    assert res2["maintain"]["expected_risk"] > 0.0 or res2["accelerate"]["expected_risk"] > 0.0

    # Barrier-crossing vehicle from opposite side is NOT filtered
    rel_b, opp_b, _ = filter_traffic_by_carriageway(ego, [barrier_breach], DEFAULT_HIGHWAY_GEOMETRY)
    assert len(rel_b) == 1 and len(opp_b) == 0

    # If ego itself crosses to y < 0 (undivided/crossed state), opp_car is evaluated normally!
    ego_crossed = VehicleState("EGO", -200.0, -3.18, -20.0, 0.0, math.pi, 4.93, 1.86, "ego")
    rel_c, opp_c, _ = filter_traffic_by_carriageway(ego_crossed, [opp_car], DEFAULT_HIGHWAY_GEOMETRY)
    assert len(rel_c) == 1 and len(opp_c) == 0


def test_v3_model_dataset_disjointness_and_uncertainty_calibration():
    hw_path = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3.npz"
    assert hw_path.is_file()
    hw = np.load(hw_path)
    used_seeds = set(int(s) for s in hw["episode_seeds"])
    assert used_seeds.isdisjoint(set(range(42, 49)))
    assert len(set(hw["train_indices"]).intersection(set(hw["test_indices"]))) == 0

    m = RoadwiseGRU_v3()
    bx = torch.zeros((4, 50, 4), dtype=torch.float32)
    bv = torch.tensor([[-20.0, 0.0]] * 4, dtype=torch.float32)
    mu, lv = m(bx, bv)
    assert mu.shape == (4, 30, 2) and lv.shape == (4, 30, 2)
    assert torch.isfinite(mu).all() and torch.isfinite(lv).all()

    if CHECKPOINT_V3_PATH.is_file():
        h = np.zeros((50, 4), dtype=np.float32)
        h[:, 2] = -20.0
        out = predict_with_v3_model_batch([h, None])
        assert out[0] is not None and out[1] is None
        assert out[0]["sigma"].shape == (30, 2)

    # Synthetic calibrated bivariate Gaussian check -> empirical PICP ~ nominal levels
    rng = np.random.default_rng(7)
    sig = np.full((1000, 10, 2), 1.5, dtype=np.float64)
    tgt = rng.normal(0.0, 1.5, size=(1000, 10, 2))
    cal = evaluate_2d_uncertainty_calibration(np.zeros_like(tgt), sig, tgt)
    assert abs(cal["picp"]["90%"]["empirical_coverage"] - 0.90) < 0.03
    assert cal["ece"] < 0.03


def test_shadow_pipeline_p6_with_geometry_and_v3():
    ego = VehicleState("EGO", -200.0, 6.875, -22.0, 0.0, math.pi, 4.93, 1.86, "ego")
    opp = VehicleState("OPP", -240.0, -3.18, 25.0, 0.0, 0.0, 4.8, 1.9, "car")
    opp_track = SimpleNamespace(
        track_id=1,
        last_seen=1.0,
        coasting=False,
        hits=5,
        to_vehicle_state=lambda: opp,
    )
    pipe = ShadowModePipeline(
        road_bounds=(1.25, 12.5),
        road_geometry=DEFAULT_HIGHWAY_GEOMETRY,
    )
    rec = pipe.step(1.0, ego, [opp_track], num_detections=1)
    assert rec["opposing_filtered_tracks"] == 1
    assert rec["expected_risk"] == 0.0
    assert rec["proposed_action"] == "accelerate"
