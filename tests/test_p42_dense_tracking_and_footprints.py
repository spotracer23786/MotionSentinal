
import math
from pathlib import Path
import struct

import numpy as np
import pytest

from perception.eval_attribution import SumoTrackEvaluator
from perception.frames import (
    DEFAULT_EXTRINSICS,
    SUMO_METADATA_MAGIC,
    SUMO_METADATA_MAGIC_V2,
    decode_sumo_metadata_packet,
)
from perception.radar_tracker import TRACK_MAX_AGE_SECONDS, WorldRadarTracker
from planning.risk_aware_planner import ACTIONS, choose_action, evaluate_action
from safety.geometry import (
    VEHICLE_CLASS_DIMENSIONS,
    footprint_within_road_bounds,
    obb_clearance,
)
from safety.integrated_risk import evaluate_traffic_risk
from safety.supervisor import safety_check
from simulation.webots.worlds.scenarios.generate_scenarios import (
    EgoSpawnExclusion,
    validate_sumo_routes,
    validate_world_sumo_spawns,
)
from vehicle.state import VehicleState


def _make_detection(ego: VehicleState, tx: float, ty: float, tvx: float, tvy: float):
    radar_wx = ego.x + DEFAULT_EXTRINSICS.radar_offset_x * math.cos(ego.heading)
    radar_wy = ego.y + DEFAULT_EXTRINSICS.radar_offset_x * math.sin(ego.heading)
    dx = tx - radar_wx
    dy = ty - radar_wy
    dist = math.hypot(dx, dy)
    # World vector in body frame (+X fwd, +Y left)
    c, s = math.cos(ego.heading), math.sin(ego.heading)
    bx = dx * c + dy * s
    by = -dx * s + dy * c
    # Webots azimuth is positive to the right (-Y_body)
    azimuth = math.atan2(-by, bx)
    ux, uy = dx / dist, dy / dist
    v_rad = (tvx - ego.vx) * ux + (tvy - ego.vy) * uy
    return {
        "distance": dist,
        "azimuth": azimuth,
        "radial_speed": v_rad,
        "received_power": -40.0,
    }


def test_vehicle_state_backward_compatibility():
    v_pos = VehicleState("V1", 10.0, 2.0, -15.0, 0.0)
    assert v_pos.heading == 0.0
    assert v_pos.length == 4.8
    assert v_pos.width == 1.9
    assert v_pos.vehicle_class == "unknown"

    v_kw = VehicleState("V2", 0.0, 0.0, -20.0, 0.0, heading=math.pi)
    assert math.isclose(v_kw.heading, math.pi)
    assert v_kw.length == 4.8


def test_closely_spaced_vehicles_and_motorcycle_beside_car_id_stability():
    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, heading=math.pi)

    # Car in lane 0 (y=10.6) at -15 m/s and faster motorcycle splitting at y=8.5 at -26 m/s.
    car_x, car_y, car_vx = -130.0, 10.6, -15.0
    moto_x, moto_y, moto_vx = -130.5, 8.5, -26.0

    initial_ids = None
    for step in range(80):  # 0.8 s at 100 Hz; motorcycle overtakes car closely
        t = (step + 1) * 0.01
        ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
        car_x += car_vx * 0.01
        moto_x += moto_vx * 0.01

        dets = [
            _make_detection(ego, car_x, car_y, car_vx, 0.0),
            _make_detection(ego, moto_x, moto_y, moto_vx, 0.0),
        ]
        tracks = tracker.update(dets, ego, t)
        assert len(tracks) == 2
        ids = {tr.track_id for tr in tracks}
        if initial_ids is None:
            initial_ids = ids
        else:
            # Zero track ID switches or splits even as motorcycle crosses car X
            assert ids == initial_ids

    by_speed = sorted(tracks, key=lambda tr: abs(tr.vx))
    assert math.isclose(by_speed[0].vx, -15.0, abs_tol=1.5)
    assert math.isclose(by_speed[1].vx, -26.0, abs_tol=1.5)
    assert tracker.tracks_created == 2


def test_crossing_vehicles_maintain_separate_ids_via_radial_velocity():
    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, heading=math.pi)

    # Vehicle A moving -X at -20 m/s, Vehicle B oncoming +X at +20 m/s in adjacent lane.
    ax, ay, avx = -140.0, 6.875, -20.0
    bx, by, bvx = -156.0, 4.5, +20.0

    initial_ids = None
    for step in range(45):  # Cross each other in X around step 40
        t = (step + 1) * 0.01
        ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
        ax += avx * 0.01
        bx += bvx * 0.01
        dets = [
            _make_detection(ego, ax, ay, avx, 0.0),
            _make_detection(ego, bx, by, bvx, 0.0),
        ]
        tracks = tracker.update(dets, ego, t)
        assert len(tracks) == 2
        if initial_ids is None:
            initial_ids = {tr.track_id for tr in tracks}
        else:
            assert {tr.track_id for tr in tracks} == initial_ids


def test_temporary_occlusion_coasting_and_safe_history_reset_on_reacquisition():
    tracker = WorldRadarTracker(max_age_seconds=TRACK_MAX_AGE_SECONDS)
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, heading=math.pi)
    tx, ty, tvx = -135.0, 6.875, -18.0

    # Build a mature track over 5.1 s (> 50 10-Hz samples)
    for step in range(510):
        t = (step + 1) * 0.01
        ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
        tx += tvx * 0.01
        tracks = tracker.update([_make_detection(ego, tx, ty, tvx, 0.0)], ego, t)

    assert len(tracks) == 1
    tr = tracks[0]
    tid = tr.track_id
    assert tr.hits == 510
    assert tr.coasting is False
    assert tr.make_lstm_history() is not None
    unc_before = tr.position_uncertainty
    conf_before = tr.confidence

    # Occlude for 0.70 s (< 1.2 s max_age, > 0.35 s history_reset_gap)
    for step in range(510, 580):
        t = (step + 1) * 0.01
        ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
        tx += tvx * 0.01
        tracks = tracker.update([], ego, t)
        assert len(tracks) == 1
        assert tracks[0].track_id == tid
        assert tracks[0].coasting is True

    assert tr.position_uncertainty > unc_before
    assert tr.confidence < conf_before

    # Coasting uncertainty propagates into integrated risk assessment
    risk_coasting = evaluate_traffic_risk(
        tr.to_vehicle_state(),
        ego_x=ego.x,
        ego_y=ego.y,
        ego_vx=ego.vx,
        ego_vy=ego.vy,
        ego_heading=ego.heading,
        coasting_uncertainty=tr.position_uncertainty,
    )
    risk_nominal = evaluate_traffic_risk(
        tr.to_vehicle_state(),
        ego_x=ego.x,
        ego_y=ego.y,
        ego_vx=ego.vx,
        ego_vy=ego.vy,
        ego_heading=ego.heading,
        coasting_uncertainty=0.0,
    )
    assert risk_coasting["uncertainty"]["mean_uncertainty"] > risk_nominal["uncertainty"]["mean_uncertainty"]

    # Reacquire after 0.70 s gap: same track ID retained, history safely reset
    t_reacq = 581 * 0.01
    ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
    tx += tvx * 0.01
    tracks = tracker.update([_make_detection(ego, tx, ty, tvx, 0.0)], ego, t_reacq)
    assert len(tracks) == 1
    assert tracks[0].track_id == tid
    assert tracks[0].coasting is False
    assert tracks[0].reacquired_count == 1
    assert tracks[0].make_lstm_history() is None  # History reset safely until 5s contiguous

    # Tentative (1-hit) clutter expires quickly (< 0.5 s) rather than coasting 1.2 s
    tracks_after_drop = tracker.update([], ego, t_reacq + 1.3)
    assert tracks_after_drop == []


def test_implausible_velocity_spike_is_rejected():
    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, heading=math.pi)
    tx, ty, tvx = -135.0, 6.875, -18.0

    # Two smooth updates (hits=2, below radial-velocity gate cutoff) followed by an
    # implausible radial-velocity spike on the same track must trigger velocity rejection.
    for step in range(2):
        t = (step + 1) * 0.01
        ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
        tx += tvx * 0.01
        tracker.update([_make_detection(ego, tx, ty, tvx, 0.0)], ego, t)

    ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
    tx += tvx * 0.01
    vel_spike_det = _make_detection(ego, tx, ty, tvx, 0.0)
    vel_spike_det["radial_speed"] = 95.0  # physically impossible closing/opening spike
    tracks = tracker.update([vel_spike_det], ego, 0.03)

    assert len(tracks) == 1
    assert tracker.implausible_velocity_rejections >= 1
    assert tracks[0].speed <= 45.0
    assert abs(tracks[0].vx - tvx) < 3.0

    # Build track maturity and verify a sudden 2.8 m / 10 ms position glitch never
    # produces a 280 m/s finite-difference velocity spike.
    for step in range(3, 6):
        t = (step + 1) * 0.01
        ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
        tx += tvx * 0.01
        tracker.update([_make_detection(ego, tx, ty, tvx, 0.0)], ego, t)

    ego = VehicleState("EGO", ego.x + ego.vx * 0.01, 6.875, -20.0, 0.0, math.pi)
    pos_glitch_det = _make_detection(ego, tx - 0.18, ty + 2.8, tvx, 0.0)
    tracks_glitch = tracker.update([pos_glitch_det], ego, 0.07)
    assert len(tracks_glitch) == 1
    assert tracks_glitch[0].speed <= 25.0

    # Also verify a wild radial_speed=95 m/s detection on an unassociated track never yields >45 m/s.
    wild_det = _make_detection(ego, tx - 15.0, ty, tvx, 0.0)
    wild_det["radial_speed"] = 95.0
    tracks2 = tracker.update([pos_glitch_det, wild_det], ego, 0.08)
    assert all(tr.speed <= 45.0 for tr in tracks2)
    assert tracker.implausible_velocity_rejections >= 2


def test_bus_and_trailer_footprint_clearance_in_planner_and_supervisor():
    ego = VehicleState(
        "EGO", -100.0, 6.875, -15.0, 0.0, heading=math.pi,
        length=4.93, width=1.86, vehicle_class="ego"
    )
    # 14 m trailer centered 8.5 m ahead in same lane: center distance = 8.5 m,
    # yet physical OBB surface clearance is 8.5 - (7.0 + 2.465) = 0.0 m (overlap)!
    trailer_len, trailer_wid = VEHICLE_CLASS_DIMENSIONS["trailer"]
    trailer_overlap = VehicleState(
        "TR1", -108.5, 6.875, -15.0, 0.0, heading=math.pi,
        length=trailer_len, width=trailer_wid, vehicle_class="trailer"
    )
    assert obb_clearance(ego, trailer_overlap) == 0.0
    assert safety_check(ego, [trailer_overlap], "maintain") == "brake"

    res_maintain = evaluate_action(ego, [trailer_overlap], *ACTIONS["maintain"])
    assert res_maintain["safe"] is False
    assert res_maintain["minimum_distance"] == 0.0

    # Trailer cleanly in adjacent lane (dy = 3.75 m): surface gap = 3.75 - (0.93 + 1.25) = 1.57 m >= 1.5 m
    trailer_adj = VehicleState(
        "TR2", -105.0, 10.625, -15.0, 0.0, heading=math.pi,
        length=trailer_len, width=trailer_wid, vehicle_class="trailer"
    )
    assert obb_clearance(ego, trailer_adj) > 1.5
    assert safety_check(ego, [trailer_adj], "maintain") == "maintain"

    # Bus ahead at 12 m center distance (half-lengths 5.0 + 2.465 = 7.465 -> 4.535 m gap)
    # vs trailer at 12 m (half-lengths 7.0 + 2.465 = 9.465 -> 2.535 m gap)
    bus_len, bus_wid = VEHICLE_CLASS_DIMENSIONS["bus"]
    bus = VehicleState("B1", -112.0, 6.875, -15.0, 0.0, math.pi, bus_len, bus_wid, "bus")
    tr_same_center = VehicleState("T1", -112.0, 6.875, -15.0, 0.0, math.pi, trailer_len, trailer_wid, "trailer")
    assert obb_clearance(ego, bus) > obb_clearance(ego, tr_same_center)


def test_road_boundary_constraints_prevent_offroad_and_pedestrian_lane():
    road_bounds = (1.25, 12.5)  # Webots Road 0 drivable corridor (excludes y > 12.5 pedestrian lane)

    # Ego in outer-right drivable lane (y=10.6, heading=pi): move_right goes into +Y (> 12.5)
    ego_right = VehicleState(
        "EGO", -120.0, 10.6, -15.0, 0.0, heading=math.pi,
        length=4.93, width=1.86, vehicle_class="ego"
    )
    res_right = evaluate_action(
        ego_right, [], *ACTIONS["move_right"], road_bounds=road_bounds
    )
    assert res_right["in_road_bounds"] is False
    assert res_right["safe"] is False
    assert safety_check(ego_right, [], "move_right", road_bounds=road_bounds) == "brake"

    chosen, _ = choose_action(ego_right, [], road_bounds=road_bounds)
    assert chosen != "move_right"

    # Ego in inner-left drivable lane (y=3.2, heading=pi): move_left goes into -Y (< 1.25)
    ego_left = VehicleState(
        "EGO", -120.0, 3.2, -15.0, 0.0, heading=math.pi,
        length=4.93, width=1.86, vehicle_class="ego"
    )
    res_left = evaluate_action(
        ego_left, [], *ACTIONS["move_left"], road_bounds=road_bounds
    )
    assert res_left["in_road_bounds"] is False
    assert safety_check(ego_left, [], "move_left", road_bounds=road_bounds) == "brake"
    assert footprint_within_road_bounds(-120.0, 6.875, math.pi, 4.93, 1.86, 1.25, 12.5) is True


def test_sumo_metadata_packet_decode_and_attach():
    # Pack 2 SUMO metadata records: 1 bus and 1 motorcycle
    header = SUMO_METADATA_MAGIC + struct.pack("<I", 2)
    rec1 = struct.pack("<ffffB3x", -150.0, 10.6, 10.0, 2.5, 3)  # bus
    rec2 = struct.pack("<ffffB3x", -140.0, 3.2, 2.8, 0.9, 2)   # motorcycle
    records = decode_sumo_metadata_packet(header + rec1 + rec2)
    assert records is not None
    assert len(records) == 2
    assert records[0]["vehicle_class"] == "bus"
    assert records[1]["vehicle_class"] == "motorcycle"

    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, heading=math.pi)
    tracker.update(
        [
            _make_detection(ego, -150.0, 10.6, -18.0, 0.0),
            _make_detection(ego, -140.0, 3.2, -25.0, 0.0),
        ],
        ego,
        0.1,
    )
    matched = tracker.attach_sumo_metadata(records)
    assert matched == 2
    states = sorted((tr.to_vehicle_state() for tr in tracker.tracks.values()), key=lambda s: s.width)
    assert states[0].vehicle_class == "motorcycle"
    assert math.isclose(states[0].length, 2.8, abs_tol=1e-5)
    assert states[1].vehicle_class == "bus"
    assert math.isclose(states[1].length, 10.0, abs_tol=1e-5)


def test_generated_dense_scenarios_have_no_ego_spawn_overlap():
    worlds_dir = Path("simulation/webots/worlds")
    expected_t0 = {
        "roadwise_dense_low.wbt": 300,
        "roadwise_dense_medium.wbt": 750,
        "roadwise_dense_high.wbt": 1350,
        "roadwise_dense_highway.wbt": 1350,
    }
    excl = EgoSpawnExclusion()
    for wbt_name, count in expected_t0.items():
        stats = validate_world_sumo_spawns(worlds_dir / wbt_name, exclusion=excl)
        assert stats["t0_vehicles"] == count
        assert stats["checked_spawns"] > 0


def test_validate_sumo_routes_rejects_overlap_at_ego_spawn():
    net_xml = Path("simulation/webots/worlds/roadwise_dense_medium_net/sumo.net.xml").read_text(
        encoding="utf-8"
    )
    bad_routes = """<routes>
  <route id="1" edges="0"/>
  <vType id="car" length="4.8" minGap="3.0"/>
  <vehicle id="246" type="car" route="1" depart="0" departLane="2" departPos="124.20"/>
</routes>"""
    with pytest.raises(ValueError, match="overlaps ego exclusion zone"):
        validate_sumo_routes(net_xml, bad_routes, EgoSpawnExclusion())


def test_sumo_metadata_v2_decode_with_sumo_id():
    header = SUMO_METADATA_MAGIC_V2 + struct.pack("<I", 2)
    rec1 = struct.pack("<ffffB3x16s", -150.0, 10.6, 10.0, 2.5, 3, b"bus_42")
    rec2 = struct.pack("<ffffB3x16s", -140.0, 3.2, 2.8, 0.9, 2, b"moto_7")
    records = decode_sumo_metadata_packet(header + rec1 + rec2)
    assert records is not None
    assert len(records) == 2
    assert records[0]["vehicle_class"] == "bus"
    assert records[0]["sumo_id"] == "bus_42"
    assert records[1]["vehicle_class"] == "motorcycle"
    assert records[1]["sumo_id"] == "moto_7"

    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, heading=math.pi)
    tracker.update(
        [
            _make_detection(ego, -150.0, 10.6, -18.0, 0.0),
            _make_detection(ego, -140.0, 3.2, -25.0, 0.0),
        ],
        ego,
        0.1,
    )
    assert tracker.attach_sumo_metadata(records) == 2
    eval_ids = {tr.eval_sumo_id for tr in tracker.tracks.values()}
    assert eval_ids == {"bus_42", "moto_7"}


def test_sumo_track_evaluator_measures_continuity_reacquisition_misses_and_switches():
    evaluator = SumoTrackEvaluator()
    tracker = WorldRadarTracker()
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, heading=math.pi)

    car_pos = -135.0
    for step in range(4):
        t = (step + 1) * 0.1
        ego = VehicleState("EGO", ego.x - 2.0, 6.875, -20.0, 0.0, heading=math.pi)
        car_pos -= 1.8
        dets = [_make_detection(ego, car_pos, 6.875, -18.0, 0.0)]
        tracks = tracker.update(dets, ego, t)
        meta = [{"sumo_id": "car_1", "x": car_pos, "y": 6.875, "length": 4.8, "width": 1.9, "vehicle_class": "car"}]
        evaluator.step(t, ego, tracks, meta, detections=dets)

    # Occlusion step: car_1 still in FOV, missed detection while track coasts
    ego = VehicleState("EGO", ego.x - 2.0, 6.875, -20.0, 0.0, heading=math.pi)
    car_pos -= 1.8
    tracks = tracker.update([], ego, 0.5)
    meta = [{"sumo_id": "car_1", "x": car_pos, "y": 6.875, "length": 4.8, "width": 1.9, "vehicle_class": "car"}]
    evaluator.step(0.5, ego, tracks, meta, detections=[])

    # Reacquisition step + unassociated clutter creating a false track + second missed FOV vehicle
    ego = VehicleState("EGO", ego.x - 2.0, 6.875, -20.0, 0.0, heading=math.pi)
    car_pos -= 1.8
    dets = [
        _make_detection(ego, car_pos, 6.875, -18.0, 0.0),
        _make_detection(ego, ego.x - 60.0, 10.6, -15.0, 0.0),  # clutter (no SUMO match)
    ]
    tracks = tracker.update(dets, ego, 0.6)
    meta = [
        {"sumo_id": "car_1", "x": car_pos, "y": 6.875, "length": 4.8, "width": 1.9, "vehicle_class": "car"},
        {"sumo_id": "car_hidden", "x": ego.x - 45.0, "y": 3.2, "length": 4.8, "width": 1.9, "vehicle_class": "car"},
    ]
    evaluator.step(0.6, ego, tracks, meta, detections=dets)

    # Simulate an ID switch for car_1 by jumping far away after expiry
    tracks_expired = tracker.update([], ego, 3.0)
    assert len(tracks_expired) == 0
    car_pos -= 30.0
    dets_new = [_make_detection(ego, car_pos, 6.875, -18.0, 0.0)]
    tracks_recreated = tracker.update(dets_new, ego, 3.1)
    s = evaluator.step(
        3.1,
        ego,
        tracks_recreated,
        [{"sumo_id": "car_1", "x": car_pos, "y": 6.875, "length": 4.8, "width": 1.9, "vehicle_class": "car"}],
        detections=dets_new,
    )

    assert s["reacquisitions"] >= 1
    assert s["missed_detections"] >= 2
    assert s["false_track_ids"] >= 1
    assert s["id_switches"] >= 1
    assert s["track_fragments"] >= 1
    assert 0.0 < s["track_continuity"] < 1.0
