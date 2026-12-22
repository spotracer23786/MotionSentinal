import math
from pathlib import Path
import re
import struct

import numpy as np
import pytest

from perception.ego_estimator import EgoStateEstimator
from perception.frames import (
    DEFAULT_EXTRINSICS,
    LEGACY_MAX_RADAR_TARGETS,
    LEGACY_RADAR_PACKET_SIZE,
    MAX_RADAR_TARGETS,
    RADAR_PACKET_SIZE,
    SensorExtrinsics,
    body_to_world_point,
    body_to_world_vector,
    compensate_gps_offset,
    decode_radar_packet,
    radar_detection_to_world,
    radar_polar_to_local,
    world_to_body_point,
    world_to_body_vector,
    wrap_angle,
)
from perception.radar_tracker import WorldRadarTracker
from vehicle.state import VehicleState


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _pack_radar_packet(records, max_targets=MAX_RADAR_TARGETS):
    """Build a fixed-size RadarPacket matching radar_target_tracker.c."""
    flat = [0.0] * (max_targets * 4)
    for idx, (dist, az, v_rad, pwr) in enumerate(records):
        base = idx * 4
        flat[base] = dist
        flat[base + 1] = az
        flat[base + 2] = v_rad
        flat[base + 3] = pwr
    return struct.pack(f"<I{max_targets * 4}f", len(records), *flat)


def test_wrap_angle():
    assert math.isclose(wrap_angle(0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(abs(wrap_angle(3 * math.pi)), math.pi, abs_tol=1e-12)
    assert math.isclose(wrap_angle(-3 * math.pi / 2), math.pi / 2, abs_tol=1e-12)


@pytest.mark.parametrize("heading", [0.0, math.pi / 2, math.pi, -math.pi / 2, 0.73])
def test_body_world_point_and_vector_roundtrip(heading):
    ego_x, ego_y = -120.0, 6.875
    xb, yb = 14.5, -3.2
    xw, yw = body_to_world_point(xb, yb, ego_x, ego_y, heading)
    xb2, yb2 = world_to_body_point(xw, yw, ego_x, ego_y, heading)
    assert math.isclose(xb2, xb, abs_tol=1e-9)
    assert math.isclose(yb2, yb, abs_tol=1e-9)

    vxb, vyb = 22.0, -1.5
    vxw, vyw = body_to_world_vector(vxb, vyb, heading)
    vxb2, vyb2 = world_to_body_vector(vxw, vyw, heading)
    assert math.isclose(vxb2, vxb, abs_tol=1e-9)
    assert math.isclose(vyb2, vyb, abs_tol=1e-9)


def test_radar_polar_to_local_sign_convention():
    # Positive azimuth in Webots is to the right -> negative Y in FLU body frame.
    x_right, y_right = radar_polar_to_local(20.0, 0.25)
    assert x_right > 0.0
    assert y_right < 0.0
    assert math.isclose(x_right, 20.0 * math.cos(0.25), abs_tol=1e-12)
    assert math.isclose(y_right, -20.0 * math.sin(0.25), abs_tol=1e-12)

    # Negative azimuth is to the left -> positive Y in FLU body frame.
    _, y_left = radar_polar_to_local(20.0, -0.25)
    assert y_left > 0.0

    with pytest.raises(ValueError):
        radar_polar_to_local(0.0, 0.0)
    with pytest.raises(ValueError):
        radar_polar_to_local(float("nan"), 0.0)


def test_decode_radar_packet():
    packet = _pack_radar_packet([
        (30.0, 0.1, -5.0, -40.0),
        (0.0, 0.0, 0.0, -80.0),          # invalid distance <= 0 filtered
        (float("nan"), 0.1, 0.0, -50.0), # non-finite filtered
    ])
    assert len(packet) == RADAR_PACKET_SIZE

    detections = decode_radar_packet(packet)
    assert detections is not None
    assert len(detections) == 1
    det = detections[0]
    assert math.isclose(det["distance"], 30.0, rel_tol=1e-6)
    assert math.isclose(det["x"], 30.0 * math.cos(0.1), rel_tol=1e-5)
    assert math.isclose(det["y"], -30.0 * math.sin(0.1), rel_tol=1e-5)

    assert decode_radar_packet(b"short") is None
    bad_count = struct.pack(
        f"<I{MAX_RADAR_TARGETS * 4}f",
        MAX_RADAR_TARGETS + 1,
        *([0.0] * (MAX_RADAR_TARGETS * 4)),
    )
    assert decode_radar_packet(bad_count) is None


def test_decode_radar_packet_64_targets_and_legacy_404_compat():
    # New 64-target (1028-byte) format
    records_64 = [(10.0 + i, 0.01 * (i % 5), -2.0, -45.0) for i in range(64)]
    pkt_64 = _pack_radar_packet(records_64, max_targets=MAX_RADAR_TARGETS)
    assert len(pkt_64) == RADAR_PACKET_SIZE == 1028
    decoded_64 = decode_radar_packet(pkt_64)
    assert decoded_64 is not None
    assert len(decoded_64) == 64
    assert math.isclose(decoded_64[-1]["distance"], 73.0, rel_tol=1e-6)

    # Legacy 25-target (404-byte) format backward compatibility
    records_25 = [(15.0 + i, -0.05, -3.0, -50.0) for i in range(25)]
    pkt_legacy = _pack_radar_packet(records_25, max_targets=LEGACY_MAX_RADAR_TARGETS)
    assert len(pkt_legacy) == LEGACY_RADAR_PACKET_SIZE == 404
    decoded_legacy = decode_radar_packet(pkt_legacy)
    assert decoded_legacy is not None
    assert len(decoded_legacy) == 25
    assert math.isclose(decoded_legacy[0]["distance"], 15.0, rel_tol=1e-6)
    assert decoded_legacy[0]["y"] > 0.0  # negative azimuth -> positive FLU Y


def test_gps_offset_and_radar_world_transform_heading_pi():
    # Ego at (-120, 6.875) facing -X (heading = pi).
    ego_x, ego_y, heading = -120.0, 6.875, math.pi
    gps_x = ego_x - DEFAULT_EXTRINSICS.gps_offset_x
    gps_y = ego_y

    rec_x, rec_y = compensate_gps_offset(gps_x, gps_y, heading, DEFAULT_EXTRINSICS)
    assert math.isclose(rec_x, ego_x, abs_tol=1e-9)
    assert math.isclose(rec_y, ego_y, abs_tol=1e-9)

    # Target at world (-149.11, 10.6): 25 m ahead of radar (at -124.11) and +3.725 m in +Y
    # (which is to ego's RIGHT when facing -X -> positive azimuth).
    dx_ahead = 25.0
    dy_right = 3.725
    distance = math.hypot(dx_ahead, dy_right)
    azimuth = math.atan2(dy_right, dx_ahead)  # positive azimuth = right

    wx, wy, ux, uy = radar_detection_to_world(
        distance, azimuth, ego_x, ego_y, heading, DEFAULT_EXTRINSICS
    )
    assert math.isclose(wx, -120.0 - DEFAULT_EXTRINSICS.radar_offset_x - dx_ahead, abs_tol=1e-9)
    assert math.isclose(wy, 10.6, abs_tol=1e-9)
    assert ux < 0.0
    assert uy > 0.0
    assert math.isclose(math.hypot(ux, uy), 1.0, abs_tol=1e-12)


def test_gps_offset_compensation_during_yaw():
    extr = SensorExtrinsics(gps_offset_x=5.03, gps_offset_y=0.0)
    ego_x, ego_y, heading = -200.0, 6.875, math.pi + 0.15
    gps_x, gps_y = body_to_world_point(extr.gps_offset_x, 0.0, ego_x, ego_y, heading)

    rec_x, rec_y = compensate_gps_offset(gps_x, gps_y, heading, extr)
    assert math.isclose(rec_x, ego_x, abs_tol=1e-9)
    assert math.isclose(rec_y, ego_y, abs_tol=1e-9)


def test_ego_estimator_highway_motion_and_units():
    est = EgoStateEstimator(initial_heading=math.pi)
    speed_mps = 20.0
    speed_kmh = speed_mps * 3.6  # Webots Driver.getCurrentSpeed() returns km/h

    # First frame stationary at (-120, 6.875) -> GPS is at (-125.03, 6.875).
    s0 = est.update([-125.03, 6.875, 0.3], timestamp=0.01, speed_kmh=0.0)
    assert s0 is not None
    assert math.isclose(s0.x, -120.0, abs_tol=1e-6)
    assert math.isclose(s0.y, 6.875, abs_tol=1e-6)
    assert math.isclose(s0.heading, math.pi, abs_tol=1e-6)
    assert math.isclose(s0.speed, 0.0, abs_tol=1e-6)

    # Non-finite GPS is ignored without corrupting state.
    s_nan = est.update([float("nan"), 6.875, 0.3], timestamp=0.02, speed_kmh=speed_kmh)
    assert s_nan == s0

    # Simulate 0.5 s driving in -X at 20 m/s (100 Hz).
    state = s0
    true_x, true_y = -120.0, 6.875
    for step in range(2, 52):
        t = step * 0.01
        true_x -= speed_mps * 0.01
        gps_x, gps_y = body_to_world_point(
            DEFAULT_EXTRINSICS.gps_offset_x, 0.0, true_x, true_y, math.pi
        )
        state = est.update([gps_x, gps_y, 0.3], timestamp=t, speed_kmh=speed_kmh)

    assert math.isclose(state.x, true_x, abs_tol=1e-2)
    assert math.isclose(state.y, true_y, abs_tol=1e-2)
    assert math.isclose(state.vx, -20.0, abs_tol=0.15)
    assert math.isclose(state.vy, 0.0, abs_tol=0.15)
    assert math.isclose(abs(state.heading), math.pi, abs_tol=0.02)


def test_world_radar_tracker_lead_vehicle_at_ego_speed():
    """Lead car matching ego speed has radial_speed=0, yet world vx must be ~ -20 m/s."""
    tracker = WorldRadarTracker()
    ego_vx = -20.0
    ego_x, ego_y = -120.0, 6.875
    target_x, target_y = -154.11, 6.875  # 30 m ahead of radar (radar_offset_x = 4.11)

    track = None
    for step in range(520):  # 5.2 s at 100 Hz
        t = (step + 1) * 0.01
        ego_x += ego_vx * 0.01
        target_x += ego_vx * 0.01
        ego_state = VehicleState("EGO", ego_x, ego_y, ego_vx, 0.0, math.pi)

        det = {
            "distance": 30.0,
            "azimuth": 0.0,
            "radial_speed": 0.0,  # Zero relative radial speed!
            "received_power": -40.0,
        }
        tracks = tracker.update([det], ego_state, t)
        assert len(tracks) == 1
        track = tracks[0]

    assert track is not None
    assert math.isclose(track.x, target_x, abs_tol=0.25)
    assert math.isclose(track.y, target_y, abs_tol=0.25)
    assert math.isclose(track.vx, -20.0, abs_tol=0.5)
    assert math.isclose(track.vy, 0.0, abs_tol=0.5)

    history = track.make_lstm_history()
    assert history is not None
    assert history.shape == (50, 4)
    assert history.dtype == np.float32
    assert np.isfinite(history).all()
    assert np.allclose(history[-1, :2], [0.0, 0.0], atol=1e-5)
    assert np.allclose(history[-1, 2:], [-20.0, 0.0], atol=0.5)


def test_world_radar_tracker_lateral_cut_in_recovers_tangential_velocity():
    """Target moving laterally in world Y (zero radial speed component on Y) converges."""
    tracker = WorldRadarTracker()
    ego_x, ego_y, ego_vx = -120.0, 6.875, -20.0
    target_x = -154.11
    target_y = 10.6
    target_vx, target_vy = -20.0, -2.5  # Cutting in from lane 0 toward lane 1

    track = None
    for step in range(150):  # 1.5 s at 100 Hz
        t = (step + 1) * 0.01
        ego_x += ego_vx * 0.01
        target_x += target_vx * 0.01
        target_y += target_vy * 0.01

        ego_state = VehicleState("EGO", ego_x, ego_y, ego_vx, 0.0, math.pi)
        radar_wx = ego_x - DEFAULT_EXTRINSICS.radar_offset_x
        radar_wy = ego_y
        dx = target_x - radar_wx
        dy = target_y - radar_wy
        dist = math.hypot(dx, dy)
        # In world frame facing -X: forward = -dx, right = +dy -> positive azimuth = atan2(dy, -dx)
        azimuth = math.atan2(dy, -dx)
        ux_w, uy_w = dx / dist, dy / dist
        radial_speed = (target_vx - ego_vx) * ux_w + (target_vy - 0.0) * uy_w

        tracks = tracker.update(
            [
                {
                    "distance": dist,
                    "azimuth": azimuth,
                    "radial_speed": radial_speed,
                    "received_power": -40.0,
                }
            ],
            ego_state,
            t,
        )
        track = tracks[0]

    assert math.isclose(track.vx, target_vx, abs_tol=0.6)
    assert math.isclose(track.vy, target_vy, abs_tol=0.6)
    vs = track.to_vehicle_state()
    assert vs.vehicle_id == f"R{track.track_id}"
    assert math.isclose(vs.vy, track.vy, abs_tol=1e-9)


def test_world_radar_tracker_timeout():
    tracker = WorldRadarTracker(max_age_seconds=0.5)
    ego = VehicleState("EGO", -120.0, 6.875, -20.0, 0.0, math.pi)
    det = {"distance": 25.0, "azimuth": 0.0, "radial_speed": 0.0, "received_power": -40.0}
    tracks = tracker.update([det], ego, 0.1)
    assert len(tracks) == 1

    assert tracker.update([], ego, 0.5) != []
    assert tracker.update([], ego, 0.7) == []


def test_webots_world_spawn_position_is_on_active_highway():
    wbt_path = (
        PROJECT_ROOT / "simulation" / "webots" / "worlds" / "roadwise_highway.wbt"
    )
    content = wbt_path.read_text(encoding="utf-8")
    match = re.search(
        r"DEF WEBOTS_VEHICLE0 LincolnMKZ \{.*?translation\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+).*?rotation\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)",
        content,
        re.DOTALL,
    )
    assert match is not None
    tx, ty, tz = float(match.group(1)), float(match.group(2)), float(match.group(3))
    rz, rangle = float(match.group(6)), float(match.group(7))

    # StraightRoadSegment id "0" covers X in [-5000, 0] and Y in [1.25, 16.25];
    # currentLane=1 center is Y=6.875, facing -X (rotation ~ pi around +Z).
    assert -5000.0 < tx < 0.0
    assert math.isclose(tx, -120.0, abs_tol=1e-3)
    assert math.isclose(ty, 6.875, abs_tol=1e-3)
    assert 0.0 < tz < 1.0
    assert math.isclose(abs(rz), 1.0, abs_tol=1e-6)
    assert math.isclose(abs(rangle), math.pi, abs_tol=1e-4)


def test_dense_scenario_worlds_and_sumo_configs_exist():
    worlds_dir = PROJECT_ROOT / "simulation" / "webots" / "worlds"
    assert (worlds_dir / "roadwise_highway.wbt").is_file()
    for world_name in (
        "roadwise_dense_low",
        "roadwise_dense_medium",
        "roadwise_dense_high",
        "roadwise_dense_highway",
    ):
        wbt = worlds_dir / f"{world_name}.wbt"
        net_dir = worlds_dir / f"{world_name}_net"
        assert wbt.is_file()
        assert (net_dir / "sumo.net.xml").is_file()
        assert (net_dir / "sumo.rou.xml").is_file()
        assert (net_dir / "sumo.sumocfg").is_file()
        text = wbt.read_text(encoding="utf-8")
        assert "maxVehicles 200" in text
        assert "maxRange 100" in text
