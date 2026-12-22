"""Coordinate-frame conventions and sensor extrinsic transforms for ROADWISE.

Conventions (Webots FLU / World ENU-like 2D plane):
- Vehicle body frame: +X forward, +Y left, +Z up; heading = 0 aligns +X_body with +X_world.
- Webots Radar target polar coordinates: distance > 0, azimuth positive to the right
  (clockwise around +Z), so radar-local FLU Cartesian is:
      x_radar = distance * cos(azimuth)
      y_radar = -distance * sin(azimuth)
  matching ``radar_target_tracker.c`` visualization coordinates.
"""

from dataclasses import dataclass
import math
import struct
from typing import Optional


MAX_RADAR_TARGETS = 64
RADAR_PACKET_SIZE = 4 + MAX_RADAR_TARGETS * 16
LEGACY_MAX_RADAR_TARGETS = 25
LEGACY_RADAR_PACKET_SIZE = 4 + LEGACY_MAX_RADAR_TARGETS * 16

SUMO_METADATA_MAGIC = b"RWM1"
SUMO_METADATA_MAGIC_V2 = b"RWM2"
SUMO_METADATA_MAGIC_V3 = b"RWM3"
SUMO_METADATA_HEADER_SIZE = 8
SUMO_METADATA_RECORD_SIZE = 20
SUMO_METADATA_V2_RECORD_SIZE = 36
SUMO_METADATA_V3_RECORD_SIZE = 52
SUMO_CLASS_BY_ID = {
    0: "unknown",
    1: "car",
    2: "motorcycle",
    3: "bus",
    4: "truck",
    5: "trailer",
}


@dataclass(frozen=True)
class SensorExtrinsics:
    """Rigid mounting offsets relative to the ego vehicle reference origin (metres, rad)."""

    # In roadwise_highway.wbt, GPS sits at translation (5.03, 0, 0) in sensorsSlotCenter.
    gps_offset_x: float = 5.03
    gps_offset_y: float = 0.0

    # In roadwise_highway.wbt, radar sits at translation (0.11, 0, 0) inside sensorsSlotFront.
    # sensorsSlotFront is ~4.0 m ahead of sensorsSlotCenter on LincolnMKZ.
    radar_offset_x: float = 4.11
    radar_offset_y: float = 0.0
    radar_yaw_offset: float = 0.0


DEFAULT_EXTRINSICS = SensorExtrinsics()


def wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def body_to_world_vector(
    vx_body: float, vy_body: float, ego_heading: float
) -> tuple[float, float]:
    """Rotate a 2D vector from ego body frame (+X fwd, +Y left) to world frame."""
    c = math.cos(ego_heading)
    s = math.sin(ego_heading)
    return (vx_body * c - vy_body * s, vx_body * s + vy_body * c)


def world_to_body_vector(
    vx_world: float, vy_world: float, ego_heading: float
) -> tuple[float, float]:
    """Rotate a 2D vector from world frame to ego body frame (+X fwd, +Y left)."""
    c = math.cos(ego_heading)
    s = math.sin(ego_heading)
    return (vx_world * c + vy_world * s, -vx_world * s + vy_world * c)


def body_to_world_point(
    x_body: float,
    y_body: float,
    ego_x: float,
    ego_y: float,
    ego_heading: float,
) -> tuple[float, float]:
    """Transform a 2D point from ego body frame to world frame."""
    dx, dy = body_to_world_vector(x_body, y_body, ego_heading)
    return (ego_x + dx, ego_y + dy)


def world_to_body_point(
    x_world: float,
    y_world: float,
    ego_x: float,
    ego_y: float,
    ego_heading: float,
) -> tuple[float, float]:
    """Transform a 2D point from world frame to ego body frame."""
    return world_to_body_vector(x_world - ego_x, y_world - ego_y, ego_heading)


def radar_polar_to_local(distance: float, azimuth: float) -> tuple[float, float]:
    """Convert Webots radar polar (distance, azimuth) to radar-local FLU (x, y).

    Webots RadarTarget.azimuth is positive to the right, while +Y is left,
    so y_local = -distance * sin(azimuth).
    """
    distance = float(distance)
    azimuth = float(azimuth)
    if not (math.isfinite(distance) and math.isfinite(azimuth)) or distance <= 0.0:
        raise ValueError("Radar detection requires finite positive distance and finite azimuth")
    return (distance * math.cos(azimuth), -distance * math.sin(azimuth))


def radar_local_to_body(
    x_radar: float,
    y_radar: float,
    extrinsics: SensorExtrinsics = DEFAULT_EXTRINSICS,
) -> tuple[float, float]:
    """Transform radar-local FLU coordinates into ego body coordinates."""
    rx, ry = body_to_world_vector(x_radar, y_radar, extrinsics.radar_yaw_offset)
    return (extrinsics.radar_offset_x + rx, extrinsics.radar_offset_y + ry)


def radar_detection_to_world(
    distance: float,
    azimuth: float,
    ego_x: float,
    ego_y: float,
    ego_heading: float,
    extrinsics: SensorExtrinsics = DEFAULT_EXTRINSICS,
) -> tuple[float, float, float, float]:
    """Transform a radar polar detection to world (x, y) and unit line-of-sight (ux, uy).

    Returns:
        (world_x, world_y, ux_world, uy_world)
    """
    x_radar, y_radar = radar_polar_to_local(distance, azimuth)
    x_body, y_body = radar_local_to_body(x_radar, y_radar, extrinsics)
    world_x, world_y = body_to_world_point(
        x_body, y_body, ego_x, ego_y, ego_heading
    )

    los_yaw_world = ego_heading + extrinsics.radar_yaw_offset
    ux_local = math.cos(azimuth)
    uy_local = -math.sin(azimuth)
    ux_world, uy_world = body_to_world_vector(ux_local, uy_local, los_yaw_world)

    return (world_x, world_y, ux_world, uy_world)


def compensate_gps_offset(
    gps_x: float,
    gps_y: float,
    ego_heading: float,
    extrinsics: SensorExtrinsics = DEFAULT_EXTRINSICS,
) -> tuple[float, float]:
    """Recover ego reference (x, y) from GPS world (x, y) by removing the GPS lever arm."""
    off_x, off_y = body_to_world_vector(
        extrinsics.gps_offset_x, extrinsics.gps_offset_y, ego_heading
    )
    return (float(gps_x) - off_x, float(gps_y) - off_y)


def decode_radar_packet(data: bytes) -> Optional[list[dict]]:
    """Decode fixed-size packet from radar_target_tracker.c.

    Supports both the current 64-target (1028-byte) format and the legacy
    25-target (404-byte) format for backward compatibility.
    Layout: uint32 count followed by N records of 4 float32 values:
    distance, azimuth, radial_speed, received_power.
    """
    if len(data) == RADAR_PACKET_SIZE:
        max_targets = MAX_RADAR_TARGETS
        unpack_fmt = f"<I{MAX_RADAR_TARGETS * 4}f"
    elif len(data) == LEGACY_RADAR_PACKET_SIZE:
        max_targets = LEGACY_MAX_RADAR_TARGETS
        unpack_fmt = f"<I{LEGACY_MAX_RADAR_TARGETS * 4}f"
    else:
        return None

    values = struct.unpack(unpack_fmt, data)
    detection_count = int(values[0])
    if detection_count > max_targets:
        return None

    detections = []
    for i in range(detection_count):
        offset = 1 + i * 4
        distance = float(values[offset])
        azimuth = float(values[offset + 1])
        radial_speed = float(values[offset + 2])
        received_power = float(values[offset + 3])

        if not all(
            math.isfinite(v)
            for v in (distance, azimuth, radial_speed, received_power)
        ):
            continue
        if distance <= 0.0:
            continue

        x, y = radar_polar_to_local(distance, azimuth)
        detections.append(
            {
                "distance": distance,
                "azimuth": azimuth,
                "radial_speed": radial_speed,
                "received_power": received_power,
                "x": x,
                "y": y,
            }
        )

    return detections


def decode_sumo_metadata_packet(data: bytes) -> Optional[list[dict]]:
    """Decode simulation-evaluation-only SUMO ground-truth metadata (channel 1).

    Supports legacy 'RWM1' (20B), 'RWM2' (36B, sumo_id[16]), and 'RWM3' (52B,
    sumo_id[32]) so long SUMO actor IDs are preserved without truncation.
    """
    if len(data) < SUMO_METADATA_HEADER_SIZE:
        return None
    magic = data[:4]
    if magic == SUMO_METADATA_MAGIC_V3:
        rec_size = SUMO_METADATA_V3_RECORD_SIZE
    elif magic == SUMO_METADATA_MAGIC_V2:
        rec_size = SUMO_METADATA_V2_RECORD_SIZE
    elif magic == SUMO_METADATA_MAGIC:
        rec_size = SUMO_METADATA_RECORD_SIZE
    else:
        return None

    (count,) = struct.unpack("<I", data[4:8])
    if count > MAX_RADAR_TARGETS:
        return None
    expected_min = SUMO_METADATA_HEADER_SIZE + count * rec_size
    if len(data) < expected_min:
        return None

    records = []
    for i in range(count):
        offset = SUMO_METADATA_HEADER_SIZE + i * rec_size
        if magic == SUMO_METADATA_MAGIC_V3:
            x, y, length, width, class_id, raw_id = struct.unpack(
                "<ffffB3x32s", data[offset : offset + rec_size]
            )
            sumo_id = raw_id.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
        elif magic == SUMO_METADATA_MAGIC_V2:
            x, y, length, width, class_id, raw_id = struct.unpack(
                "<ffffB3x16s", data[offset : offset + rec_size]
            )
            sumo_id = raw_id.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
        else:
            x, y, length, width, class_id = struct.unpack(
                "<ffffB3x", data[offset : offset + rec_size]
            )
            sumo_id = ""
        if not all(math.isfinite(v) for v in (x, y, length, width)):
            continue
        records.append(
            {
                "x": float(x),
                "y": float(y),
                "length": max(0.5, float(length)),
                "width": max(0.5, float(width)),
                "vehicle_class": SUMO_CLASS_BY_ID.get(int(class_id), "unknown"),
                "sumo_id": sumo_id,
            }
        )
    return records
