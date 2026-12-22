"""Surround multi-radar packet decoding, sensor health checks, and lane-zone occupancy estimation (P8)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
from typing import Any, Dict, Iterable, Optional, Sequence

from perception.frames import SensorExtrinsics
from vehicle.state import VehicleState

P8_RADAR_MAGIC = b"RWP8"
MAX_P8_RADAR_TARGETS = 96
P8_HEADER_FORMAT = "<4sII"
P8_HEADER_SIZE = struct.calcsize(P8_HEADER_FORMAT)  # 12 bytes
P8_RECORD_FORMAT = "<ffffI"
P8_RECORD_SIZE = struct.calcsize(P8_RECORD_FORMAT)  # 20 bytes
P8_PACKET_SIZE = P8_HEADER_SIZE + MAX_P8_RADAR_TARGETS * P8_RECORD_SIZE  # 1932 bytes

SENSOR_FRONT = 0
SENSOR_REAR = 1
SENSOR_LEFT_BSM = 2
SENSOR_RIGHT_BSM = 3

SENSOR_NAMES = {
    SENSOR_FRONT: "front_radar",
    SENSOR_REAR: "rear_radar",
    SENSOR_LEFT_BSM: "left_bsm_radar",
    SENSOR_RIGHT_BSM: "right_bsm_radar",
}


@dataclass(frozen=True)
class SurroundExtrinsicsMap:
    """Rigid mounting offsets on DEF WEBOTS_VEHICLE0 LincolnMKZ (+X fwd, +Y left)."""

    front: SensorExtrinsics = SensorExtrinsics(gps_offset_x=5.03, gps_offset_y=0.0, radar_offset_x=4.11, radar_offset_y=0.0, radar_yaw_offset=0.0)
    rear: SensorExtrinsics = SensorExtrinsics(gps_offset_x=5.03, gps_offset_y=0.0, radar_offset_x=-1.09, radar_offset_y=0.0, radar_yaw_offset=math.pi)
    left_bsm: SensorExtrinsics = SensorExtrinsics(gps_offset_x=5.03, gps_offset_y=0.0, radar_offset_x=1.20, radar_offset_y=1.05, radar_yaw_offset=2.35)
    right_bsm: SensorExtrinsics = SensorExtrinsics(gps_offset_x=5.03, gps_offset_y=0.0, radar_offset_x=1.20, radar_offset_y=-1.05, radar_yaw_offset=-2.35)

    def get(self, sensor_id: int) -> SensorExtrinsics:
        if sensor_id == SENSOR_REAR:
            return self.rear
        if sensor_id == SENSOR_LEFT_BSM:
            return self.left_bsm
        if sensor_id == SENSOR_RIGHT_BSM:
            return self.right_bsm
        return self.front


DEFAULT_SURROUND_EXTRINSICS = SurroundExtrinsicsMap()


@dataclass
class SurroundSensorHealth:
    """Live per-radar freshness & operational status; missing/stale -> blind zones UNKNOWN."""

    timestamp_s: float = -1e9
    front_ok: bool = False
    rear_ok: bool = False
    left_bsm_ok: bool = False
    right_bsm_ok: bool = False
    side_dist_left_m: Optional[float] = None
    side_dist_right_m: Optional[float] = None
    rear_dist_m: Optional[float] = None
    max_stale_s: float = 0.25

    def is_fresh(self, now_s: float) -> bool:
        return math.isfinite(float(now_s)) and math.isfinite(float(self.timestamp_s)) and (
            float(now_s) - float(self.timestamp_s) <= self.max_stale_s
        )

    def blind_zone_coverage_ok(self, now_s: float, side: str) -> bool:
        """Require healthy rear + corresponding BSM radar (or fresh dual coverage) for lateral check."""
        if not self.is_fresh(now_s) or not self.front_ok or not self.rear_ok:
            return False
        if side == "left":
            return bool(self.left_bsm_ok)
        if side == "right":
            return bool(self.right_bsm_ok)
        return False


def decode_p8_radar_packet(
    raw_bytes: bytes,
    extrinsics_map: SurroundExtrinsicsMap = DEFAULT_SURROUND_EXTRINSICS,
    timestamp_s: Optional[float] = None,
) -> tuple[list[dict[str, Any]], SurroundSensorHealth]:
    """Decode an ``RWP8`` surround-radar packet strictly, tagging per-sensor extrinsics."""
    if not raw_bytes or len(raw_bytes) < P8_HEADER_SIZE:
        raise ValueError(f"RWP8 packet too short: {len(raw_bytes) if raw_bytes else 0} bytes")

    magic, count, health_mask = struct.unpack_from(P8_HEADER_FORMAT, raw_bytes, 0)
    if magic != P8_RADAR_MAGIC:
        raise ValueError(f"Invalid P8 radar magic: {magic!r}")

    if count > MAX_P8_RADAR_TARGETS:
        raise ValueError(f"Invalid P8 radar target count: {count}")

    expected_min = P8_HEADER_SIZE + count * P8_RECORD_SIZE
    if len(raw_bytes) < expected_min:
        raise ValueError(f"Truncated RWP8 packet: got {len(raw_bytes)}, need {expected_min}")

    health = SurroundSensorHealth(
        timestamp_s=float(timestamp_s) if timestamp_s is not None else 0.0,
        front_ok=bool(health_mask & (1 << SENSOR_FRONT)),
        rear_ok=bool(health_mask & (1 << SENSOR_REAR)),
        left_bsm_ok=bool(health_mask & (1 << SENSOR_LEFT_BSM)),
        right_bsm_ok=bool(health_mask & (1 << SENSOR_RIGHT_BSM)),
    )

    detections: list[dict[str, Any]] = []
    offset = P8_HEADER_SIZE
    for _ in range(count):
        dist, az, vrad, pwr, sid = struct.unpack_from(P8_RECORD_FORMAT, raw_bytes, offset)
        offset += P8_RECORD_SIZE
        if not (math.isfinite(dist) and math.isfinite(az)):
            continue
        if dist < 1.2 or dist > 150.0:
            continue
        if sid not in (SENSOR_FRONT, SENSOR_REAR, SENSOR_LEFT_BSM, SENSOR_RIGHT_BSM):
            continue
        if not math.isfinite(vrad):
            vrad = 0.0
        if not math.isfinite(pwr):
            pwr = -100.0
        ext = extrinsics_map.get(int(sid))
        # Reject reflections inside Ego's own chassis footprint [-1.35, +4.25] x [-1.22, +1.22]
        s_ang = ext.radar_yaw_offset - float(az)
        bx = ext.radar_offset_x + float(dist) * math.cos(s_ang)
        by = ext.radar_offset_y + float(dist) * math.sin(s_ang)
        if -1.35 <= bx <= 4.25 and abs(by) <= 1.22:
            continue
        detections.append({
            "distance": float(dist),
            "azimuth": float(az),
            "radial_speed": float(vrad),
            "received_power": float(pwr),
            "sensor_id": int(sid),
            "sensor_name": SENSOR_NAMES[int(sid)],
            "extrinsics": ext,
        })
    return detections, health


@dataclass
class LaneOccupancy:
    """Surrounding traffic, clearance, rear closing threat, and confidence for one highway lane."""

    lane_index: int  # 0=outer right (y=10.6), 1=center (y=6.875), 2=inner left passing (y=3.2)
    lane_y: float
    front_gap_m: float = float("inf")
    front_speed_mps: Optional[float] = None
    front_rel_speed_mps: Optional[float] = None  # ego_lon - lead_lon (>0 closing)
    front_ttc_s: float = float("inf")
    front_track_id: Optional[int] = None
    side_occupied: bool = False
    side_min_clearance_m: float = float("inf")
    rear_gap_m: float = float("inf")
    rear_speed_mps: Optional[float] = None
    rear_closing_speed_mps: Optional[float] = None  # rear_lon - ego_lon (>0 catching up)
    rear_ttc_s: float = float("inf")
    rear_track_id: Optional[int] = None
    track_confidence: float = 1.0
    blind_zone_status: str = "UNKNOWN"  # "CLEAR", "OCCUPIED", "UNKNOWN"
    vehicle_count: int = 0


@dataclass
class SurroundPerceptionSnapshot:
    """Complete 360-degree ego-relative traffic awareness per highway lane."""

    timestamp_s: float
    ego_lane_index: int
    lanes: dict[int, LaneOccupancy] = field(default_factory=dict)
    min_all_round_clearance_m: float = float("inf")
    health: SurroundSensorHealth = field(default_factory=SurroundSensorHealth)


def nearest_lane_index(y: float, lane_centers: Sequence[float] = (10.6, 6.875, 3.2)) -> int:
    return int(min(range(len(lane_centers)), key=lambda i: abs(float(y) - float(lane_centers[i]))))


def assess_surround_zones(
    now_s: float,
    ego: VehicleState,
    active_tracks: Sequence[Any],
    health: SurroundSensorHealth,
    lane_centers: Sequence[float] = (10.6, 6.875, 3.2),
    lane_half_width_m: float = 1.925,
    side_lon_window_m: tuple[float, float] = (-7.5, 8.5),
    conservative_half_len_m: float = 2.6,
) -> SurroundPerceptionSnapshot:
    """Aggregate persistent radar tracks + proximity sensors into per-lane occupancy & TTC."""
    ego_lane_idx = nearest_lane_index(float(ego.y), lane_centers)
    ch, sh = math.cos(float(ego.heading)), math.sin(float(ego.heading))
    # Ego longitudinal scalar speed along forward unit vector (ch, sh)
    ego_v_lon = float(ego.vx) * ch + float(ego.vy) * sh
    ego_half_len = 0.5 * float(getattr(ego, "length", 4.93))

    lanes: dict[int, LaneOccupancy] = {}
    for li, ly in enumerate(lane_centers):
        lanes[li] = LaneOccupancy(lane_index=li, lane_y=float(ly))

    # Determine directional blind-zone sensor readiness
    # At heading ~ pi (-X): lane_y < ego.y (toward y=3.2) is Ego LEFT; lane_y > ego.y (toward y=10.6) is Ego RIGHT.
    left_unit_x, left_unit_y = -sh, ch
    for li, occ in lanes.items():
        if li == ego_lane_idx:
            occ.blind_zone_status = "CLEAR" if health.is_fresh(now_s) and health.front_ok else "UNKNOWN"
            continue
        dy_w = occ.lane_y - float(ego.y)
        signed_left = dy_w * left_unit_y  # >0 means Ego's left
        side_name = "left" if signed_left > 0.0 else "right"
        if health.blind_zone_coverage_ok(now_s, side_name):
            occ.blind_zone_status = "CLEAR"
        else:
            occ.blind_zone_status = "UNKNOWN"

    # Also enforce physical side/rear proximity sensors directly (ignoring fixed road-edge guardrails)
    ego_half_wid = 0.5 * float(getattr(ego, "width", 1.86))
    rb = getattr(ego, "road_bounds", None)
    if health.is_fresh(now_s):
        for li, occ in lanes.items():
            if li == ego_lane_idx:
                continue
            signed_left = (occ.lane_y - float(ego.y)) * left_unit_y
            prox = health.side_dist_left_m if signed_left > 0.0 else health.side_dist_right_m
            if prox is not None and math.isfinite(float(prox)) and float(prox) < 2.2:
                ray_sign_y = left_unit_y if signed_left > 0.0 else -left_unit_y
                hit_y = float(ego.y) + (ego_half_wid + float(prox)) * ray_sign_y
                if rb is not None and (hit_y <= float(rb[0]) + 0.55 or hit_y >= float(rb[1]) - 0.55):
                    continue
                occ.side_occupied = True
                occ.side_min_clearance_m = min(occ.side_min_clearance_m, float(prox))
                occ.blind_zone_status = "OCCUPIED"
        if health.rear_dist_m is not None and math.isfinite(float(health.rear_dist_m)) and float(health.rear_dist_m) < 9.5:
            lanes[ego_lane_idx].rear_gap_m = min(lanes[ego_lane_idx].rear_gap_m, float(health.rear_dist_m))

    min_clr = float("inf")
    for tr in active_tracks:
        tx = float(getattr(tr, "x", float("nan")))
        ty = float(getattr(tr, "y", float("nan")))
        tvx = float(getattr(tr, "vx", float("nan")))
        tvy = float(getattr(tr, "vy", float("nan")))
        if not all(math.isfinite(v) for v in (tx, ty, tvx, tvy)):
            continue
        hits = int(getattr(tr, "hits", 0))
        if hits < 3:
            continue
        conf = float(getattr(tr, "confidence", 0.5))

        # Ignore separated opposite carriageway targets
        if ty < 0.0 and (tvx * ch + tvy * sh) < -0.5:
            continue

        t_v_lon = tvx * ch + tvy * sh
        dx = tx - float(ego.x)
        dy = ty - float(ego.y)
        long_s = dx * ch + dy * sh
        center_dist = math.hypot(dx, dy)
        min_clr = min(min_clr, max(0.0, center_dist - ego_half_len - conservative_half_len_m))

        # Operational control uses a fixed conservative target half-length (no SUMO metadata leakage).
        bumper_margin = ego_half_len + conservative_half_len_m
        tid = int(getattr(tr, "track_id", -1))

        # Assign to any highway lane whose center envelope it overlaps (wide trucks/lane straddlers affect both)
        for li, occ in lanes.items():
            lat_diff = abs(ty - occ.lane_y)
            if lat_diff > (lane_half_width_m + 0.55):
                continue
            occ.vehicle_count += 1
            if occ.lane_index != ego_lane_idx and -40.0 <= long_s <= 45.0:
                occ.track_confidence = min(occ.track_confidence, conf)

            # Side blind zone overlap requires >= 5 radar hits (50 ms) to ignore transient pitch glints
            if hits >= 5 and side_lon_window_m[0] <= long_s <= side_lon_window_m[1]:
                occ.side_occupied = True
                occ.side_min_clearance_m = min(occ.side_min_clearance_m, max(0.0, abs(dy) - 1.9))
                occ.blind_zone_status = "OCCUPIED"
            if long_s >= 0.0:
                gap = max(0.0, long_s - bumper_margin)
                rel_v = ego_v_lon - t_v_lon  # >0 means closing on front target
                ttc = (gap / rel_v) if rel_v > 0.25 else float("inf")
                if gap < occ.front_gap_m:
                    occ.front_gap_m = gap
                    occ.front_speed_mps = t_v_lon
                    occ.front_rel_speed_mps = rel_v
                    occ.front_ttc_s = ttc
                    occ.front_track_id = tid
            else:
                gap_r = max(0.0, (-long_s) - bumper_margin)
                closing_r = t_v_lon - ego_v_lon  # >0 means rear vehicle catching Ego
                ttc_r = (gap_r / closing_r) if closing_r > 0.25 else float("inf")
                if gap_r < occ.rear_gap_m:
                    occ.rear_gap_m = gap_r
                    occ.rear_speed_mps = t_v_lon
                    occ.rear_closing_speed_mps = closing_r
                    occ.rear_ttc_s = ttc_r
                    occ.rear_track_id = tid

    return SurroundPerceptionSnapshot(
        timestamp_s=float(now_s),
        ego_lane_index=ego_lane_idx,
        lanes=lanes,
        min_all_round_clearance_m=min_clr,
        health=health,
    )
