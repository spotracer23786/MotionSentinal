"""Generate low, medium, high, and dense_mixed SUMO scenarios & Webots worlds.

Preserves the original roadwise_highway.wbt and roadwise_highway_net/ untouched.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import shutil
import xml.etree.ElementTree as ET


WORLDS_DIR = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = Path(__file__).resolve().parent
BASE_WBT = WORLDS_DIR / "roadwise_highway.wbt"
BASE_NET = WORLDS_DIR / "roadwise_highway_net" / "sumo.net.xml"
BASE_CFG = WORLDS_DIR / "roadwise_highway_net" / "sumo.sumocfg"

EGO_SPAWN_X = -120.0
EGO_SPAWN_Y = 6.875
EGO_SPAWN_LENGTH = 4.93
EGO_SPAWN_WIDTH = 1.86

# Exclusion buffer around ego's world spawn position (metres).
DEFAULT_EXCLUSION_FRONT_M = 35.0   # ahead of ego along -X
DEFAULT_EXCLUSION_REAR_M = 35.0    # behind ego along +X
DEFAULT_EXCLUSION_LAT_M = 2.5      # extra lateral margin outside ego footprint

VTYPE_DIMENSIONS = {
    "car": (4.8, 1.9),
    "motorcycle": (2.8, 0.9),
    "bus": (10.0, 2.5),
    "truck": (8.0, 2.4),
    "trailer": (14.0, 2.5),
}


@dataclass(frozen=True)
class EgoSpawnExclusion:
    ego_x: float = EGO_SPAWN_X
    ego_y: float = EGO_SPAWN_Y
    ego_length: float = EGO_SPAWN_LENGTH
    ego_width: float = EGO_SPAWN_WIDTH
    front_margin_m: float = DEFAULT_EXCLUSION_FRONT_M
    rear_margin_m: float = DEFAULT_EXCLUSION_REAR_M
    lat_margin_m: float = DEFAULT_EXCLUSION_LAT_M

    @property
    def x_min(self) -> float:
        return self.ego_x - 0.5 * self.ego_length - self.front_margin_m

    @property
    def x_max(self) -> float:
        return self.ego_x + 0.5 * self.ego_length + self.rear_margin_m

    def overlaps(self, cx: float, cy: float, length: float, width: float) -> bool:
        x_clear = (cx + 0.5 * length < self.x_min) or (cx - 0.5 * length > self.x_max)
        lat_limit = 0.5 * (self.ego_width + width) + self.lat_margin_m
        y_clear = abs(cy - self.ego_y) >= lat_limit
        return not (x_clear or y_clear)


SCENARIOS = {
    "low": {
        "scenario_id": "P4_low_density",
        "world_name": "roadwise_dense_low",
        "seed": 42,
        "initial_per_dir": 150,  # 10 veh/km/lane across 3 lanes * 5 km
        "insert_interval_s": 1.0,
        "weights": [("car", 1.0)],
    },
    "medium": {
        "scenario_id": "P4_medium_density",
        "world_name": "roadwise_dense_medium",
        "seed": 42,
        "initial_per_dir": 375,  # 25 veh/km/lane
        "insert_interval_s": 0.40,
        "weights": [("car", 0.78), ("motorcycle", 0.10), ("truck", 0.06), ("bus", 0.06)],
    },
    "high": {
        "scenario_id": "S1_high_density",
        "world_name": "roadwise_dense_high",
        "seed": 42,
        "initial_per_dir": 675,  # 45 veh/km/lane
        "insert_interval_s": 0.22,
        "weights": [("car", 0.80), ("motorcycle", 0.08), ("truck", 0.06), ("bus", 0.06)],
        "description": "High-density multi-lane highway traffic (675 veh/dir, ~45 veh/km/lane).",
        "expected_trigger_time_s": None,
        "acceptance_criteria": {
            "min_sim_duration_s": 20.0,
            "min_active_tracks_max": 12,
            "min_detection_rate": 0.60,
            "min_track_continuity": 0.50,
            "max_p95_latency_ms": 100.0,
        },
    },
    "moto_cutin": {
        "scenario_id": "S2_moto_cutin",
        "world_name": "roadwise_p5_moto_cutin",
        "seed": 43,
        "initial_per_dir": 120,
        "insert_interval_s": 1.2,
        "weights": [("car", 0.70), ("motorcycle", 0.15), ("truck", 0.15)],
        "scripted_clear_range": (110.0, 320.0),
        "extra_vtypes_xml": (
            '  <vType id="p5_moto_cutin" accel="3.0" decel="5.0" sigma="0.0" length="2.8" width="0.9" minGap="1.5" maxSpeed="17.5" guiShape="motorcycle" vClass="motorcycle" lcStrategic="1.0" lcCooperative="0.0" lcSpeedGain="2.5" lcKeepRight="0.0" lcAssertive="2.5"/>\n'
            '  <vType id="p5_slow_truck" accel="1.0" decel="4.0" sigma="0.0" length="8.0" width="2.4" minGap="4.0" maxSpeed="11.5" guiShape="truck" vClass="truck" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>'
        ),
        "scripted_vehicles": [
            {"id": "p5_slow_truck_lead", "type": "p5_slow_truck", "route": "1", "depart": "0", "departLane": "1", "departPos": "275.00", "departSpeed": "11.5", "role": "blocking_slow_truck", "vehicle_class": "truck"},
            {"id": "p5_slow_truck_1", "type": "p5_slow_truck", "route": "1", "depart": "0", "departLane": "1", "departPos": "235.00", "departSpeed": "11.5", "role": "slow_truck_overtaken", "vehicle_class": "truck"},
            {"id": "p5_moto_cutin", "type": "p5_moto_cutin", "route": "1", "depart": "0", "departLane": "1", "departPos": "172.00", "departSpeed": "17.5", "role": "cutting_in_motorcycle", "vehicle_class": "motorcycle"},
        ],
        "description": "Fast motorcycle closes on slow truck in lane 0_1 and cuts left into ego lane 0_2 ahead of ego.",
        "expected_trigger_time_s": 5.5,
        "acceptance_criteria": {
            "min_sim_duration_s": 20.0,
            "min_detection_rate": 0.65,
            "min_track_continuity": 0.55,
            "max_p95_latency_ms": 100.0,
            "require_key_actors_detected": True,
            "require_risk_detection": True,
        },
    },
    "sudden_brake": {
        "scenario_id": "S3_sudden_braking",
        "world_name": "roadwise_p5_sudden_brake",
        "seed": 44,
        "initial_per_dir": 120,
        "insert_interval_s": 1.2,
        "weights": [("car", 0.80), ("truck", 0.10), ("motorcycle", 0.10)],
        "scripted_clear_range": (110.0, 320.0),
        "extra_vtypes_xml": (
            '  <vType id="p5_lead_brake" accel="2.2" decel="6.5" emergencyDecel="8.0" sigma="0.0" length="4.8" width="1.9" minGap="2.5" maxSpeed="17.0" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>'
        ),
        "scripted_vehicles": [
            {"id": "p5_lead_brake", "type": "p5_lead_brake", "route": "1", "depart": "0", "departLane": "2", "departPos": "174.00", "departSpeed": "17.0", "role": "sudden_braking_lead", "vehicle_class": "car"},
        ],
        "add_xml": (
            '<additional>\n'
            '  <variableSpeedSign id="vss_sudden_brake" lanes="0_2">\n'
            '    <step time="0.0" speed="17.0"/>\n'
            '    <step time="7.5" speed="3.5"/>\n'
            '    <step time="14.5" speed="14.0"/>\n'
            '  </variableSpeedSign>\n'
            '</additional>\n'
        ),
        "description": "Lead car in ego lane abruptly decelerates from 17.0 m/s to 3.5 m/s at t=7.5s via SUMO variableSpeedSign.",
        "expected_trigger_time_s": 7.5,
        "acceptance_criteria": {
            "min_sim_duration_s": 20.0,
            "min_detection_rate": 0.65,
            "min_track_continuity": 0.55,
            "max_p95_latency_ms": 100.0,
            "require_key_actors_detected": True,
            "require_risk_detection": True,
        },
    },
    "lane_changes": {
        "scenario_id": "S4_multi_lane_changes",
        "world_name": "roadwise_p5_lane_changes",
        "seed": 45,
        "initial_per_dir": 150,
        "insert_interval_s": 1.0,
        "weights": [("car", 0.65), ("bus", 0.15), ("truck", 0.15), ("motorcycle", 0.05)],
        "scripted_clear_range": (110.0, 360.0),
        "extra_vtypes_xml": (
            '  <vType id="p5_slow_bus_lc" accel="1.0" decel="4.0" sigma="0.0" length="10.0" width="2.5" minGap="4.0" maxSpeed="11.0" guiShape="bus" vClass="bus" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
            '  <vType id="p5_slow_truck_lc" accel="1.0" decel="4.0" sigma="0.0" length="8.0" width="2.4" minGap="4.0" maxSpeed="11.5" guiShape="truck" vClass="truck" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
            '  <vType id="p5_car_left_lc" accel="2.5" decel="4.5" sigma="0.0" length="4.8" width="1.9" minGap="2.0" maxSpeed="20.5" lcStrategic="2.5" lcCooperative="0.0" lcSpeedGain="50.0" lcKeepRight="0.0" lcAssertive="5.0"/>\n'
            '  <vType id="p5_car_right_lc" accel="2.5" decel="4.5" sigma="0.0" length="4.8" width="1.9" minGap="2.0" maxSpeed="21.0" lcStrategic="2.5" lcCooperative="0.0" lcSpeedGain="0.0" lcKeepRight="5.0" lcAssertive="5.0"/>'
        ),
        "scripted_vehicles": [
            {"id": "p5_slow_bus_1", "type": "p5_slow_bus_lc", "route": "1", "depart": "0", "departLane": "1", "departPos": "235.00", "departSpeed": "11.0", "role": "slow_bus_lane1", "vehicle_class": "bus"},
            {"id": "p5_car_left_1", "type": "p5_car_left_lc", "route": "1", "depart": "0", "departLane": "1", "departPos": "178.00", "departSpeed": "20.5", "role": "car_overtaking_left_1_to_2", "vehicle_class": "car"},
            {"id": "p5_slow_truck_1", "type": "p5_slow_truck_lc", "route": "1", "depart": "0", "departLane": "3", "departPos": "245.00", "departSpeed": "11.5", "role": "slow_truck_lane3", "vehicle_class": "truck"},
            {"id": "p5_car_right_1", "type": "p5_car_right_lc", "route": "1", "depart": "0", "departLane": "3", "departPos": "188.00", "departSpeed": "21.0", "role": "car_overtaking_right_3_to_2", "vehicle_class": "car"},
            {"id": "p5_slow_bus_2", "type": "p5_slow_bus_lc", "route": "1", "depart": "0", "departLane": "1", "departPos": "330.00", "departSpeed": "11.0", "role": "downstream_slow_bus", "vehicle_class": "bus"},
            {"id": "p5_car_left_2", "type": "p5_car_left_lc", "route": "1", "depart": "0", "departLane": "1", "departPos": "275.00", "departSpeed": "20.5", "role": "downstream_overtaking_car", "vehicle_class": "car"},
        ],
        "description": "Bidirectional multi-lane overtaking involving faster cars weaving past slower buses and trucks.",
        "expected_trigger_time_s": 5.5,
        "acceptance_criteria": {
            "min_sim_duration_s": 20.0,
            "min_detection_rate": 0.65,
            "min_track_continuity": 0.50,
            "max_p95_latency_ms": 100.0,
            "require_key_actors_detected": True,
        },
    },
    "merging": {
        "scenario_id": "S5_vehicle_merging",
        "world_name": "roadwise_p5_merging",
        "seed": 46,
        "initial_per_dir": 120,
        "insert_interval_s": 1.2,
        "weights": [("car", 0.70), ("truck", 0.15), ("motorcycle", 0.15)],
        "scripted_clear_range": (110.0, 320.0),
        "extra_vtypes_xml": (
            '  <vType id="p5_merge_moto" accel="3.0" decel="5.0" sigma="0.0" length="2.8" width="0.9" minGap="1.5" maxSpeed="15.5" guiShape="motorcycle" vClass="motorcycle" lcStrategic="3.0" lcCooperative="0.5" lcKeepRight="0.0" lcSpeedGain="0.0"/>\n'
            '  <vType id="p5_merge_car" accel="2.2" decel="4.5" sigma="0.0" length="4.8" width="1.9" minGap="2.5" maxSpeed="14.5" lcStrategic="3.0" lcCooperative="0.5" lcKeepRight="0.0" lcSpeedGain="0.0"/>\n'
            '  <vType id="p5_merge_truck" accel="1.2" decel="4.0" sigma="0.0" length="8.0" width="2.4" minGap="4.0" maxSpeed="13.0" guiShape="truck" vClass="truck" lcStrategic="3.0" lcCooperative="0.5" lcKeepRight="0.0" lcSpeedGain="0.0"/>'
        ),
        "scripted_vehicles": [
            {"id": "p5_merge_moto", "type": "p5_merge_moto", "route": "1", "depart": "0", "departLane": "3", "departPos": "166.00", "departSpeed": "15.5", "role": "merging_motorcycle", "vehicle_class": "motorcycle"},
            {"id": "p5_merge_car", "type": "p5_merge_car", "route": "1", "depart": "0", "departLane": "3", "departPos": "196.00", "departSpeed": "14.5", "role": "merging_car", "vehicle_class": "car"},
            {"id": "p5_merge_truck", "type": "p5_merge_truck", "route": "1", "depart": "0", "departLane": "3", "departPos": "228.00", "departSpeed": "13.0", "role": "merging_truck", "vehicle_class": "truck"},
        ],
        "add_xml": (
            '<additional>\n'
            '  <rerouter id="p5_merge_rerouter" edges="0">\n'
            '    <interval begin="6.0" end="26.0">\n'
            '      <closingLaneReroute id="0_3" disallow="all"/>\n'
            '    </interval>\n'
            '  </rerouter>\n'
            '</additional>\n'
        ),
        "description": "Right lane 0_3 closes at t=6.0s via SUMO closingLaneReroute, forcing motorcycle, car, and truck to merge into ego lane.",
        "expected_trigger_time_s": 6.0,
        "acceptance_criteria": {
            "min_sim_duration_s": 20.0,
            "min_detection_rate": 0.65,
            "min_track_continuity": 0.50,
            "max_p95_latency_ms": 100.0,
            "require_key_actors_detected": True,
        },
    },
    "occlusion": {
        "scenario_id": "S6_radar_occlusion",
        "world_name": "roadwise_p5_occlusion",
        "seed": 47,
        "initial_per_dir": 90,
        "insert_interval_s": 1.5,
        "weights": [("car", 0.80), ("bus", 0.10), ("truck", 0.10)],
        "scripted_clear_range": (110.0, 320.0),
        "extra_vtypes_xml": (
            '  <vType id="p5_blocker_trailer" accel="1.0" decel="3.8" sigma="0.0" length="14.0" width="2.5" minGap="4.0" maxSpeed="15.5" guiShape="truck" vClass="trailer" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
            '  <vType id="p5_occluded_car" accel="2.5" decel="4.5" sigma="0.0" length="4.8" width="1.9" minGap="2.0" maxSpeed="17.5" lcStrategic="2.0" lcCooperative="0.0" lcSpeedGain="10.0" lcKeepRight="0.0" lcAssertive="5.0"/>\n'
            '  <vType id="p5_occ_trigger_truck" accel="1.0" decel="4.0" sigma="0.0" length="8.0" width="2.4" minGap="4.0" maxSpeed="13.0" guiShape="truck" vClass="truck" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>'
        ),
        "scripted_vehicles": [
            {"id": "p5_blocker_trailer", "type": "p5_blocker_trailer", "route": "1", "depart": "0", "departLane": "2", "departPos": "174.00", "departSpeed": "15.5", "role": "occluding_trailer", "vehicle_class": "trailer"},
            {"id": "p5_occluded_car", "type": "p5_occluded_car", "route": "1", "depart": "0", "departLane": "1", "departPos": "196.00", "departSpeed": "16.5", "role": "occluded_target_car", "vehicle_class": "car"},
            {"id": "p5_occ_trigger_truck", "type": "p5_occ_trigger_truck", "route": "1", "depart": "0", "departLane": "2", "departPos": "240.00", "departSpeed": "13.0", "role": "downstream_slow_truck", "vehicle_class": "truck"},
        ],
        "add_xml": (
            '<additional>\n'
            '  <rerouter id="p5_occlusion_rerouter" edges="0">\n'
            '    <interval begin="5.5" end="10.0">\n'
            '      <closingLaneReroute id="0_1" disallow="all"/>\n'
            '      <closingLaneReroute id="0_3" disallow="all"/>\n'
            '    </interval>\n'
            '  </rerouter>\n'
            '</additional>\n'
        ),
        "description": "Target car moves from lane 1 into lane 2 ahead of wide trailer [5.5s, 10.0s], triggering Webots physical radar occlusion and reacquisition.",
        "expected_trigger_time_s": 5.5,
        "acceptance_criteria": {
            "min_sim_duration_s": 20.0,
            "min_detection_rate": 0.55,
            "min_track_continuity": 0.45,
            "max_p95_latency_ms": 100.0,
            "require_key_actors_detected": True,
            "require_occlusion_observed": True,
            "occluded_actor_id": "p5_occluded_car",
            "min_occlusion_steps": 2,
        },
    },
    "dense_mixed": {
        "scenario_id": "S7_dense_mixed",
        "world_name": "roadwise_dense_highway",
        "seed": 48,
        "initial_per_dir": 675,  # 45 veh/km/lane
        "insert_interval_s": 0.22,
        "weights": [
            ("car", 0.55),
            ("motorcycle", 0.20),
            ("bus", 0.10),
            ("truck", 0.08),
            ("trailer", 0.07),
        ],
        "description": "Dense mixed highway traffic (675 veh/dir across cars, motorcycles, buses, trucks, trailers).",
        "expected_trigger_time_s": None,
        "acceptance_criteria": {
            "min_sim_duration_s": 20.0,
            "min_active_tracks_max": 12,
            "min_detection_rate": 0.60,
            "min_track_continuity": 0.45,
            "max_p95_latency_ms": 100.0,
        },
    },
}


VTYPES_XML = """  <vType id="car" accel="2.2" decel="4.5" sigma="0.5" length="4.8" minGap="3.0" maxSpeed="30.0" speedFactor="1.0" speedDev="0.12" lcStrategic="1.5" lcCooperative="0.7" lcSpeedGain="1.5"/>
  <vType id="motorcycle" accel="3.0" decel="5.0" sigma="0.4" length="2.8" minGap="1.5" maxSpeed="32.0" speedFactor="1.08" speedDev="0.12" guiShape="motorcycle" vClass="motorcycle" lcStrategic="1.8" lcSpeedGain="2.5"/>
  <vType id="bus" accel="1.0" decel="4.0" sigma="0.6" length="10.0" minGap="5.0" maxSpeed="22.0" speedFactor="0.95" speedDev="0.08" guiShape="bus" vClass="bus"/>
  <vType id="truck" accel="1.0" decel="4.0" sigma="0.5" length="8.0" minGap="5.0" maxSpeed="23.0" speedFactor="0.95" speedDev="0.08" guiShape="truck" vClass="truck"/>
  <vType id="trailer" accel="0.8" decel="3.8" sigma="0.6" length="14.0" minGap="6.0" maxSpeed="21.0" speedFactor="0.90" speedDev="0.06" guiShape="truck" vClass="trailer"/>"""


def _build_highway_net_xml() -> str:
    """Raise drivable lane speed limit from 13.90 m/s to 30.00 m/s for highway variation."""
    raw = BASE_NET.read_text(encoding="utf-8")
    # Keep pedestrian lanes (index="0") at 13.90; raise disallow="pedestrian" lanes to 30.00.
    return re.sub(
        r'(disallow="pedestrian"\s+speed=")13\.90(")',
        r'\g<1>30.00\g<2>',
        raw,
    )


def _pick_type(rng: random.Random, weights: list[tuple[str, float]]) -> str:
    types, probs = zip(*weights)
    return rng.choices(types, weights=probs, k=1)[0]


def parse_sumo_net_lanes(net_xml_text: str) -> dict[tuple[str, int], tuple[tuple[float, float], tuple[float, float], float]]:
    """Return {(edge_id, lane_index): (world_start_xy, world_end_xy, length)}."""
    root = ET.fromstring(net_xml_text)
    loc = root.find("location")
    ox, oy = (0.0, 0.0)
    if loc is not None and loc.attrib.get("netOffset"):
        parts = [float(v) for v in loc.attrib["netOffset"].split(",")]
        ox, oy = parts[0], parts[1]

    lanes: dict[tuple[str, int], tuple[tuple[float, float], tuple[float, float], float]] = {}
    for edge in root.findall("edge"):
        edge_id = edge.attrib["id"]
        for lane in edge.findall("lane"):
            idx = int(lane.attrib["index"])
            length = float(lane.attrib["length"])
            shape_pts = []
            for token in lane.attrib["shape"].strip().split():
                xs, ys = token.split(",")
                shape_pts.append((float(xs) - ox, float(ys) - oy))
            if len(shape_pts) >= 2:
                lanes[(edge_id, idx)] = (shape_pts[0], shape_pts[-1], length)
    return lanes


def sumo_spawn_to_world_box(
    lane_geom: tuple[tuple[float, float], tuple[float, float], float],
    depart_pos: float,
    veh_length: float,
    veh_width: float,
) -> tuple[float, float, float, float]:
    """Convert SUMO (lane_geom, departPos=front_bumper) to Webots center box (cx, cy, L, W)."""
    (sx, sy), (ex, ey), total_len = lane_geom
    ux = (ex - sx) / total_len
    uy = (ey - sy) / total_len
    center_s = float(depart_pos) - 0.5 * float(veh_length)
    cx = sx + center_s * ux
    cy = sy + center_s * uy
    return (cx, cy, float(veh_length), float(veh_width))


def _redistribute_positions(
    count: int,
    pos_min: float,
    pos_max: float,
    blocked_interval: tuple[float, float] | None,
) -> list[float]:
    """Place ``count`` vehicles uniformly outside ``blocked_interval`` without dropping any."""
    if count <= 0:
        return []
    if blocked_interval is None:
        step = (pos_max - pos_min) / count
        return [pos_max - (k + 0.5) * step for k in range(count)]

    b_lo, b_hi = blocked_interval
    segs = []
    if b_lo > pos_min:
        segs.append((pos_min, min(b_lo, pos_max)))
    if b_hi < pos_max:
        segs.append((max(b_hi, pos_min), pos_max))

    lengths = [max(0.0, hi - lo) for lo, hi in segs]
    total_avail = sum(lengths)
    if total_avail <= 0.0:
        raise ValueError("No valid lane length remaining outside ego exclusion zone")

    raw_counts = [count * (seg_len / total_avail) for seg_len in lengths]
    seg_counts = [int(math.floor(c)) for c in raw_counts]
    remainder = count - sum(seg_counts)
    if remainder > 0:
        order = sorted(
            range(len(segs)),
            key=lambda idx: raw_counts[idx] - seg_counts[idx],
            reverse=True,
        )
        for idx in order[:remainder]:
            seg_counts[idx] += 1

    positions: list[float] = []
    for (lo, hi), seg_n in zip(segs, seg_counts):
        if seg_n <= 0:
            continue
        step = (hi - lo) / seg_n
        for k in range(seg_n):
            positions.append(hi - (k + 0.5) * step)
    positions.sort(reverse=True)
    return positions


def validate_sumo_routes(
    net_xml_text: str,
    routes_xml_text: str,
    exclusion: EgoSpawnExclusion | None = None,
) -> dict:
    """Validate that no SUMO spawn overlaps ego's exclusion zone or adjacent vehicles."""
    excl = exclusion or EgoSpawnExclusion()
    lanes = parse_sumo_net_lanes(net_xml_text)
    root = ET.fromstring(routes_xml_text)

    route_edges = {
        r.attrib["id"]: r.attrib["edges"].strip().split()[0]
        for r in root.findall("route")
    }
    vtype_dims = dict(VTYPE_DIMENSIONS)
    for vt in root.findall("vType"):
        vid = vt.attrib["id"]
        length = float(vt.attrib.get("length", 4.8))
        width = float(vt.attrib.get("width", VTYPE_DIMENSIONS.get(vid, (4.8, 1.9))[1]))
        vtype_dims[vid] = (length, width)

    t0_boxes_by_lane: dict[tuple[str, int], list[tuple[str, float, float, float]]] = {}
    checked_count = 0

    for veh in root.findall("vehicle"):
        vid = veh.attrib["id"]
        vtype = veh.attrib["type"]
        route_id = veh.attrib["route"]
        edge_id = route_edges[route_id]
        length, width = vtype_dims.get(vtype, (4.8, 1.9))
        depart_s = float(veh.attrib.get("depart", "0"))
        lane_attr = veh.attrib.get("departLane", "1")
        pos_attr = veh.attrib.get("departPos", "base")

        # Determine exact numeric departPos when fixed or at base (0.0 -> rear=0)
        if pos_attr in ("base", "free", "random", "random_free"):
            pos_val = length
        else:
            pos_val = float(pos_attr)

        if lane_attr in ("random", "free", "best", "first"):
            candidate_lanes = [1, 2, 3]
        else:
            candidate_lanes = [int(lane_attr)]

        for lane_idx in candidate_lanes:
            geom = lanes.get((edge_id, lane_idx))
            if geom is None:
                continue
            cx, cy, l_m, w_m = sumo_spawn_to_world_box(geom, pos_val, length, width)
            checked_count += 1
            if depart_s <= 0.5 and excl.overlaps(cx, cy, l_m, w_m):
                raise ValueError(
                    f"SUMO vehicle '{vid}' (type={vtype}, route={route_id}, "
                    f"lane={lane_idx}, departPos={pos_attr}, depart={depart_s}) "
                    f"overlaps ego exclusion zone at world ({cx:.2f}, {cy:.2f})"
                )
            if depart_s == 0.0 and lane_attr not in ("random", "free", "best", "first"):
                t0_boxes_by_lane.setdefault((edge_id, lane_idx), []).append(
                    (vid, cx, length, pos_val)
                )

    for (edge_id, lane_idx), items in t0_boxes_by_lane.items():
        items.sort(key=lambda it: it[1])
        for i in range(len(items) - 1):
            id_a, cx_a, len_a, _ = items[i]
            id_b, cx_b, len_b, _ = items[i + 1]
            if (cx_a + 0.5 * len_a) > (cx_b - 0.5 * len_b) + 1e-6:
                raise ValueError(
                    f"SUMO vehicles '{id_a}' and '{id_b}' overlap on edge={edge_id} "
                    f"lane={lane_idx} at x={cx_a:.2f} / {cx_b:.2f}"
                )

    return {
        "checked_spawns": checked_count,
        "t0_vehicles": sum(len(v) for v in t0_boxes_by_lane.values()),
    }


def _build_routes_xml(
    spec: dict,
    net_xml_text: str,
    seed: int = 42,
    sim_duration_s: int = 1800,
    exclusion: EgoSpawnExclusion | None = None,
) -> str:
    excl = exclusion or EgoSpawnExclusion()
    lanes = parse_sumo_net_lanes(net_xml_text)
    route_to_edge = {"0": "1", "1": "0"}
    max_veh_len = max(VTYPE_DIMENSIONS[t][0] for t, _ in spec["weights"])
    max_veh_wid = max(VTYPE_DIMENSIONS[t][1] for t, _ in spec["weights"])

    rng = random.Random(seed)
    lines = [
        '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">',
        '  <route id="0" edges="1"/>',
        '  <route id="1" edges="0"/>',
        VTYPES_XML,
    ]
    if spec.get("extra_vtypes_xml"):
        lines.append(spec["extra_vtypes_xml"])

    for sv in spec.get("scripted_vehicles") or ():
        lines.append(
            f'  <vehicle id="{sv["id"]}" type="{sv["type"]}" route="{sv["route"]}" '
            f'depart="{sv["depart"]}" departLane="{sv["departLane"]}" '
            f'departPos="{sv["departPos"]}" departSpeed="{sv["departSpeed"]}"/>'
        )

    veh_id = 0
    per_dir = int(spec["initial_per_dir"])
    weights = spec["weights"]
    clear_range = spec.get("scripted_clear_range")

    # Distribute t=0 vehicles evenly across the 3 drivable lanes (indices 1, 2, 3)
    # on each 5000 m carriageway, redistributing around ego's exclusion zone
    # (and scripted interaction window where present) without deleting vehicles.
    for route_id in ("1", "0"):
        edge_id = route_to_edge[route_id]
        per_lane = per_dir // 3
        for lane_idx in (1, 2, 3):
            geom = lanes[(edge_id, lane_idx)]
            (sx, sy), (ex, ey), total_len = geom
            ux = (ex - sx) / total_len

            blocked = None
            lat_limit = 0.5 * (excl.ego_width + max_veh_wid) + excl.lat_margin_m
            if abs(sy - excl.ego_y) < lat_limit and abs(ux + 1.0) < 1e-6:
                b_lo = max(25.0, -excl.x_max)
                b_hi = min(4985.0, -excl.x_min + max_veh_len)
                if b_hi > b_lo:
                    blocked = (b_lo, b_hi)

            if clear_range is not None and route_id == "1":
                c_lo, c_hi = float(clear_range[0]), float(clear_range[1])
                if blocked is None:
                    blocked = (c_lo, c_hi)
                else:
                    blocked = (min(blocked[0], c_lo), max(blocked[1], c_hi))

            depart_positions = _redistribute_positions(
                per_lane, pos_min=25.0, pos_max=4985.0, blocked_interval=blocked
            )
            for depart_pos in depart_positions:
                vtype = _pick_type(rng, weights)
                lines.append(
                    f'  <vehicle id="{veh_id}" type="{vtype}" route="{route_id}" '
                    f'depart="0" departLane="{lane_idx}" departPos="{depart_pos:.2f}" '
                    f'departSpeed="max"/>'
                )
                veh_id += 1

    # Continuous traffic inflow
    interval = float(spec["insert_interval_s"])
    count = int(sim_duration_s / interval)
    for i in range(count):
        t = (i + 1) * interval
        route_id = "1" if (i % 2 == 0) else "0"
        vtype = _pick_type(rng, weights)
        lines.append(
            f'  <vehicle id="{veh_id}" type="{vtype}" route="{route_id}" '
            f'depart="{t:.2f}" departLane="random" departSpeed="max"/>'
        )
        veh_id += 1

    lines.append("</routes>")
    return "\n".join(lines) + "\n"


def _build_dense_wbt(scenario_label: str) -> str:
    """Create a dense-traffic Webots world derived from roadwise_highway.wbt."""
    raw = BASE_WBT.read_text(encoding="utf-8")

    # 1. Strip the 50 pre-saved stale SUMO_VEHICLE* blocks (at x=10000) so
    #    SumoSupervisor dynamically spawns up to maxVehicles=200 matching vTypes.
    marker = "\nDEF SUMO_VEHICLE0 Solid {"
    idx = raw.find(marker)
    if idx != -1:
        raw = raw[:idx] + "\n"

    # 2. Update WorldInfo title for clarity
    raw = raw.replace(
        'title "Highway overtake"',
        f'title "ROADWISE Highway ({scenario_label})"',
    )

    # 3. Configure SumoInterface with higher vehicle capacity and 100 ms (10 Hz) step
    raw = raw.replace(
        "SumoInterface {\n  gui FALSE\n  radius 250\n  laneChangeDelay 4\n}",
        "SumoInterface {\n  gui FALSE\n  maxVehicles 200\n  step 100\n  radius 250\n  laneChangeDelay 3\n}",
    )

    # 4. Upgrade Radar range, FOV, and range resolution for dense multi-lane traffic
    raw = raw.replace(
        "        DEF radar Radar {\n"
        "          maxRange 60\n"
        "          horizontalFieldOfView 0.9\n"
        "          verticalFieldOfView 0.07854\n"
        "          minRadialSpeed -100\n"
        "          maxRadialSpeed 40\n"
        "          cellDistance 2",
        "        DEF radar Radar {\n"
        "          maxRange 100\n"
        "          horizontalFieldOfView 1.4\n"
        "          verticalFieldOfView 0.08727\n"
        "          minRadialSpeed -100\n"
        "          maxRadialSpeed 40\n"
        "          cellDistance 1",
    )

    return raw


def validate_world_sumo_spawns(
    world_path: Path,
    exclusion: EgoSpawnExclusion | None = None,
) -> dict:
    """Validate paired SUMO net + route files for ``world_path`` before launching Webots."""
    net_dir = Path(world_path).with_name(f"{Path(world_path).stem}_net")
    net_path = net_dir / "sumo.net.xml"
    rou_path = net_dir / "sumo.rou.xml"
    if not net_path.is_file() or not rou_path.is_file():
        raise FileNotFoundError(f"Missing SUMO network/route files under {net_dir}")
    return validate_sumo_routes(
        net_path.read_text(encoding="utf-8"),
        rou_path.read_text(encoding="utf-8"),
        exclusion=exclusion,
    )


def _build_sumocfg_xml(base_cfg_text: str, has_add_xml: bool) -> str:
    if not has_add_xml:
        return base_cfg_text
    return base_cfg_text.replace(
        '    <route-files value="sumo.rou.xml"/>',
        '    <route-files value="sumo.rou.xml"/>\n    <additional-files value="sumo.add.xml"/>',
    )


def build_scenario_manifest(
    name: str,
    spec: dict,
    net_xml_text: str,
    world_path: Path,
    scen_dir: Path,
) -> dict:
    """Create structured P5 scenario manifest (actors, world/SUMO paths, gates)."""
    lanes = parse_sumo_net_lanes(net_xml_text)
    key_actors = []
    for sv in spec.get("scripted_vehicles") or ():
        vcls = sv.get("vehicle_class", "car")
        length, width = VTYPE_DIMENSIONS.get(vcls, (4.8, 1.9))
        lane_idx = int(sv["departLane"])
        geom = lanes[("0", lane_idx)]
        cx, cy, l_m, w_m = sumo_spawn_to_world_box(
            geom, float(sv["departPos"]), length, width
        )
        key_actors.append(
            {
                "sumo_id": sv["id"],
                "role": sv.get("role", ""),
                "vehicle_class": vcls,
                "length": l_m,
                "width": w_m,
                "initial_lane": f"0_{lane_idx}",
                "initial_world_x": round(cx, 3),
                "initial_world_y": round(cy, 3),
                "initial_speed_mps": float(sv["departSpeed"]),
            }
        )

    def _rel_str(p: Path) -> str:
        try:
            return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return p.as_posix()

    return {
        "scenario_id": spec.get("scenario_id", name),
        "scenario_name": name,
        "seed": int(spec.get("seed", 42)),
        "world_path": _rel_str(world_path),
        "sumo_config_path": _rel_str(scen_dir / "sumo.sumocfg"),
        "ego_spawn": {
            "x": EGO_SPAWN_X,
            "y": EGO_SPAWN_Y,
            "heading_rad": math.pi,
            "length": EGO_SPAWN_LENGTH,
            "width": EGO_SPAWN_WIDTH,
        },
        "initial_per_dir": int(spec["initial_per_dir"]),
        "vehicle_mix": dict(spec["weights"]),
        "description": spec.get("description", ""),
        "expected_trigger_time_s": spec.get("expected_trigger_time_s"),
        "actual_trigger_time_s": None,
        "observed_event_metadata": {},
        "key_actors": key_actors,
        "acceptance_criteria": dict(spec.get("acceptance_criteria") or {}),
    }


def generate_all(
    exclusion: EgoSpawnExclusion | None = None,
    only_names: tuple[str, ...] | None = None,
) -> None:
    excl = exclusion or EgoSpawnExclusion()
    net_xml = _build_highway_net_xml()
    base_cfg = BASE_CFG.read_text(encoding="utf-8")

    for name, spec in SCENARIOS.items():
        if only_names is not None and name not in only_names:
            continue
        seed = int(spec.get("seed", 42))
        routes_xml = _build_routes_xml(spec, net_xml_text=net_xml, seed=seed, exclusion=excl)
        stats = validate_sumo_routes(net_xml, routes_xml, exclusion=excl)
        add_xml = spec.get("add_xml")
        cfg_xml = _build_sumocfg_xml(base_cfg, has_add_xml=bool(add_xml))

        # Write canonical scenario folder under worlds/scenarios/<name>/
        scen_dir = SCENARIOS_DIR / name
        scen_dir.mkdir(parents=True, exist_ok=True)
        (scen_dir / "sumo.net.xml").write_text(net_xml, encoding="utf-8")
        (scen_dir / "sumo.rou.xml").write_text(routes_xml, encoding="utf-8")
        (scen_dir / "sumo.sumocfg").write_text(cfg_xml, encoding="utf-8")
        copy_files = ["sumo.net.xml", "sumo.rou.xml", "sumo.sumocfg"]
        if add_xml:
            (scen_dir / "sumo.add.xml").write_text(add_xml, encoding="utf-8")
            copy_files.append("sumo.add.xml")

        # Write matching Webots world + <world>_net/ directory
        world_name = spec["world_name"]
        net_dir = WORLDS_DIR / f"{world_name}_net"
        net_dir.mkdir(parents=True, exist_ok=True)
        for fname in copy_files:
            shutil.copy2(scen_dir / fname, net_dir / fname)

        wbt_path = WORLDS_DIR / f"{world_name}.wbt"
        wbt_path.write_text(_build_dense_wbt(name), encoding="utf-8")
        validate_world_sumo_spawns(wbt_path, exclusion=excl)

        manifest = build_scenario_manifest(name, spec, net_xml, wbt_path, scen_dir)
        (scen_dir / "scenario_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print(
            f"Generated & validated '{name}' (seed={seed}): {wbt_path.name} + {net_dir.name}/ "
            f"(t0_vehicles={stats['t0_vehicles']}, checked={stats['checked_spawns']})"
        )


if __name__ == "__main__":
    generate_all(only_names=("high", "moto_cutin", "sudden_brake", "lane_changes", "merging", "occlusion", "dense_mixed"))
