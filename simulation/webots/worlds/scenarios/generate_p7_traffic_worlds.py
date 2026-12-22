"""Generate deterministic Webots + SUMO worlds for P7 Stages C, D, and E.

Preserves all P0-P7 Stage A/B worlds intact. Removes static clutter props
(WEBOTS_VEHICLE1/2 and TrafficCones) so all obstacles are genuine physical SUMO
traffic actors seen via Webots 76.5 GHz radar and tracked on channel 0.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.webots.worlds.scenarios.generate_scenarios import (
    BASE_CFG,
    BASE_WBT,
    EgoSpawnExclusion,
    _build_highway_net_xml,
    _build_sumocfg_xml,
    validate_world_sumo_spawns,
)

WORLDS_DIR = PROJECT_ROOT / "simulation" / "webots" / "worlds"

STAGE_C_PROFILES = {
    "c1_constant": {
        "desc": "Constant lead vehicle speed (8.0 m/s)",
        "lead_pos": 165.0,
        "lead_speed": 8.0,
        "decel": 4.5,
        "add_xml": (
            "<additional>\n"
            '  <variableSpeedSign id="vss_stage_c" lanes="0_2">\n'
            '    <step time="0.0" speed="8.0"/>\n'
            "  </variableSpeedSign>\n"
            "</additional>\n"
        ),
    },
    "c2_gradual_decel": {
        "desc": "Lead gradual deceleration (9.5 -> 6.5 -> 3.8 m/s)",
        "lead_pos": 165.0,
        "lead_speed": 9.5,
        "decel": 2.0,
        "add_xml": (
            "<additional>\n"
            '  <variableSpeedSign id="vss_stage_c" lanes="0_2">\n'
            '    <step time="0.0" speed="9.5"/>\n'
            '    <step time="7.0" speed="6.5"/>\n'
            '    <step time="13.0" speed="3.8"/>\n'
            "  </variableSpeedSign>\n"
            "</additional>\n"
        ),
    },
    "c3_sudden_stop": {
        "desc": "Lead sudden braking to complete stop (9.5 -> 0.0 m/s at t=8.5s)",
        "lead_pos": 165.0,
        "lead_speed": 9.5,
        "decel": 6.5,
        "add_xml": (
            "<additional>\n"
            '  <variableSpeedSign id="vss_stage_c" lanes="0_2">\n'
            '    <step time="0.0" speed="9.5"/>\n'
            '    <step time="8.5" speed="0.0"/>\n'
            "  </variableSpeedSign>\n"
            "</additional>\n"
        ),
    },
    "c4_restart": {
        "desc": "Lead stops (t=6.0s) and safely restarts (t=13.5s -> 8.0 m/s)",
        "lead_pos": 165.0,
        "lead_speed": 9.5,
        "decel": 6.5,
        "add_xml": (
            "<additional>\n"
            '  <variableSpeedSign id="vss_stage_c" lanes="0_2">\n'
            '    <step time="0.0" speed="9.5"/>\n'
            '    <step time="6.0" speed="0.0"/>\n'
            '    <step time="13.5" speed="8.0"/>\n'
            "  </variableSpeedSign>\n"
            "</additional>\n"
        ),
    },
}


def _remove_top_level_block(text: str, header_prefix: str) -> str:
    pattern = "\n" + header_prefix + " {"
    idx = text.find(pattern)
    if idx == -1:
        return text
    brace_start = text.find("{", idx)
    if brace_start == -1:
        return text
    depth = 0
    pos = brace_start
    while pos < len(text):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = pos + 1
                while end < len(text) and text[end] in "\r\n":
                    end += 1
                return text[: idx + 1] + text[end:]
        pos += 1
    return text


def _build_traffic_cl_wbt(title: str) -> str:
    raw = BASE_WBT.read_text(encoding="utf-8")
    marker = "\nDEF SUMO_VEHICLE0 Solid {"
    idx = raw.find(marker)
    if idx != -1:
        raw = raw[:idx] + "\n"

    for blk in (
        "DEF WEBOTS_VEHICLE1 RangeRoverSportSVRSimple",
        "DEF WEBOTS_VEHICLE2 Solid",
        "TrafficCone",
        "TrafficCone",
        "TrafficCone",
    ):
        raw = _remove_top_level_block(raw, blk)

    raw = raw.replace('title "Highway overtake"', f'title "{title}"', 1)
    raw = raw.replace('controller "roadwise_controller"', 'controller "roadwise_traffic_cl_controller"', 1)
    raw = raw.replace(
        "SumoInterface {\n  gui FALSE\n  radius 250\n  laneChangeDelay 4\n}",
        "SumoInterface {\n  gui FALSE\n  maxVehicles 120\n  step 100\n  radius 250\n  laneChangeDelay 3\n}",
    )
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
    old_vp = re.search(r"\nViewpoint\s*\{.*?\n\}", raw, re.DOTALL)
    if old_vp is not None:
        raw = (
            raw[: old_vp.start()]
            + "\nViewpoint {\n"
            + "  orientation 0.08528277688299951 0.04475102797397983 -0.9953512914857731 2.8168366661369832\n"
            + "  position -108.5 10.2 5.4\n"
            + "  near 1\n"
            + '  follow "vehicle"\n'
            + "  followSmoothness 0.08\n"
            + "}"
            + raw[old_vp.end() :]
        )
    return raw


def _write_sumo_dir(net_dir: Path, rou_xml: str, add_xml: str | None) -> None:
    net_dir.mkdir(parents=True, exist_ok=True)
    (net_dir / "sumo.net.xml").write_text(_build_highway_net_xml(), encoding="utf-8")
    (net_dir / "sumo.rou.xml").write_text(rou_xml, encoding="utf-8")
    if add_xml is not None:
        (net_dir / "sumo.add.xml").write_text(add_xml, encoding="utf-8")
    elif (net_dir / "sumo.add.xml").is_file():
        (net_dir / "sumo.add.xml").unlink()
    cfg_txt = _build_sumocfg_xml(BASE_CFG.read_text(encoding="utf-8"), add_xml is not None)
    (net_dir / "sumo.sumocfg").write_text(cfg_txt, encoding="utf-8")


def configure_stage_c_world(profile_name: str = "c4_restart") -> Path:
    if profile_name not in STAGE_C_PROFILES:
        raise ValueError(f"Unknown Stage C profile: {profile_name}")
    prof = STAGE_C_PROFILES[profile_name]
    wbt_path = WORLDS_DIR / "roadwise_p7_stage_c_following.wbt"
    net_dir = WORLDS_DIR / "roadwise_p7_stage_c_following_net"
    wbt_path.write_text(_build_traffic_cl_wbt(f"ROADWISE P7 Stage C ({profile_name})"), encoding="utf-8")

    rou = (
        "<routes>\n"
        '  <vType id="p7c_lead" accel="2.2" decel="{decel}" emergencyDecel="7.5" sigma="0.0" '
        'length="4.8" width="1.9" minGap="3.0" maxSpeed="14.0" '
        'lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <vehicle id="p7c_lead_car" type="p7c_lead" route="1" depart="0" '
        'departLane="2" departPos="{pos:.2f}" departSpeed="{spd:.2f}"/>\n'
        "</routes>\n"
    ).format(decel=prof["decel"], pos=prof["lead_pos"], spd=prof["lead_speed"])

    _write_sumo_dir(net_dir, rou, prof["add_xml"])
    validate_world_sumo_spawns(wbt_path, EgoSpawnExclusion())
    return wbt_path


def configure_stage_d_worlds() -> dict[str, Path]:
    paths: dict[str, Path] = {}

    # D1: Cut-in into ego lane (faster car passes slow truck in lane 1 and cuts closely in front of ego)
    wbt_d1 = WORLDS_DIR / "roadwise_p7_stage_d_cutin.wbt"
    wbt_d1.write_text(_build_traffic_cl_wbt("ROADWISE P7 Stage D1 (Cut-In)"), encoding="utf-8")
    rou_d1 = (
        "<routes>\n"
        '  <vType id="d1_truck" accel="1.0" decel="4.0" sigma="0.0" length="8.0" width="2.4" minGap="4.0" maxSpeed="4.0" guiShape="truck" vClass="truck" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="d1_cutin_car" accel="2.5" decel="5.0" sigma="0.0" length="4.8" width="1.9" minGap="2.0" maxSpeed="7.8" lcStrategic="1.0" lcCooperative="0.0" lcSpeedGain="40.0" lcKeepRight="0.0" lcAssertive="5.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <vehicle id="d1_slow_truck" type="d1_truck" route="1" depart="0" departLane="1" departPos="206.00" departSpeed="4.0"/>\n'
        '  <vehicle id="d1_cutin_car" type="d1_cutin_car" route="1" depart="0" departLane="1" departPos="166.00" departSpeed="7.8"/>\n'
        "</routes>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p7_stage_d_cutin_net", rou_d1, None)
    validate_world_sumo_spawns(wbt_d1, EgoSpawnExclusion())
    paths["d1_cutin"] = wbt_d1

    # D2: Lead vehicle sudden braking with adjacent vehicles occupying blind zones
    wbt_d2 = WORLDS_DIR / "roadwise_p7_stage_d_brake.wbt"
    wbt_d2.write_text(_build_traffic_cl_wbt("ROADWISE P7 Stage D2 (Sudden Braking)"), encoding="utf-8")
    rou_d2 = (
        "<routes>\n"
        '  <vType id="d2_lead" accel="2.0" decel="6.5" emergencyDecel="8.0" sigma="0.0" length="4.8" width="1.9" minGap="2.5" maxSpeed="10.0" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="d2_adj" accel="1.5" decel="4.0" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="9.5" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <vehicle id="d2_lead_car" type="d2_lead" route="1" depart="0" departLane="2" departPos="165.00" departSpeed="9.5"/>\n'
        '  <vehicle id="d2_adj_left" type="d2_adj" route="1" depart="0" departLane="1" departPos="168.00" departSpeed="9.0"/>\n'
        '  <vehicle id="d2_adj_right" type="d2_adj" route="1" depart="0" departLane="3" departPos="170.00" departSpeed="9.0"/>\n'
        "</routes>\n"
    )
    add_d2 = (
        "<additional>\n"
        '  <variableSpeedSign id="vss_d2" lanes="0_2">\n'
        '    <step time="0.0" speed="9.5"/>\n'
        '    <step time="7.5" speed="1.0"/>\n'
        '    <step time="16.0" speed="7.5"/>\n'
        "  </variableSpeedSign>\n"
        "</additional>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p7_stage_d_brake_net", rou_d2, add_d2)
    validate_world_sumo_spawns(wbt_d2, EgoSpawnExclusion())
    paths["d2_sudden_brake"] = wbt_d2

    # D3: Vehicle ahead in ego lane approaches slow blocker and changes lanes AWAY into lane 1 while ego follows
    wbt_d3 = WORLDS_DIR / "roadwise_p7_stage_d_cutout.wbt"
    wbt_d3.write_text(_build_traffic_cl_wbt("ROADWISE P7 Stage D3 (Lane Change Away)"), encoding="utf-8")
    rou_d3 = (
        "<routes>\n"
        '  <vType id="d3_away" accel="2.0" decel="4.0" sigma="0.0" length="4.8" width="1.9" minGap="2.5" maxSpeed="8.8" lcStrategic="1.0" lcCooperative="0.0" lcSpeedGain="40.0" lcKeepRight="0.0" lcAssertive="5.0"/>\n'
        '  <vType id="d3_down" accel="1.5" decel="4.0" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="4.8" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <vehicle id="d3_away_car" type="d3_away" route="1" depart="0" departLane="2" departPos="165.00" departSpeed="8.5"/>\n'
        '  <vehicle id="d3_downstream_car" type="d3_down" route="1" depart="0" departLane="2" departPos="206.00" departSpeed="4.8"/>\n'
        "</routes>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p7_stage_d_cutout_net", rou_d3, None)
    validate_world_sumo_spawns(wbt_d3, EgoSpawnExclusion())
    paths["d3_lane_away"] = wbt_d3

    # D4: Controlled merging vehicle (0_3 closes at t=4.5s -> merges into ego lane 0_2 ahead of ego)
    wbt_d4 = WORLDS_DIR / "roadwise_p7_stage_d_merge.wbt"
    wbt_d4.write_text(_build_traffic_cl_wbt("ROADWISE P7 Stage D4 (Controlled Merge)"), encoding="utf-8")
    rou_d4 = (
        "<routes>\n"
        '  <vType id="d4_merge" accel="2.0" decel="4.5" sigma="0.0" length="4.8" width="1.9" minGap="2.5" maxSpeed="7.2" lcStrategic="5.0" lcCooperative="0.5" lcKeepRight="0.0" lcSpeedGain="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <vehicle id="d4_merge_car" type="d4_merge" route="1" depart="0" departLane="3" departPos="165.00" departSpeed="7.2"/>\n'
        "</routes>\n"
    )
    add_d4 = (
        "<additional>\n"
        '  <rerouter id="d4_merge_rerouter" edges="0">\n'
        '    <interval begin="4.5" end="26.0">\n'
        '      <closingLaneReroute id="0_3" disallow="all"/>\n'
        "    </interval>\n"
        "  </rerouter>\n"
        "</additional>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p7_stage_d_merge_net", rou_d4, add_d4)
    validate_world_sumo_spawns(wbt_d4, EgoSpawnExclusion())
    paths["d4_merging"] = wbt_d4

    return paths


def configure_stage_e_world() -> Path:
    wbt_e = WORLDS_DIR / "roadwise_p7_stage_e_mixed.wbt"
    wbt_e.write_text(_build_traffic_cl_wbt("ROADWISE P7 Stage E (Mixed Traffic Following)"), encoding="utf-8")
    rou_e = (
        "<routes>\n"
        '  <vType id="e_car" accel="2.2" decel="6.0" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="11.0" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="e_moto" accel="3.0" decel="5.0" sigma="0.0" length="2.8" width="0.9" minGap="2.0" maxSpeed="12.5" guiShape="motorcycle" vClass="motorcycle" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="e_truck" accel="1.0" decel="4.0" sigma="0.0" length="8.0" width="2.4" minGap="4.0" maxSpeed="8.5" guiShape="truck" vClass="truck" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="e_bus" accel="1.0" decel="4.0" sigma="0.0" length="10.0" width="2.5" minGap="4.5" maxSpeed="9.0" guiShape="bus" vClass="bus" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <route id="0" edges="1"/>\n'
        '  <vehicle id="e_lead_car" type="e_car" route="1" depart="0" departLane="2" departPos="165.00" departSpeed="9.5"/>\n'
        '  <vehicle id="e_truck_left" type="e_truck" route="1" depart="0" departLane="1" departPos="172.00" departSpeed="8.2"/>\n'
        '  <vehicle id="e_moto_right" type="e_moto" route="1" depart="0" departLane="3" departPos="165.00" departSpeed="11.5"/>\n'
        '  <vehicle id="e_bus_left_ahead" type="e_bus" route="1" depart="0" departLane="1" departPos="210.00" departSpeed="8.5"/>\n'
        '  <vehicle id="e_car_right_ahead" type="e_car" route="1" depart="0" departLane="3" departPos="195.00" departSpeed="9.2"/>\n'
        '  <vehicle id="e_opp_car" type="e_car" route="0" depart="0" departLane="2" departPos="4760.00" departSpeed="11.0"/>\n'
        "</routes>\n"
    )
    add_e = (
        "<additional>\n"
        '  <variableSpeedSign id="vss_e" lanes="0_2">\n'
        '    <step time="0.0" speed="9.5"/>\n'
        '    <step time="7.5" speed="2.0"/>\n'
        '    <step time="14.0" speed="8.5"/>\n'
        "  </variableSpeedSign>\n"
        "</additional>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p7_stage_e_mixed_net", rou_e, add_e)
    validate_world_sumo_spawns(wbt_e, EgoSpawnExclusion())
    return wbt_e


if __name__ == "__main__":
    p = configure_stage_c_world("c1_constant")
    print("Configured Stage C:", p)
