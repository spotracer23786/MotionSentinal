"""Generate isolated Webots + SUMO worlds for P8 autonomous overtaking (Scenarios A-D).

Leaves all validated P7 worlds untouched. Mounts rear_radar (95m), left_bsm_radar (45m),
and right_bsm_radar (45m) alongside existing front radar (100m), sets controller to
`roadwise_p8_overtake_controller` + `p8_surround_radar_bridge`, and attaches the passive
`roadwise_demo_director` chase camera.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.webots.worlds.scenarios.generate_p7_traffic_worlds import _build_traffic_cl_wbt, _write_sumo_dir
from simulation.webots.worlds.scenarios.generate_scenarios import EgoSpawnExclusion, validate_world_sumo_spawns

WORLDS_DIR = PROJECT_ROOT / "simulation" / "webots" / "worlds"

SURROUND_RADARS_BLOCK = """        DEF rear_radar Radar {
          translation -5.20 0 0.25
          rotation 0 0 1 3.14159265
          name "rear_radar"
          maxRange 95
          horizontalFieldOfView 1.5
          verticalFieldOfView 0.08727
          minRadialSpeed -100
          maxRadialSpeed 40
          cellDistance 1
          rangeNoise 0.25
          speedNoise 0.15
          angularNoise 0.002
          frequency 76.5
          transmittedPower 31
          minDetectableSignal -80
          occlusion TRUE
        }
        DEF left_bsm_radar Radar {
          translation -2.91 1.05 0.35
          rotation 0 0 1 2.35
          name "left_bsm_radar"
          maxRange 45
          horizontalFieldOfView 1.6
          verticalFieldOfView 0.08727
          minRadialSpeed -100
          maxRadialSpeed 40
          cellDistance 1
          rangeNoise 0.25
          speedNoise 0.15
          angularNoise 0.002
          frequency 76.5
          transmittedPower 28
          minDetectableSignal -80
          occlusion TRUE
        }
        DEF right_bsm_radar Radar {
          translation -2.91 -1.05 0.35
          rotation 0 0 1 -2.35
          name "right_bsm_radar"
          maxRange 45
          horizontalFieldOfView 1.6
          verticalFieldOfView 0.08727
          minRadialSpeed -100
          maxRadialSpeed 40
          cellDistance 1
          rangeNoise 0.25
          speedNoise 0.15
          angularNoise 0.002
          frequency 76.5
          transmittedPower 28
          minDetectableSignal -80
          occlusion TRUE
        }"""

DIRECTOR_BLOCK = """
DEF ROADWISE_DEMO_DIRECTOR Robot {{
  name "roadwise_demo_director"
  controller "roadwise_demo_director"
  customData "{preset}"
  supervisor TRUE
}}
"""


def _build_p8_wbt(title: str, cam_preset: str = "chase", random_seed: int = 42) -> str:
    raw = _build_traffic_cl_wbt(title)
    raw = raw.replace("  basicTimeStep 10\n", f"  basicTimeStep 10\n  randomSeed {int(random_seed)}\n", 1)
    raw = raw.replace('controller "roadwise_traffic_cl_controller"', 'controller "roadwise_p8_overtake_controller"', 1)
    raw = raw.replace('controller "radar_target_tracker"', 'controller "p8_surround_radar_bridge"', 1)

    # Inject rear_radar, left_bsm_radar, right_bsm_radar right after Emitter inside the surround bridge Robot
    target_em = '        Emitter {\n          name "roadwise_emitter"\n          channel 0\n        }'
    assert target_em in raw, "roadwise_emitter block not found"
    raw = raw.replace(target_em, target_em + "\n" + SURROUND_RADARS_BLOCK, 1)

    # Remove unused TOP_CAMERA overlay so 3D view & recordings stay unobstructed
    raw = re.sub(
        r"\n  sensorsSlotTop \[\s*DEF TOP_CAMERA Camera \{.*?\n  \]",
        "\n  sensorsSlotTop [\n  ]",
        raw,
        flags=re.DOTALL,
    )
    raw = raw.rstrip() + "\n" + DIRECTOR_BLOCK.format(preset=cam_preset)
    return raw


def _seed_wbproj(wbt_path: Path) -> None:
    src_proj = WORLDS_DIR / ".roadwise_demo_mixed_3d.wbproj"
    dst_proj = WORLDS_DIR / f".{wbt_path.stem}.wbproj"
    if src_proj.is_file() and not dst_proj.is_file():
        dst_proj.write_text(src_proj.read_text(encoding="utf-8"), encoding="utf-8")


def generate_p8_worlds() -> dict[str, Path]:
    paths: dict[str, Path] = {}

    # A: Slow Vehicle Overtaking (slow lead car at 5.0 m/s in Lane 2)
    wbt_a = WORLDS_DIR / "roadwise_p8_slow_overtake.wbt"
    wbt_a.write_text(_build_p8_wbt("ROADWISE P8 Scenario A (Slow Vehicle Overtake)", "chase"), encoding="utf-8")
    _seed_wbproj(wbt_a)
    rou_a = (
        "<routes>\n"
        '  <vType id="p8a_slow" accel="1.5" decel="4.5" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="5.0" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <vehicle id="p8a_slow_car" type="p8a_slow" route="1" depart="0" departLane="2" departPos="174.00" departSpeed="5.0"/>\n'
        "</routes>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p8_slow_overtake_net", rou_a, None)
    validate_world_sumo_spawns(wbt_a, EgoSpawnExclusion())
    paths["slow_overtake"] = wbt_a

    # B: Stationary Vehicle Avoidance (stopped vehicle at 0.0 m/s in Lane 2)
    wbt_b = WORLDS_DIR / "roadwise_p8_stationary_avoid.wbt"
    wbt_b.write_text(_build_p8_wbt("ROADWISE P8 Scenario B (Stationary Vehicle Avoidance)", "chase"), encoding="utf-8")
    _seed_wbproj(wbt_b)
    rou_b = (
        "<routes>\n"
        '  <vType id="p8b_stopped" accel="0.1" decel="5.0" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="0.01" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <vehicle id="p8b_stopped_car" type="p8b_stopped" route="1" depart="0" departLane="2" departPos="185.00" departSpeed="0.0"/>\n'
        "</routes>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p8_stationary_avoid_net", rou_b, None)
    validate_world_sumo_spawns(wbt_b, EgoSpawnExclusion())
    paths["stationary_avoid"] = wbt_b

    # D: Unsafe Overtaking Rejection (slow lead + fast rear vehicle approaching from behind in Lane 3!)
    wbt_d = WORLDS_DIR / "roadwise_p8_unsafe_reject.wbt"
    wbt_d.write_text(_build_p8_wbt("ROADWISE P8 Scenario D (Unsafe Overtake Rejection)", "rear_side"), encoding="utf-8")
    _seed_wbproj(wbt_d)
    rou_d = (
        "<routes>\n"
        '  <vType id="p8d_slow" accel="1.5" decel="4.5" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="5.0" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="p8d_fast" accel="2.5" decel="5.0" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="19.5" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <vehicle id="p8d_slow_car" type="p8d_slow" route="1" depart="0" departLane="2" departPos="174.00" departSpeed="5.0"/>\n'
        '  <vehicle id="p8d_fast_rear" type="p8d_fast" route="1" depart="0" departLane="3" departPos="72.00" departSpeed="19.5"/>\n'
        "</routes>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p8_unsafe_reject_net", rou_d, None)
    validate_world_sumo_spawns(wbt_d, EgoSpawnExclusion())
    paths["unsafe_reject"] = wbt_d

    # C: Dense Mixed-Traffic Overtaking (wait through passing gap, overtake slow car + truck cleanly)
    wbt_c = WORLDS_DIR / "roadwise_p8_dense_overtake.wbt"
    wbt_c.write_text(_build_p8_wbt("ROADWISE P8 Scenario C (Dense Traffic Overtaking)", "rear_side"), encoding="utf-8")
    _seed_wbproj(wbt_c)
    rou_c = (
        "<routes>\n"
        '  <vType id="p8c_slow" accel="1.5" decel="4.5" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="5.0" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="p8c_fast" accel="2.5" decel="5.0" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="17.5" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="p8c_truck" accel="1.0" decel="4.0" sigma="0.0" length="8.0" width="2.4" minGap="4.0" maxSpeed="5.5" guiShape="truck" vClass="truck" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="p8c_bus" accel="1.0" decel="4.0" sigma="0.0" length="10.0" width="2.5" minGap="4.5" maxSpeed="8.0" guiShape="bus" vClass="bus" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="p8c_moto" accel="3.0" decel="5.0" sigma="0.0" length="2.8" width="0.9" minGap="2.0" maxSpeed="15.0" guiShape="motorcycle" vClass="motorcycle" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <route id="0" edges="1"/>\n'
        '  <vehicle id="p8c_slow_car" type="p8c_slow" route="1" depart="0" departLane="2" departPos="174.00" departSpeed="5.0"/>\n'
        '  <vehicle id="p8c_blocker_fast" type="p8c_fast" route="1" depart="0" departLane="3" departPos="72.00" departSpeed="17.5"/>\n'
        '  <vehicle id="p8c_truck_right" type="p8c_truck" route="1" depart="0" departLane="1" departPos="172.00" departSpeed="5.5"/>\n'
        '  <vehicle id="p8c_bus_right_far" type="p8c_bus" route="1" depart="0" departLane="1" departPos="215.00" departSpeed="8.0"/>\n'
        '  <vehicle id="p8c_moto_ahead_pass" type="p8c_moto" route="1" depart="0" departLane="3" departPos="210.00" departSpeed="15.0"/>\n'
        '  <vehicle id="p8c_opp_car" type="p8c_fast" route="0" depart="0" departLane="2" departPos="4760.00" departSpeed="13.0"/>\n'
        "</routes>\n"
    )
    _write_sumo_dir(WORLDS_DIR / "roadwise_p8_dense_overtake_net", rou_c, None)
    validate_world_sumo_spawns(wbt_c, EgoSpawnExclusion())
    paths["dense_overtake"] = wbt_c

    return paths


if __name__ == "__main__":
    for k, p in generate_p8_worlds().items():
        print("Created P8 world:", k, p)
