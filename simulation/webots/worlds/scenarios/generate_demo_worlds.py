"""Generate dedicated non-destructive 3D recording worlds for ROADWISE Webots demos.

Uses validated `roadwise_traffic_cl_controller` and deterministic SUMO traffic so
the ego vehicle is genuinely controlled by ROADWISE in every 3D Webots clip
(lane keeping + adaptive following; no faked autonomous overtaking).
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.webots.worlds.scenarios.generate_p7_traffic_worlds import _write_sumo_dir
from simulation.webots.worlds.scenarios.generate_scenarios import EgoSpawnExclusion, validate_world_sumo_spawns

WORLDS_DIR = PROJECT_ROOT / "simulation" / "webots" / "worlds"

DEMO_SPECS = [
    ("roadwise_p7_stage_e_mixed.wbt", "roadwise_demo_mixed_3d.wbt", "chase"),
    ("roadwise_p7_stage_c_following.wbt", "roadwise_demo_following_3d.wbt", "chase"),
    ("roadwise_p7_stage_d_brake.wbt", "roadwise_demo_braking_3d.wbt", "rear_side"),
    ("roadwise_p7_stage_e_mixed.wbt", "roadwise_demo_wide_3d.wbt", "wide"),
]

DIRECTOR_BLOCK = """
DEF ROADWISE_DEMO_DIRECTOR Robot {{
  name "roadwise_demo_director"
  controller "roadwise_demo_director"
  customData "{preset}"
  supervisor TRUE
}}
"""


def _expand_wide_demo_sumo(net_dir: Path) -> None:
    """Populate a rich, deterministic mixed-traffic highway corridor for the Wide clip."""
    rou = (
        "<routes>\n"
        '  <vType id="w_car" accel="2.2" decel="6.0" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="11.5" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="w_moto" accel="3.0" decel="5.0" sigma="0.0" length="2.8" width="0.9" minGap="2.0" maxSpeed="13.5" guiShape="motorcycle" vClass="motorcycle" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="w_truck" accel="1.0" decel="4.0" sigma="0.0" length="8.0" width="2.4" minGap="4.0" maxSpeed="8.8" guiShape="truck" vClass="truck" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="w_bus" accel="1.0" decel="4.0" sigma="0.0" length="10.0" width="2.5" minGap="4.5" maxSpeed="9.2" guiShape="bus" vClass="bus" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <vType id="w_opp_car" accel="2.0" decel="5.0" sigma="0.0" length="4.8" width="1.9" minGap="3.0" maxSpeed="12.5" lcStrategic="0.0" lcSpeedGain="0.0" lcKeepRight="0.0" lcCooperative="0.0"/>\n'
        '  <route id="1" edges="0"/>\n'
        '  <route id="0" edges="1"/>\n'
        # Forward carriageways (same -X direction around Ego spawn x=-120 <-> pos=120)
        '  <vehicle id="w_lead_car" type="w_car" route="1" depart="0" departLane="2" departPos="165.00" departSpeed="9.5"/>\n'
        '  <vehicle id="w_truck_left" type="w_truck" route="1" depart="0" departLane="1" departPos="172.00" departSpeed="8.6"/>\n'
        '  <vehicle id="w_moto_right" type="w_moto" route="1" depart="0" departLane="3" departPos="165.00" departSpeed="12.0"/>\n'
        '  <vehicle id="w_bus_left_ahead" type="w_bus" route="1" depart="0" departLane="1" departPos="206.00" departSpeed="9.0"/>\n'
        '  <vehicle id="w_car_right_ahead" type="w_car" route="1" depart="0" departLane="3" departPos="192.00" departSpeed="10.0"/>\n'
        '  <vehicle id="w_car_ahead_lane2" type="w_car" route="1" depart="0" departLane="2" departPos="198.00" departSpeed="10.2"/>\n'
        '  <vehicle id="w_truck_right_far" type="w_truck" route="1" depart="0" departLane="3" departPos="228.00" departSpeed="8.8"/>\n'
        '  <vehicle id="w_car_behind_left" type="w_car" route="1" depart="0" departLane="1" departPos="72.00" departSpeed="10.2"/>\n'
        '  <vehicle id="w_moto_behind_right" type="w_moto" route="1" depart="0" departLane="3" departPos="72.00" departSpeed="11.8"/>\n'
        # Opposite carriageway vehicles moving past Ego (valid SUMO lanes 1, 2, 3)
        '  <vehicle id="w_opp_car_1" type="w_opp_car" route="0" depart="0" departLane="1" departPos="4760.00" departSpeed="11.5"/>\n'
        '  <vehicle id="w_opp_truck_1" type="w_truck" route="0" depart="0" departLane="2" departPos="4720.00" departSpeed="8.5"/>\n'
        '  <vehicle id="w_opp_bus_1" type="w_bus" route="0" depart="0" departLane="3" departPos="4670.00" departSpeed="9.0"/>\n'
        "</routes>\n"
    )
    add = (
        "<additional>\n"
        '  <variableSpeedSign id="vss_wide" lanes="0_2">\n'
        '    <step time="0.0" speed="9.5"/>\n'
        '    <step time="10.0" speed="7.5"/>\n'
        '    <step time="17.0" speed="9.2"/>\n'
        "  </variableSpeedSign>\n"
        "</additional>\n"
    )
    _write_sumo_dir(net_dir, rou, add)


def generate_demo_worlds() -> list[Path]:
    created: list[Path] = []
    for src_name, dst_name, cam_preset in DEMO_SPECS:
        src = WORLDS_DIR / src_name
        if not src.is_file():
            raise FileNotFoundError(f"Missing source world: {src}")
        text = src.read_text(encoding="utf-8")
        # Remove unused TOP_CAMERA overlay node in demo recording worlds ONLY so no blank HUD box renders
        text = re.sub(
            r"\n  sensorsSlotTop \[\s*DEF TOP_CAMERA Camera \{.*?\n  \]",
            "\n  sensorsSlotTop [\n  ]",
            text,
            flags=re.DOTALL,
        )
        if 'controller "roadwise_demo_director"' not in text:
            text = text.rstrip() + "\n" + DIRECTOR_BLOCK.format(preset=cam_preset)

        dst = WORLDS_DIR / dst_name
        dst.write_text(text, encoding="utf-8")

        src_net_dir = WORLDS_DIR / (src_name[:-4] + "_net")
        dst_net_dir = WORLDS_DIR / (dst_name[:-4] + "_net")
        if dst_net_dir.exists():
            shutil.rmtree(dst_net_dir)
        if dst_name == "roadwise_demo_wide_3d.wbt":
            _expand_wide_demo_sumo(dst_net_dir)
        elif src_net_dir.is_dir():
            shutil.copytree(src_net_dir, dst_net_dir)

        validate_world_sumo_spawns(dst, EgoSpawnExclusion())
        created.append(dst)
    return created


if __name__ == "__main__":
    for p in generate_demo_worlds():
        print("Created:", p)
