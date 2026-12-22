"""Generate dedicated P7 Stage B empty-highway Webots world without disturbing baseline worlds."""

from __future__ import annotations

from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_WORLD = PROJECT_ROOT / "simulation" / "webots" / "worlds" / "roadwise_highway.wbt"
DST_WORLD = PROJECT_ROOT / "simulation" / "webots" / "worlds" / "roadwise_p7_closed_loop_empty.wbt"


def create_stage_b_world() -> Path:
    text = SRC_WORLD.read_text(encoding="utf-8")

    # 1. Remove SumoInterface block cleanly
    text = re.sub(r"SumoInterface\s*\{[^}]*\}\s*", "", text, count=1)

    # 2. Remove static obstacle vehicle WEBOTS_VEHICLE1, WEBOTS_VEHICLE2, and 3 TrafficCones
    text = re.sub(r"DEF WEBOTS_VEHICLE1\s+[^{]+\{[^}]*\}\s*", "", text, count=1)
    text = re.sub(r"DEF WEBOTS_VEHICLE2\s+[^{]+\{[^}]*\}\s*", "", text, count=1)
    text = re.sub(r"TrafficCone\s*\{[^}]*\}\s*", "", text)

    # 3. Assign dedicated Stage B closed-loop controller on WEBOTS_VEHICLE0
    text = text.replace(
        'controller "roadwise_controller"',
        'controller "roadwise_closed_loop_controller"',
        1,
    )

    # 4. Refine Viewpoint for clean demonstration chase camera behind WEBOTS_VEHICLE0 (-120, 6.875) facing -X
    old_vp = re.search(r"Viewpoint\s*\{.*?followSmoothness[^\n]*\n(?:.*?\n)*?\}", text, re.DOTALL)
    if old_vp is not None:
        new_vp = (
            "Viewpoint {\n"
            "  orientation 0.08528277688299951 0.04475102797397983 -0.9953512914857731 2.8168366661369832\n"
            "  position -108.5 10.2 5.4\n"
            "  near 1\n"
            '  follow "vehicle"\n'
            "  followSmoothness 0.08\n"
            "}"
        )
        text = text[:old_vp.start()] + new_vp + text[old_vp.end():]

    # 5. Update WorldInfo title/description cleanly
    text = text.replace(
        'title "Highway overtake"',
        'title "ROADWISE P7 Stage B Empty-Highway Closed-Loop Validation"',
        1,
    )

    DST_WORLD.write_text(text, encoding="utf-8")
    return DST_WORLD


if __name__ == "__main__":
    p = create_stage_b_world()
    print(f"Created Stage B empty closed-loop world: {p}")
