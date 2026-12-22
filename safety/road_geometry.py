"""Road geometry and divided-carriageway semantics for safety risk filtering (P6.3)."""

from dataclasses import dataclass
import math
from typing import Iterable, Optional


@dataclass(frozen=True)
class DividedCarriagewayGeometry:
    """Divided highway geometry separating ego's carriageway from opposite traffic.

    Uses ego's current world pose and heading along with target footprint bounds
    and motion vector relative to the physical divider so that:
      - If ego stays inside the forward carriageway, vehicles completely on the
        opposite side of the physical divider moving in the opposing direction
        without crossing toward the divider are classified ``opposing_separated``.
      - If ego itself crosses the divider or enters an undivided zone, traffic
        remains evaluated normally (never a blind global Y filter).
    """

    drivable_y_min: float = 1.25
    drivable_y_max: float = 12.50
    divider_y: float = 0.0
    divider_half_width: float = 0.5
    lane_half_width: float = 1.925
    opposing_cos_threshold: float = -0.35
    barrier_crossing_vy_limit: float = 1.8

    @property
    def road_bounds(self) -> tuple[float, float]:
        return (self.drivable_y_min, self.drivable_y_max)

    def classify_vehicle(self, ego, target) -> dict:
        """Classify target direction & lane relative to ego and highway divider."""
        ex = float(ego.x)
        ey = float(ego.y)
        eh = float(ego.heading)
        tx = float(target.x)
        ty = float(target.y)
        tvx = float(target.vx)
        tvy = float(target.vy)
        tw = float(getattr(target, "width", 1.9))
        half_tw = 0.5 * tw

        ux, uy = math.cos(eh), math.sin(eh)
        ego_spd = math.hypot(float(ego.vx), float(ego.vy))
        ego_aligned_with_fwd_carriageway = ux < -0.5

        if ey >= self.divider_y + self.divider_half_width and ego_aligned_with_fwd_carriageway:
            ego_side = 1
        elif ey <= self.divider_y - self.divider_half_width and ux > 0.5:
            ego_side = -1
        else:
            ego_side = 0

        opp_clear = (ty + half_tw) < (self.divider_y - self.divider_half_width) if ego_side == 1 else (
            (ty - half_tw) > (self.divider_y + self.divider_half_width) if ego_side == -1 else False
        )

        t_spd = math.hypot(tvx, tvy)
        cos_rel = (tvx * ux + tvy * uy) / t_spd if t_spd > 1.5 else 0.0
        moving_opposing = cos_rel <= self.opposing_cos_threshold

        # Check lateral velocity away from/into divider so barrier-crossing vehicles remain hazards.
        moving_toward_ego_carriageway = (
            (tvy > self.barrier_crossing_vy_limit)
            if ego_side == 1
            else (tvy < -self.barrier_crossing_vy_limit if ego_side == -1 else True)
        )

        # Ignore targets well behind ego or clearly separated across the physical barrier.
        if opp_clear and moving_opposing and not moving_toward_ego_carriageway:
            return {
                "direction": "opposing_separated",
                "lane": "opposing_lane",
                "exclude_from_risk": True,
            }

        if opp_clear and not moving_opposing:
            # Target across divider is stationary/crossing anomaly -> keep evaluated safely.
            return {
                "direction": "opposing_breach_risk",
                "lane": "opposing_lane",
                "exclude_from_risk": False,
            }

        # Same carriageway checks
        in_drivable = (
            (self.drivable_y_min - 0.5) <= ty <= (self.drivable_y_max + 0.5)
            if ego_side == 1
            else True
        )
        if not in_drivable:
            lane = "off_road"
        elif abs(ty - ey) <= self.lane_half_width:
            lane = "ego_lane"
        else:
            lane = "adjacent_lane"

        _ = ego_spd, ex, tx
        return {
            "direction": "same_carriageway",
            "lane": lane,
            "exclude_from_risk": False,
        }


DEFAULT_HIGHWAY_GEOMETRY = DividedCarriagewayGeometry()


def filter_traffic_by_carriageway(
    ego,
    traffic: Iterable,
    road_geometry: Optional[DividedCarriagewayGeometry] = None,
) -> tuple[list, list, list[dict]]:
    """Split traffic into (risk_relevant, opposing_separated, classifications)."""
    traffic_list = list(traffic)
    if road_geometry is None:
        classes = [
            {"direction": "unfiltered", "lane": "unknown", "exclude_from_risk": False}
            for _ in traffic_list
        ]
        return traffic_list, [], classes

    risk_relevant = []
    opposing_separated = []
    classes = []
    for veh in traffic_list:
        info = road_geometry.classify_vehicle(ego, veh)
        classes.append(info)
        if info["exclude_from_risk"]:
            opposing_separated.append(veh)
        else:
            risk_relevant.append(veh)
    return risk_relevant, opposing_separated, classes
