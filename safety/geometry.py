"""2D oriented bounding-box (OBB) footprint clearance and road-boundary checks."""

import math
from typing import Optional, Tuple

import numpy as np


# Realistic dimensions (length, width) in metres matching SUMO & Webots protos.
VEHICLE_CLASS_DIMENSIONS = {
    "ego": (4.93, 1.86),
    "car": (4.8, 1.9),
    "motorcycle": (2.8, 0.9),
    "bus": (10.0, 2.5),
    "truck": (8.0, 2.4),
    "trailer": (14.0, 2.5),
    "unknown": (4.8, 1.9),
}


def dimensions_for_class(vehicle_class: str) -> Tuple[float, float]:
    """Return default (length, width) in metres for a vehicle class."""
    return VEHICLE_CLASS_DIMENSIONS.get(
        str(vehicle_class).lower(), VEHICLE_CLASS_DIMENSIONS["unknown"]
    )


def obb_corners(
    x: float, y: float, heading: float, length: float, width: float
) -> Tuple[Tuple[float, float], ...]:
    """Return the 4 world-frame corners of an oriented rectangle."""
    hl = 0.5 * max(0.1, float(length))
    hw = 0.5 * max(0.1, float(width))
    c = math.cos(heading)
    s = math.sin(heading)

    # Local corners: (+hl, +hw), (+hl, -hw), (-hl, -hw), (-hl, +hw)
    lx_c = hl * c
    lx_s = hl * s
    wy_c = hw * c
    wy_s = hw * s

    return (
        (x + lx_c - wy_s, y + lx_s + wy_c),
        (x + lx_c + wy_s, y + lx_s - wy_c),
        (x - lx_c + wy_s, y - lx_s - wy_c),
        (x - lx_c - wy_s, y - lx_s + wy_c),
    )


def _axes_from_heading(heading: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    c = math.cos(heading)
    s = math.sin(heading)
    return (c, s), (-s, c)


def _sat_overlap(
    corners_a: Tuple[Tuple[float, float], ...],
    corners_b: Tuple[Tuple[float, float], ...],
    axes: Tuple[Tuple[float, float], ...],
) -> bool:
    for ax, ay in axes:
        projs_a = [px * ax + py * ay for px, py in corners_a]
        projs_b = [px * ax + py * ay for px, py in corners_b]
        if max(projs_a) < min(projs_b) or max(projs_b) < min(projs_a):
            return False
    return True


def _point_to_segment_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def obb_distance(
    x1: float,
    y1: float,
    heading1: float,
    length1: float,
    width1: float,
    x2: float,
    y2: float,
    heading2: float,
    length2: float,
    width2: float,
) -> float:
    """Exact Euclidean surface-to-surface distance between two 2D OBBs (0.0 if overlapping)."""
    hx1 = 0.5 * float(length1)
    hy1 = 0.5 * float(width1)
    hx2 = 0.5 * float(length2)
    hy2 = 0.5 * float(width2)
    h1 = float(heading1)
    h2 = float(heading2)
    dx = float(x2) - float(x1)
    dy = float(y2) - float(y1)
    c1 = math.cos(h1)
    s1 = math.sin(h1)
    dx_a = dx * c1 + dy * s1
    dy_a = -dx * s1 + dy * c1

    dh = h2 - h1
    sd = math.sin(dh)
    # Exact closed-form O(1) path when headings are aligned or anti-aligned (mod pi).
    if abs(sd) < 1e-7:
        d_lon = abs(dx_a) - (hx1 + hx2)
        d_lat = abs(dy_a) - (hy1 + hy2)
        if d_lon <= 0.0 and d_lat <= 0.0:
            return 0.0
        return math.hypot(max(0.0, d_lon), max(0.0, d_lat))

    cd = math.cos(dh)
    acd = abs(cd)
    asd = abs(sd)

    # Exact 4-axis SAT overlap test without tuple/corner allocations.
    if (
        abs(dx_a) <= hx1 + hx2 * acd + hy2 * asd
        and abs(dy_a) <= hy1 + hx2 * asd + hy2 * acd
    ):
        c2 = math.cos(h2)
        s2 = math.sin(h2)
        dx_b = dx * c2 + dy * s2
        dy_b = -dx * s2 + dy * c2
        if (
            abs(dx_b) <= hx2 + hx1 * acd + hy1 * asd
            and abs(dy_b) <= hy2 + hx1 * asd + hy1 * acd
        ):
            return 0.0
    else:
        c2 = math.cos(h2)
        s2 = math.sin(h2)
        dx_b = dx * c2 + dy * s2
        dy_b = -dx * s2 + dy * c2

    # Disjoint convex boxes: closest points involve at least one vertex on A or B,
    # and distance from a vertex to the other box equals distance to its local AABB.
    ux_a = hx2 * cd
    uy_a = hx2 * sd
    vx_a = -hy2 * sd
    vy_a = hy2 * cd
    best_sq = float("inf")
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            gx = abs(dx_a + sx * ux_a + sy * vx_a) - hx1
            gy = abs(dy_a + sx * uy_a + sy * vy_a) - hy1
            if gx < 0.0:
                gx = 0.0
            if gy < 0.0:
                gy = 0.0
            d2 = gx * gx + gy * gy
            if d2 < best_sq:
                best_sq = d2

    neg_dx_b = -dx_b
    neg_dy_b = -dy_b
    ux_b = hx1 * cd
    uy_b = -hx1 * sd
    vx_b = hy1 * sd
    vy_b = hy1 * cd
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            gx = abs(neg_dx_b + sx * ux_b + sy * vx_b) - hx2
            gy = abs(neg_dy_b + sx * uy_b + sy * vy_b) - hy2
            if gx < 0.0:
                gx = 0.0
            if gy < 0.0:
                gy = 0.0
            d2 = gx * gx + gy * gy
            if d2 < best_sq:
                best_sq = d2

    return math.sqrt(best_sq)


def obb_clearance(
    state_a,
    state_b,
    pos_a: Optional[Tuple[float, float]] = None,
    pos_b: Optional[Tuple[float, float]] = None,
) -> float:
    """Return surface-to-surface OBB clearance between two VehicleStates."""
    x1, y1 = pos_a if pos_a is not None else (float(state_a.x), float(state_a.y))
    x2, y2 = pos_b if pos_b is not None else (float(state_b.x), float(state_b.y))
    l1 = float(getattr(state_a, "length", 4.8))
    w1 = float(getattr(state_a, "width", 1.9))
    l2 = float(getattr(state_b, "length", 4.8))
    w2 = float(getattr(state_b, "width", 1.9))
    return obb_distance(
        x1,
        y1,
        float(state_a.heading),
        l1,
        w1,
        x2,
        y2,
        float(state_b.heading),
        l2,
        w2,
    )


def footprint_within_road_bounds(
    x: float,
    y: float,
    heading: float,
    length: float,
    width: float,
    y_min: float,
    y_max: float,
) -> bool:
    """Return True if all 4 corners of the vehicle footprint stay within [y_min, y_max]."""
    for _, cy in obb_corners(x, y, heading, length, width):
        if cy < y_min or cy > y_max:
            return False
    return True


_OBB_SIGNS = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=np.float64)


def obb_distance_batch(
    x1, y1, h1, l1, w1,
    x2, y2, h2, l2, w2,
) -> np.ndarray:
    """Exact vectorized Euclidean surface-to-surface distance between broadcastable 2D OBBs.

    Mathematically identical to scalar ``obb_distance`` across arbitrary NumPy shapes.
    """
    x1_a, y1_a, h1_a, l1_a, w1_a, x2_a, y2_a, h2_a, l2_a, w2_a = np.broadcast_arrays(
        np.asarray(x1, dtype=np.float64),
        np.asarray(y1, dtype=np.float64),
        np.asarray(h1, dtype=np.float64),
        np.asarray(l1, dtype=np.float64),
        np.asarray(w1, dtype=np.float64),
        np.asarray(x2, dtype=np.float64),
        np.asarray(y2, dtype=np.float64),
        np.asarray(h2, dtype=np.float64),
        np.asarray(l2, dtype=np.float64),
        np.asarray(w2, dtype=np.float64),
    )
    out_shape = x1_a.shape
    out = np.zeros(out_shape, dtype=np.float64)

    hx1 = 0.5 * l1_a
    hy1 = 0.5 * w1_a
    hx2 = 0.5 * l2_a
    hy2 = 0.5 * w2_a

    dx = x2_a - x1_a
    dy = y2_a - y1_a
    c1 = np.cos(h1_a)
    s1 = np.sin(h1_a)
    dx_a = dx * c1 + dy * s1
    dy_a = -dx * s1 + dy * c1

    dh = h2_a - h1_a
    sd = np.sin(dh)
    aligned = np.abs(sd) < 1e-7

    if np.any(aligned):
        d_lon = np.maximum(0.0, np.abs(dx_a[aligned]) - (hx1[aligned] + hx2[aligned]))
        d_lat = np.maximum(0.0, np.abs(dy_a[aligned]) - (hy1[aligned] + hy2[aligned]))
        out[aligned] = np.hypot(d_lon, d_lat)

    non_aligned = ~aligned
    if not np.any(non_aligned):
        return out

    cd = np.cos(dh[non_aligned])
    sd_na = sd[non_aligned]
    acd = np.abs(cd)
    asd = np.abs(sd_na)

    dx_na = dx[non_aligned]
    dy_na = dy[non_aligned]
    dxa_na = dx_a[non_aligned]
    dya_na = dy_a[non_aligned]
    hx1_na, hy1_na = hx1[non_aligned], hy1[non_aligned]
    hx2_na, hy2_na = hx2[non_aligned], hy2[non_aligned]

    c2 = np.cos(h2_a[non_aligned])
    s2 = np.sin(h2_a[non_aligned])
    dxb_na = dx_na * c2 + dy_na * s2
    dyb_na = -dx_na * s2 + dy_na * c2

    overlap = (
        (np.abs(dxa_na) <= hx1_na + hx2_na * acd + hy2_na * asd)
        & (np.abs(dya_na) <= hy1_na + hx2_na * asd + hy2_na * acd)
        & (np.abs(dxb_na) <= hx2_na + hx1_na * acd + hy1_na * asd)
        & (np.abs(dyb_na) <= hy2_na + hx1_na * asd + hy1_na * acd)
    )

    disjoint = ~overlap
    if np.any(disjoint):
        sx = _OBB_SIGNS[:, 0]
        sy = _OBB_SIGNS[:, 1]

        dxa_d = dxa_na[disjoint][:, None]
        dya_d = dya_na[disjoint][:, None]
        hx1_d = hx1_na[disjoint][:, None]
        hy1_d = hy1_na[disjoint][:, None]
        cd_d = cd[disjoint][:, None]
        sd_d = sd_na[disjoint][:, None]
        hx2_d = hx2_na[disjoint][:, None]
        hy2_d = hy2_na[disjoint][:, None]

        ux_a = hx2_d * cd_d
        uy_a = hx2_d * sd_d
        vx_a = -hy2_d * sd_d
        vy_a = hy2_d * cd_d
        gx_a = np.maximum(0.0, np.abs(dxa_d + sx * ux_a + sy * vx_a) - hx1_d)
        gy_a = np.maximum(0.0, np.abs(dya_d + sx * uy_a + sy * vy_a) - hy1_d)
        min_sq_a = np.min(gx_a * gx_a + gy_a * gy_a, axis=1)

        dxb_d = -dxb_na[disjoint][:, None]
        dyb_d = -dyb_na[disjoint][:, None]
        ux_b = hx1_d * cd_d
        uy_b = -hx1_d * sd_d
        vx_b = hy1_d * sd_d
        vy_b = hy1_d * cd_d
        gx_b = np.maximum(0.0, np.abs(dxb_d + sx * ux_b + sy * vx_b) - hx2_d)
        gy_b = np.maximum(0.0, np.abs(dyb_d + sx * uy_b + sy * vy_b) - hy2_d)
        min_sq_b = np.min(gx_b * gx_b + gy_b * gy_b, axis=1)

        na_vals = np.zeros(dxa_na.shape, dtype=np.float64)
        na_vals[disjoint] = np.sqrt(np.minimum(min_sq_a, min_sq_b))
        out[non_aligned] = na_vals

    return out


def footprint_positions_within_road_bounds(
    x: np.ndarray,
    y: np.ndarray,
    heading: float,
    length: float,
    width: float,
    y_min: float,
    y_max: float,
) -> bool:
    """Vectorized check that all OBB corners along trajectory ``(x, y)`` lie in [y_min, y_max]."""
    hl = 0.5 * max(0.1, float(length))
    hw = 0.5 * max(0.1, float(width))
    # Max vertical half-extent of a rotated rectangle around center Y is |hl*sin(h)| + |hw*cos(h)|.
    y_extent = abs(hl * math.sin(heading)) + abs(hw * math.cos(heading))
    y_arr = np.asarray(y, dtype=np.float64)
    return bool(np.all((y_arr - y_extent >= y_min) & (y_arr + y_extent <= y_max)))
