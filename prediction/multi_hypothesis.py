from dataclasses import dataclass
import math
from typing import List, Sequence

import numpy as np

from perception.frames import body_to_world_vector
from vehicle.state import VehicleState


# Fixed hypothesis definitions: (name, a_lon, a_lat, probability) in body frame
_HYPOTHESES_SPEC = (
    ("straight", 0.0, 0.0, 0.40),
    ("accelerate", 1.5, 0.0, 0.15),
    ("brake", -2.0, 0.0, 0.20),
    ("turn_left", 0.0, 1.5, 0.125),
    ("turn_right", 0.0, -1.5, 0.125),
)
_HYP_ALON = np.array([h[1] for h in _HYPOTHESES_SPEC], dtype=np.float64)
_HYP_ALAT = np.array([h[2] for h in _HYPOTHESES_SPEC], dtype=np.float64)
_HYP_PROBS = np.array([h[3] for h in _HYPOTHESES_SPEC], dtype=np.float64)


@dataclass
class TrajectoryHypothesis:

    name: str
    probability: float

    positions: List[tuple]
    velocities: List[tuple]


def _step_body_acceleration(
    state: VehicleState,
    a_lon: float,
    a_lat: float,
    time: float,
) -> tuple[float, float, float, float]:
    """Propagate state over ``time`` seconds under body-frame (a_lon, a_lat)."""
    heading = float(state.heading)
    c = math.cos(heading)
    s = math.sin(heading)
    ax, ay = body_to_world_vector(a_lon, a_lat, heading)

    # Prevent braking from reversing a forward-moving vehicle past zero speed.
    v_lon = state.vx * c + state.vy * s
    if a_lon < 0.0 and v_lon >= 0.0 and v_lon + a_lon * time < 0.0:
        t_stop = v_lon / (-a_lon)
        v_lat = -state.vx * s + state.vy * c
        disp_lon = v_lon * t_stop + 0.5 * a_lon * t_stop * t_stop
        disp_lat = v_lat * time + 0.5 * a_lat * time * time
        dx, dy = body_to_world_vector(disp_lon, disp_lat, heading)
        vx, vy = body_to_world_vector(0.0, v_lat + a_lat * time, heading)
        return (state.x + dx, state.y + dy, vx, vy)

    x = state.x + state.vx * time + 0.5 * ax * time * time
    y = state.y + state.vy * time + 0.5 * ay * time * time
    vx = state.vx + ax * time
    vy = state.vy + ay * time
    return (x, y, vx, vy)


def predict_multiple(
    state: VehicleState,
    horizon: int = 30,
    dt: float = 0.1
):

    # (name, a_lon, a_lat, probability) in vehicle body frame (+X fwd, +Y left)
    hypotheses = [
        ("straight", 0.0, 0.0, 0.40),
        ("accelerate", 1.5, 0.0, 0.15),
        ("brake", -2.0, 0.0, 0.20),
        ("turn_left", 0.0, 1.5, 0.125),
        ("turn_right", 0.0, -1.5, 0.125),
    ]

    heading = float(state.heading)
    c = math.cos(heading)
    s = math.sin(heading)
    v_lon = state.vx * c + state.vy * s
    v_lat = -state.vx * s + state.vy * c
    x0 = float(state.x)
    y0 = float(state.y)
    vx0 = float(state.vx)
    vy0 = float(state.vy)

    predictions = []

    for name, a_lon, a_lat, probability in hypotheses:
        ax = a_lon * c - a_lat * s
        ay = a_lon * s + a_lat * c
        positions = []
        velocities = []
        stops_before_end = a_lon < 0.0 and v_lon >= 0.0

        for step in range(1, horizon + 1):
            t = step * dt
            if stops_before_end and v_lon + a_lon * t < 0.0:
                t_stop = v_lon / (-a_lon)
                disp_lon = v_lon * t_stop + 0.5 * a_lon * t_stop * t_stop
                disp_lat = v_lat * t + 0.5 * a_lat * t * t
                vx_lat = v_lat + a_lat * t
                x = x0 + (disp_lon * c - disp_lat * s)
                y = y0 + (disp_lon * s + disp_lat * c)
                vx = -vx_lat * s
                vy = vx_lat * c
            else:
                half_t2 = 0.5 * t * t
                x = x0 + vx0 * t + ax * half_t2
                y = y0 + vy0 * t + ay * half_t2
                vx = vx0 + ax * t
                vy = vy0 + ay * t
            positions.append((x, y))
            velocities.append((vx, vy))

        predictions.append(
            TrajectoryHypothesis(
                name=name,
                probability=probability,
                positions=positions,
                velocities=velocities
            )
        )

    return predictions


def predict_multiple_batch(
    states: Sequence[VehicleState],
    horizon: int = 30,
    dt: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batch rollout for N vehicles x 5 hypotheses x T steps.

    Returns:
        positions: (N, 5, T, 2) float64 world positions
        velocities: (N, 5, T, 2) float64 world velocities
        probabilities: (5,) float64 prior probabilities
    """
    n = len(states)
    steps = max(0, int(horizon))
    if n == 0 or steps == 0:
        return (
            np.zeros((n, 5, steps, 2), dtype=np.float64),
            np.zeros((n, 5, steps, 2), dtype=np.float64),
            _HYP_PROBS.copy(),
        )

    x0 = np.array([float(s.x) for s in states], dtype=np.float64)[:, None, None]
    y0 = np.array([float(s.y) for s in states], dtype=np.float64)[:, None, None]
    vx0 = np.array([float(s.vx) for s in states], dtype=np.float64)[:, None, None]
    vy0 = np.array([float(s.vy) for s in states], dtype=np.float64)[:, None, None]
    hdg = np.array([float(s.heading) for s in states], dtype=np.float64)[:, None, None]

    c = np.cos(hdg)
    s = np.sin(hdg)
    v_lon = vx0 * c + vy0 * s
    v_lat = -vx0 * s + vy0 * c

    a_lon = _HYP_ALON[None, :, None]
    a_lat = _HYP_ALAT[None, :, None]
    ax = a_lon * c - a_lat * s
    ay = a_lon * s + a_lat * c

    t = (np.arange(1, steps + 1, dtype=np.float64) * float(dt))[None, None, :]
    half_t2 = 0.5 * t * t

    px = x0 + vx0 * t + ax * half_t2
    py = y0 + vy0 * t + ay * half_t2
    vx = vx0 + ax * t
    vy = vy0 + ay * t

    # Clamp braking so forward vehicles stop cleanly at v_lon = 0 instead of reversing.
    stops_mask = (a_lon < 0.0) & (v_lon >= 0.0) & (v_lon + a_lon * t < 0.0)
    if np.any(stops_mask):
        t_stop = np.where(a_lon < 0.0, v_lon / np.where(a_lon < 0.0, -a_lon, 1.0), 0.0)
        disp_lon = v_lon * t_stop + 0.5 * a_lon * t_stop * t_stop
        disp_lat = v_lat * t + 0.5 * a_lat * t * t
        vx_lat = v_lat + a_lat * t
        sx = x0 + (disp_lon * c - disp_lat * s)
        sy = y0 + (disp_lon * s + disp_lat * c)
        svx = -vx_lat * s
        svy = vx_lat * c
        px = np.where(stops_mask, sx, px)
        py = np.where(stops_mask, sy, py)
        vx = np.where(stops_mask, svx, vx)
        vy = np.where(stops_mask, svy, vy)

    positions = np.stack((px, py), axis=-1)
    velocities = np.stack((vx, vy), axis=-1)
    return positions, velocities, _HYP_PROBS.copy()