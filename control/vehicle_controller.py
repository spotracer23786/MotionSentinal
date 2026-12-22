import math
from perception.frames import body_to_world_vector
from vehicle.state import VehicleState
from planning.risk_aware_planner import ACTIONS


MAX_SPEED = 20.0
MAX_ACCELERATION = 4.0


def apply_control(state, action, dt=0.1):

    if action not in ACTIONS:
        action = "brake"

    a_lon, a_lat = ACTIONS[action]
    a_lon = max(-MAX_ACCELERATION, min(a_lon, MAX_ACCELERATION))

    heading = float(state.heading)
    c = math.cos(heading)
    s = math.sin(heading)
    v_lon = state.vx * c + state.vy * s

    ax_w, ay_w = body_to_world_vector(a_lon, a_lat, heading)

    vx = state.vx + ax_w * dt
    vy = state.vy + ay_w * dt

    # Prevent braking from reversing a forward-moving vehicle.
    if a_lon < 0.0 and v_lon >= 0.0:
        new_v_lon = vx * c + vy * s
        if new_v_lon < 0.0:
            vx -= new_v_lon * c
            vy -= new_v_lon * s

    speed = math.hypot(vx, vy)

    if speed > MAX_SPEED:
        scale = MAX_SPEED / speed
        vx *= scale
        vy *= scale

    x = state.x + vx * dt
    y = state.y + vy * dt

    new_heading = math.atan2(vy, vx) if math.hypot(vx, vy) > 1e-6 else heading

    return VehicleState(
        vehicle_id=state.vehicle_id,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        heading=new_heading,
    )