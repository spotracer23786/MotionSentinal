import math


def calculate_ttc(distance, relative_speed):

    if distance <= 0:
        return 0.0

    if relative_speed <= 0:
        return float("inf")

    return distance / relative_speed


def closest_approach(ego, target, horizon=5.0):

    rx = target.x - ego.x
    ry = target.y - ego.y

    vx = target.vx - ego.vx
    vy = target.vy - ego.vy

    relative_speed_squared = vx**2 + vy**2

    if relative_speed_squared == 0:
        t = 0.0
    else:
        t = -(rx * vx + ry * vy) / relative_speed_squared

    t = max(0.0, min(t, horizon))

    closest_x = rx + vx * t
    closest_y = ry + vy * t

    distance = math.sqrt(closest_x**2 + closest_y**2)

    return {
        "time": t,
        "distance": distance,
        "collision_risk": distance < 3.0
    }