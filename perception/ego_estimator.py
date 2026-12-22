"""World-frame ego-state estimator from GPS + speed (with optional IMU yaw)."""

from collections import deque
import math
from typing import Optional, Sequence

from perception.frames import (
    DEFAULT_EXTRINSICS,
    SensorExtrinsics,
    body_to_world_vector,
    compensate_gps_offset,
    wrap_angle,
)
from vehicle.state import VehicleState


class EgoStateEstimator:
    """Estimate world-frame VehicleState(x, y, vx, vy, heading) in SI units (m, m/s, rad).

    Handles:
    - Webots Driver.getCurrentSpeed() conversion from km/h to m/s.
    - Heading estimation from smoothed GPS displacement when moving (or optional IMU yaw),
      retaining ``initial_heading`` while stationary or below ``min_heading_speed``.
    - GPS mounting lever-arm compensation (position and angular-velocity coupling).
    """

    def __init__(
        self,
        initial_heading: float = math.pi,
        extrinsics: SensorExtrinsics = DEFAULT_EXTRINSICS,
        min_heading_speed: float = 0.5,
        gps_window_samples: int = 5,
        heading_alpha: float = 0.35,
        velocity_alpha: float = 0.5,
    ):
        self.extrinsics = extrinsics
        self.min_heading_speed = float(min_heading_speed)
        self.heading_alpha = float(heading_alpha)
        self.velocity_alpha = float(velocity_alpha)

        self._heading = wrap_angle(float(initial_heading))
        self._gps_history: deque[tuple[float, float, float]] = deque(
            maxlen=max(2, int(gps_window_samples))
        )
        self._last_time: Optional[float] = None
        self._last_state: Optional[VehicleState] = None
        self._vx = 0.0
        self._vy = 0.0
        self.last_speed_mps = 0.0
        self.heading_source = "initial"

    @property
    def last_state(self) -> Optional[VehicleState]:
        return self._last_state

    def update(
        self,
        gps_values: Sequence[float],
        timestamp: float,
        speed_kmh: Optional[float] = None,
        imu_yaw: Optional[float] = None,
    ) -> Optional[VehicleState]:
        """Update ego state estimate from current GPS [x, y, ...] and optional speed/yaw."""
        if gps_values is None or len(gps_values) < 2:
            return self._last_state

        gx = float(gps_values[0])
        gy = float(gps_values[1])
        timestamp = float(timestamp)
        if not (math.isfinite(gx) and math.isfinite(gy) and math.isfinite(timestamp)):
            return self._last_state

        if (
            self._last_time is not None
            and timestamp <= self._last_time
        ):
            return self._last_state

        dt = (
            timestamp - self._last_time
            if self._last_time is not None
            else 0.0
        )

        # Convert Webots Driver speed (km/h) to m/s when finite.
        speed_mps: Optional[float] = None
        if speed_kmh is not None:
            raw_speed = float(speed_kmh)
            if math.isfinite(raw_speed):
                speed_mps = max(0.0, raw_speed / 3.6)
                self.last_speed_mps = speed_mps

        self._gps_history.append((timestamp, gx, gy))

        prev_heading = self._heading
        prev_heading_source = self.heading_source
        gps_vx = 0.0
        gps_vy = 0.0
        gps_vel_valid = False

        if len(self._gps_history) >= 2:
            t0, gx0, gy0 = self._gps_history[0]
            t1, gx1, gy1 = self._gps_history[-1]
            win_dt = t1 - t0
            if win_dt > 1e-6:
                gps_vx = (gx1 - gx0) / win_dt
                gps_vy = (gy1 - gy0) / win_dt
                gps_vel_valid = True

        # Update heading from IMU if available, otherwise from GPS motion vector.
        if imu_yaw is not None and math.isfinite(float(imu_yaw)):
            self._heading = wrap_angle(float(imu_yaw))
            self.heading_source = "imu"
        elif gps_vel_valid:
            gps_speed = math.hypot(gps_vx, gps_vy)
            if gps_speed >= self.min_heading_speed:
                measured_heading = math.atan2(gps_vy, gps_vx)
                if self.heading_source == "initial":
                    self._heading = measured_heading
                else:
                    diff = wrap_angle(measured_heading - self._heading)
                    self._heading = wrap_angle(
                        self._heading + self.heading_alpha * diff
                    )
                self.heading_source = "gps"

        # Compensate GPS rotational velocity v_gps = v_ego + omega x r_gps
        if gps_vel_valid and dt > 1e-6:
            if prev_heading_source == "initial":
                yaw_rate = 0.0
            else:
                raw_yaw_rate = wrap_angle(self._heading - prev_heading) / dt
                yaw_rate = max(-1.5, min(1.5, raw_yaw_rate))
            #omega x (rx, ry) in body = (-omega * ry, omega * rx)
            rot_vx_b = -yaw_rate * self.extrinsics.gps_offset_y
            rot_vy_b = yaw_rate * self.extrinsics.gps_offset_x
            rot_vx_w, rot_vy_w = body_to_world_vector(
                rot_vx_b, rot_vy_b, self._heading
            )
            meas_vx = gps_vx - rot_vx_w
            meas_vy = gps_vy - rot_vy_w

            if self._last_state is None:
                self._vx = meas_vx
                self._vy = meas_vy
            else:
                a = self.velocity_alpha
                self._vx = a * meas_vx + (1.0 - a) * self._vx
                self._vy = a * meas_vy + (1.0 - a) * self._vy
        elif speed_mps is not None:
            self._vx = speed_mps * math.cos(self._heading)
            self._vy = speed_mps * math.sin(self._heading)

        ego_x, ego_y = compensate_gps_offset(
            gx, gy, self._heading, self.extrinsics
        )

        self._last_time = timestamp
        self._last_state = VehicleState(
            vehicle_id="EGO",
            x=ego_x,
            y=ego_y,
            vx=self._vx,
            vy=self._vy,
            heading=self._heading,
        )
        return self._last_state
