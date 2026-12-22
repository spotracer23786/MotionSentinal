from dataclasses import dataclass


@dataclass
class VehicleState:
    vehicle_id: str
    x: float
    y: float
    vx: float
    vy: float
    heading: float = 0.0
    length: float = 4.8
    width: float = 1.9
    vehicle_class: str = "unknown"

    @property
    def speed(self):
        return (self.vx**2 + self.vy**2)**0.5
