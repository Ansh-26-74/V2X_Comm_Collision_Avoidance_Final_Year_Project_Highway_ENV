"""Phase 14 Step 2: Connected Pedestrian (VRU) Simulation Module.

Defines the ConnectedPedestrian class representing a vulnerable road user (VRU)
equipped with a simulated V2P communication unit (DSRC / C-V2X direct wireless beacon).
The pedestrian moves along a deterministic, curved parametric trajectory crossing
the intersection's North crosswalk with a continuous, realistic heading change.
"""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any


class CrosswalkState(str, Enum):
    """Discrete progression states for pedestrian crosswalk crossing."""
    INACTIVE = "INACTIVE"
    APPROACHING = "APPROACHING"
    CROSSING = "CROSSING"
    CLEARED = "CLEARED"


# Deterministic Cubic Bézier Control Points for North Crosswalk (East -> West)
# Road boundaries at North approach: West curb x=495, East curb x=625. North crosswalk at y=325.
P0 = (665.0, 312.0)  # East sidewalk approach
P1 = (635.0, 322.0)  # Entering roadway at East curb (Lane 2 corridor x=628)
P2 = (565.0, 332.0)  # Mid-crossing diagonal drift (Lane 1 corridor x=592)
P3 = (475.0, 322.0)  # Safe West sidewalk exit

DEFAULT_WALKING_SPEED = 24.0  # pixels/second (~1.2 m/s human crossing pace)


def eval_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    u: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Evaluate position and velocity derivative on a cubic Bézier curve at parameter u in [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    one_minus_u = 1.0 - u
    one_minus_u2 = one_minus_u * one_minus_u
    one_minus_u3 = one_minus_u2 * one_minus_u
    u2 = u * u
    u3 = u2 * u

    x = (
        one_minus_u3 * p0[0]
        + 3.0 * one_minus_u2 * u * p1[0]
        + 3.0 * one_minus_u * u2 * p2[0]
        + u3 * p3[0]
    )
    y = (
        one_minus_u3 * p0[1]
        + 3.0 * one_minus_u2 * u * p1[1]
        + 3.0 * one_minus_u * u2 * p2[1]
        + u3 * p3[1]
    )

    # First derivative with respect to u: B'(u)
    dx = (
        3.0 * one_minus_u2 * (p1[0] - p0[0])
        + 6.0 * one_minus_u * u * (p2[0] - p1[0])
        + 3.0 * u2 * (p3[0] - p2[0])
    )
    dy = (
        3.0 * one_minus_u2 * (p1[1] - p0[1])
        + 6.0 * one_minus_u * u * (p2[1] - p1[1])
        + 3.0 * u2 * (p3[1] - p2[1])
    )

    return (x, y), (dx, dy)


class ConnectedPedestrian:
    """Represents connected pedestrian P-01 with simulated V2P communication.

    Operates with deterministic kinematics, a curved diagonal crossing trajectory,
    and periodic Personal Safety Message (PSM) broadcast generation.
    """

    def __init__(
        self,
        pedestrian_id: str = "P-01",
        target_speed: float = DEFAULT_WALKING_SPEED,
        p0: tuple[float, float] = P0,
        p1: tuple[float, float] = P1,
        p2: tuple[float, float] = P2,
        p3: tuple[float, float] = P3,
    ):
        self.pedestrian_id = pedestrian_id
        self.target_speed = float(target_speed)
        self.speed = 0.0
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3

        # State & lifecycle flags
        self.active: bool = False
        self.v2p_connected: bool = True
        self.crosswalk_state: CrosswalkState = CrosswalkState.INACTIVE
        self.u: float = 0.0
        self.elapsed_active_time: float = 0.0
        self.timestamp: float = 0.0

        # Physical representation
        self.radius: float = 7.0  # Human scale radius in pixels

        # Initialize position at P0
        pos, vel = eval_cubic_bezier(self.p0, self.p1, self.p2, self.p3, 0.0)
        self.x = pos[0]
        self.y = pos[1]
        v_mag = math.hypot(vel[0], vel[1])
        self.vx = vel[0] / v_mag if v_mag > 1e-6 else -1.0
        self.vy = vel[1] / v_mag if v_mag > 1e-6 else 0.0
        self.heading = math.atan2(self.vy, self.vx)

    def activate(self, sim_time: float = 0.0) -> None:
        """Activate the pedestrian to begin approaching and crossing the crosswalk."""
        self.active = True
        self.crosswalk_state = CrosswalkState.APPROACHING
        self.speed = self.target_speed
        self.timestamp = float(sim_time)
        self.elapsed_active_time = 0.0
        self.u = 0.0

    def update(self, dt: float, sim_time: float = 0.0) -> None:
        """Update deterministic curved position and kinematics for time-step dt."""
        if not self.active:
            return

        self.timestamp = float(sim_time)
        self.elapsed_active_time += dt

        if self.u >= 1.0:
            # Trajectory fully completed: clamped at endpoint on safe West sidewalk
            self.u = 1.0
            self.crosswalk_state = CrosswalkState.CLEARED
            self.speed = 0.0
            pos, vel = eval_cubic_bezier(self.p0, self.p1, self.p2, self.p3, 1.0)
            self.x, self.y = pos
            return

        # Advance parametric progression u using target walking speed: du/dt = target_speed / ||B'(u)||
        pos, vel = eval_cubic_bezier(self.p0, self.p1, self.p2, self.p3, self.u)
        v_mag = math.hypot(vel[0], vel[1])
        speed_for_progress = self.target_speed if self.target_speed > 0.0 else self.speed
        if v_mag > 1e-6:
            du = (speed_for_progress * dt) / v_mag
        else:
            du = (speed_for_progress * dt) / 200.0

        self.u = min(1.0, self.u + du)

        # Update position, direction, and heading from curve
        new_pos, new_vel = eval_cubic_bezier(self.p0, self.p1, self.p2, self.p3, self.u)
        self.x = new_pos[0]
        self.y = new_pos[1]

        new_mag = math.hypot(new_vel[0], new_vel[1])
        if new_mag > 1e-6:
            self.vx = new_vel[0] / new_mag
            self.vy = new_vel[1] / new_mag
            self.heading = math.atan2(self.vy, self.vx)

        # Check trajectory completion: progress reaches u=1.0 before permanently stopping
        if self.u >= 1.0:
            self.u = 1.0
            self.crosswalk_state = CrosswalkState.CLEARED
            self.speed = 0.0
            self.x, self.y = new_pos[0], new_pos[1]
        elif self.x > 632.0:
            self.crosswalk_state = CrosswalkState.APPROACHING
            self.speed = self.target_speed
        else:
            self.crosswalk_state = CrosswalkState.CROSSING
            self.speed = self.target_speed

    def get_v2p_telemetry(self, now: float = 0.0) -> Any:
        """Construct simulated V2P Personal Safety Message (PSM / VRU Telemetry)."""
        from v2i.v2p_manager import V2PPedestrianMessage
        return V2PPedestrianMessage(
            sender_id=self.pedestrian_id,
            receiver_id="BROADCAST",
            user_type="PEDESTRIAN",
            x=float(self.x),
            y=float(self.y),
            vx=float(self.vx),
            vy=float(self.vy),
            speed=float(self.speed),
            heading=float(self.heading),
            crosswalk_state=self.crosswalk_state.value,
            timestamp=float(now if now > 0.0 else self.timestamp),
        )

    def reset(self) -> None:
        """Reset pedestrian state to inactive initial conditions."""
        self.active = False
        self.speed = 0.0
        self.crosswalk_state = CrosswalkState.INACTIVE
        self.u = 0.0
        self.elapsed_active_time = 0.0
        self.timestamp = 0.0
        pos, vel = eval_cubic_bezier(self.p0, self.p1, self.p2, self.p3, 0.0)
        self.x = pos[0]
        self.y = pos[1]
        v_mag = math.hypot(vel[0], vel[1])
        self.vx = vel[0] / v_mag if v_mag > 1e-6 else -1.0
        self.vy = vel[1] / v_mag if v_mag > 1e-6 else 0.0
        self.heading = math.atan2(self.vy, self.vx)
