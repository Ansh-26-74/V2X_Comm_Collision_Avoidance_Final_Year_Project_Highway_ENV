"""Phase 14 Step 3: V2P Pedestrian Trajectory Prediction and Conflict Risk Analysis.

Provides:
1. Deterministic kinematic / trajectory predictor for connected pedestrian P-01.
2. 6 future waypoints over a 1.50s horizon (0.25s intervals) following the actual
   curved / changing-heading Bézier crosswalk geometry.
3. Decoupled geometric conflict analysis against the approaching emergency vehicle's
   forward safety corridor (Lane 2, x ~ 628).
4. Discrete V2P risk states: PREDICTED_SAFE, PREDICTED_WARNING, PREDICTED_CONFLICT.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any

from v2i.pedestrian import eval_cubic_bezier, P0, P1, P2, P3

FORECAST_HORIZONS = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50]


@dataclass
class PedestrianWaypoint:
    """A single predicted future pedestrian waypoint."""
    horizon_offset_s: float
    x: float
    y: float
    in_corridor: bool = False

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.horizon_offset_s, self.x, self.y)


@dataclass
class PedestrianPredictionResult:
    """Structured result of pedestrian trajectory prediction and corridor conflict analysis."""
    sender_id: str = "P-01"
    prediction_available: bool = False
    horizon_seconds: float = 1.50
    waypoints: list[PedestrianWaypoint] = field(default_factory=list)
    risk_state: str = "PREDICTED_SAFE"  # "PREDICTED_SAFE", "PREDICTED_WARNING", "PREDICTED_CONFLICT"
    predicted_conflict: bool = False
    predicted_min_distance: float = float("inf")
    ttc: float | None = None
    inference_time_ms: float = 0.0
    status_message: str = "INITIALIZING"

    def get_waypoint_coords(self) -> list[tuple[float, float]]:
        """Return list of (x, y) coordinates for all predicted waypoints."""
        return [(wp.x, wp.y) for wp in self.waypoints]


class PedestrianConflictAnalyzer:
    """Decoupled deterministic geometric conflict analyzer for crosswalk V2P interactions.

    Evaluates predicted pedestrian waypoints against the ambulance's forward travel corridor.
    """

    def __init__(
        self,
        corridor_half_width: float = 20.0,      # Lane 2 center x~628, width 36px, vehicle width 20px
        warning_margin: float = 45.0,           # Lateral warning margin approaching corridor
        safe_longitudinal_buffer: float = 35.0, # Longitudinal bumper safety buffer
    ):
        self.corridor_half_width = corridor_half_width
        self.warning_margin = warning_margin
        self.safe_longitudinal_buffer = safe_longitudinal_buffer

    def evaluate_vehicle(
        self,
        waypoints: list[PedestrianWaypoint],
        veh_x: float,
        veh_y: float,
        veh_speed: float,
        veh_vx: float = 0.0,
        veh_vy: float = -1.0,
        veh_length: float = 36.0,
        veh_width: float = 18.0,
        current_x: float | None = None,
        approach: str = "SOUTH",
    ) -> tuple[str, bool, float, float | None]:
        """Evaluate predicted pedestrian waypoints against a specific vehicle's kinematics.

        Returns (risk_state, predicted_conflict, min_distance, ttc).
        """
        if not waypoints:
            return "PREDICTED_SAFE", False, float("inf"), None

        # 1. Approach filtering & corridor geometry
        app = approach.upper()
        crosswalk_y = 325.0

        if app in ("EAST", "WEST"):
            # Perpendicular traffic at y=383 (East) or y=447 (West) never intersects North crosswalk at y=325
            min_dist = min(
                math.hypot(wp.x - (veh_x + veh_vx * veh_speed * wp.horizon_offset_s), wp.y - veh_y)
                for wp in waypoints
            )
            return "PREDICTED_SAFE", False, min_dist, None

        if app == "NORTH":
            # Vehicle traveling Southbound (+Y)
            front_y = veh_y + veh_length / 2.0
            rear_y = veh_y - veh_length / 2.0
            min_dist = min(
                math.hypot(wp.x - veh_x, wp.y - (veh_y + veh_vy * veh_speed * wp.horizon_offset_s))
                for wp in waypoints
            )
            if rear_y > 340.0:
                # Already south of North crosswalk moving South into junction
                return "PREDICTED_SAFE", False, min_dist, None
            # If approaching crosswalk from North
            ttc = None
            if veh_speed > 5.0 and front_y < crosswalk_y + 15.0:
                dist_to_cw = crosswalk_y - front_y
                if dist_to_cw > 0.0:
                    ttc = dist_to_cw / veh_speed
            if ttc is not None and ttc > 2.5:
                return "PREDICTED_SAFE", False, min_dist, ttc

            corridor_half_w = (veh_width / 2.0) + 10.0
            warn_margin = corridor_half_w + 25.0
            curr_x = current_x if current_x is not None else waypoints[0].x
            curr_in_corridor = abs(curr_x - veh_x) <= corridor_half_w
            first_wp_in_corridor = abs(waypoints[0].x - veh_x) <= corridor_half_w
            any_in_corridor = any(abs(wp.x - veh_x) <= corridor_half_w for wp in waypoints)
            any_in_warning = any(abs(wp.x - veh_x) <= warn_margin for wp in waypoints)

            if curr_in_corridor or first_wp_in_corridor:
                return "PREDICTED_CONFLICT", True, min_dist, ttc
            elif any_in_corridor or any_in_warning:
                return "PREDICTED_WARNING", False, min_dist, ttc
            return "PREDICTED_SAFE", False, min_dist, ttc

        # Default: SOUTH approach (Northbound, vy = -1.0)
        half_len = veh_length / 2.0
        front_y = veh_y - half_len
        rear_y = veh_y + half_len

        # Corridor dimensions based on vehicle width + pedestrian margin
        if veh_width >= 20.0 or veh_length >= 44.0:
            corridor_half_w = self.corridor_half_width
            warn_margin = self.warning_margin
        else:
            corridor_half_w = max(18.0, (veh_width / 2.0) + 10.0)
            warn_margin = corridor_half_w + 25.0

        min_dist = float("inf")
        for wp in waypoints:
            dt = wp.horizon_offset_s
            veh_future_y = veh_y + (veh_vy * veh_speed * dt)
            spatial_dist = math.hypot(wp.x - veh_x, wp.y - veh_future_y)
            if spatial_dist < min_dist:
                min_dist = spatial_dist

        # Clearance check: vehicle has already cleared past the crosswalk moving North
        if rear_y < 290.0:
            return "PREDICTED_SAFE", False, min_dist, None

        # Kinematic TTC calculation
        ttc = None
        dist_to_cw = max(0.0, front_y - crosswalk_y)
        if veh_speed > 5.0 and dist_to_cw > 0.0:
            ttc = dist_to_cw / veh_speed

        if dist_to_cw > 180.0 and ttc is not None and ttc > 2.5:
            return "PREDICTED_SAFE", False, min_dist, ttc

        # Corridor and warning evaluation relative to this vehicle's lateral position (veh_x)
        curr_x = current_x if current_x is not None else waypoints[0].x
        curr_in_corridor = abs(curr_x - veh_x) <= corridor_half_w
        first_wp_in_corridor = abs(waypoints[0].x - veh_x) <= corridor_half_w
        any_in_corridor = any(abs(wp.x - veh_x) <= corridor_half_w for wp in waypoints)
        any_in_warning = any(abs(wp.x - veh_x) <= warn_margin for wp in waypoints)

        if curr_in_corridor or first_wp_in_corridor:
            risk_state = "PREDICTED_CONFLICT"
            conflict_flag = True
        elif any_in_corridor or any_in_warning:
            risk_state = "PREDICTED_WARNING"
            conflict_flag = False
        else:
            risk_state = "PREDICTED_SAFE"
            conflict_flag = False

        return risk_state, conflict_flag, min_dist, ttc

    def evaluate(
        self,
        waypoints: list[PedestrianWaypoint],
        amb_x: float,
        amb_y: float,
        amb_speed: float,
        amb_vy: float = -1.0,  # Northbound
        current_x: float | None = None,
    ) -> tuple[str, bool, float, float | None]:
        """Evaluate waypoints against ambulance position and speed.

        Returns (risk_state, predicted_conflict, min_distance, ttc).
        """
        # Mark waypoints in ambulance corridor for backward compatibility
        for wp in waypoints:
            lat_offset = abs(wp.x - amb_x)
            if lat_offset <= self.corridor_half_width:
                wp.in_corridor = True

        return self.evaluate_vehicle(
            waypoints=waypoints,
            veh_x=amb_x,
            veh_y=amb_y,
            veh_speed=amb_speed,
            veh_vx=0.0,
            veh_vy=amb_vy,
            veh_length=44.0,
            veh_width=20.0,
            current_x=current_x,
            approach="SOUTH",
        )


class PedestrianTrajectoryPredictor:
    """Predicts future pedestrian trajectory and evaluates safety corridor conflict risk."""

    def __init__(
        self,
        horizons: list[float] | None = None,
        p0: tuple[float, float] = P0,
        p1: tuple[float, float] = P1,
        p2: tuple[float, float] = P2,
        p3: tuple[float, float] = P3,
    ):
        self.horizons = horizons or list(FORECAST_HORIZONS)
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.conflict_analyzer = PedestrianConflictAnalyzer()

    def find_progress_u(self, target_x: float) -> float:
        """Deterministically invert parametric progression parameter u from world coordinate x.

        Because the crossing is strictly East-to-West, x(u) is monotonically decreasing.
        Binary search converges to within 1e-6 in 20 iterations.
        """
        low = 0.0
        high = 1.0
        for _ in range(20):
            mid = (low + high) * 0.5
            pos, _ = eval_cubic_bezier(self.p0, self.p1, self.p2, self.p3, mid)
            if pos[0] > target_x:
                low = mid
            else:
                high = mid
        return (low + high) * 0.5

    def predict(
        self,
        telemetry: Any,
        ambulance_pos: tuple[float, float] | None = None,
        ambulance_speed: float = 95.0,
    ) -> PedestrianPredictionResult:
        """Generate 6 future waypoints over a 1.50s horizon and evaluate corridor conflict risk.

        Parameters
        ----------
        telemetry : V2PPedestrianMessage or dict or ConnectedPedestrian
            Current telemetry sample from pedestrian P-01.
        ambulance_pos : tuple[float, float], optional
            Current (x, y) coordinates of the approaching ambulance.
        ambulance_speed : float
            Current scalar speed of the ambulance (pixels/s).

        Returns
        -------
        PedestrianPredictionResult
            Structured prediction with 6 future waypoints and corridor risk state.
        """
        start_time = time.perf_counter()

        if telemetry is None:
            return PedestrianPredictionResult(
                prediction_available=False,
                status_message="NO_TELEMETRY",
            )

        # Extract telemetry fields
        try:
            if isinstance(telemetry, dict):
                sender_id = str(telemetry.get("sender_id", "P-01"))
                x = float(telemetry["x"])
                y = float(telemetry["y"])
                speed = float(telemetry.get("speed", 24.0))
                crosswalk_state = str(telemetry.get("crosswalk_state", "CROSSING"))
                u_attr = telemetry.get("u")
            else:
                sender_id = str(getattr(telemetry, "sender_id", getattr(telemetry, "pedestrian_id", "P-01")))
                x = float(getattr(telemetry, "x"))
                y = float(getattr(telemetry, "y"))
                speed = float(getattr(telemetry, "speed", 24.0))
                crosswalk_state = str(getattr(telemetry, "crosswalk_state", "CROSSING"))
                u_attr = getattr(telemetry, "u", None)
        except Exception as e:
            return PedestrianPredictionResult(
                prediction_available=False,
                status_message=f"INVALID_TELEMETRY: {e}",
            )

        # Check if pedestrian has already cleared
        if crosswalk_state == "CLEARED" or x <= self.p3[0] + 2.0:
            # Pedestrian has cleared the roadway
            waypoints = [
                PedestrianWaypoint(horizon_offset_s=h, x=self.p3[0], y=self.p3[1], in_corridor=False)
                for h in self.horizons
            ]
            infer_ms = (time.perf_counter() - start_time) * 1000.0
            return PedestrianPredictionResult(
                sender_id=sender_id,
                prediction_available=True,
                waypoints=waypoints,
                risk_state="PREDICTED_SAFE",
                predicted_conflict=False,
                predicted_min_distance=abs(ambulance_pos[0] - self.p3[0]) if ambulance_pos else 150.0,
                ttc=None,
                inference_time_ms=infer_ms,
                status_message="CLEARED",
            )

        # Determine current curve parameter u
        if u_attr is not None and 0.0 <= float(u_attr) <= 1.0:
            curr_u = float(u_attr)
        else:
            curr_u = self.find_progress_u(x)

        # Generate waypoints along the Bézier curve using pedestrian walking dynamics
        walking_speed = speed if speed > 0.0 else 24.0
        waypoints: list[PedestrianWaypoint] = []
        dt_sub = 0.025
        simulated_u = curr_u
        simulated_t = 0.0

        for h in self.horizons:
            while simulated_t < h and simulated_u < 1.0:
                pos, vel = eval_cubic_bezier(self.p0, self.p1, self.p2, self.p3, simulated_u)
                v_mag = math.hypot(vel[0], vel[1])
                du = (walking_speed * dt_sub) / v_mag if v_mag > 1e-6 else 0.0
                simulated_u = min(1.0, simulated_u + du)
                simulated_t += dt_sub

            pos, _ = eval_cubic_bezier(self.p0, self.p1, self.p2, self.p3, simulated_u)
            waypoints.append(
                PedestrianWaypoint(
                    horizon_offset_s=h,
                    x=pos[0],
                    y=pos[1],
                    in_corridor=False,
                )
            )

        # Evaluate deterministic conflict analysis against ambulance corridor
        risk_state = "PREDICTED_SAFE"
        conflict = False
        min_dist = float("inf")
        ttc = None

        if ambulance_pos is not None:
            amb_x, amb_y = ambulance_pos
            risk_state, conflict, min_dist, ttc = self.conflict_analyzer.evaluate(
                waypoints=waypoints,
                amb_x=amb_x,
                amb_y=amb_y,
                amb_speed=ambulance_speed,
                current_x=x,
            )

        infer_ms = (time.perf_counter() - start_time) * 1000.0

        return PedestrianPredictionResult(
            sender_id=sender_id,
            prediction_available=True,
            horizon_seconds=self.horizons[-1],
            waypoints=waypoints,
            risk_state=risk_state,
            predicted_conflict=conflict,
            predicted_min_distance=min_dist,
            ttc=ttc,
            inference_time_ms=infer_ms,
            status_message="OK",
        )

    def evaluate_vehicle_conflict(
        self,
        vehicle: Any,
        prediction_result: PedestrianPredictionResult | None = None,
        telemetry: Any | None = None,
    ) -> tuple[str, bool, float, float | None]:
        """Evaluate pedestrian conflict risk for a specific vehicle.

        Returns (risk_state, predicted_conflict, min_distance, ttc).
        """
        if prediction_result is None or not getattr(prediction_result, "prediction_available", False):
            if telemetry is not None:
                prediction_result = self.predict(telemetry)
            else:
                return "PREDICTED_SAFE", False, float("inf"), None

        if not prediction_result.waypoints or getattr(prediction_result, "status_message", "") == "CLEARED":
            return "PREDICTED_SAFE", False, float("inf"), None

        curr_x = None
        if telemetry is not None:
            curr_x = getattr(telemetry, "x", None)
            if curr_x is None and isinstance(telemetry, dict):
                curr_x = telemetry.get("x")

        return self.conflict_analyzer.evaluate_vehicle(
            waypoints=prediction_result.waypoints,
            veh_x=float(getattr(vehicle, "x", 0.0)),
            veh_y=float(getattr(vehicle, "y", 0.0)),
            veh_speed=float(getattr(vehicle, "speed", 0.0)),
            veh_vx=float(getattr(vehicle, "vx", 0.0)),
            veh_vy=float(getattr(vehicle, "vy", -1.0)),
            veh_length=float(getattr(vehicle, "length", 36.0)),
            veh_width=float(getattr(vehicle, "width", 18.0)),
            current_x=curr_x,
            approach=str(getattr(vehicle, "approach", "SOUTH")),
        )
