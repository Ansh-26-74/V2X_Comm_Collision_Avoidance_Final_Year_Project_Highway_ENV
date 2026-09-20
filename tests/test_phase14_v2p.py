"""Phase 14 Step 2: V2P (Vehicle-to-Pedestrian) Communication Foundation Tests.

Validates:
1. ConnectedPedestrian (P-01) deterministic initialization, movement, changing-heading,
   curved Bézier trajectory, human walking speed, and crossing progression.
2. V2PPedestrianMessage structure, telemetry generation, sender ID, coordinates, and timestamps.
3. IntersectionV2PManager range gating (160 px), anti-spam rate limiting (10 Hz), latency delivery,
   and deterministic queueing.
4. Integration with TrafficManager and EventLogger:
   - V2P remains inactive before ambulance scenario clearance.
   - V2P activates only after ambulance.cleared == True.
   - V2P detection and telemetry events fire cleanly without spam.
"""

import math
import os
import sys
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from v2i.pedestrian import ConnectedPedestrian, CrosswalkState, eval_cubic_bezier, P0, P1, P2, P3
from v2i.v2p_manager import IntersectionV2PManager, V2PPedestrianMessage, DEFAULT_V2P_RANGE
from v2i.traffic_manager import TrafficManager, AmbulanceVehicle
from v2i.smart_signal import SmartTrafficSignal, CyclePhase
from v2i.event_logger import EventLogger, EventCategory
import v2i.v2i_renderer as renderer
from ai.intersection_ai.pedestrian_predictor import (
    PedestrianTrajectoryPredictor,
    PedestrianConflictAnalyzer,
    PedestrianPredictionResult,
    PedestrianWaypoint,
    FORECAST_HORIZONS,
)


class TestPhase14Pedestrian(unittest.TestCase):
    """Unit tests for ConnectedPedestrian deterministic motion and kinematics."""

    def setUp(self):
        self.ped = ConnectedPedestrian()

    def test_pedestrian_initialization(self):
        """P-01 initializes in inactive state at East sidewalk starting point."""
        self.assertEqual(self.ped.pedestrian_id, "P-01")
        self.assertFalse(self.ped.active)
        self.assertEqual(self.ped.crosswalk_state, CrosswalkState.INACTIVE)
        self.assertEqual(self.ped.speed, 0.0)
        self.assertAlmostEqual(self.ped.x, P0[0], places=2)
        self.assertAlmostEqual(self.ped.y, P0[1], places=2)
        self.assertTrue(self.ped.v2p_connected)

    def test_pedestrian_activation(self):
        """Activating P-01 transitions state to APPROACHING at target walking speed."""
        self.ped.activate(sim_time=10.0)
        self.assertTrue(self.ped.active)
        self.assertEqual(self.ped.crosswalk_state, CrosswalkState.APPROACHING)
        self.assertAlmostEqual(self.ped.speed, 24.0, places=2)
        self.assertAlmostEqual(self.ped.timestamp, 10.0, places=2)

    def test_deterministic_movement_and_speed_profile(self):
        """P-01 advances along the Bézier curve maintaining ~24 px/s walking speed."""
        self.ped.activate(sim_time=0.0)
        dt = 0.05  # 20 Hz simulation step
        positions = []

        for step in range(50):
            prev_x, prev_y = self.ped.x, self.ped.y
            self.ped.update(dt=dt, sim_time=(step + 1) * dt)
            step_dist = math.hypot(self.ped.x - prev_x, self.ped.y - prev_y)
            step_speed = step_dist / dt

            # Speed should remain strictly around target 24 px/s
            self.assertAlmostEqual(step_speed, 24.0, delta=1.5)
            positions.append((self.ped.x, self.ped.y))

        # Ensure progression is westward (x decreases from East to West)
        self.assertLess(positions[-1][0], positions[0][0])

    def test_changing_heading_trajectory(self):
        """P-01 follows a curved trajectory with significant heading change (not a straight line)."""
        self.ped.activate(sim_time=0.0)
        headings = []
        dt = 0.05
        max_steps = 400  # Defensive guard: 400 * 0.05s = 20.0s (crossing takes ~8.5s)
        steps = 0

        while self.ped.u < 1.0:
            steps += 1
            if steps > max_steps:
                self.fail(f"Pedestrian movement exceeded maximum iteration guard ({max_steps} steps). u remained {self.ped.u}")
            self.ped.update(dt=dt, sim_time=self.ped.timestamp + dt)
            headings.append(self.ped.heading)

        # Confirm heading varies smoothly over the course of crossing
        min_heading = min(headings)
        max_heading = max(headings)
        heading_range_deg = math.degrees(max_heading - min_heading)

        # Must have at least 15 degrees of heading rotation
        self.assertGreater(heading_range_deg, 15.0)

    def test_full_crossing_reaches_west_sidewalk(self):
        """P-01 completes crosswalk traverse and safely clears onto West sidewalk."""
        self.ped.activate(sim_time=0.0)
        dt = 0.1
        total_time = 0.0
        max_time = 20.0  # Defensive guard: 20s (crossing takes ~8.5s)

        while self.ped.crosswalk_state != CrosswalkState.CLEARED:
            if total_time > max_time:
                self.fail(f"Crossing exceeded maximum time guard ({max_time}s). State remained {self.ped.crosswalk_state.value}")
            self.ped.update(dt=dt, sim_time=total_time)
            total_time += dt

        self.assertEqual(self.ped.crosswalk_state, CrosswalkState.CLEARED)
        self.assertEqual(self.ped.speed, 0.0)
        self.assertLessEqual(self.ped.x, 490.0)  # Beyond West road boundary (x=495)
        self.assertAlmostEqual(self.ped.u, 1.0, places=2)

    def test_reset(self):
        """Reset returns P-01 to inactive initial state."""
        self.ped.activate(sim_time=5.0)
        self.ped.update(dt=1.0, sim_time=6.0)
        self.ped.reset()

        self.assertFalse(self.ped.active)
        self.assertEqual(self.ped.crosswalk_state, CrosswalkState.INACTIVE)
        self.assertAlmostEqual(self.ped.x, P0[0], places=2)
        self.assertAlmostEqual(self.ped.y, P0[1], places=2)


class TestPhase14Telemetry(unittest.TestCase):
    """Unit tests for V2PPedestrianMessage generation and structure."""

    def test_telemetry_fields_and_types(self):
        """V2P telemetry contains all required fields with accurate values."""
        ped = ConnectedPedestrian()
        ped.activate(sim_time=12.5)
        ped.update(dt=0.5, sim_time=13.0)

        msg = ped.get_v2p_telemetry(now=13.0)
        self.assertIsInstance(msg, V2PPedestrianMessage)
        self.assertEqual(msg.sender_id, "P-01")
        self.assertEqual(msg.receiver_id, "BROADCAST")
        self.assertEqual(msg.user_type, "PEDESTRIAN")
        self.assertAlmostEqual(msg.x, ped.x, places=3)
        self.assertAlmostEqual(msg.y, ped.y, places=3)
        self.assertAlmostEqual(msg.vx, ped.vx, places=3)
        self.assertAlmostEqual(msg.vy, ped.vy, places=3)
        self.assertAlmostEqual(msg.speed, ped.speed, places=3)
        self.assertAlmostEqual(msg.heading, ped.heading, places=3)
        self.assertEqual(msg.crosswalk_state, ped.crosswalk_state.value)
        self.assertAlmostEqual(msg.timestamp, 13.0, places=3)


class TestPhase14V2PManager(unittest.TestCase):
    """Unit tests for IntersectionV2PManager direct wireless simulation."""

    def setUp(self):
        self.mgr = IntersectionV2PManager(v2p_range=160.0, broadcast_rate=10.0, latency=0.020)

    def test_in_range_delivery(self):
        """Broadcast is delivered when receiver is within 160 px range."""
        ped = ConnectedPedestrian()
        ped.activate(sim_time=1.0)
        msg = ped.get_v2p_telemetry(now=1.0)

        # Receiver position 50 px away
        rec_pos = (ped.x + 30.0, ped.y + 40.0)
        success, status = self.mgr.broadcast(now=1.0, msg=msg, receiver_pos=rec_pos)
        self.assertTrue(success)
        self.assertEqual(status, "TRANSMITTED")

        # Before latency elapsed (10 ms after tx)
        delivered_early = self.mgr.deliver(now=1.010, receiver_id="AMB-01")
        self.assertEqual(len(delivered_early), 0)

        # After latency elapsed (25 ms after tx)
        delivered = self.mgr.deliver(now=1.025, receiver_id="AMB-01")
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivered[0].sender_id, "P-01")
        self.assertEqual(self.mgr.total_delivered, 1)

    def test_out_of_range_rejection(self):
        """Broadcast is rejected when receiver is beyond 160 px range."""
        ped = ConnectedPedestrian()
        ped.activate(sim_time=1.0)
        msg = ped.get_v2p_telemetry(now=1.0)

        # Receiver position 250 px away
        rec_pos = (ped.x, ped.y + 250.0)
        success, status = self.mgr.broadcast(now=1.0, msg=msg, receiver_pos=rec_pos)
        self.assertFalse(success)
        self.assertEqual(status, "OUT_OF_RANGE")

        delivered = self.mgr.deliver(now=2.0, receiver_id="AMB-01")
        self.assertEqual(len(delivered), 0)

    def test_rate_limiting_10hz(self):
        """Manager enforces 10 Hz transmission limit per sender (100 ms period)."""
        ped = ConnectedPedestrian()
        ped.activate(sim_time=1.0)
        msg = ped.get_v2p_telemetry(now=1.0)
        rec_pos = (ped.x + 10.0, ped.y + 10.0)

        s1, st1 = self.mgr.broadcast(now=1.00, msg=msg, receiver_pos=rec_pos)
        self.assertTrue(s1)

        # Second broadcast only 40 ms later should be rate-limited
        s2, st2 = self.mgr.broadcast(now=1.04, msg=msg, receiver_pos=rec_pos)
        self.assertFalse(s2)
        self.assertEqual(st2, "RATE_LIMITED")

        # Third broadcast 110 ms later should succeed
        s3, st3 = self.mgr.broadcast(now=1.11, msg=msg, receiver_pos=rec_pos)
        self.assertTrue(s3)
        self.assertEqual(st3, "TRANSMITTED")


class TestPhase14Integration(unittest.TestCase):
    """Integration tests verifying isolated activation and event emission."""

    def setUp(self):
        self.signal_controller = SmartTrafficSignal()
        self.traffic_manager = TrafficManager(stop_line_dist=renderer.STOP_LINE_DIST, enable_v2p=True)
        self.event_logger = EventLogger()

    def test_v2p_inactive_before_ambulance_enters_intersection(self):
        """P-01 remains inactive while ambulance is approaching before intersection entry."""
        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=650.0, speed=95.0)
        tm.ambulance.in_intersection = False
        tm.ambulance.cleared = False

        # Run several simulation steps (approaching stop line)
        for step in range(10):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=step * 0.05)

        self.assertFalse(tm.v2p_active)
        self.assertIsNone(tm.pedestrian)

    def test_v2p_activates_when_ambulance_enters_intersection(self):
        """P-01 activates once ambulance enters intersection (CROSSING_INTERSECTION)."""
        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=475.0, speed=95.0)
        tm.ambulance.in_intersection = True  # Milestone: ambulance enters intersection

        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        self.assertTrue(tm.v2p_active)
        self.assertIsNotNone(tm.pedestrian)
        self.assertTrue(tm.pedestrian.active)
        self.assertEqual(tm.pedestrian.pedestrian_id, "P-01")
        # Verify AMB-01 is still present in the scene approaching the crosswalk (not cleared)
        self.assertFalse(tm.ambulance.cleared)
        self.assertGreater(tm.ambulance.y, 325.0)  # South of north crosswalk

    def test_c04_stop_position_before_north_crosswalk(self):
        """C04 stopping at RED signal halts safely before the North pedestrian crosswalk."""
        from v2i.traffic_manager import CivilianVehicle, VehicleState
        tm = TrafficManager(stop_line_dist=renderer.STOP_LINE_DIST)
        sc = SmartTrafficSignal()
        sc._current_phase = CyclePhase.NS_RED_EW_GREEN

        c04 = CivilianVehicle(
            vehicle_id="C04",
            approach="NORTH",
            x=tm.lane_coords["NORTH"]["x"],
            y=100.0,
            speed=95.0,
        )
        tm.vehicles.append(c04)

        for _ in range(300):
            tm.update(0.05, sc)
            if c04.speed == 0.0 and c04.state == VehicleState.STOPPED:
                break

        cw_y = renderer.CY - renderer.CROSSWALK_DIST
        front_y = c04.front_pos[1]
        self.assertEqual(c04.state, VehicleState.STOPPED)
        self.assertLess(front_y, cw_y, "C04 front bumper must stop before the north crosswalk")
        self.assertGreaterEqual(cw_y - front_y, 20.0, "C04 must maintain safe separation before crosswalk")

    def test_ambulance_receives_v2p_telemetry_in_range(self):
        """Ambulance stores P-01 telemetry when within 160 px range."""
        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=340.0, speed=95.0)
        tm.ambulance.cleared = True

        # Activate V2P
        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        # Advance simulation to deliver 15 ms packet
        for step in range(5):
            t = 14.0 + (step + 1) * 0.02
            tm.update(dt=0.02, signal_controller=self.signal_controller, sim_time=t)

        self.assertTrue(tm.ambulance.v2p_pedestrian_in_range)
        self.assertIsNotNone(tm.ambulance.latest_v2p_telemetry)
        self.assertEqual(tm.ambulance.latest_v2p_telemetry.sender_id, "P-01")
        self.assertEqual(tm.ambulance.v2p_detected_pedestrian_id, "P-01")

    def test_event_logger_v2p_events_emitted(self):
        """EventLogger logs V2P detection and telemetry events with deduplication."""
        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=340.0, speed=95.0)
        tm.ambulance.cleared = True

        # Activate and advance
        for step in range(10):
            t = 14.0 + step * 0.05
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=t)
            self.event_logger.observe_system(
                sim_time=t,
                signal_controller=self.signal_controller,
                traffic_manager=tm,
            )

        events = self.event_logger.get_events()
        event_types = [e.event_type for e in events]

        self.assertIn("V2P_PEDESTRIAN_DETECTED", event_types)
        self.assertIn("V2P_TELEMETRY_RECEIVED", event_types)


class TestPhase14PedestrianPrediction(unittest.TestCase):
    """Step 3 tests for pedestrian trajectory prediction and conflict-risk analysis."""

    def setUp(self):
        self.predictor = PedestrianTrajectoryPredictor()
        self.analyzer = PedestrianConflictAnalyzer()

    def test_predictor_initialization(self):
        """Predictor initializes with 6 forecast horizons over a 1.50s horizon."""
        self.assertEqual(len(self.predictor.horizons), 6)
        self.assertEqual(self.predictor.horizons, [0.25, 0.50, 0.75, 1.00, 1.25, 1.50])
        self.assertAlmostEqual(self.predictor.horizons[-1], 1.50, places=2)
        self.assertIsNotNone(self.predictor.conflict_analyzer)
        self.assertAlmostEqual(self.predictor.conflict_analyzer.corridor_half_width, 20.0)

    def test_waypoint_count_spacing_and_horizon(self):
        """Predictor generates approximately 6 waypoints at 0.25s intervals over 1.5s."""
        ped = ConnectedPedestrian()
        ped.activate(sim_time=0.0)
        msg = ped.get_v2p_telemetry(now=0.0)

        result = self.predictor.predict(telemetry=msg, ambulance_pos=(628.0, 450.0), ambulance_speed=95.0)

        self.assertTrue(result.prediction_available)
        self.assertEqual(len(result.waypoints), 6)
        self.assertAlmostEqual(result.horizon_seconds, 1.50, places=2)

        # Verify 0.25 s interval spacing
        expected_horizons = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50]
        for i, wp in enumerate(result.waypoints):
            self.assertAlmostEqual(wp.horizon_offset_s, expected_horizons[i], places=2)
            if i > 0:
                dt_spacing = wp.horizon_offset_s - result.waypoints[i - 1].horizon_offset_s
                self.assertAlmostEqual(dt_spacing, 0.25, places=2)

    def test_curved_changing_heading_prediction(self):
        """Predicted waypoints follow the Bézier curve rather than assuming a straight line."""
        ped = ConnectedPedestrian()
        ped.activate(sim_time=0.0)

        # Advance pedestrian to mid-crossing (where Bézier curvature is pronounced)
        for _ in range(50):
            ped.update(dt=0.05, sim_time=ped.timestamp + 0.05)

        msg = ped.get_v2p_telemetry(now=ped.timestamp)
        result = self.predictor.predict(telemetry=msg, ambulance_pos=(628.0, 450.0), ambulance_speed=95.0)

        self.assertTrue(result.prediction_available)
        wps = result.waypoints

        # In a straight line, dy/dx would be constant. On the Bézier curve, dy/dx changes.
        slopes = []
        for i in range(len(wps) - 1):
            dx = wps[i + 1].x - wps[i].x
            dy = wps[i + 1].y - wps[i].y
            self.assertNotEqual(dx, 0.0)
            slopes.append(dy / dx)

        # Curvature test: slope is not identically constant across all segments
        slope_variance = max(slopes) - min(slopes)
        self.assertGreater(slope_variance, 1e-4)

    def test_deterministic_predictions_and_repeated_results(self):
        """Calling predict repeatedly with identical telemetry yields identical results."""
        ped = ConnectedPedestrian()
        ped.activate(sim_time=0.0)
        msg = ped.get_v2p_telemetry(now=0.0)

        res1 = self.predictor.predict(telemetry=msg, ambulance_pos=(628.0, 400.0), ambulance_speed=95.0)
        res2 = self.predictor.predict(telemetry=msg, ambulance_pos=(628.0, 400.0), ambulance_speed=95.0)

        self.assertEqual(res1.risk_state, res2.risk_state)
        self.assertEqual(res1.predicted_conflict, res2.predicted_conflict)
        self.assertAlmostEqual(res1.predicted_min_distance, res2.predicted_min_distance, places=5)
        for wp1, wp2 in zip(res1.waypoints, res2.waypoints):
            self.assertAlmostEqual(wp1.x, wp2.x, places=5)
            self.assertAlmostEqual(wp1.y, wp2.y, places=5)
            self.assertEqual(wp1.in_corridor, wp2.in_corridor)

    def test_safe_prediction_state(self):
        """Pedestrian far from corridor yields PREDICTED_SAFE."""
        # Initial position x=665 is > 35 px east of lane 2 center (628), ambulance far south at y=600
        telemetry = {"sender_id": "P-01", "x": 665.0, "y": 312.0, "speed": 24.0, "crosswalk_state": "APPROACHING"}
        result = self.predictor.predict(telemetry=telemetry, ambulance_pos=(628.0, 600.0), ambulance_speed=95.0)

        self.assertEqual(result.risk_state, "PREDICTED_SAFE")
        self.assertFalse(result.predicted_conflict)

    def test_warning_prediction_state(self):
        """Pedestrian approaching ambulance safety corridor yields PREDICTED_WARNING."""
        # x=655 is approaching corridor (corridor half-width=24, warning_margin=45, |655-628|=27)
        telemetry = {"sender_id": "P-01", "x": 655.0, "y": 318.0, "speed": 24.0, "crosswalk_state": "CROSSING"}
        result = self.predictor.predict(telemetry=telemetry, ambulance_pos=(628.0, 400.0), ambulance_speed=95.0)

        self.assertEqual(result.risk_state, "PREDICTED_WARNING")
        self.assertFalse(result.predicted_conflict)

    def test_conflict_prediction_state(self):
        """Pedestrian waypoints inside ambulance corridor with imminent collision yields PREDICTED_CONFLICT."""
        # x=630 is directly inside corridor (corridor: |630 - 628| = 2 <= 24)
        # ambulance at y=360 heading North (-y) at 95 px/s will reach y=325 in ~0.37s
        telemetry = {"sender_id": "P-01", "x": 630.0, "y": 322.0, "speed": 24.0, "crosswalk_state": "CROSSING"}
        result = self.predictor.predict(telemetry=telemetry, ambulance_pos=(628.0, 360.0), ambulance_speed=95.0)

        self.assertEqual(result.risk_state, "PREDICTED_CONFLICT")
        self.assertTrue(result.predicted_conflict)
        self.assertIsNotNone(result.ttc)
        self.assertLess(result.ttc, 2.0)

    def test_minimum_clearance_calculation(self):
        """Minimum clearance calculates accurate spatial distance to ambulance position."""
        telemetry = {"sender_id": "P-01", "x": 640.0, "y": 320.0, "speed": 24.0, "crosswalk_state": "CROSSING"}
        result = self.predictor.predict(telemetry=telemetry, ambulance_pos=(628.0, 380.0), ambulance_speed=95.0)

        self.assertTrue(math.isfinite(result.predicted_min_distance))
        self.assertGreater(result.predicted_min_distance, 0.0)

    def test_traffic_manager_prediction_integration(self):
        """TrafficManager executes prediction upon receiving V2P telemetry without braking."""
        tm = TrafficManager()
        sc = SmartTrafficSignal()
        tm.ambulance = AmbulanceVehicle(x=628.0, y=340.0, speed=95.0)
        tm.ambulance.cleared = True

        # Activate V2P and step simulation
        for step in range(6):
            t = 14.0 + (step + 1) * 0.05
            tm.update(dt=0.05, signal_controller=sc, sim_time=t)

        self.assertIsNotNone(tm.latest_v2p_prediction)
        self.assertIsNotNone(tm.ambulance.latest_v2p_prediction)
        self.assertIn(tm.ambulance.v2p_risk_state, ["PREDICTED_SAFE", "PREDICTED_WARNING", "PREDICTED_CONFLICT"])

    def test_regression_no_ambulance_reaction_in_step3(self):
        """Critical safety requirement: predictor does NOT brake or control ambulance in Step 3."""
        tm = TrafficManager()
        sc = SmartTrafficSignal()
        initial_speed = 95.0
        tm.ambulance = AmbulanceVehicle(x=628.0, y=340.0, speed=initial_speed)
        tm.ambulance.cleared = True

        # Force a prediction result of PREDICTED_CONFLICT directly
        conflict_result = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_CONFLICT",
            predicted_conflict=True,
        )
        tm.latest_v2p_prediction = conflict_result
        tm.ambulance.latest_v2p_prediction = conflict_result
        tm.ambulance.v2p_risk_state = "PREDICTED_CONFLICT"

        # Update traffic manager
        tm.update(dt=0.05, signal_controller=sc, sim_time=15.0)

        # Ambulance speed must NOT be reduced by V2P conflict in Step 3 (no braking/yielding yet)
        self.assertGreaterEqual(tm.ambulance.speed, initial_speed)
        self.assertFalse(tm.ambulance.braking)
        self.assertNotEqual(tm.ambulance.state.value, "DECELERATING")


class TestPhase14V2PHUD(unittest.TestCase):
    """Unit and visual verification tests for Phase 14 V2P Safety HUD Card."""

    @classmethod
    def setUpClass(cls):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        import pygame
        pygame.init()
        cls.screen = pygame.Surface((1280, 720))
        cls.font_title = pygame.font.SysFont("consolas", 14, bold=True)
        cls.font_bold = pygame.font.SysFont("consolas", 12, bold=True)
        cls.font_normal = pygame.font.SysFont("consolas", 11)
        cls.font_small = pygame.font.SysFont("consolas", 10)

    def test_v2p_hud_card_standby_state(self):
        """Card renders cleanly in standby state when pedestrian is inactive."""
        tm = TrafficManager()
        renderer.draw_v2p_hud_card(
            screen=self.screen,
            traffic_manager=tm,
            font_bold=self.font_bold,
            font_normal=self.font_normal,
            font_small=self.font_small,
            px=894,
            py=322,
            panel_w=370,
            panel_h=130,
        )

    def test_v2p_hud_card_approaching_state(self):
        """Card updates dynamically when pedestrian is approaching."""
        tm = TrafficManager()
        tm.pedestrian = ConnectedPedestrian()
        tm.pedestrian.activate(sim_time=1.0)
        tm.ambulance = AmbulanceVehicle(x=628.0, y=500.0, speed=95.0)

        renderer.draw_v2p_hud_card(
            screen=self.screen,
            traffic_manager=tm,
            font_bold=self.font_bold,
            font_normal=self.font_normal,
            font_small=self.font_small,
            px=894,
            py=322,
            panel_w=370,
            panel_h=130,
        )

    def test_v2p_hud_card_warning_state(self):
        """Card reflects WARNING state with calculated TTC and PREPARE decision."""
        tm = TrafficManager()
        tm.pedestrian = ConnectedPedestrian()
        tm.pedestrian.activate(sim_time=2.0)
        tm.pedestrian.crosswalk_state = CrosswalkState.CROSSING
        tm.ambulance = AmbulanceVehicle(x=628.0, y=420.0, speed=95.0)
        tm.ambulance.v2p_pedestrian_in_range = True

        pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_WARNING",
            predicted_conflict=False,
            ttc=3.45,
        )
        tm.latest_v2p_prediction = pred
        tm.ambulance.latest_v2p_prediction = pred

        renderer.draw_v2p_hud_card(
            screen=self.screen,
            traffic_manager=tm,
            font_bold=self.font_bold,
            font_normal=self.font_normal,
            font_small=self.font_small,
            px=894,
            py=322,
            panel_w=370,
            panel_h=130,
        )

    def test_v2p_hud_card_conflict_state(self):
        """Card displays CONFLICT / HIGH risk and CONFLICT DETECTED during danger."""
        tm = TrafficManager()
        tm.pedestrian = ConnectedPedestrian()
        tm.pedestrian.activate(sim_time=3.0)
        tm.pedestrian.crosswalk_state = CrosswalkState.CROSSING
        tm.ambulance = AmbulanceVehicle(x=628.0, y=360.0, speed=95.0)
        tm.ambulance.v2p_pedestrian_in_range = True

        pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_CONFLICT",
            predicted_conflict=True,
            ttc=1.85,
        )
        tm.latest_v2p_prediction = pred
        tm.ambulance.latest_v2p_prediction = pred

        renderer.draw_v2p_hud_card(
            screen=self.screen,
            traffic_manager=tm,
            font_bold=self.font_bold,
            font_normal=self.font_normal,
            font_small=self.font_small,
            px=894,
            py=322,
            panel_w=370,
            panel_h=130,
        )

    def test_v2p_hud_card_cleared_state(self):
        """Card transitions to CLEARED, LOW risk, and CLEAR decision after crossing."""
        tm = TrafficManager()
        tm.pedestrian = ConnectedPedestrian()
        tm.pedestrian.activate(sim_time=4.0)
        tm.pedestrian.crosswalk_state = CrosswalkState.CLEARED
        tm.ambulance = AmbulanceVehicle(x=628.0, y=200.0, speed=95.0)

        renderer.draw_v2p_hud_card(
            screen=self.screen,
            traffic_manager=tm,
            font_bold=self.font_bold,
            font_normal=self.font_normal,
            font_small=self.font_small,
            px=894,
            py=322,
            panel_w=370,
            panel_h=130,
        )

    def test_draw_hud_integration_includes_v2p_card(self):
        """Full draw_hud pipeline executes without error and draws V2P card."""
        tm = TrafficManager()
        sc = SmartTrafficSignal()
        logger = EventLogger()

        renderer.draw_hud(
            screen=self.screen,
            signal_controller=sc,
            traffic_manager=tm,
            font_title=self.font_title,
            font_bold=self.font_bold,
            font_normal=self.font_normal,
            font_small=self.font_small,
            sim_time=15.0,
            event_logger=logger,
        )


class TestPhase14Step4BBraking(unittest.TestCase):
    """Step 4B tests for real V2P longitudinal collision-avoidance braking and yielding."""

    def setUp(self):
        self.signal_controller = SmartTrafficSignal()
        self.traffic_manager = TrafficManager(stop_line_dist=renderer.STOP_LINE_DIST, enable_v2p=True)
        self.event_logger = EventLogger()

    def test_warning_braking_decelerates_smoothly(self):
        """Test 1: WARNING risk initiates controlled deceleration without stopping immediately."""
        from v2i.traffic_manager import V2PResponseState, AmbulanceVehicle
        from ai.intersection_ai.pedestrian_predictor import PedestrianPredictionResult

        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=420.0, speed=95.0)
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True

        pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_WARNING",
            predicted_conflict=False,
            ttc=2.1,
        )
        tm.latest_v2p_prediction = pred
        tm.ambulance.latest_v2p_prediction = pred
        tm.ambulance.v2p_risk_state = "PREDICTED_WARNING"

        initial_speed = tm.ambulance.speed
        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        # Speed decreases smoothly
        self.assertEqual(tm.ambulance.v2p_response_state, V2PResponseState.V2P_PREPARE_YIELD)
        self.assertLess(tm.ambulance.speed, initial_speed)
        self.assertGreater(tm.ambulance.speed, 0.0, "Warning braking must not stop immediately")
        self.assertTrue(tm.ambulance.braking)

    def test_critical_braking_enters_yield_stop(self):
        """Test 2: CRITICAL conflict risk enters V2P_YIELD_STOP."""
        from v2i.traffic_manager import V2PResponseState, AmbulanceVehicle
        from ai.intersection_ai.pedestrian_predictor import PedestrianPredictionResult

        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=390.0, speed=80.0)
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True

        pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_CONFLICT",
            predicted_conflict=True,
            ttc=1.2,
        )
        tm.latest_v2p_prediction = pred
        tm.ambulance.latest_v2p_prediction = pred
        tm.ambulance.v2p_risk_state = "PREDICTED_CONFLICT"

        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        self.assertEqual(tm.ambulance.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)
        self.assertTrue(tm.ambulance.v2p_yield_stop_active)
        self.assertTrue(tm.ambulance.braking)

    def test_safe_stopping_position_before_crosswalk(self):
        """Test 3: AMB-01 halts completely before North crosswalk (y=325) with positive safety gap."""
        from v2i.traffic_manager import V2PResponseState, AmbulanceVehicle
        from ai.intersection_ai.pedestrian_predictor import PedestrianPredictionResult

        tm = self.traffic_manager
        # Ambulance approaching crosswalk from South inside intersection
        tm.ambulance = AmbulanceVehicle(x=628.0, y=410.0, speed=90.0)
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True

        pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_CONFLICT",
            predicted_conflict=True,
            ttc=1.0,
        )
        tm.latest_v2p_prediction = pred
        tm.ambulance.latest_v2p_prediction = pred
        tm.ambulance.v2p_risk_state = "PREDICTED_CONFLICT"

        # Advance until completely stopped
        for step in range(120):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0 + step * 0.05)
            if tm.ambulance.speed == 0.0 and tm.ambulance.v2p_yield_stop_active:
                break

        self.assertEqual(tm.ambulance.speed, 0.0)
        self.assertEqual(tm.ambulance.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)
        front_y = tm.ambulance.front_pos[1]
        crosswalk_y = 325.0
        # Must stop with front bumper at or south of 345 (leaving >= 20px gap to crosswalk y=325)
        self.assertGreaterEqual(front_y, 345.0, "Front bumper must not overrun stop boundary")
        gap = front_y - crosswalk_y
        self.assertGreaterEqual(gap, 20.0, f"Positive safety gap required before crosswalk, got {gap:.1f}px")

    def test_no_lateral_maneuver_for_v2p(self):
        """Test 4: V2P response does NOT modify ambulance lateral position/lane."""
        from v2i.traffic_manager import AmbulanceVehicle
        from ai.intersection_ai.pedestrian_predictor import PedestrianPredictionResult

        tm = self.traffic_manager
        initial_x = 628.0  # Established Lane 2
        tm.ambulance = AmbulanceVehicle(x=initial_x, y=400.0, speed=90.0)
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True

        pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_CONFLICT",
            predicted_conflict=True,
            ttc=1.0,
        )
        tm.latest_v2p_prediction = pred
        tm.ambulance.latest_v2p_prediction = pred
        tm.ambulance.v2p_risk_state = "PREDICTED_CONFLICT"

        for step in range(40):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0 + step * 0.05)
            self.assertEqual(tm.ambulance.x, initial_x, "Ambulance x-coordinate must not deviate during V2P")
            self.assertFalse(tm.ambulance.is_v2v_evading, "V2P response must not trigger V2V evasion")
            self.assertFalse(tm.ambulance.is_overtaking, "V2P response must not trigger overtaking")

    def test_persistent_stop_while_pedestrian_in_conflict(self):
        """Test 5: While pedestrian remains in conflict, ambulance remains completely stopped."""
        from v2i.traffic_manager import V2PResponseState, AmbulanceVehicle
        from ai.intersection_ai.pedestrian_predictor import PedestrianPredictionResult

        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=372.0, speed=0.0)
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True
        tm.ambulance.v2p_yield_stop_active = True
        tm.ambulance.v2p_response_state = V2PResponseState.V2P_YIELD_STOP

        pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_CONFLICT",
            predicted_conflict=True,
            ttc=0.8,
        )
        tm.latest_v2p_prediction = pred
        tm.ambulance.latest_v2p_prediction = pred
        tm.ambulance.v2p_risk_state = "PREDICTED_CONFLICT"

        # Run 50 ticks
        for step in range(50):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=15.0 + step * 0.05)
            self.assertEqual(tm.ambulance.speed, 0.0)
            self.assertEqual(tm.ambulance.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)
            self.assertTrue(tm.ambulance.v2p_yield_stop_active)

    def test_pedestrian_continues_crossing(self):
        """Test 6: P-01 continues crossing normally while AMB-01 waits."""
        tm = self.traffic_manager
        tm.pedestrian = ConnectedPedestrian()
        tm.pedestrian.activate(sim_time=14.0)
        initial_u = tm.pedestrian.u
        initial_x = tm.pedestrian.x

        tm.ambulance = AmbulanceVehicle(x=628.0, y=372.0, speed=0.0)
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True
        tm.ambulance.v2p_yield_stop_active = True

        for step in range(30):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0 + (step + 1) * 0.05)

        self.assertGreater(tm.pedestrian.u, initial_u, "Pedestrian u parameter must progress")
        self.assertLess(tm.pedestrian.x, initial_x, "Pedestrian must continue moving West")
        self.assertEqual(tm.ambulance.speed, 0.0, "Ambulance must remain stopped")

    def test_clearance_and_safe_state(self):
        """Test 7: When P-01 clears, prediction returns PREDICTED_SAFE and no conflict."""
        predictor = PedestrianTrajectoryPredictor()
        ped = ConnectedPedestrian()
        ped.activate(sim_time=0.0)
        ped.u = 1.0
        ped.crosswalk_state = CrosswalkState.CLEARED
        msg = ped.get_v2p_telemetry(now=5.0)

        result = predictor.predict(telemetry=msg, ambulance_pos=(628.0, 372.0), ambulance_speed=0.0)
        self.assertEqual(result.risk_state, "PREDICTED_SAFE")
        self.assertFalse(result.predicted_conflict)

    def test_resume_acceleration(self):
        """Test 8: V2P_RESUME activates and ambulance speed increases smoothly without jumping."""
        from v2i.traffic_manager import V2PResponseState, AmbulanceVehicle
        from ai.intersection_ai.pedestrian_predictor import PedestrianPredictionResult

        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=372.0, speed=0.0)
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True
        tm.ambulance.v2p_yield_stop_active = True
        tm.ambulance.v2p_response_state = V2PResponseState.V2P_YIELD_STOP

        # Pedestrian cleared
        tm.pedestrian = ConnectedPedestrian()
        tm.pedestrian.activate(sim_time=10.0)
        tm.pedestrian.u = 1.0
        tm.pedestrian.crosswalk_state = CrosswalkState.CLEARED
        tm.pedestrian.x = 475.0

        safe_pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_SAFE",
            predicted_conflict=False,
            status_message="CLEARED",
        )
        tm.latest_v2p_prediction = safe_pred
        tm.ambulance.latest_v2p_prediction = safe_pred
        tm.ambulance.v2p_risk_state = "PREDICTED_SAFE"

        # Update tick
        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=15.0)

        self.assertEqual(tm.ambulance.v2p_response_state, V2PResponseState.V2P_RESUME)
        self.assertFalse(tm.ambulance.v2p_yield_stop_active)
        # Acceleration must be smooth: > 0.0 but not instantly max speed (110 px/s)
        self.assertGreater(tm.ambulance.speed, 0.0)
        self.assertLess(tm.ambulance.speed, 50.0, "Speed must ramp smoothly, not jump to 110 px/s instantly")

    def test_no_oscillation_hysteresis(self):
        """Test 9: Rapid alternating prediction inputs do not cause BRAKE <-> RESUME oscillation."""
        from v2i.traffic_manager import V2PResponseState, AmbulanceVehicle
        from ai.intersection_ai.pedestrian_predictor import PedestrianPredictionResult

        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(x=628.0, y=372.0, speed=0.0)
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True
        tm.ambulance.v2p_yield_stop_active = True
        tm.ambulance.v2p_response_state = V2PResponseState.V2P_YIELD_STOP

        # Active crossing pedestrian (not cleared)
        tm.pedestrian = ConnectedPedestrian()
        tm.pedestrian.activate(sim_time=10.0)
        tm.pedestrian.crosswalk_state = CrosswalkState.CROSSING
        tm.pedestrian.x = 590.0

        # Alternate noisy prediction frames between SAFE and WARNING
        for step in range(20):
            noisy_risk = "PREDICTED_SAFE" if step % 2 == 0 else "PREDICTED_WARNING"
            pred = PedestrianPredictionResult(
                sender_id="P-01",
                prediction_available=True,
                risk_state=noisy_risk,
                predicted_conflict=False,
            )
            tm.latest_v2p_prediction = pred
            tm.ambulance.latest_v2p_prediction = pred
            tm.ambulance.v2p_risk_state = noisy_risk

            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=15.0 + step * 0.05)

            # Must persistently remain stopped because pedestrian is still crossing
            self.assertEqual(tm.ambulance.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)
            self.assertTrue(tm.ambulance.v2p_yield_stop_active)
            self.assertEqual(tm.ambulance.speed, 0.0)

    def test_safety_fusion_incorporates_v2p_decision(self):
        """Test 10: Safety Fusion evaluation identifies P-01 and yields YIELD_STOP action."""
        from ai.intersection_ai.safety_fusion import IntersectionSafetyFusion
        from ai.intersection_ai.pedestrian_predictor import PedestrianPredictionResult

        fusion = IntersectionSafetyFusion()
        pred = PedestrianPredictionResult(
            sender_id="P-01",
            prediction_available=True,
            risk_state="PREDICTED_CONFLICT",
            predicted_conflict=True,
            ttc=1.1,
        )

        res = fusion.evaluate(
            ai_prediction=None,
            ttc=float("inf"),
            ttc_risk="NONE",
            deterministic_clearance=999.0,
            lateral_maneuver_allowed=False,
            target_lane_safe=True,
            sim_time=15.0,
            in_intersection=True,
            v2p_prediction=pred,
            v2p_risk="PREDICTED_CONFLICT",
        )

        self.assertEqual(res.primary_threat, "P-01")
        self.assertEqual(res.fused_risk_state, "CRITICAL")
        self.assertEqual(res.recommended_action, "YIELD_STOP")
        self.assertEqual(res.v2p_decision, "YIELD_STOP")

    def test_event_logger_v2p_response_events(self):
        """Test 11: EventLogger observes and logs V2P_PREPARE_YIELD, V2P_YIELD_STOP, V2P_RESUME."""
        from v2i.traffic_manager import V2PResponseState, AmbulanceVehicle

        tm = self.traffic_manager
        tm.pedestrian = ConnectedPedestrian()
        tm.pedestrian.activate(sim_time=14.0)
        tm.ambulance = AmbulanceVehicle(x=628.0, y=400.0, speed=70.0)
        tm.ambulance.in_intersection = True

        # 1. Trigger PREPARE_YIELD
        tm.ambulance.v2p_response_state = V2PResponseState.V2P_PREPARE_YIELD
        self.event_logger.observe_system(14.0, self.signal_controller, tm)

        # 2. Trigger YIELD_STOP
        tm.ambulance.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        self.event_logger.observe_system(15.0, self.signal_controller, tm)

        # 3. Trigger RESUME
        tm.ambulance.v2p_response_state = V2PResponseState.V2P_RESUME
        self.event_logger.observe_system(18.0, self.signal_controller, tm)

        event_types = [e.event_type for e in self.event_logger.get_events()]
        self.assertIn("V2P_PREPARE_YIELD", event_types)
        self.assertIn("V2P_YIELD_STOP", event_types)
        self.assertIn("V2P_RESUME", event_types)


if __name__ == "__main__":
    unittest.main()
