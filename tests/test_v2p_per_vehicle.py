"""Tests for Vehicle-Specific Pedestrian Collision Avoidance (V2P Bug Fix).

Validates all 10 required test scenarios:
1. AMB-01 conflict: P-01 intersects AMB-01 trajectory -> AMB-01 initiates V2P braking.
2. Adjacent civilian conflict: P-01 intersects C-02 trajectory -> C-02 initiates V2P braking independently.
3. Non-conflicting civilian: P-01 does not intersect C-03 trajectory -> C-03 maintains normal behavior.
4. Different directions: Vehicles moving away from conflict area do not brake.
5. Vehicle-specific risk coexistence: AMB-01=CRITICAL, C-02=WARNING, C-03=SAFE simultaneously.
6. Adjacent vehicle stopping: C-02 independently halts before North crosswalk with positive safety gap.
7. Pedestrian clearance: AMB-01 and C-02 independently resume acceleration after P-01 clears.
8. No global braking: Global V2P risk does not clamp all vehicles.
9. Existing V2V regression: V2V overtaking, hazard detection, and safety fusion remain intact.
10. Existing V2I regression: Emergency preemption and RSU phase control remain intact.
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from v2i.traffic_manager import (
    TrafficManager,
    CivilianVehicle,
    AmbulanceVehicle,
    V2PResponseState,
    VehicleState,
    SOUTH_PRIMARY_LANE_X,
    SOUTH_OVERTAKE_LANE_X,
    STOP_LINE_BUFFER,
)
from v2i.smart_signal import SmartTrafficSignal, SignalState, CyclePhase
from v2i.pedestrian import ConnectedPedestrian, CrosswalkState, P0, P1, P2, P3, eval_cubic_bezier
from v2i.v2p_manager import IntersectionV2PManager
from v2i.event_logger import EventLogger, EventCategory
from ai.intersection_ai.pedestrian_predictor import (
    PedestrianTrajectoryPredictor,
    PedestrianConflictAnalyzer,
    PedestrianPredictionResult,
    PedestrianWaypoint,
)


class TestV2PPerVehicle(unittest.TestCase):
    """Vehicle-specific V2P collision avoidance unit and regression tests."""

    def setUp(self):
        self.signal_controller = SmartTrafficSignal()
        self.traffic_manager = TrafficManager(stop_line_dist=75, enable_v2p=True)
        self.event_logger = EventLogger()
        self.predictor = PedestrianTrajectoryPredictor()

    def test_01_amb_01_conflict(self):
        """Test 1: P-01 intersects AMB-01 trajectory -> AMB-01 initiates V2P braking."""
        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(
            vehicle_id="AMB-01",
            approach="SOUTH",
            x=SOUTH_OVERTAKE_LANE_X,  # 628.0
            y=410.0,
            speed=90.0,
        )
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True

        # Pedestrian P-01 entering Lane 2 corridor (x~628)
        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.x = 630.0
        ped.y = 322.0
        tm.pedestrian = ped
        tm.v2p_manager = IntersectionV2PManager()

        initial_speed = tm.ambulance.speed
        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        self.assertIn(
            tm.ambulance.v2p_response_state,
            (V2PResponseState.V2P_YIELD_STOP, V2PResponseState.V2P_PREPARE_YIELD),
        )
        self.assertTrue(tm.ambulance.braking)
        self.assertLess(tm.ambulance.speed, initial_speed)

    def test_02_adjacent_civilian_conflict(self):
        """Test 2: P-01 intersects C-02 trajectory -> C-02 initiates V2P braking independently."""
        tm = self.traffic_manager
        # AMB-01 in Lane 2 (x=628), C-02 in Lane 1 (x=592) traveling beside AMB-01
        tm.ambulance = AmbulanceVehicle(
            vehicle_id="AMB-01",
            approach="SOUTH",
            x=SOUTH_OVERTAKE_LANE_X,
            y=410.0,
            speed=85.0,
        )
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True

        c02 = CivilianVehicle(
            vehicle_id="C-02",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,  # 592.0
            y=415.0,
            speed=85.0,
        )
        tm.vehicles.append(c02)

        # Pedestrian P-01 heading into Lane 1 corridor (x~592)
        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.x = 595.0
        ped.y = 325.0
        tm.pedestrian = ped
        tm.v2p_manager = IntersectionV2PManager()

        c02_initial_speed = c02.speed
        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        # C-02 must independently evaluate risk and initiate braking
        self.assertIn(
            c02.v2p_response_state,
            (V2PResponseState.V2P_YIELD_STOP, V2PResponseState.V2P_PREPARE_YIELD),
        )
        self.assertTrue(c02.braking)
        self.assertLess(c02.speed, c02_initial_speed)

    def test_03_non_conflicting_civilian(self):
        """Test 3: P-01 does not intersect C-03 trajectory -> C-03 maintains normal speed."""
        tm = self.traffic_manager
        c03 = CivilianVehicle(
            vehicle_id="C-03",
            approach="WEST",
            x=100.0,
            y=447.0,
            speed=95.0,
            target_speed=95.0,
        )
        tm.vehicles.append(c03)

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.x = 620.0
        ped.y = 325.0
        tm.pedestrian = ped
        tm.v2p_manager = IntersectionV2PManager()

        # Set West signal GREEN so signal doesn't stop C-03
        self.signal_controller.current_phase = CyclePhase.NS_RED_EW_GREEN

        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        # C-03 must evaluate to SAFE and not undergo V2P braking
        self.assertEqual(c03.v2p_risk_state, "PREDICTED_SAFE")
        self.assertEqual(c03.v2p_response_state, V2PResponseState.V2P_MONITORING)
        self.assertFalse(c03.v2p_yield_stop_active)
        self.assertAlmostEqual(c03.speed, 95.0, delta=2.0)

    def test_04_different_directions_traveling_away(self):
        """Test 4: Vehicle traveling away from crosswalk must not react to V2P."""
        tm = self.traffic_manager
        # Vehicle on South approach that has already cleared past North crosswalk (y=325)
        c_cleared = CivilianVehicle(
            vehicle_id="C-CLEARED",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=240.0,  # Far north of y=325, traveling away North (-Y)
            speed=90.0,
            target_speed=90.0,
        )
        c_cleared.past_stop_line = True
        c_cleared.cleared = True
        tm.vehicles.append(c_cleared)

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.x = 590.0
        ped.y = 325.0
        tm.pedestrian = ped
        tm.v2p_manager = IntersectionV2PManager()

        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        self.assertEqual(c_cleared.v2p_risk_state, "PREDICTED_SAFE")
        self.assertEqual(c_cleared.v2p_response_state, V2PResponseState.V2P_MONITORING)
        self.assertFalse(c_cleared.braking)

    def test_05_vehicle_specific_risk_coexistence(self):
        """Test 5: AMB-01=CRITICAL, C-02=WARNING, C-03=SAFE coexist simultaneously."""
        analyzer = PedestrianConflictAnalyzer()

        # Predicted pedestrian waypoints crossing around Lane 2 (x~628) and approaching Lane 1 (x~592)
        waypoints = [
            PedestrianWaypoint(horizon_offset_s=0.25, x=627.0, y=325.0),
            PedestrianWaypoint(horizon_offset_s=0.50, x=622.0, y=326.0),
            PedestrianWaypoint(horizon_offset_s=0.75, x=615.0, y=327.0),
            PedestrianWaypoint(horizon_offset_s=1.00, x=608.0, y=328.0),
            PedestrianWaypoint(horizon_offset_s=1.25, x=600.0, y=329.0),
            PedestrianWaypoint(horizon_offset_s=1.50, x=592.0, y=330.0),
        ]

        # 1. AMB-01 in Lane 2 (x=628), close to crosswalk (y=390, speed=75) -> CRITICAL
        amb_risk, amb_conflict, _, _ = analyzer.evaluate_vehicle(
            waypoints=waypoints,
            veh_x=628.0,
            veh_y=390.0,
            veh_speed=75.0,
            veh_length=44.0,
            veh_width=20.0,
            current_x=628.0,
            approach="SOUTH",
        )

        # 2. C-02 in Lane 1 (x=592), farther back (y=440, speed=70) -> WARNING
        c02_risk, c02_conflict, _, _ = analyzer.evaluate_vehicle(
            waypoints=waypoints,
            veh_x=592.0,
            veh_y=440.0,
            veh_speed=70.0,
            veh_length=36.0,
            veh_width=18.0,
            current_x=628.0,
            approach="SOUTH",
        )

        # 3. C-03 on East approach (y=383, speed=80) -> SAFE
        c03_risk, c03_conflict, _, _ = analyzer.evaluate_vehicle(
            waypoints=waypoints,
            veh_x=700.0,
            veh_y=383.0,
            veh_speed=80.0,
            veh_vx=-1.0,
            veh_vy=0.0,
            veh_length=36.0,
            veh_width=18.0,
            approach="EAST",
        )

        self.assertEqual(amb_risk, "PREDICTED_CONFLICT")
        self.assertTrue(amb_conflict)

        self.assertEqual(c02_risk, "PREDICTED_WARNING")
        self.assertFalse(c02_conflict)

        self.assertEqual(c03_risk, "PREDICTED_SAFE")
        self.assertFalse(c03_conflict)

    def test_06_adjacent_vehicle_stopping_independently(self):
        """Test 6: C-02 halts completely before North crosswalk without inheriting AMB-01 state."""
        tm = self.traffic_manager
        c02 = CivilianVehicle(
            vehicle_id="C-02",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,  # 592.0
            y=410.0,
            speed=80.0,
        )
        c02.past_stop_line = True
        c02.in_intersection = True
        tm.vehicles.append(c02)

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.target_speed = 8.0
        ped.speed = 8.0
        ped.u = self.predictor.find_progress_u(592.0)
        pos, vel = eval_cubic_bezier(ped.p0, ped.p1, ped.p2, ped.p3, ped.u)
        ped.x = pos[0]
        ped.y = pos[1]
        tm.pedestrian = ped
        tm.v2p_manager = IntersectionV2PManager()

        # Advance simulation until C-02 comes to a full stop
        stopped = False
        for step in range(60):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0 + step * 0.05)
            if c02.speed == 0.0 and c02.v2p_yield_stop_active:
                stopped = True
                break

        self.assertTrue(stopped, f"C-02 should have halted, final speed={c02.speed}, state={c02.v2p_response_state}")
        self.assertEqual(c02.speed, 0.0)
        self.assertEqual(c02.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)
        self.assertTrue(c02.v2p_yield_stop_active)

        # Front bumper must stop before North crosswalk (y=325) leaving >= 20px buffer
        front_y = c02.front_pos[1]
        self.assertGreaterEqual(front_y, 345.0)
        gap = front_y - 325.0
        self.assertGreaterEqual(gap, 20.0)

    def test_07_pedestrian_clearance_independent_resume(self):
        """Test 7: After P-01 clears, AMB-01 and C-02 resume independently."""
        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(
            vehicle_id="AMB-01",
            approach="SOUTH",
            x=SOUTH_OVERTAKE_LANE_X,
            y=372.0,
            speed=0.0,
        )
        tm.ambulance.in_intersection = True
        tm.ambulance.is_authorized = True
        tm.ambulance.v2p_yield_stop_active = True
        tm.ambulance.v2p_response_state = V2PResponseState.V2P_YIELD_STOP

        c02 = CivilianVehicle(
            vehicle_id="C-02",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=372.0,
            speed=0.0,
        )
        c02.past_stop_line = True
        c02.in_intersection = True
        c02.v2p_yield_stop_active = True
        c02.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        tm.vehicles.append(c02)

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.crosswalk_state = CrosswalkState.CLEARED
        ped.x = 460.0  # West sidewalk
        ped.u = 1.0
        tm.pedestrian = ped
        tm.v2p_active = True
        tm.v2p_manager = IntersectionV2PManager()

        # Update simulation after clearance
        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=20.0)

        self.assertEqual(tm.ambulance.v2p_response_state, V2PResponseState.V2P_RESUME)
        self.assertFalse(tm.ambulance.v2p_yield_stop_active)

        self.assertEqual(c02.v2p_response_state, V2PResponseState.V2P_RESUME)
        self.assertFalse(c02.v2p_yield_stop_active)

    def test_08_no_global_braking(self):
        """Test 8: Global V2P risk does not clamp all vehicles."""
        tm = self.traffic_manager
        # Civilian vehicle far away on SOUTH approach
        c_far = CivilianVehicle(
            vehicle_id="C-FAR",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=700.0,
            speed=95.0,
            target_speed=95.0,
        )
        # Civilian vehicle on WEST approach
        c_west = CivilianVehicle(
            vehicle_id="C-WEST",
            approach="WEST",
            x=200.0,
            y=447.0,
            speed=90.0,
            target_speed=90.0,
        )
        tm.vehicles.extend([c_far, c_west])

        # Active pedestrian crossing North crosswalk (CRITICAL for Lane 2)
        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.x = 628.0
        ped.y = 325.0
        tm.pedestrian = ped
        tm.v2p_manager = IntersectionV2PManager()

        # Ensure signals don't stop c_west
        self.signal_controller.current_phase = CyclePhase.NS_RED_EW_GREEN

        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        # Neither vehicle should have their speed set to 0.0 or enter YIELD_STOP
        self.assertNotEqual(c_far.speed, 0.0)
        self.assertNotEqual(c_west.speed, 0.0)
        self.assertNotEqual(c_far.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)
        self.assertNotEqual(c_west.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)

    def test_09_v2v_regression(self):
        """Test 9: Existing V2V overtaking and hazard response remain intact."""
        tm = self.traffic_manager
        tm.ambulance = AmbulanceVehicle(
            vehicle_id="AMB-01",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=600.0,
            speed=90.0,
        )
        tm.ambulance.is_authorized = True

        c01 = CivilianVehicle(
            vehicle_id="C-01",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=520.0,
            speed=15.0,  # Decelerating obstacle
        )
        c01.set_hazard("DECELERATING", target_speed=15.0)
        tm.vehicles.append(c01)

        # AMB-01 should initiate overtaking to Lane 2 without V2P confusion
        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=10.0)

        self.assertTrue(tm.ambulance.is_overtaking or tm.ambulance.target_lane_x == SOUTH_OVERTAKE_LANE_X)
        self.assertNotEqual(tm.ambulance.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)

    def test_10_v2i_regression(self):
        """Test 10: Existing V2I emergency preemption remains intact."""
        signal = self.signal_controller
        signal.current_phase = CyclePhase.NS_RED_EW_GREEN

        req = {
            "type": "EMERGENCY_REQUEST",
            "vehicleId": "AMB-01",
            "vehicleType": "EMERGENCY",
            "emergency": True,
            "approach": "SOUTH",
            "speed": 95.0,
            "distance": 150.0,
            "position": (628.0, 600.0),
            "eta": 1.5,
            "timestamp": 12.0,
        }

        accepted = signal.receive_emergency_request(req, current_time=12.0, auto_preempt=True)
        self.assertTrue(accepted)
        self.assertIn(
            signal.current_phase,
            (
                CyclePhase.PREEMPTION_YELLOW,
                CyclePhase.PREEMPTION_ALL_RED,
                CyclePhase.EMERGENCY_SOUTH_GREEN,
            ),
        )


if __name__ == "__main__":
    unittest.main()
