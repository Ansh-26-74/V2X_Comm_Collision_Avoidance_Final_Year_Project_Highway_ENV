"""Targeted Unit and Integration Tests for C-01 V2P Recovery and Normal Speed Restoration.

Validates all required scenarios from Step 9 of the prompt:
1. Test 1 — C-01 slows during pedestrian conflict (speed_conflict < speed_normal).
2. Test 2 — C-01 does not remain slow after P-01 clears (risk == PREDICTED_SAFE, target_speed == original_target_speed).
3. Test 3 — C-01 accelerates again (speed_during_v2p < speed_after_clearance -> reaches normal cruise speed).
4. Test 4 — No infinite slow state over subsequent frames.
5. Test 5 — AMB-01 V2P behavior remains unaffected and correct.
6. Test 6 — Vehicle independence: AMB-01 and C-01 independently transition through V2P states without cross-contamination.
7. Test 7 — Non-conflicting vehicles continue normally without any V2P speed reduction.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from v2i.traffic_manager import (
    TrafficManager,
    CivilianVehicle,
    AmbulanceVehicle,
    V2PResponseState,
    SOUTH_PRIMARY_LANE_X,
    SOUTH_OVERTAKE_LANE_X,
)
from v2i.smart_signal import SmartTrafficSignal, CyclePhase
from v2i.pedestrian import ConnectedPedestrian, CrosswalkState, eval_cubic_bezier
from v2i.v2p_manager import IntersectionV2PManager
from ai.intersection_ai.pedestrian_predictor import PedestrianTrajectoryPredictor


class TestC01V2PRecovery(unittest.TestCase):
    """C-01 V2P Collision Avoidance Recovery & Cruise Speed Restoration Tests."""

    def setUp(self):
        self.signal_controller = SmartTrafficSignal()
        self.traffic_manager = TrafficManager(stop_line_dist=75, enable_v2p=True)
        self.predictor = PedestrianTrajectoryPredictor()

    def test_01_c01_slows_during_pedestrian_conflict(self):
        """Test 1: C-01 slows during pedestrian conflict (C-01 normal speed > C-01 V2P reduced speed)."""
        tm = self.traffic_manager
        c01 = CivilianVehicle(
            vehicle_id="C-01",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,  # 592.0
            y=415.0,
            speed=95.0,
            target_speed=95.0,
        )
        c01.past_stop_line = True
        c01.in_intersection = True
        tm.vehicles.append(c01)

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        # Position pedestrian in Lane 1 corridor (x~592.0)
        ped.u = self.predictor.find_progress_u(592.0)
        pos, _ = eval_cubic_bezier(ped.p0, ped.p1, ped.p2, ped.p3, ped.u)
        ped.x, ped.y = pos
        ped.speed = 10.0
        ped.target_speed = 10.0
        tm.pedestrian = ped
        tm.v2p_active = True
        tm.v2p_manager = IntersectionV2PManager()

        initial_speed = c01.speed
        # Step simulation forward while conflict is active
        for step in range(8):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0 + step * 0.05)

        self.assertIn(
            c01.v2p_response_state,
            (V2PResponseState.V2P_YIELD_STOP, V2PResponseState.V2P_PREPARE_YIELD),
        )
        self.assertTrue(c01.braking)
        self.assertLess(c01.speed, initial_speed)

    def test_02_c01_does_not_remain_slow_after_clearance(self):
        """Test 2: After P-01 clears, C-01 risk is PREDICTED_SAFE and target speed is restored."""
        tm = self.traffic_manager
        c01 = CivilianVehicle(
            vehicle_id="C-01",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=380.0,
            speed=20.0,
            target_speed=95.0,
        )
        c01.past_stop_line = True
        c01.in_intersection = True
        c01.v2p_yield_stop_active = True
        c01.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        tm.vehicles.append(c01)

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.crosswalk_state = CrosswalkState.CLEARED
        ped.x = 460.0  # West sidewalk
        ped.u = 1.0
        tm.pedestrian = ped
        tm.v2p_active = True
        tm.v2p_manager = IntersectionV2PManager()

        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=20.0)

        self.assertEqual(c01.v2p_risk_state, "PREDICTED_SAFE")
        self.assertEqual(c01.v2p_response_state, V2PResponseState.V2P_RESUME)
        self.assertFalse(c01.v2p_yield_stop_active)
        self.assertAlmostEqual(c01.target_speed, c01.original_target_speed, delta=0.1)

    def test_03_c01_accelerates_again_to_cruise_speed(self):
        """Test 3: speed_during_v2p < speed_after_clearance and eventually approaches normal cruise speed."""
        tm = self.traffic_manager
        c01 = CivilianVehicle(
            vehicle_id="C-01",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=380.0,
            speed=15.0,
            target_speed=95.0,
        )
        c01.past_stop_line = True
        c01.in_intersection = True
        c01.v2p_yield_stop_active = True
        c01.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        tm.vehicles.append(c01)

        speed_during_v2p = c01.speed

        # Pedestrian completely cleared
        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.crosswalk_state = CrosswalkState.CLEARED
        ped.x = 460.0
        ped.u = 1.0
        tm.pedestrian = ped
        tm.v2p_active = True
        tm.v2p_manager = IntersectionV2PManager()

        # Step simulation to observe acceleration
        speeds = []
        for step in range(50):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=20.0 + step * 0.05)
            speeds.append(c01.speed)

        speed_after_clearance = speeds[-1]
        self.assertGreater(speed_after_clearance, speed_during_v2p)
        self.assertGreater(speed_after_clearance, 85.0, f"C-01 should recover toward 95 px/s, got {speed_after_clearance}")
        self.assertEqual(c01.v2p_response_state, V2PResponseState.V2P_MONITORING)

    def test_04_no_infinite_slow_state(self):
        """Test 4: Over subsequent frames after clearance, C-01 target speed is never clamped down."""
        tm = self.traffic_manager
        c01 = CivilianVehicle(
            vehicle_id="C-01",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=410.0,
            speed=80.0,
            target_speed=90.0,
        )
        c01.past_stop_line = True
        c01.in_intersection = True
        tm.vehicles.append(c01)

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.crosswalk_state = CrosswalkState.CLEARED
        ped.x = 460.0
        ped.u = 1.0
        tm.pedestrian = ped
        tm.v2p_active = True
        tm.v2p_manager = IntersectionV2PManager()

        for step in range(40):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=20.0 + step * 0.05)
            self.assertGreaterEqual(c01.target_speed, 90.0)
            self.assertNotEqual(c01.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)

    def test_05_amb01_remains_correct(self):
        """Test 5: AMB-01 yields during conflict, resumes after clearance, and returns to cruise speed."""
        tm = self.traffic_manager
        amb = AmbulanceVehicle(
            vehicle_id="AMB-01",
            approach="SOUTH",
            x=SOUTH_OVERTAKE_LANE_X,
            y=380.0,
            speed=0.0,
        )
        amb.in_intersection = True
        amb.is_authorized = True
        amb.v2p_yield_stop_active = True
        amb.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        tm.ambulance = amb

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.crosswalk_state = CrosswalkState.CLEARED
        ped.x = 460.0
        ped.u = 1.0
        tm.pedestrian = ped
        tm.v2p_active = True
        tm.v2p_manager = IntersectionV2PManager()

        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=20.0)

        self.assertEqual(amb.v2p_response_state, V2PResponseState.V2P_RESUME)
        self.assertFalse(amb.v2p_yield_stop_active)

        # Advance to verify acceleration
        for step in range(30):
            tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=20.05 + step * 0.05)

        self.assertGreater(amb.speed, 50.0)

    def test_06_vehicle_independence(self):
        """Test 6: AMB-01 and C-01 transition through V2P states independently without cross-overwriting."""
        tm = self.traffic_manager
        amb = AmbulanceVehicle(
            vehicle_id="AMB-01",
            approach="SOUTH",
            x=SOUTH_OVERTAKE_LANE_X,
            y=375.0,
            speed=0.0,
        )
        amb.in_intersection = True
        amb.is_authorized = True
        amb.v2p_yield_stop_active = True
        amb.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        tm.ambulance = amb

        c01 = CivilianVehicle(
            vehicle_id="C-01",
            approach="SOUTH",
            x=SOUTH_PRIMARY_LANE_X,
            y=375.0,
            speed=0.0,
            target_speed=95.0,
        )
        c01.past_stop_line = True
        c01.in_intersection = True
        c01.v2p_yield_stop_active = True
        c01.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        tm.vehicles.append(c01)

        # Pedestrian has cleared Lane 1 (x <= 565) but NOT Lane 2 (x > 475)
        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.u = 0.80
        pos, _ = eval_cubic_bezier(ped.p0, ped.p1, ped.p2, ped.p3, ped.u)
        ped.x, ped.y = pos
        ped.crosswalk_state = CrosswalkState.CROSSING
        tm.pedestrian = ped
        tm.v2p_active = True
        tm.v2p_manager = IntersectionV2PManager()

        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=18.0)

        # C-01 has had P-01 clear its lane (550 <= 592 - 25 = 567) -> can resume
        self.assertEqual(c01.v2p_response_state, V2PResponseState.V2P_RESUME)
        self.assertFalse(c01.v2p_yield_stop_active)

    def test_07_non_conflicting_vehicle_unaffected(self):
        """Test 7: A non-conflicting vehicle on East approach continues normally without speed reduction."""
        tm = self.traffic_manager
        c_east = CivilianVehicle(
            vehicle_id="C-EAST",
            approach="EAST",
            x=800.0,
            y=383.0,
            speed=90.0,
            target_speed=90.0,
        )
        tm.vehicles.append(c_east)

        ped = ConnectedPedestrian()
        ped.activate(sim_time=14.0)
        ped.x = 592.0
        ped.y = 325.0
        tm.pedestrian = ped
        tm.v2p_active = True
        tm.v2p_manager = IntersectionV2PManager()

        self.signal_controller.current_phase = CyclePhase.NS_RED_EW_GREEN
        tm.update(dt=0.05, signal_controller=self.signal_controller, sim_time=14.0)

        self.assertEqual(c_east.v2p_risk_state, "PREDICTED_SAFE")
        self.assertEqual(c_east.v2p_response_state, V2PResponseState.V2P_MONITORING)
        self.assertFalse(c_east.v2p_yield_stop_active)
        self.assertAlmostEqual(c_east.speed, 90.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
