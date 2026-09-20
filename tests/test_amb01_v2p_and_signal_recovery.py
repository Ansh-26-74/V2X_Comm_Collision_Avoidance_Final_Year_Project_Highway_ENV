"""Dedicated Regression Test Suite for AMB-01 V2P Recovery & Traffic Signal Restoration.

Validates:
  Test A: AMB-01 V2P warning slows speed.
  Test B: AMB-01 critical conflict yields/stops before North crosswalk.
  Test C: AMB-01 vehicle-specific clearance: resumes when P-01 clears AMB-01's corridor (even while P-01 is still crossing elsewhere).
  Test D: AMB-01 resumes speed and increases toward normal cruise speed.
  Test E: AMB-01 does not remain permanently below its normal cruise speed.
  Test F: RECOVERY_ALL_RED transitions to SOUTH_GREEN (South=GREEN, North=RED, East=RED, West=RED).
  Test G: North does NOT become green immediately after recovery all-red.
  Test H: Emergency flags cleared after AMB-01 clearance.
  Test I: Normal signal cycle resumes after emergency termination.
  Test J: Signal does not get stuck in any emergency or recovery state.
  Test K: C-01 regression: C-01 slows, yields, and recovers normal speed.
  Test L: V2V regression: AMB-01 evasive lane change is intact.
  Test M: V2I regression: Emergency preemption initiates correctly.
  Test N: V2P per-vehicle independence: Each vehicle reacts to its own corridor risk.
"""

import math
import unittest

from ai.intersection_ai.pedestrian_predictor import (
    PedestrianTrajectoryPredictor,
    eval_cubic_bezier,
)
from v2i.pedestrian import ConnectedPedestrian, CrosswalkState, P0, P1, P2, P3
from v2i.smart_signal import CyclePhase, SignalState, SmartTrafficSignal
from v2i.traffic_manager import (
    AmbulanceState,
    AmbulanceVehicle,
    CivilianVehicle,
    SOUTH_OVERTAKE_LANE_X,
    SOUTH_PRIMARY_LANE_X,
    TrafficManager,
    V2PResponseState,
)


class TestAMB01V2PAndSignalRecovery(unittest.TestCase):
    """Test suite covering AMB-01 V2P recovery and traffic signal recovery."""

    def setUp(self):
        self.signal = SmartTrafficSignal("INT-01")
        self.tm = TrafficManager(enable_v2p=True)
        self.tm.ambulance = AmbulanceVehicle(
            vehicle_id="AMB-01",
            approach="SOUTH",
            x=SOUTH_OVERTAKE_LANE_X,
            y=410.0,
            speed=95.0,
        )
        self.tm.ambulance.in_intersection = True
        self.tm.ambulance.is_authorized = True
        self.tm.pedestrian_predictor = PedestrianTrajectoryPredictor()

    # ── Test A: AMB-01 V2P Warning ───────────────────────────────────────────
    def test_A_amb01_v2p_warning_slows_speed(self):
        """AMB-01 detects warning and decelerates toward safe yield speed."""
        amb = self.tm.ambulance
        amb.x = SOUTH_OVERTAKE_LANE_X
        amb.y = 400.0
        amb.speed = 95.0
        amb.target_speed = amb.emergency_cruise_speed

        # Pedestrian approaching Lane 2 warning zone
        ped = ConnectedPedestrian(pedestrian_id="P-01", target_speed=24.0)
        ped.active = True
        ped.u = 0.12
        pos, vel = eval_cubic_bezier(P0, P1, P2, P3, ped.u)
        ped.x, ped.y = pos
        ped.vx, ped.vy = vel
        ped.crosswalk_state = CrosswalkState.APPROACHING
        self.tm.pedestrian = ped

        # Step simulation
        for _ in range(10):
            self.tm.update(dt=0.05, signal_controller=self.signal, sim_time=1.0)

        self.assertIn(
            amb.v2p_response_state,
            (V2PResponseState.V2P_PREPARE_YIELD, V2PResponseState.V2P_YIELD_STOP),
        )
        self.assertLess(amb.speed, 95.0, "AMB-01 should decelerate upon V2P warning")

    # ── Test B: AMB-01 Critical Yield ─────────────────────────────────────────
    def test_B_amb01_critical_yield(self):
        """PREDICTED_CONFLICT causes AMB-01 to enter V2P_YIELD_STOP."""
        amb = self.tm.ambulance
        amb.x = SOUTH_OVERTAKE_LANE_X
        amb.y = 380.0
        amb.speed = 40.0

        # Pedestrian directly in Lane 2 corridor (x=628)
        ped = ConnectedPedestrian(pedestrian_id="P-01", target_speed=24.0)
        ped.active = True
        ped.u = 0.25
        pos, vel = eval_cubic_bezier(P0, P1, P2, P3, ped.u)
        ped.x, ped.y = pos
        ped.vx, ped.vy = vel
        ped.crosswalk_state = CrosswalkState.CROSSING
        self.tm.pedestrian = ped

        for _ in range(15):
            self.tm.update(dt=0.05, signal_controller=self.signal, sim_time=2.0)

        self.assertEqual(amb.v2p_response_state, V2PResponseState.V2P_YIELD_STOP)
        self.assertTrue(amb.v2p_yield_stop_active)

    # ── Test C: Vehicle-Specific Clearance (Partial Crossing) ─────────────────
    def test_C_amb01_vehicle_specific_clearance_without_global_cleared(self):
        """AMB-01 resumes when P-01 clears Lane 2 corridor, even while P-01 is still crossing in Lane 1."""
        amb = self.tm.ambulance
        amb.x = SOUTH_OVERTAKE_LANE_X  # 628.0
        amb.y = 372.0
        amb.speed = 0.0
        amb.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        amb.v2p_yield_stop_active = True
        self.signal.current_phase = CyclePhase.EMERGENCY_SOUTH_GREEN
        self.signal.preemption_active = True

        # Pedestrian is in Lane 1 (x=580.0), which is NOT CLEARED globally (u=0.55),
        # but is safely past AMB-01's Lane 2 corridor (x=628, corridor threshold ~25px -> x <= 603)
        ped = ConnectedPedestrian(pedestrian_id="P-01", target_speed=24.0)
        ped.active = True
        ped.u = 0.55
        pos, vel = eval_cubic_bezier(P0, P1, P2, P3, ped.u)
        ped.x, ped.y = pos
        ped.vx, ped.vy = vel
        ped.crosswalk_state = CrosswalkState.CROSSING
        self.tm.pedestrian = ped

        self.assertNotEqual(ped.crosswalk_state, CrosswalkState.CLEARED)
        self.assertLess(ped.x, amb.x - 25.0, "Pedestrian must be west of AMB-01 corridor")

        # Step update
        self.tm.update(dt=0.05, signal_controller=self.signal, sim_time=3.0)

        # AMB-01 must transition to V2P_RESUME without waiting for global pedestrian clearance
        self.assertEqual(
            amb.v2p_response_state,
            V2PResponseState.V2P_RESUME,
            "AMB-01 should enter V2P_RESUME as soon as P-01 clears its own Lane 2 corridor",
        )
        self.assertFalse(amb.v2p_yield_stop_active)
        self.assertAlmostEqual(amb.target_speed, amb.emergency_cruise_speed, places=1)

    # ── Test D: AMB-01 Resumes Speed ──────────────────────────────────────────
    def test_D_amb01_resumes_speed_and_accelerates(self):
        """Verify speed during V2P < normal speed, and speed after clearance increases toward cruise speed."""
        amb = self.tm.ambulance
        amb.x = SOUTH_OVERTAKE_LANE_X
        amb.y = 372.0
        amb.speed = 0.0
        amb.v2p_response_state = V2PResponseState.V2P_YIELD_STOP
        amb.v2p_yield_stop_active = True
        self.signal.current_phase = CyclePhase.EMERGENCY_SOUTH_GREEN
        self.signal.preemption_active = True

        # Pedestrian has cleared Lane 2 corridor
        ped = ConnectedPedestrian(pedestrian_id="P-01", target_speed=24.0)
        ped.active = True
        ped.u = 0.60
        pos, vel = eval_cubic_bezier(P0, P1, P2, P3, ped.u)
        ped.x, ped.y = pos
        ped.vx, ped.vy = vel
        self.tm.pedestrian = ped

        speeds = []
        for _ in range(25):
            self.tm.update(dt=0.05, signal_controller=self.signal, sim_time=4.0)
            speeds.append(amb.speed)

        self.assertGreater(speeds[-1], speeds[0], "Speed should increase after clearance")
        self.assertGreater(speeds[-1], 20.0, "AMB-01 should accelerate smoothly toward cruise speed")

    # ── Test E: No Infinite Slow State ────────────────────────────────────────
    def test_E_amb01_does_not_remain_slow(self):
        """Run sufficient frames after clearance and verify AMB-01 returns to normal cruise speed."""
        amb = self.tm.ambulance
        amb.x = SOUTH_OVERTAKE_LANE_X
        amb.y = 372.0
        amb.speed = 10.0
        amb.v2p_response_state = V2PResponseState.V2P_RESUME
        amb.target_speed = amb.emergency_cruise_speed
        self.signal.current_phase = CyclePhase.SOUTH_GREEN
        self.signal.preemption_active = True

        # Pedestrian cleared
        ped = ConnectedPedestrian(pedestrian_id="P-01", target_speed=24.0)
        ped.active = True
        ped.crosswalk_state = CrosswalkState.CLEARED
        ped.u = 1.0
        self.tm.pedestrian = ped

        for _ in range(80):
            self.tm.update(dt=0.05, signal_controller=self.signal, sim_time=5.0)

        self.assertGreaterEqual(
            amb.speed,
            amb.emergency_cruise_speed - 5.0,
            f"AMB-01 should reach normal cruise speed (~{amb.emergency_cruise_speed}), got {amb.speed:.1f}",
        )

    # ── Test F: RECOVERY_ALL_RED -> SOUTH_GREEN ───────────────────────────────
    def test_F_recovery_all_red_transitions_to_south_green_only(self):
        """RECOVERY_ALL_RED must transition to SOUTH_GREEN where South=GREEN and North/East/West=RED."""
        self.signal.current_phase = CyclePhase.RECOVERY_ALL_RED
        self.assertEqual(self.signal.get_signal("SOUTH"), SignalState.RED)
        self.assertEqual(self.signal.get_signal("NORTH"), SignalState.RED)
        self.assertEqual(self.signal.get_signal("EAST"), SignalState.RED)
        self.assertEqual(self.signal.get_signal("WEST"), SignalState.RED)

        # Advance past 1.0s duration
        self.signal.update(1.1)

        self.assertEqual(self.signal.current_phase, CyclePhase.SOUTH_GREEN)
        self.assertEqual(self.signal.get_signal("SOUTH"), SignalState.GREEN)
        self.assertEqual(self.signal.get_signal("NORTH"), SignalState.RED)
        self.assertEqual(self.signal.get_signal("EAST"), SignalState.RED)
        self.assertEqual(self.signal.get_signal("WEST"), SignalState.RED)

    # ── Test G: No Incorrect North Green ──────────────────────────────────────
    def test_G_no_incorrect_north_green_after_recovery_all_red(self):
        """North direction must NOT become green immediately after recovery all-red."""
        self.signal.current_phase = CyclePhase.RECOVERY_ALL_RED
        self.signal.update(1.1)

        self.assertNotEqual(
            self.signal.get_signal("NORTH"),
            SignalState.GREEN,
            "North signal must NOT be GREEN in recovery phase",
        )
        self.assertEqual(self.signal.get_signal("NORTH"), SignalState.RED)

    # ── Test H: Emergency Flags Cleared ───────────────────────────────────────
    def test_H_emergency_flags_cleared_after_clearance(self):
        """After AMB-01 clears emergency area, preemption_active and emergency flags are reset."""
        self.signal.current_phase = CyclePhase.SOUTH_GREEN
        self.signal.preemption_active = True

        res = self.signal.notify_ambulance_cleared("AMB-01")
        self.assertTrue(res)

        self.assertFalse(self.signal.preemption_active)
        self.assertFalse(self.signal.emergency_terminating)
        self.assertTrue(self.signal.emergency_completed)
        self.assertEqual(self.signal.current_phase, CyclePhase.NS_RED_EW_GREEN)

    # ── Test I: Normal Cycle Restored ─────────────────────────────────────────
    def test_I_normal_cycle_restored_after_termination(self):
        """After emergency termination, running simulation frames confirms normal cycle sequence."""
        self.signal.current_phase = CyclePhase.SOUTH_GREEN
        self.signal.notify_ambulance_cleared("AMB-01")

        self.assertEqual(self.signal.current_phase, CyclePhase.NS_RED_EW_GREEN)

        # Advance through EW GREEN (8.0s) -> EW YELLOW (3.0s) -> NS GREEN (8.0s)
        self.signal.update(8.1)
        self.assertEqual(self.signal.current_phase, CyclePhase.NS_RED_EW_YELLOW)

        self.signal.update(3.1)
        self.assertEqual(self.signal.current_phase, CyclePhase.NS_GREEN_EW_RED)
        self.assertEqual(self.signal.get_signal("SOUTH"), SignalState.GREEN)
        self.assertEqual(self.signal.get_signal("NORTH"), SignalState.GREEN)

    # ── Test J: No Signal Stuck ───────────────────────────────────────────────
    def test_J_no_signal_stuck(self):
        """Verify controller does not remain indefinitely in emergency green, recovery all-red, south green, emergency termination."""
        # 1. Emergency terminating does not get stuck -> transitions to RECOVERY_ALL_RED
        self.signal.current_phase = CyclePhase.EMERGENCY_TERMINATING
        self.signal.emergency_terminating = True
        self.signal.update(3.5)
        self.assertEqual(self.signal.current_phase, CyclePhase.RECOVERY_ALL_RED)

        # 2. Recovery all-red does not get stuck -> transitions to SOUTH_GREEN
        self.signal.update(1.5)
        self.assertEqual(self.signal.current_phase, CyclePhase.SOUTH_GREEN)

        # 3. South green does not get stuck -> transitions to NS_RED_EW_GREEN
        self.signal.update(6.5)
        self.assertEqual(self.signal.current_phase, CyclePhase.NS_RED_EW_GREEN)
        self.assertFalse(self.signal.preemption_active)

        # 4. Emergency South green does not get stuck -> notify clearance transitions to terminating
        self.signal.current_phase = CyclePhase.EMERGENCY_SOUTH_GREEN
        self.signal.preemption_active = True
        self.signal.emergency_terminating = False
        self.signal.notify_ambulance_cleared("AMB-01")
        self.assertEqual(self.signal.current_phase, CyclePhase.EMERGENCY_TERMINATING)

    # ── Test K: C-01 Regression ───────────────────────────────────────────────
    def test_K_c01_regression_behavior(self):
        """C-01 yields during conflict and recovers normal speed after pedestrian clears."""
        c01 = CivilianVehicle("C-01", "SOUTH", x=SOUTH_PRIMARY_LANE_X, y=410.0, speed=85.0)
        c01.target_speed = 85.0
        self.tm.vehicles = [c01]

        # Conflict present
        ped = ConnectedPedestrian(pedestrian_id="P-01", target_speed=24.0)
        ped.active = True
        ped.u = 0.50
        pos, vel = eval_cubic_bezier(P0, P1, P2, P3, ped.u)
        ped.x, ped.y = pos
        ped.vx, ped.vy = vel
        self.tm.pedestrian = ped

        for _ in range(15):
            self.tm.update(dt=0.05, signal_controller=self.signal, sim_time=1.0)

        self.assertIn(
            c01.v2p_response_state,
            (V2PResponseState.V2P_YIELD_STOP, V2PResponseState.V2P_PREPARE_YIELD),
        )
        self.assertLess(c01.speed, 85.0)

        # Clearance
        ped.u = 0.95
        pos, vel = eval_cubic_bezier(P0, P1, P2, P3, ped.u)
        ped.x, ped.y = pos
        ped.crosswalk_state = CrosswalkState.CLEARED

        for _ in range(50):
            self.tm.update(dt=0.05, signal_controller=self.signal, sim_time=2.0)

        self.assertGreater(c01.speed, 50.0, "C-01 must accelerate after clearance")

    # ── Test L: V2V Regression ────────────────────────────────────────────────
    def test_L_v2v_evasion_regression(self):
        """AMB-01 lateral lane change evasion remains intact."""
        amb = self.tm.ambulance
        amb.in_intersection = False
        amb.past_stop_line = False
        amb.cleared = False
        amb.v2v_evasion_complete = False
        amb.is_v2v_evading = False
        amb.lateral_maneuver_allowed = True
        amb.x = SOUTH_PRIMARY_LANE_X  # 592.0
        amb.y = 620.0
        amb.speed = 95.0
        amb.target_speed = 95.0

        c01 = CivilianVehicle("C-01", "SOUTH", x=SOUTH_PRIMARY_LANE_X, y=540.0, speed=20.0)
        c01.hazard_status = "BRAKING"
        self.tm.vehicles = [c01]

        msg = c01.get_v2v_telemetry(now=1.0)
        amb.evaluate_v2v_hazards([msg], now=1.025)

        for _ in range(40):
            amb.update_control(
                dt=0.016,
                signal_state=SignalState.GREEN,
                stop_line_coord=490.0,
                intersection_enter=480.0,
                intersection_exit=350.0,
                lead_vehicle=c01,
                all_vehicles=[c01],
            )

        self.assertTrue(amb.is_v2v_evading or amb.v2v_evasion_complete or amb.overtaking_complete)
        self.assertAlmostEqual(amb.target_lane_x, SOUTH_OVERTAKE_LANE_X, delta=1.0)

    # ── Test M: V2I Regression ────────────────────────────────────────────────
    def test_M_v2i_preemption_initiation(self):
        """SmartTrafficSignal initiates preemption properly upon emergency request."""
        self.signal.current_phase = CyclePhase.NS_RED_EW_GREEN
        req = {
            "type": "EMERGENCY_REQUEST",
            "vehicleId": "AMB-01",
            "vehicleType": "EMERGENCY",
            "emergency": True,
            "position": (592.5, 550.0),
            "velocity": (0.0, -95.0),
            "approach": "SOUTH",
            "speed": 95.0,
            "timestamp": 1.0,
            "priority": "HIGH",
            "eta": 4.5,
        }
        accepted = self.signal.receive_emergency_request(req, current_time=1.0, auto_preempt=True)
        self.assertTrue(accepted)
        self.assertEqual(self.signal.current_phase, CyclePhase.PREEMPTION_YELLOW)

    # ── Test N: V2P Per-Vehicle Independence ───────────────────────────────────
    def test_N_v2p_per_vehicle_independence(self):
        """AMB-01 and C-01 independently evaluate pedestrian risks and can have distinct states."""
        from v2i.v2p_manager import IntersectionV2PManager

        amb = self.tm.ambulance
        amb.x = SOUTH_OVERTAKE_LANE_X  # 628.0
        amb.y = 415.0
        amb.speed = 85.0
        amb.in_intersection = True
        amb.is_authorized = True

        c02 = CivilianVehicle("C-02", "SOUTH", x=SOUTH_PRIMARY_LANE_X, y=415.0, speed=85.0)  # 592.0
        self.tm.vehicles = [c02]

        # Pedestrian is at x=575.0 (in Lane 1 corridor for C-02, but completely outside warning zone for AMB-01)
        ped = ConnectedPedestrian(pedestrian_id="P-01", target_speed=24.0)
        ped.activate(sim_time=14.0)
        ped.u = self.tm.pedestrian_predictor.find_progress_u(575.0)
        pos, vel = eval_cubic_bezier(P0, P1, P2, P3, ped.u)
        ped.x, ped.y = pos
        ped.vx, ped.vy = vel
        self.tm.pedestrian = ped
        self.tm.v2p_manager = IntersectionV2PManager()

        # Update per-vehicle evaluation
        self.tm._step_v2p(dt=0.05, sim_time=14.0)

        # C-02 must be in CONFLICT or WARNING
        self.assertIn(
            c02.v2p_risk_state,
            ("PREDICTED_CONFLICT", "PREDICTED_WARNING"),
        )
        # AMB-01's corridor conflict evaluation must be SAFE
        self.assertEqual(amb.v2p_risk_state, "PREDICTED_SAFE")


if __name__ == "__main__":
    unittest.main()
