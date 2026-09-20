"""Headless verification of full runtime scenario (V2I + V2V + V2P + Safety Fusion)."""
import os
import sys

sys.path.insert(0, ".")
os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

pygame.init()
pygame.font.init()

from v2i.traffic_manager import TrafficManager, V2PResponseState, VehicleState
from v2i.smart_signal import SmartTrafficSignal, CyclePhase
from v2i.v2i_manager import V2IManager
from v2i.v2v_inter_manager import IntersectionV2VManager
from v2i.event_logger import EventLogger
import v2i.v2i_renderer as renderer

def run_simulation():
    screen = pygame.Surface((1280, 720))
    signal = SmartTrafficSignal("INT-01", renderer.CX, renderer.CY)
    tm = TrafficManager(
        center_x=renderer.CX,
        center_y=renderer.CY,
        road_width=renderer.ROAD_WIDTH,
        stop_line_dist=renderer.STOP_LINE_DIST,
        enable_v2v_hazard=True,
        enable_v2p=True,
    )
    v2i = V2IManager(v2i_range=400.0, latency=0.20, packet_loss_rate=0.0)
    v2v = IntersectionV2VManager(v2v_range=200.0, latency=0.020, packet_loss_rate=0.0)
    logger = EventLogger(max_events=50)

    # Attach AI predictor synchronously for headless verification
    from ai.intersection_ai.predictor import IntersectionTrajectoryPredictor
    predictor = IntersectionTrajectoryPredictor(base_dir=".")
    tm.set_ai_predictor(predictor)

    sim_time = 0.0
    dt = 1.0 / 60.0
    total_frames = 1800

    milestones = {
        "AMB_SPAWNED": False,
        "V2V_EVASION_STARTED": False,
        "V2V_EVASION_COMPLETED": False,
        "AMB_ENTERED_INTERSECTION": False,
        "P01_ACTIVATED": False,
        "V2P_TELEMETRY": False,
        "V2P_PREPARE_YIELD": False,
        "V2P_YIELD_STOP": False,
        "AMB_STOPPED": False,
        "P01_CLEARED": False,
        "V2P_RESUME": False,
        "AMB_CLEARED": False,
    }

    min_stopped_y = 999.0
    stopped_gap_to_crosswalk = None
    speeds_during_stop = []

    for frame in range(total_frames):
        sim_time += dt
        signal.update(dt)

        tm.update(
            dt=dt,
            signal_controller=signal,
            sim_time=sim_time,
            v2i_channel=v2i,
            rsu_pos=(renderer.CX + 170, renderer.CY - 130),
            v2v_inter_manager=v2v,
        )

        for msg in v2i.deliver_to_rsu(sim_time):
            signal.receive_emergency_request(msg, sim_time, auto_preempt=True)

        signal.update_traffic_analysis(tm.vehicles, tm.ambulance, sim_time)
        logger.observe_system(sim_time, signal, tm, v2i, v2v)

        amb = tm.ambulance
        ped = tm.pedestrian

        if amb is not None:
            milestones["AMB_SPAWNED"] = True
            if amb.is_v2v_evading:
                milestones["V2V_EVASION_STARTED"] = True
            if amb.overtaking_complete:
                milestones["V2V_EVASION_COMPLETED"] = True
            if amb.in_intersection:
                milestones["AMB_ENTERED_INTERSECTION"] = True
            if amb.v2p_response_state == V2PResponseState.V2P_PREPARE_YIELD:
                milestones["V2P_PREPARE_YIELD"] = True
            if amb.v2p_response_state == V2PResponseState.V2P_YIELD_STOP:
                milestones["V2P_YIELD_STOP"] = True
                speeds_during_stop.append(amb.speed)
                if amb.speed == 0.0:
                    milestones["AMB_STOPPED"] = True
                    if amb.y < min_stopped_y:
                        min_stopped_y = amb.y
                        stopped_gap_to_crosswalk = amb.front_pos[1] - 325.0
            if amb.v2p_response_state == V2PResponseState.V2P_RESUME:
                milestones["V2P_RESUME"] = True
            if amb.cleared:
                milestones["AMB_CLEARED"] = True

        if ped is not None and ped.active:
            milestones["P01_ACTIVATED"] = True
            if amb is not None and amb.latest_v2p_telemetry is not None:
                milestones["V2P_TELEMETRY"] = True
            if ped.crosswalk_state.value == "CLEARED" or ped.u >= 1.0:
                milestones["P01_CLEARED"] = True

    print("=== SCENARIO MILESTONES ===")
    for k, v in milestones.items():
        status = "PASSED" if v else "FAILED"
        print(f"  {k:28}: {status}")

    if stopped_gap_to_crosswalk is not None:
        print(f"\nStop position front bumper y: {min_stopped_y - 22.0:.1f}")
        print(f"Safety gap to crosswalk (y=325.0): {stopped_gap_to_crosswalk:.1f} px")

    events = [e.event_type for e in logger.get_events()]
    print(f"\nTotal Events Logged: {len(events)}")
    print("Key Events in Timeline:")
    for et in ["V2V_EVASIVE_MANEUVER_STARTED", "V2V_LANE_CHANGE_COMPLETED", "EMERGENCY_SOUTH_GREEN",
               "AMB_ENTERED_INTERSECTION", "V2P_PREPARE_YIELD", "V2P_YIELD_STOP", "V2P_RESUME",
               "AMB_CLEARED_INTERSECTION"]:
        present = "YES" if et in events else "NO"
        print(f"  {et:30}: {present}")

    all_passed = all(milestones.values())
    print(f"\nALL MILESTONES ACHIEVED: {all_passed}")
    return all_passed

if __name__ == "__main__":
    success = run_simulation()
    sys.exit(0 if success else 1)
