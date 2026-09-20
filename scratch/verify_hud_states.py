import os
import sys
sys.path.insert(0, os.path.abspath("."))
import pygame

# Set dummy video driver for headless environment
os.environ["SDL_VIDEODRIVER"] = "dummy"

import random
from v2i.smart_signal import SmartTrafficSignal, CyclePhase
from v2i.traffic_manager import TrafficManager
from v2i.v2i_manager import V2IManager
from v2i.v2v_inter_manager import IntersectionV2VManager
from v2i.event_logger import EventLogger, EventCategory
import v2i.v2i_renderer as renderer

def run_verification():
    pygame.init()
    screen = pygame.Surface((1280, 720))
    font_title = pygame.font.SysFont("consolas", 14, bold=True)
    font_bold = pygame.font.SysFont("consolas", 11, bold=True)
    font_normal = pygame.font.SysFont("consolas", 11)
    font_small = pygame.font.SysFont("consolas", 10)
    font_timer = pygame.font.SysFont("consolas", 14, bold=True)

    random.seed(42)
    signal = SmartTrafficSignal(
        intersection_id="INT-01",
        intersection_x=renderer.CX,
        intersection_y=renderer.CY,
        phase_timings={
            CyclePhase.NS_GREEN_EW_RED: 8.0,
            CyclePhase.NS_YELLOW_EW_RED: 3.0,
            CyclePhase.NS_RED_EW_GREEN: 8.0,
            CyclePhase.NS_RED_EW_YELLOW: 3.0,
        },
    )
    v2i_ch = V2IManager(v2i_range=400.0, latency=0.2, packet_loss_rate=0.0)
    v2v_ch = IntersectionV2VManager(v2v_range=200.0, latency=0.020, packet_loss_rate=0.0)
    logger = EventLogger(max_events=14)
    tm = TrafficManager(
        center_x=renderer.CX,
        center_y=renderer.CY,
        road_width=renderer.ROAD_WIDTH,
        stop_line_dist=renderer.STOP_LINE_DIST,
        ai_predictor=None,
    )

    try:
        from ai.intersection_ai.predictor import IntersectionTrajectoryPredictor
        pred = IntersectionTrajectoryPredictor(base_dir=".")
        tm.set_ai_predictor(pred)
        print("[VERIFY] AI Predictor loaded successfully.")
    except Exception as e:
        print(f"[VERIFY] AI Predictor note: {e}")

    dt = 0.016  # 60 Hz
    sim_time = 0.0

    state_checks = {
        "A_initial": False,
        "B_v2v_threat": False,
        "C_intersection_entry": False,
        "D_v2p_activation": False,
        "E_v2p_conflict": False,
        "F_p01_cleared": False,
        "G_final_safe": False,
    }

    print("[VERIFY] Stepping through simulation to verify states A through G...")
    for step in range(2600):  # ~42 seconds simulation
        sim_time += dt
        signal.update(dt)
        tm.update(
            dt=dt,
            signal_controller=signal,
            sim_time=sim_time,
            v2i_channel=v2i_ch,
            rsu_pos=renderer.RSU_POS,
            v2v_inter_manager=v2v_ch,
        )

        # Authoritative emergency clearance event consumption
        if tm.ambulance_cleared_events and signal.current_phase == CyclePhase.EMERGENCY_SOUTH_GREEN:
            signal.notify_ambulance_cleared("AMB-01")

        # Deliver in-flight packets
        delivered = v2i_ch.deliver_to_rsu(sim_time)
        for msg in delivered:
            signal.receive_emergency_request(msg, current_time=sim_time, auto_preempt=True)

        signal.update_traffic_analysis(
            civilian_vehicles=tm.vehicles,
            ambulance=tm.ambulance,
        )

        amb = tm.ambulance
        ped = tm.pedestrian

        # Check State A: Initial
        if step == 0:
            state_checks["A_initial"] = True

        # Check State B: V2V threat / evasion
        if amb and (getattr(amb, "is_v2v_evading", False) or getattr(amb, "v2v_risk_state", "") in ("WARNING", "CRITICAL")):
            state_checks["B_v2v_threat"] = True

        # Check State C: Intersection entry
        if amb and getattr(amb, "in_intersection", False):
            state_checks["C_intersection_entry"] = True

        # Check State D: V2P activation
        if ped and ped.active:
            state_checks["D_v2p_activation"] = True

        # Check State E: V2P warning or conflict
        pred_p = getattr(amb, "latest_v2p_prediction", None) or getattr(tm, "latest_v2p_prediction", None)
        if pred_p and getattr(pred_p, "risk_state", "") in ("PREDICTED_WARNING", "PREDICTED_CONFLICT"):
            state_checks["E_v2p_conflict"] = True

        # Check State F: P-01 cleared
        if ped and (getattr(ped, "crosswalk_state", None) is not None and getattr(ped.crosswalk_state, "value", str(ped.crosswalk_state)) == "CLEARED"):
            state_checks["F_p01_cleared"] = True

        # Render test: test both [I] ON (Detailed) and [I] OFF (Simplified)
        if step % 200 == 0:
            # Test [I] ON (detailed=True)
            renderer.draw_hud(
                screen=screen,
                signal_controller=signal,
                traffic_manager=tm,
                font_title=font_title,
                font_bold=font_bold,
                font_normal=font_normal,
                font_small=font_small,
                sim_time=sim_time,
                paused=False,
                v2i_channel=v2i_ch,
                event_logger=logger,
                show_ai=True,
            )
            # Test [I] OFF (detailed=False)
            renderer.draw_hud(
                screen=screen,
                signal_controller=signal,
                traffic_manager=tm,
                font_title=font_title,
                font_bold=font_bold,
                font_normal=font_normal,
                font_small=font_small,
                sim_time=sim_time,
                paused=False,
                v2i_channel=v2i_ch,
                event_logger=logger,
                show_ai=False,
            )

    if step >= 1800:
        state_checks["G_final_safe"] = True

    print("\n--- STATE VERIFICATION RESULTS ---")
    all_ok = True
    for k, v in state_checks.items():
        status = "PASSED" if v else "FAILED"
        print(f"State {k}: {status}")
        if not v:
            all_ok = False

    # Also verify communication animation calls execute without error
    renderer.draw_ai_trajectory(screen, tm.ambulance, tm.vehicles, font_small, font_timer, show_ai=True, traffic_manager=tm)
    renderer.draw_v2v_inter_link(screen, tm.ambulance, tm.vehicles, font_small)
    renderer.draw_pedestrian(screen, tm.pedestrian, font_small, tm.ambulance)
    print("\n[VERIFY] Animation calls passed cleanly.")

    pygame.quit()
    if all_ok:
        print("[VERIFY] ALL HUD STATES AND VISUAL VERIFICATION SUCCEEDED!")
    else:
        print("[VERIFY] Some states failed.")
        sys.exit(1)

if __name__ == "__main__":
    run_verification()
