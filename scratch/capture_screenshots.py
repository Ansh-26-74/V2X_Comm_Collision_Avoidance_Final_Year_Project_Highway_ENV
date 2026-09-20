"""Capture runtime visual sequence screenshots of Phase 14 Step 4B."""
import os
import sys

sys.path.insert(0, ".")
os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

pygame.init()
pygame.font.init()

from v2i.traffic_manager import TrafficManager, V2PResponseState
from v2i.smart_signal import SmartTrafficSignal
from v2i.v2i_manager import V2IManager
from v2i.v2v_inter_manager import IntersectionV2VManager
from v2i.event_logger import EventLogger
import v2i.v2i_renderer as renderer
from ai.intersection_ai.predictor import IntersectionTrajectoryPredictor

artifact_dir = r"C:\Users\HP\.gemini\antigravity-ide\brain\600ee8e9-dd4e-47b9-a729-2044ac1af385"

font_title = pygame.font.SysFont("consolas", 18, bold=True)
font_bold = pygame.font.SysFont("consolas", 14, bold=True)
font_normal = pygame.font.SysFont("consolas", 13)
font_small = pygame.font.SysFont("consolas", 12, bold=True)
font_timer = pygame.font.SysFont("consolas", 11)

def render_frame(screen, tm, signal, v2i, v2v, logger, sim_time, dt=1/60.0):
    screen.fill((15, 23, 42))
    renderer.draw_four_way_intersection(screen)
    renderer.draw_conflict_zone(screen, signal.latest_analysis, font_small)
    renderer.draw_v2i_communication(screen, v2i, tm.ambulance, font_small, signal_controller=signal)
    renderer.draw_civilian_vehicles(screen, tm.vehicles, font_small, font_timer)
    renderer.draw_vehicle_conflict_highlights(screen, tm.vehicles, font_small)
    renderer.draw_ai_trajectory(
        screen=screen,
        ambulance=tm.ambulance,
        civilian_vehicles=tm.vehicles,
        font_small=font_small,
        font_timer=font_timer,
        show_ai=True,
        traffic_manager=tm,
    )
    if v2v is not None:
        renderer.draw_v2v_inter_link(screen, tm.ambulance, tm.vehicles, font_small)
    if tm.ambulance is not None:
        renderer.draw_ambulance(screen, tm.ambulance, font_small, font_timer, dt)
    renderer.draw_pedestrian(screen, tm.pedestrian, font_small, tm.ambulance)
    renderer.draw_all_signals(screen, signal, font_small, font_timer)
    renderer.draw_rsu_station(screen, font_small)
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
        v2i_channel=v2i,
        event_logger=logger,
        show_ai=True,
    )

def capture_stages():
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

    predictor = IntersectionTrajectoryPredictor(base_dir=".")
    tm.set_ai_predictor(predictor)

    sim_time = 0.0
    dt = 1.0 / 60.0
    total_frames = 1800

    captured = {
        "v2v_evasion": False,
        "v2p_warning": False,
        "v2p_yield_stop": False,
        "pedestrian_crossing": False,
        "v2p_resume": False,
        "ambulance_cleared": False,
    }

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

        # 1. V2V evasion
        if amb and amb.is_v2v_evading and not captured["v2v_evasion"]:
            render_frame(screen, tm, signal, v2i, v2v, logger, sim_time, dt)
            pygame.image.save(screen, os.path.join(artifact_dir, "01_v2v_evasion.png"))
            captured["v2v_evasion"] = True

        # 2. V2P warning / prepare yield
        if amb and amb.v2p_response_state == V2PResponseState.V2P_PREPARE_YIELD and not captured["v2p_warning"]:
            render_frame(screen, tm, signal, v2i, v2v, logger, sim_time, dt)
            pygame.image.save(screen, os.path.join(artifact_dir, "02_v2p_warning_prepare_yield.png"))
            captured["v2p_warning"] = True

        # 3. V2P yield stop
        if amb and amb.v2p_response_state == V2PResponseState.V2P_YIELD_STOP and amb.speed == 0.0 and not captured["v2p_yield_stop"]:
            render_frame(screen, tm, signal, v2i, v2v, logger, sim_time, dt)
            pygame.image.save(screen, os.path.join(artifact_dir, "03_v2p_critical_yield_stop.png"))
            captured["v2p_yield_stop"] = True

        # 4. Pedestrian crossing in front of stopped ambulance
        if amb and amb.speed == 0.0 and ped and 550.0 < ped.x < 620.0 and not captured["pedestrian_crossing"]:
            render_frame(screen, tm, signal, v2i, v2v, logger, sim_time, dt)
            pygame.image.save(screen, os.path.join(artifact_dir, "04_pedestrian_crossing.png"))
            captured["pedestrian_crossing"] = True

        # 5. V2P resume
        if amb and amb.v2p_response_state == V2PResponseState.V2P_RESUME and not captured["v2p_resume"]:
            render_frame(screen, tm, signal, v2i, v2v, logger, sim_time, dt)
            pygame.image.save(screen, os.path.join(artifact_dir, "05_v2p_resume.png"))
            captured["v2p_resume"] = True

        # 6. Ambulance cleared
        if amb and amb.cleared and not captured["ambulance_cleared"]:
            render_frame(screen, tm, signal, v2i, v2v, logger, sim_time, dt)
            pygame.image.save(screen, os.path.join(artifact_dir, "06_ambulance_cleared.png"))
            captured["ambulance_cleared"] = True

    print("Captured stages:", captured)

if __name__ == "__main__":
    capture_stages()
