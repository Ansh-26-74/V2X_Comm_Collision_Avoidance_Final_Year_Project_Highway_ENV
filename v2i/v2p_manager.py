"""Phase 14 Step 2: Simulated Vehicle-to-Pedestrian (V2P) Communication Manager.

Simulates peer-to-peer direct wireless V2P / C-V2X (PC5 / DSRC 5.9 GHz) communications
between connected pedestrians (e.g. P-01) and approaching emergency vehicles (e.g. AMB-01).

Operates with configurable broadcast rate (10 Hz), communication range (~160 px),
and simulated channel latency (15 ms).
"""

from dataclasses import dataclass
import math
import random


DEFAULT_V2P_RANGE = 160.0    # pixels (~55 metres direct wireless radius)
DEFAULT_V2P_RATE = 10.0      # Hz (10 packets / second, 100ms interval)
DEFAULT_V2P_LATENCY = 0.015  # seconds (15ms direct wireless latency)


@dataclass
class V2PPedestrianMessage:
    """Represents a simulated V2P Personal Safety Message (PSM / VRU Telemetry)."""
    sender_id: str          # e.g., "P-01"
    receiver_id: str        # e.g., "AMB-01" or "BROADCAST"
    user_type: str          # "PEDESTRIAN"
    x: float                # World position X (pixels)
    y: float                # World position Y (pixels)
    vx: float               # Unit velocity direction X
    vy: float               # Unit velocity direction Y
    speed: float            # Walking speed (pixels/s)
    heading: float          # Heading angle in radians
    crosswalk_state: str    # "APPROACHING", "CROSSING", "CLEARED"
    timestamp: float        # Simulation timestamp (seconds)


class IntersectionV2PManager:
    """Simulates direct V2P wireless communication in the urban intersection environment."""

    def __init__(
        self,
        v2p_range: float = DEFAULT_V2P_RANGE,
        broadcast_rate: float = DEFAULT_V2P_RATE,
        latency: float = DEFAULT_V2P_LATENCY,
        packet_loss_rate: float = 0.0,
        random_seed: int = 42,
    ):
        self.v2p_range = float(v2p_range)
        self.broadcast_period = 1.0 / broadcast_rate if broadcast_rate > 0 else 0.1
        self.latency = float(latency)
        self.packet_loss_rate = float(packet_loss_rate)

        self._random = random.Random(random_seed)
        self._last_broadcast_times: dict[str, float] = {}
        self._pending: list[tuple[float, V2PPedestrianMessage]] = []
        self._latest_messages: dict[str, V2PPedestrianMessage] = {}

        # Telemetry & Diagnostics
        self.total_transmitted: int = 0
        self.total_delivered: int = 0
        self.total_dropped: int = 0
        self.last_status: str = "IDLE"
        self._last_in_range: bool = False

    def is_in_range(self, sender_pos: tuple[float, float], receiver_pos: tuple[float, float]) -> bool:
        """Check if distance between sender and receiver is within communication range."""
        dist = math.hypot(sender_pos[0] - receiver_pos[0], sender_pos[1] - receiver_pos[1])
        return dist <= self.v2p_range

    def broadcast(
        self,
        now: float,
        msg: V2PPedestrianMessage,
        receiver_pos: tuple[float, float],
    ) -> tuple[bool, str]:
        """Broadcast a V2P message toward receiver position with range & loss checks.

        Returns (success, status_str).
        """
        # 1. Range verification
        dist = math.hypot(msg.x - receiver_pos[0], msg.y - receiver_pos[1])
        if dist > self.v2p_range:
            self.last_status = "OUT_OF_RANGE"
            self._last_in_range = False
            return False, "OUT_OF_RANGE"

        self._last_in_range = True

        # 2. Anti-spam / rate-limiting per sender (10 Hz)
        last_tx = self._last_broadcast_times.get(msg.sender_id, -float("inf"))
        if now - last_tx < self.broadcast_period:
            self.last_status = "RATE_LIMITED"
            return False, "RATE_LIMITED"

        self._last_broadcast_times[msg.sender_id] = now
        self.total_transmitted += 1

        # 3. Packet loss simulation
        if self.packet_loss_rate > 0.0 and self._random.random() < self.packet_loss_rate:
            self.total_dropped += 1
            self.last_status = "DROPPED"
            return False, "DROPPED"

        # 4. Enqueue for latency delivery
        deliver_time = now + self.latency
        self._pending.append((deliver_time, msg))
        self.last_status = "TRANSMITTED"
        return True, "TRANSMITTED"

    def deliver(self, now: float, receiver_id: str = "AMB-01") -> list[V2PPedestrianMessage]:
        """Deliver all pending packets that have reached their latency delivery time."""
        delivered: list[V2PPedestrianMessage] = []
        remaining: list[tuple[float, V2PPedestrianMessage]] = []

        for deliver_time, msg in self._pending:
            if deliver_time <= now:
                delivered.append(msg)
                self.total_delivered += 1
                self._latest_messages[msg.sender_id] = msg
            else:
                remaining.append((deliver_time, msg))

        self._pending = remaining
        return delivered

    def get_latest_message(self, sender_id: str = "P-01") -> V2PPedestrianMessage | None:
        """Return the most recently delivered telemetry message for sender_id."""
        return self._latest_messages.get(sender_id)

    def reset(self) -> None:
        """Reset internal buffers and statistics."""
        self._pending.clear()
        self._last_broadcast_times.clear()
        self._latest_messages.clear()
        self.total_transmitted = 0
        self.total_delivered = 0
        self.total_dropped = 0
        self.last_status = "IDLE"
        self._last_in_range = False
