"""Test bench: runs the ECU on a python-can virtual bus and captures decoded frames (DBC-based)."""
import os
import uuid
from typing import List, Optional, Tuple

import can
import cantools

from .ecu_sim import BASE_DT, CYCLE, EngineECU, FaultSpec

DBC_PATH = os.path.join(os.path.dirname(__file__), "engine.dbc")
Frame = Tuple[float, str, dict]          # (timestamp, message name, decoded signals)


def load_db():
    return cantools.database.load_file(DBC_PATH)


def capture(duration: float = 20.0, seed: int = 0, fault: Optional[FaultSpec] = None) -> List[Frame]:
    """Simulate `duration` seconds of bus traffic and return decoded frames in arrival order."""
    db = load_db()
    ecu = EngineECU(seed=seed, fault=fault)
    channel = f"bench-{uuid.uuid4().hex}"
    tx = can.Bus(interface="virtual", channel=channel)
    rx = can.Bus(interface="virtual", channel=channel)
    frames: List[Frame] = []
    steps = int(duration / BASE_DT)
    try:
        for i in range(steps):
            t = round(i * BASE_DT, 6)
            sig = None
            for name, period in CYCLE.items():
                if i % int(round(period / BASE_DT)) != 0 or ecu.is_silent(name, t):
                    continue
                if sig is None:
                    sig = ecu.signals(t)
                m = db.get_message_by_name(name)
                data = m.encode({s.name: sig[s.name] for s in m.signals}, strict=False)
                tx.send(can.Message(arbitration_id=m.frame_id, data=data, is_extended_id=False))
                got = rx.recv(timeout=1.0)
                dec = db.decode_message(got.arbitration_id, got.data)
                frames.append((t, name, {k: float(v) for k, v in dec.items()}))
    finally:
        tx.shutdown()
        rx.shutdown()
    return frames
