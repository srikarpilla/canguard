"""Simulated diesel-engine ECU that publishes frames defined in engine.dbc, with fault injection."""
import math
import random
from dataclasses import dataclass
from typing import Optional

BASE_DT = 0.01                    # 10 ms simulation step
CYCLE = {"EngineData": 0.01, "PowerData": 0.05}   # message cycle times (s)

FAULTS = ["overheat", "oil_pressure_drop", "sensor_stuck", "dropout", "voltage_sag", "fuel_drift"]


@dataclass
class FaultSpec:
    kind: Optional[str] = None
    start: float = 0.0            # seconds into the scenario


class EngineECU:
    """Generates physically-correlated signals: oil pressure and fuel rate follow engine speed/load."""

    def __init__(self, seed: int = 0, fault: Optional[FaultSpec] = None):
        self.rng = random.Random(seed)
        self.fault = fault or FaultSpec()
        self.ph = [self.rng.uniform(0, 6.28) for _ in range(3)]
        self._stuck_rpm = None

    def _throttle(self, t):
        v = 45 + 18 * math.sin(0.5 * t + self.ph[0]) + 12 * math.sin(1.3 * t + self.ph[1]) \
            + 5 * math.sin(3.1 * t + self.ph[2])
        return min(max(v, 10), 80)

    def signals(self, t: float) -> dict:
        n = self.rng.gauss
        thr = self._throttle(t)
        rpm = 800 + 18 * thr + n(0, 8)
        oil = 150 + 0.1 * rpm + n(0, 3)
        coolant = 88 + n(0, 0.3)
        batt = 27.6 + n(0, 0.05)
        fuel = 0.002 * rpm * (0.3 + thr / 100) * 10 + n(0, 0.2)

        f = self.fault
        if f.kind and t >= f.start:
            dt = t - f.start
            if f.kind == "overheat":
                coolant = min(88 + 3.0 * dt, 125) + n(0, 0.3)
            elif f.kind == "oil_pressure_drop":
                oil *= 0.55
            elif f.kind == "sensor_stuck":
                if self._stuck_rpm is None:
                    self._stuck_rpm = rpm
                rpm = self._stuck_rpm
            elif f.kind == "voltage_sag":
                batt = 22.0 + n(0, 0.05)
            elif f.kind == "fuel_drift":
                fuel *= 1.35
        return {"EngineSpeed": rpm, "CoolantTemp": coolant, "OilPressure": oil, "ThrottlePos": thr,
                "BatteryVoltage": batt, "FuelRate": fuel}

    def is_silent(self, msg_name: str, t: float) -> bool:
        f = self.fault
        return bool(f.kind == "dropout" and msg_name == "PowerData" and t >= f.start)
