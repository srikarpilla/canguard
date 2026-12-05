"""Rule-based diagnostics: range checks (debounced), message timeout and stuck-signal detection -> DTCs."""
from typing import Dict, List
from .bench import Frame
from .ecu_sim import CYCLE

# Illustrative DTC names/codes for this project (not an official OEM mapping)
LIMITS = {"CoolantTemp": (60, 105), "OilPressure": (100, 600),
          "BatteryVoltage": (23.0, 30.0), "EngineSpeed": (0, 2600)}
DTC_NAMES = {"CoolantTemp": "P0217_COOLANT_OVERTEMP", "OilPressure": "P0524_OIL_PRESSURE_LOW",
             "BatteryVoltage": "P0562_SYSTEM_VOLTAGE_LOW", "EngineSpeed": "P0335_RPM_OUT_OF_RANGE"}
DEBOUNCE = 3                  # consecutive samples out of range before a DTC is set
TIMEOUT_FACTOR = 3            # frame gap > 3x cycle time -> timeout DTC
STUCK_WINDOW = 100            # samples (1 s) with throttle moving but RPM constant


def run_rules(frames: List[Frame], end_time: float = None) -> Dict[str, float]:
    """Returns {dtc: time first set}. end_time lets a message that never reappears time out."""
    dtcs: Dict[str, float] = {}
    streak = {k: 0 for k in LIMITS}
    last_seen: Dict[str, float] = {}
    rpm_hist, thr_hist = [], []

    for t, msg, sig in frames:
        if msg in last_seen and t - last_seen[msg] > TIMEOUT_FACTOR * CYCLE[msg]:
            dtcs.setdefault(f"U0100_TIMEOUT_{msg.upper()}", last_seen[msg] + TIMEOUT_FACTOR * CYCLE[msg])
        last_seen[msg] = t

        for name, (lo, hi) in LIMITS.items():
            if name in sig:
                bad = not (lo <= sig[name] <= hi)
                streak[name] = streak[name] + 1 if bad else 0
                if streak[name] >= DEBOUNCE:
                    dtcs.setdefault(DTC_NAMES[name], t)

        if msg == "EngineData":
            rpm_hist.append(sig["EngineSpeed"]); thr_hist.append(sig["ThrottlePos"])
            if len(rpm_hist) >= STUCK_WINDOW:
                r, th = rpm_hist[-STUCK_WINDOW:], thr_hist[-STUCK_WINDOW:]
                if max(r) - min(r) < 0.01 and max(th) - min(th) > 2.0:
                    dtcs.setdefault("P0335_RPM_SIGNAL_STUCK", t)
    end = end_time if end_time is not None else (frames[-1][0] if frames else 0.0)
    for msg, seen in last_seen.items():
        if end - seen > TIMEOUT_FACTOR * CYCLE[msg]:
            dtcs.setdefault(f"U0100_TIMEOUT_{msg.upper()}", seen + TIMEOUT_FACTOR * CYCLE[msg])
    return dtcs
