# CANGuard: CAN Bus Diagnostics Test Bench with ML Anomaly Detection

An automated software-testing and diagnostics bench for a **simulated diesel-engine ECU** on a **CAN bus**.
It combines the three things embedded/diagnostics teams care about:
**CAN + DBC signal decoding**, **automated test cases (pytest)**, and **ML-based fault detection**.

## Architecture
```
EngineECU (fault injection) --> python-can virtual bus --> DBC decode (cantools)
                                                             |-- Rule-based diagnostics -> DTCs (range, timeout, stuck)
                                                             `-- Windowed features -> Mahalanobis anomaly detector
                                         pytest suite (22 tests) + evaluation report
```
* `canguard/engine.dbc` - CAN database: EngineData (0x100, 10 ms) and PowerData (0x200, 50 ms).
* `canguard/ecu_sim.py` - ECU simulator with physically correlated signals and 6 injectable faults.
* `canguard/bench.py` - test bench: sends/receives real `can.Message` frames, decodes via DBC.
* `canguard/diagnostics.py` - debounced range checks, message-timeout and stuck-signal DTCs.
* `canguard/anomaly.py` - detector trained on healthy data only; threshold tuned on separate validation runs.
* `tests/` - automated test cases (DBC round-trip, cycle times, per-fault DTC, timeout budget, ML FPR/recall).

## Run
```
pip install -r requirements.txt
pytest -q          # 28 tests
python run_demo.py # writes results.json and detection_results.png
```

## Run the web app
```
uvicorn app:app --host 0.0.0.0 --port 8000
```
Then open `http://localhost:8000` for the interactive dashboard, or `http://localhost:8000/docs` for Swagger API docs.

* Live demo: `<RENDER_LIVE_URL>`

## Results (simulated data, seeded and reproducible)
| Fault | Rule-based | ML | Combined |
|---|---|---|---|
| Coolant overheat | 100% | 100% | 100% |
| Oil pressure drop (inside static limits) | 0% | 100% | 100% |
| RPM sensor stuck | 100% | 100% | 100% |
| Message dropout (timeout) | 100% | 100% | 100% |
| Battery voltage sag | 100% | 100% | 100% |
| Fuel-rate drift (inside static limits) | 0% | 100% | 100% |

Healthy data: 0 false alarms in 200 windows (ML) and 0/10 runs (rules). ML window-level recall: 99.4%.
Key finding: static rules miss faults that stay in range but are inconsistent with the operating point
(e.g. oil pressure too low *for the current RPM*); the correlation-aware detector catches them.

## Limitations (be upfront about these)
* Data is **simulated**, so results show the method works, not field accuracy. Faults are clean step/ramp changes.
* DTC names are illustrative, not an OEM or SAE J1939 mapping.
* Uses a virtual bus. Swap `interface="virtual"` for `socketcan` / `pcan` / `vector` to run on real hardware.

## Next steps
SAE J1939 DBC and real CAN logs, LIN/XCP, SIL/HIL integration, CI via GitHub Actions.
