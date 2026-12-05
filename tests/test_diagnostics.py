import pytest
from canguard.bench import capture
from canguard.diagnostics import run_rules
from canguard.ecu_sim import FaultSpec


def run(kind=None, seed=3):
    return run_rules(capture(20.0, seed=seed, fault=FaultSpec(kind, 10.0) if kind else None), end_time=19.99)


@pytest.mark.parametrize("seed", range(5))
def test_healthy_bus_sets_no_dtc(seed):
    assert run(None, seed) == {}


@pytest.mark.parametrize("kind,dtc", [
    ("overheat", "P0217_COOLANT_OVERTEMP"),
    ("sensor_stuck", "P0335_RPM_SIGNAL_STUCK"),
    ("dropout", "U0100_TIMEOUT_POWERDATA"),
    ("voltage_sag", "P0562_SYSTEM_VOLTAGE_LOW"),
])
def test_fault_sets_expected_dtc_after_injection(kind, dtc):
    d = run(kind)
    assert dtc in d
    assert d[dtc] >= 10.0          # never before the fault was injected


def test_dropout_detected_within_timeout_budget():
    d = run("dropout")
    assert d["U0100_TIMEOUT_POWERDATA"] - 10.0 <= 0.25   # last frame + 3 cycles


@pytest.mark.parametrize("kind", ["oil_pressure_drop", "fuel_drift"])
def test_known_limitation_subtle_faults_pass_range_rules(kind):
    """Documents WHY ML is needed: these stay inside static limits."""
    assert run(kind) == {}
