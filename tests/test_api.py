import pytest
from fastapi.testclient import TestClient

from app import app
from canguard.ecu_sim import FAULTS


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_faults(client):
    res = client.get("/faults")
    assert res.status_code == 200
    assert res.json() == list(FAULTS)


def test_dashboard_and_docs(client):
    home = client.get("/")
    assert home.status_code == 200
    assert "CANGuard" in home.text

    docs = client.get("/docs")
    assert docs.status_code == 200


def test_simulate_healthy(client):
    res = client.get("/simulate?fault=none&seed=0&duration=20")
    assert res.status_code == 200
    data = res.json()
    assert data["fault"] == "none"
    assert data["dtcs"] == {}
    assert len(data["windows"]) == 20
    for sig in ("CoolantTemp", "OilPressure", "EngineSpeed", "BatteryVoltage", "FuelRate"):
        assert sig in data["series"]
        assert len(data["series"][sig]) == 200


def test_simulate_overheat(client):
    res = client.get("/simulate?fault=overheat&seed=3&duration=20")
    assert res.status_code == 200
    data = res.json()
    assert "P0217_COOLANT_OVERTEMP" in data["dtcs"]
    assert data["dtcs"]["P0217_COOLANT_OVERTEMP"] >= 10.0
    assert any(w["anomaly"] for w in data["windows"] if w["start"] >= 10.0)


def test_simulate_invalid_fault_and_duration(client):
    res = client.get("/simulate?fault=nonexistent_fault")
    assert res.status_code == 400

    res_short = client.get("/simulate?fault=none&duration=2")
    assert res_short.status_code == 400

    res_long = client.get("/simulate?fault=none&duration=45")
    assert res_long.status_code == 400
