import pytest
from canguard.bench import capture, load_db
from canguard.ecu_sim import CYCLE


def test_dbc_encode_decode_roundtrip():
    db = load_db()
    m = db.get_message_by_name("EngineData")
    vals = {"EngineSpeed": 1500.0, "CoolantTemp": 90.0, "OilPressure": 300.0, "ThrottlePos": 40.0}
    out = db.decode_message(m.frame_id, m.encode(vals))
    for k, v in vals.items():
        assert out[k] == pytest.approx(v, abs=m.get_signal_by_name(k).scale)


def test_message_cycle_times_are_respected():
    fr = capture(2.0, seed=1)
    for name, period in CYCLE.items():
        ts = [t for t, n, _ in fr if n == name]
        gaps = {round(b - a, 4) for a, b in zip(ts, ts[1:])}
        assert gaps == {round(period, 4)}


def test_healthy_signals_are_physically_plausible():
    for _, _, s in capture(5.0, seed=2):
        if "CoolantTemp" in s:
            assert 80 < s["CoolantTemp"] < 95 and 700 < s["EngineSpeed"] < 2400
