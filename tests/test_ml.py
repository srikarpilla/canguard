import numpy as np
import pytest
from canguard.anomaly import window_features
from canguard.bench import capture
from canguard.ecu_sim import FaultSpec
from canguard.evaluate import FAULT_START, train_detector


@pytest.fixture(scope="module")
def detector():
    return train_detector(n_runs=8, val_runs=4)[0]


def test_window_feature_shape():
    X, starts = window_features(capture(5.0, seed=1))
    assert X.shape[0] == 5 and X.shape[1] == 16 and starts[0] == 0.0


def test_low_false_positive_rate_on_healthy_data(detector):
    X, _ = window_features(capture(20.0, seed=777))
    assert detector.predict(X).mean() <= 0.10


@pytest.mark.parametrize("kind", ["oil_pressure_drop", "fuel_drift", "overheat", "voltage_sag", "dropout"])
def test_ml_flags_fault_windows(detector, kind):
    X, s = window_features(capture(20.0, seed=778, fault=FaultSpec(kind, FAULT_START)))
    pred = detector.predict(X)
    assert pred[s >= FAULT_START + 1].mean() >= 0.8
    assert pred[s < FAULT_START].mean() <= 0.2
