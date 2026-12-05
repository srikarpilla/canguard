"""ML anomaly detector trained on healthy bus data only.
Catches subtle faults that stay inside rule limits (e.g. oil pressure too low *for the current RPM*)."""
from typing import List
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from .bench import Frame

WINDOW = 1.0   # seconds
SIGNALS = ["EngineSpeed", "CoolantTemp", "OilPressure", "ThrottlePos", "BatteryVoltage", "FuelRate"]


def window_features(frames: List[Frame], window: float = WINDOW):
    """Returns (features [n_windows, n_feat], window_start_times)."""
    if not frames:
        return np.empty((0, 0)), np.array([])
    t_end = frames[-1][0] + 0.01   # include the last sample period
    X, starts = [], []
    w0 = 0.0
    while w0 + window <= t_end + 1e-9:
        sel = [f for f in frames if w0 <= f[0] < w0 + window]
        vals = {s: [f[2][s] for f in sel if s in f[2]] for s in SIGNALS}
        n_eng = sum(1 for f in sel if f[1] == "EngineData")
        n_pow = sum(1 for f in sel if f[1] == "PowerData")
        if all(len(v) > 1 for v in vals.values()):
            m = {s: float(np.mean(v)) for s, v in vals.items()}
            sd = {s: float(np.std(v)) for s, v in vals.items()}
            feat = [m[s] for s in SIGNALS] + [sd[s] for s in SIGNALS] + [
                m["OilPressure"] / m["EngineSpeed"],
                m["FuelRate"] / (m["EngineSpeed"] * (0.3 + m["ThrottlePos"] / 100)),
                n_eng, n_pow]
        else:   # a whole message vanished in this window
            feat = [0.0] * (2 * len(SIGNALS) + 2) + [n_eng, n_pow]
        X.append(feat); starts.append(w0)
        w0 += window
    return np.array(X), np.array(starts)


class AnomalyDetector:
    """Mahalanobis-distance detector with Ledoit-Wolf shrinkage, fitted on healthy windows only.
    Correlated signals (RPM vs oil pressure vs fuel) mean a fault can be 'normal' per-signal yet
    abnormal jointly; Mahalanobis distance captures that. The alarm threshold is calibrated on
    a separate healthy validation set."""

    def __init__(self, quantile: float = 0.99, margin: float = 1.5):
        self.scaler = StandardScaler()
        self.cov = LedoitWolf()
        self.quantile, self.margin = quantile, margin
        self.threshold = None

    def fit(self, X_train, X_val):
        self.cov.fit(self.scaler.fit_transform(X_train))
        d = self.score(X_val)
        self.threshold = float(np.quantile(d, self.quantile) * self.margin)
        return self

    def score(self, X):
        return np.sqrt(self.cov.mahalanobis(self.scaler.transform(X)))

    def predict(self, X):
        """True = anomalous window."""
        return self.score(X) > self.threshold
