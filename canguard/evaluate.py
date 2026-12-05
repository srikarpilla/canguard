"""Builds a labelled dataset by fault injection and compares rules vs ML vs combined."""
from collections import defaultdict
import numpy as np
from .anomaly import AnomalyDetector, window_features
from .bench import capture
from .diagnostics import run_rules
from .ecu_sim import FAULTS, FaultSpec

FAULT_START = 10.0
DURATION = 20.0


def train_detector(n_runs: int = 12, val_runs: int = 6, seed0: int = 1000):
    """Fit on healthy runs; calibrate the threshold on separate healthy validation runs."""
    feats = lambda a, b: np.vstack([window_features(capture(DURATION, seed=seed0 + i))[0] for i in range(a, b)])
    X_train, X_val = feats(0, n_runs), feats(n_runs, n_runs + val_runs)
    return AnomalyDetector().fit(X_train, X_val), X_train.shape[0]


def evaluate(detector, runs_per_fault: int = 8, healthy_runs: int = 10, seed0: int = 5000):
    """Fault runs: windows fully after FAULT_START are 'faulty'. Returns metrics dict."""
    res = {"per_fault": {}, "healthy": {}}
    # healthy runs -> false positive rate
    fp_ml = n_win = rule_fp = 0
    for i in range(healthy_runs):
        fr = capture(DURATION, seed=seed0 + i)
        X, _ = window_features(fr)
        fp_ml += int(detector.predict(X).sum()); n_win += len(X)
        rule_fp += int(len(run_rules(fr, end_time=DURATION - 0.01)) > 0)
    res["healthy"] = {"windows": n_win, "ml_false_positive_windows": fp_ml,
                      "ml_fpr": fp_ml / n_win, "rule_false_alarm_runs": rule_fp, "runs": healthy_runs}

    tp = defaultdict(lambda: [0, 0, 0, 0])      # rule_hit_runs, ml_hit_runs, either_hit_runs, runs
    ml_win_tp = ml_win_total = 0
    for kind in FAULTS:
        row = tp[kind]
        for i in range(runs_per_fault):
            fr = capture(DURATION, seed=seed0 + 100 + i, fault=FaultSpec(kind, FAULT_START))
            rule_hit = len(run_rules(fr, end_time=DURATION - 0.01)) > 0
            X, starts = window_features(fr)
            pred = detector.predict(X)
            faulty = starts >= FAULT_START
            ml_hit = bool(pred[faulty].any())
            ml_win_tp += int(pred[faulty].sum()); ml_win_total += int(faulty.sum())
            row[0] += rule_hit; row[1] += ml_hit; row[2] += (rule_hit or ml_hit); row[3] += 1
    res["per_fault"] = {k: {"rules": v[0] / v[3], "ml": v[1] / v[3], "combined": v[2] / v[3]}
                        for k, v in tp.items()}
    res["ml_window_recall"] = ml_win_tp / ml_win_total
    return res
