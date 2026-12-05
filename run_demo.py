"""Train, evaluate and write results: python run_demo.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from canguard.evaluate import evaluate, train_detector

det, n_train = train_detector()
res = evaluate(det)
res["train_windows"] = n_train
json.dump(res, open("results.json", "w"), indent=2)

kinds = list(res["per_fault"]); x = np.arange(len(kinds)); w = 0.27
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, (key, lab) in enumerate([("rules", "Rule-based DTCs"), ("ml", "ML anomaly detector"), ("combined", "Combined")]):
    ax.bar(x + (i - 1) * w, [res["per_fault"][k][key] * 100 for k in kinds], w, label=lab)
ax.set_xticks(x); ax.set_xticklabels([k.replace("_", "\n") for k in kinds]); ax.set_ylabel("Fault runs detected (%)")
ax.set_title("CANGuard: fault detection by method"); ax.legend(loc="lower right"); ax.set_ylim(0, 105)
plt.tight_layout(); plt.savefig("detection_results.png", dpi=150)

print(f"Training windows (healthy): {n_train}")
h = res["healthy"]
print(f"Healthy: ML FPR {h['ml_fpr']:.1%} ({h['ml_false_positive_windows']}/{h['windows']} windows); "
      f"rule false-alarm runs {h['rule_false_alarm_runs']}/{h['runs']}")
print(f"ML window-level recall on faulty windows: {res['ml_window_recall']:.1%}")
for k, v in res["per_fault"].items():
    print(f"{k:18s} rules {v['rules']:.0%}  ml {v['ml']:.0%}  combined {v['combined']:.0%}")
