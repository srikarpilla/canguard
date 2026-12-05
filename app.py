"""FastAPI web app and self-contained dashboard for CANGuard."""
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from canguard.anomaly import WINDOW, window_features
from canguard.bench import capture
from canguard.diagnostics import run_rules
from canguard.ecu_sim import FAULTS, FaultSpec
from canguard.evaluate import FAULT_START, train_detector

SIGNALS_OUT = ["CoolantTemp", "OilPressure", "EngineSpeed", "BatteryVoltage", "FuelRate"]

_detector = None


def get_detector():
    """Return the cached AnomalyDetector, training it once if needed."""
    global _detector
    if _detector is None:
        _detector, _ = train_detector()
    return _detector


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_detector()
    yield


app = FastAPI(
    title="CANGuard",
    description="CAN bus diagnostics test bench with rule-based DTCs and ML anomaly detection.",
    version="1.0.0",
    lifespan=lifespan,
)


def _downsample_signals(frames, duration: float, step: float = 0.1) -> Dict[str, List[Any]]:
    """Sample signals at ~1 point per 0.1 s for lightweight JSON responses and charting."""
    n_points = int(round(duration / step))
    timestamps = [round(i * step, 2) for i in range(n_points)]
    buckets: Dict[float, Dict[str, float]] = {}
    for t, _, sig in frames:
        if int(round(t * 100)) % 10 == 0:
            key = round(t, 2)
            entry = buckets.setdefault(key, {})
            for name in SIGNALS_OUT:
                if name in sig:
                    entry[name] = round(float(sig[name]), 3)
    series: Dict[str, List[Any]] = {"timestamps": timestamps}
    for name in SIGNALS_OUT:
        series[name] = [buckets.get(ts, {}).get(name) for ts in timestamps]
    return series


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/faults")
def faults() -> List[str]:
    return list(FAULTS)


@app.get("/simulate")
def simulate(
    fault: Optional[str] = Query(
        default="none",
        description="Fault name from /faults, or 'none' for a healthy simulation.",
    ),
    seed: int = Query(default=0, description="Random seed for ECU simulation."),
    duration: float = Query(
        default=20.0,
        description="Simulation duration in seconds (must be between 5 and 30).",
    ),
) -> Dict[str, Any]:
    fault_clean = (fault or "none").strip()
    if fault_clean.lower() == "none" or fault_clean == "":
        fault_kind = None
    elif fault_clean in FAULTS:
        fault_kind = fault_clean
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown fault '{fault}'. Valid options: {', '.join(FAULTS)}, or 'none'.",
        )

    if duration < 5 or duration > 30:
        raise HTTPException(
            status_code=400,
            detail="duration must be between 5 and 30 seconds.",
        )

    fault_spec = FaultSpec(kind=fault_kind, start=FAULT_START) if fault_kind else None
    frames = capture(duration=duration, seed=seed, fault=fault_spec)
    end_time = round(duration - 0.01, 6)
    dtcs = {code: round(float(t), 3) for code, t in run_rules(frames, end_time=end_time).items()}

    det = get_detector()
    X, starts = window_features(frames)
    windows: List[Dict[str, Any]] = []
    if len(X) > 0:
        scores = det.score(X)
        preds = scores > det.threshold
        for s, sc, pred in zip(starts, scores, preds):
            windows.append(
                {
                    "start": round(float(s), 2),
                    "end": round(float(s + WINDOW), 2),
                    "score": round(float(sc), 4),
                    "anomaly": bool(pred),
                }
            )

    return {
        "fault": fault_kind or "none",
        "fault_start": FAULT_START,
        "seed": seed,
        "duration": duration,
        "dtcs": dtcs,
        "ml_threshold": round(float(det.threshold), 4),
        "windows": windows,
        "series": _downsample_signals(frames, duration),
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CANGuard — CAN Bus Diagnostics & ML Anomaly Bench</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #0f172a;
      --surface: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok-bg: #064e3b;
      --ok-fg: #6ee7b7;
      --bad-bg: #7f1d1d;
      --bad-fg: #fca5a5;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container { max-width: 1200px; margin: 0 auto; }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 20px;
    }
    h1 { margin: 0; font-size: 1.5rem; }
    .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 2px; }
    a.docs-link {
      color: var(--accent);
      text-decoration: none;
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 0.85rem;
    }
    a.docs-link:hover { background: var(--surface); }
    .controls {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      display: flex;
      flex-wrap: wrap;
      align-items: end;
      gap: 14px;
      margin-bottom: 20px;
    }
    .field { display: flex; flex-direction: column; gap: 4px; }
    .field label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    select, input {
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 0.92rem;
    }
    button {
      background: var(--accent);
      color: #0f172a;
      border: none;
      border-radius: 6px;
      padding: 9px 18px;
      font-weight: 600;
      font-size: 0.92rem;
      cursor: pointer;
    }
    button:disabled { opacity: 0.6; cursor: wait; }
    .status { margin-left: auto; font-size: 0.88rem; color: var(--muted); }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 20px;
    }
    .card h2 { margin: 0 0 12px 0; font-size: 1.05rem; }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .badge {
      padding: 6px 10px;
      border-radius: 6px;
      font-size: 0.78rem;
      font-weight: 600;
      text-align: center;
      min-width: 78px;
      border: 1px solid transparent;
    }
    .badge.ok { background: var(--ok-bg); color: var(--ok-fg); border-color: #059669; }
    .badge.anomaly { background: var(--bad-bg); color: var(--bad-fg); border-color: #dc2626; }
    .badge small { display: block; font-weight: 400; opacity: 0.85; font-size: 0.7rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }
    .empty-dtc { color: var(--muted); font-style: italic; }
    .charts-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
    }
    .chart-box {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      height: 250px;
    }
    .error-banner {
      background: var(--bad-bg);
      color: var(--bad-fg);
      border: 1px solid #dc2626;
      padding: 10px 14px;
      border-radius: 8px;
      margin-bottom: 16px;
      display: none;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>CANGuard Diagnostics Bench</h1>
        <div class="subtitle">Simulated Diesel ECU &bull; DBC Decoding &bull; Rule-Based DTCs + Mahalanobis ML</div>
      </div>
      <a class="docs-link" href="/docs" target="_blank">Swagger API Docs (/docs)</a>
    </header>

    <div class="controls">
      <div class="field">
        <label for="fault-select">Fault Scenario</label>
        <select id="fault-select">
          <option value="none">none (healthy)</option>
        </select>
      </div>
      <div class="field">
        <label for="seed-input">Seed</label>
        <input id="seed-input" type="number" value="0" min="0" max="99999" style="width: 90px;" />
      </div>
      <div class="field">
        <label for="duration-input">Duration (s)</label>
        <input id="duration-input" type="number" value="20" min="5" max="30" step="1" style="width: 95px;" />
      </div>
      <button id="run-btn" type="button">Run</button>
      <div class="status" id="status-text">Ready</div>
    </div>

    <div class="error-banner" id="error-banner"></div>

    <div class="card">
      <h2>ML Anomaly Windows (1 s) <span id="threshold-info" style="font-weight:400; color:var(--muted); font-size:0.85rem;"></span></h2>
      <div class="badges" id="window-badges"></div>
    </div>

    <div class="card">
      <h2>Rule-Based Diagnostic Trouble Codes (DTCs)</h2>
      <table>
        <thead>
          <tr><th>DTC Code</th><th>Time First Set (s)</th></tr>
        </thead>
        <tbody id="dtc-tbody">
          <tr><td colspan="2" class="empty-dtc">Run a simulation to inspect DTCs.</td></tr>
        </tbody>
      </table>
    </div>

    <div class="charts-grid" id="charts-grid"></div>
  </div>

  <script>
    const SIGNALS = [
      { key: "CoolantTemp", label: "CoolantTemp (degC)", color: "#f97316" },
      { key: "OilPressure", label: "OilPressure (kPa)", color: "#38bdf8" },
      { key: "EngineSpeed", label: "EngineSpeed (rpm)", color: "#a78bfa" },
      { key: "BatteryVoltage", label: "BatteryVoltage (V)", color: "#34d399" },
      { key: "FuelRate", label: "FuelRate (L/h)", color: "#facc15" }
    ];

    const faultMarkerPlugin = {
      id: "faultMarker",
      afterDatasetsDraw(chart, _args, pluginOptions) {
        const faultTime = pluginOptions && pluginOptions.faultTime;
        if (faultTime == null) return;
        const xScale = chart.scales.x;
        const yScale = chart.scales.y;
        if (!xScale || faultTime < xScale.min || faultTime > xScale.max) return;
        const xPos = xScale.getPixelForValue(faultTime);
        const ctx = chart.ctx;
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = "#f59e0b";
        ctx.moveTo(xPos, yScale.top);
        ctx.lineTo(xPos, yScale.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#f59e0b";
        ctx.font = "11px sans-serif";
        ctx.fillText("Fault @ " + faultTime + "s", Math.min(xPos + 4, chart.width - 72), yScale.top + 12);
        ctx.restore();
      }
    };

    const charts = {};

    function initCharts() {
      const grid = document.getElementById("charts-grid");
      for (const sig of SIGNALS) {
        const box = document.createElement("div");
        box.className = "chart-box";
        const canvas = document.createElement("canvas");
        box.appendChild(canvas);
        grid.appendChild(box);
        charts[sig.key] = new Chart(canvas.getContext("2d"), {
          type: "line",
          data: {
            datasets: [{
              label: sig.label,
              data: [],
              borderColor: sig.color,
              borderWidth: 1.8,
              pointRadius: 0,
              spanGaps: false,
              tension: 0.1
            }]
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            plugins: {
              legend: { labels: { color: "#e2e8f0" } },
              faultMarker: { faultTime: 10 }
            },
            scales: {
              x: {
                type: "linear",
                min: 0,
                max: 20,
                title: { display: true, text: "Time (s)", color: "#94a3b8" },
                ticks: { color: "#94a3b8" },
                grid: { color: "rgba(148,163,184,0.12)" }
              },
              y: {
                ticks: { color: "#94a3b8" },
                grid: { color: "rgba(148,163,184,0.12)" }
              }
            }
          },
          plugins: [faultMarkerPlugin]
        });
      }
    }

    async function loadFaults() {
      const res = await fetch("/faults");
      const list = await res.json();
      const sel = document.getElementById("fault-select");
      for (const f of list) {
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = f;
        sel.appendChild(opt);
      }
      sel.value = "overheat";
    }

    function renderResult(data) {
      document.getElementById("threshold-info").textContent =
        "(threshold: " + data.ml_threshold + ")";

      const badgesEl = document.getElementById("window-badges");
      badgesEl.innerHTML = "";
      let anomalyCount = 0;
      for (const w of data.windows) {
        if (w.anomaly) anomalyCount++;
        const div = document.createElement("div");
        div.className = "badge " + (w.anomaly ? "anomaly" : "ok");
        div.title = "Window " + w.start + "-" + w.end + "s | score=" + w.score;
        div.innerHTML = (w.anomaly ? "ANOMALY" : "OK") +
          "<small>" + w.start + "–" + w.end + "s (" + w.score.toFixed(1) + ")</small>";
        badgesEl.appendChild(div);
      }

      const tbody = document.getElementById("dtc-tbody");
      tbody.innerHTML = "";
      const entries = Object.entries(data.dtcs);
      if (entries.length === 0) {
        const tr = document.createElement("tr");
        tr.innerHTML = '<td colspan="2" class="empty-dtc">No DTCs set</td>';
        tbody.appendChild(tr);
      } else {
        for (const [code, t] of entries) {
          const tr = document.createElement("tr");
          tr.innerHTML = "<td><code>" + code + "</code></td><td>" + t.toFixed(2) + " s</td>";
          tbody.appendChild(tr);
        }
      }

      const ts = data.series.timestamps;
      for (const sig of SIGNALS) {
        const chart = charts[sig.key];
        const vals = data.series[sig.key];
        chart.data.datasets[0].data = ts.map((t, idx) => ({ x: t, y: vals[idx] }));
        chart.options.scales.x.max = data.duration;
        chart.options.plugins.faultMarker.faultTime = 10;
        chart.update();
      }

      document.getElementById("status-text").textContent =
        "Fault: " + data.fault + " | DTCs: " + entries.length +
        " | ML anomalies: " + anomalyCount + "/" + data.windows.length;
    }

    async function runSimulation() {
      const btn = document.getElementById("run-btn");
      const errEl = document.getElementById("error-banner");
      errEl.style.display = "none";
      btn.disabled = true;
      document.getElementById("status-text").textContent = "Running simulation...";
      try {
        const fault = document.getElementById("fault-select").value;
        const seed = document.getElementById("seed-input").value || 0;
        const duration = document.getElementById("duration-input").value || 20;
        const url = "/simulate?fault=" + encodeURIComponent(fault) +
          "&seed=" + encodeURIComponent(seed) +
          "&duration=" + encodeURIComponent(duration);
        const res = await fetch(url);
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Simulation failed");
        }
        renderResult(data);
      } catch (err) {
        errEl.textContent = err.message;
        errEl.style.display = "block";
        document.getElementById("status-text").textContent = "Error";
      } finally {
        btn.disabled = false;
      }
    }

    document.getElementById("run-btn").addEventListener("click", runSimulation);
    window.addEventListener("DOMContentLoaded", async () => {
      initCharts();
      await loadFaults();
      await runSimulation();
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML
