"""Zero-extra-dependency local interactive web dashboard for Grocery Checkout Queues.

Works out-of-the-box with Python's built-in http.server + pandas/scikit-learn/joblib.
Run after 'python3 run_all.py':
    python3 dashboard_server.py
Then open: http://127.0.0.1:8501
"""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from src.advisor import advise_staffed_counters, build_slot_staffing_plan, load_trained_models
from src.data_utils import DAY_ORDER, load_config, order_slots, validate_and_load_dataset


class DashboardState:
    """Holds loaded dataset, EDA summary, ML comparison, and trained models."""

    def __init__(self, project_root: str | Path = ".") -> None:
        self.root = Path(project_root)
        cfg_path = self.root / "project_config.json"
        self.config = load_config(cfg_path) if cfg_path.exists() else {}

        self.csv_path = self.root / "data/checkout_queues.csv"
        self.outputs_dir = self.root / "outputs"
        self.models_dir = self.root / "models"

        self.ready = False
        self.error_message = ""
        self.df = None
        self.eda_summary: dict[str, Any] = {}
        self.ml_results: dict[str, Any] = {}
        self.models_bundle: dict[str, Any] = {}
        self.staffing_plan: list[dict[str, Any]] = []
        self.reload()

    def reload(self) -> None:
        try:
            req_days = int(self.config.get("collection_days_required", 18))
            slots_per_day = int(self.config.get("slots_per_day", 3))
            self.df, _ = validate_and_load_dataset(
                self.csv_path, required_days=req_days, slots_per_day=slots_per_day
            )
            eda_path = self.outputs_dir / "eda_summary.json"
            comp_path = self.outputs_dir / "model_comparison.json"
            if not eda_path.exists() or not comp_path.exists():
                raise FileNotFoundError("Pipeline outputs missing. Run 'python3 run_all.py' first.")
            self.eda_summary = json.loads(eda_path.read_text(encoding="utf-8"))
            self.ml_results = json.loads(comp_path.read_text(encoding="utf-8"))
            self.models_bundle = load_trained_models(self.models_dir)
            self.staffing_plan = build_slot_staffing_plan(
                self.df,
                self.models_bundle["best_model"],
                target_wait_min=float(self.config.get("target_wait_minutes", 5.0)),
                max_counters=int(self.config.get("max_counters_to_simulate", 6)),
            )
            self.ready = True
            self.error_message = ""
        except Exception as exc:
            self.ready = False
            self.error_message = str(exc)


def render_dashboard_html(state: DashboardState) -> str:
    """Render the full interactive single-page HTML dashboard."""
    cfg = state.config
    title = html.escape(cfg.get("project_title", "Grocery Checkout Queues"))
    course = html.escape(cfg.get("course", "DSC293 — Pakistan Field Capstone"))
    store = html.escape(cfg.get("store_name", "[Fill Store Name in project_config.json]"))

    if not state.ready:
        err = html.escape(state.error_message)
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title} — Setup Required</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#f4f7fa; color:#1c2833; margin:0; padding:40px; }}
  .box {{ max-width:720px; margin:40px auto; background:#fff; padding:32px; border-radius:14px; box-shadow:0 6px 24px rgba(0,0,0,.08); }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:14px; border-radius:8px; overflow-x:auto; }}
  .warn {{ background:#fff3cd; border-left:4px solid #e0a800; padding:14px; border-radius:6px; margin:16px 0; }}
</style></head><body>
<div class="box">
  <h1>{title} — Dashboard Setup</h1>
  <p>{course}</p>
  <div class="warn"><strong>Not ready yet:</strong> {err}</div>
  <h3>Next Steps</h3>
  <ol>
    <li>Add your real collected observations to <code>data/checkout_queues.csv</code> (columns: <code>date,slot,queue_size,open_counter,wait_min</code>).</li>
    <li>Run <code>python3 run_all.py</code> to generate EDA charts, train the 3 ML models, and build the PDF &amp; PPT deliverables.</li>
    <li>Refresh this page to view the interactive dashboard.</li>
  </ol>
</div></body></html>"""

    eda = state.eda_summary
    ml = state.ml_results
    ov = eda["overall"]
    busiest = eda["busiest_window"]
    best_name = ml["best_model_name"]
    best_metrics = ml["best_model_metrics"]
    slots = order_slots(eda["slots"])
    model_names = list(state.models_bundle["standard"].keys())
    default_q = int(round(ov["avg_queue"]))
    default_c = max(1, int(round(ov["avg_counters"])))
    target_w = float(cfg.get("target_wait_minutes", 5.0))
    max_c = int(cfg.get("max_counters_to_simulate", 6))

    # Build model comparison rows HTML
    comp_rows_html = []
    for row in ml.get("comparison", []):
        is_best = row["model"] == best_name and row["training_mode"] == "Standard (Real Only)"
        cls = ' class="best-row"' if is_best else ""
        cv_mae = "-" if row["cv_mae"] is None else f"{row['cv_mae']:.3f}"
        cv_rmse = "-" if row["cv_rmse"] is None else f"{row['cv_rmse']:.3f}"
        badge = ' <span class="badge">BEST</span>' if is_best else ""
        comp_rows_html.append(
            f"<tr{cls}><td>{html.escape(row['model'])}{badge}</td>"
            f"<td>{html.escape(row['training_mode'])}</td>"
            f"<td>{row['train_rows']}</td><td>{row['test_rows']}</td>"
            f"<td>{cv_mae}</td><td>{cv_rmse}</td>"
            f"<td><strong>{row['test_mae']:.3f}</strong></td>"
            f"<td><strong>{row['test_rmse']:.3f}</strong></td>"
            f"<td>{row['test_r2']:.3f}</td></tr>"
        )

    # Build staffing schedule rows HTML
    plan_rows_html = []
    for item in state.staffing_plan:
        plan_rows_html.append(
            f"<tr><td>{html.escape(item['period'])}</td>"
            f"<td>{html.escape(item['slot'].title())}</td>"
            f"<td>{item['avg_queue']}</td>"
            f"<td>{item['peak_queue_p85']}</td>"
            f"<td>{item['observed_avg_counters']}</td>"
            f"<td>{item['observed_avg_wait']} min</td>"
            f"<td><strong>{item['recommended_typical_counters']}</strong> ({item['predicted_wait_typical']}m)</td>"
            f"<td><strong>{item['recommended_peak_counters']}</strong> ({item['predicted_wait_peak']}m)</td></tr>"
        )

    slot_options = "".join(
        f'<option value="{html.escape(s)}"{" selected" if idx == len(slots) - 1 else ""}>{html.escape(s.title())}</option>'
        for idx, s in enumerate(slots)
    )
    day_options = "".join(
        f'<option value="{i}"{" selected" if i == 5 else ""}>{d}</option>'
        for i, d in enumerate(DAY_ORDER)
    )
    model_options = "".join(
        f'<option value="{html.escape(m)}"{" selected" if m == best_name else ""}>{html.escape(m)}</option>'
        for m in model_names
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — Dashboard</title>
<style>
  :root {{
    --navy:#1B4965; --teal:#2A9D8F; --coral:#E76F51; --amber:#F4A261;
    --bg:#F4F7FA; --card:#FFFFFF; --text:#1E293B; --muted:#64748B; --border:#E2E8F0;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ background:linear-gradient(135deg,#133246,#1B4965); color:#fff; padding:24px 32px; }}
  header h1 {{ margin:0; font-size:24px; }}
  header p {{ margin:6px 0 0; opacity:.88; font-size:14px; }}
  main {{ max-width:1280px; margin:24px auto; padding:0 20px 48px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin-bottom:22px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; box-shadow:0 2px 8px rgba(15,23,42,.04); }}
  .kpi .label {{ font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
  .kpi .value {{ font-size:24px; font-weight:700; color:var(--navy); margin-top:4px; }}
  .kpi .sub {{ font-size:12px; color:var(--teal); margin-top:4px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:22px 24px; margin-bottom:22px; box-shadow:0 2px 10px rgba(15,23,42,.04); }}
  .card h2 {{ margin:0 0 12px; font-size:18px; color:var(--navy); }}
  .img-full {{ width:100%; height:auto; border-radius:8px; border:1px solid var(--border); }}
  .advisor-grid {{ display:grid; grid-template-columns:320px 1fr; gap:24px; align-items:start; }}
  @media (max-width:860px) {{ .advisor-grid {{ grid-template-columns:1fr; }} }}
  .control {{ margin-bottom:14px; }}
  .control label {{ display:flex; justify-content:space-between; font-size:13px; font-weight:600; margin-bottom:6px; }}
  .control select, .control input[type=range] {{ width:100%; }}
  .control select {{ padding:8px 10px; border:1px solid var(--border); border-radius:8px; background:#fff; font-size:14px; }}
  .advice-banner {{ padding:14px 16px; border-radius:10px; font-size:14px; font-weight:600; margin-bottom:16px; }}
  .advice-open {{ background:#FEE2E2; color:#991B1B; border-left:4px solid var(--coral); }}
  .advice-opt {{ background:#DCFCE7; color:#166534; border-left:4px solid var(--teal); }}
  .advice-red {{ background:#DBEAFE; color:#1E40AF; border-left:4px solid var(--navy); }}
  .mini-kpis {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-bottom:14px; }}
  .mini-kpi {{ background:#F8FAFC; border:1px solid var(--border); border-radius:10px; padding:12px; text-align:center; }}
  .mini-kpi .lbl {{ font-size:11px; color:var(--muted); text-transform:uppercase; }}
  .mini-kpi .val {{ font-size:20px; font-weight:700; color:var(--navy); margin-top:4px; }}
  .bars {{ display:flex; align-items:flex-end; gap:12px; height:190px; padding:18px 12px 6px; border:1px solid var(--border); border-radius:10px; background:#FAFCFE; }}
  .bar-col {{ flex:1; display:flex; flex-direction:column; align-items:center; height:100%; justify-content:flex-end; }}
  .bar-fill {{ width:72%; max-width:56px; border-radius:8px 8px 0 0; transition:height .25s ease; }}
  .bar-val {{ font-size:12px; font-weight:700; margin-bottom:4px; }}
  .bar-lbl {{ font-size:12px; color:var(--muted); margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:#F8FAFC; color:var(--navy); font-weight:700; }}
  tr.best-row {{ background:#ECFDF5; }}
  .badge {{ background:var(--teal); color:#fff; font-size:10px; padding:2px 6px; border-radius:999px; margin-left:6px; }}
  .note {{ font-size:12.5px; color:var(--muted); margin-top:10px; }}
</style>
</head>
<body>
<header>
  <h1>{title} — Checkout Wait-Time &amp; Staffing Dashboard</h1>
  <p>{course} | Store: {store} | Period: {eda['date_start']} to {eda['date_end']} ({eda['unique_days']} days, {eda['n_rows']} observations)</p>
</header>
<main>
  <section class="kpis">
    <div class="kpi"><div class="label">Days Collected</div><div class="value">{eda['unique_days']} / {cfg.get('collection_days_required', 18)}</div><div class="sub">{eda['n_rows']} total slot logs</div></div>
    <div class="kpi"><div class="label">Avg Wait Time</div><div class="value">{ov['avg_wait']:.1f} min</div><div class="sub">Median {ov['median_wait']:.1f}m | P90 {ov['p90_wait']:.1f}m</div></div>
    <div class="kpi"><div class="label">Avg Queue Size</div><div class="value">{ov['avg_queue']:.1f}</div><div class="sub">Max observed: {ov['max_queue']:.0f} shoppers</div></div>
    <div class="kpi"><div class="label">Peak Rush Window</div><div class="value">{html.escape(busiest['day'])} {html.escape(busiest['slot'].title())}</div><div class="sub">{busiest['avg_wait']:.1f} min avg wait</div></div>
    <div class="kpi"><div class="label">Best ML Model</div><div class="value">{html.escape(best_name)}</div><div class="sub">MAE &plusmn;{best_metrics['test_mae']:.2f}m | R&sup2; {best_metrics['test_r2']:.2f}</div></div>
  </section>

  <section class="card">
    <h2>1. Staffed-Counter Advice (Live ML Simulator)</h2>
    <div class="advisor-grid">
      <div>
        <div class="control"><label>Model</label><select id="model">{model_options}</select></div>
        <div class="control"><label>Time Slot</label><select id="slot">{slot_options}</select></div>
        <div class="control"><label>Day of Week</label><select id="dow">{day_options}</select></div>
        <div class="control">
          <label>Queue Size (shoppers) <span id="q_val">{default_q}</span></label>
          <input id="queue" type="range" min="0" max="{max(30, int(ov['max_queue'] * 1.5))}" value="{default_q}">
        </div>
        <div class="control">
          <label>Current Open Counters <span id="c_val">{default_c}</span></label>
          <input id="counters" type="range" min="1" max="{max_c}" value="{default_c}">
        </div>
        <div class="control">
          <label>Target Max Wait (min) <span id="t_val">{target_w:.1f}</span></label>
          <input id="target" type="range" min="2" max="15" step="0.5" value="{target_w:.1f}">
        </div>
      </div>
      <div>
        <div id="advice_banner" class="advice-banner advice-opt">Loading recommendation...</div>
        <div class="mini-kpis">
          <div class="mini-kpi"><div class="lbl">Predicted Wait Now</div><div class="val" id="now_wait">-</div></div>
          <div class="mini-kpi"><div class="lbl">Recommended Counters</div><div class="val" id="rec_c">-</div></div>
          <div class="mini-kpi"><div class="lbl">Wait After Advice</div><div class="val" id="rec_wait">-</div></div>
        </div>
        <div class="bars" id="sim_bars"></div>
        <div class="note">Green = Recommended counter count | Coral = Current open counters | Blue = Other simulated staffing levels.</div>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>2. Queue Heatmap (Day of Week &times; Time Slot)</h2>
    <img class="img-full" src="/figures/queue_heatmap.png" alt="Queue Heatmap">
  </section>

  <section class="card">
    <h2>3. Waiting Time Distribution &amp; Queue Load Drivers</h2>
    <img class="img-full" src="/figures/wait_distribution.png" alt="Wait Distribution">
    <br><br>
    <img class="img-full" src="/figures/queue_vs_wait.png" alt="Queue vs Wait">
  </section>

  <section class="card">
    <h2>4. Recommended Counter Schedule by Slot</h2>
    <table>
      <thead>
        <tr><th>Period</th><th>Slot</th><th>Avg Queue</th><th>Peak Queue (P85)</th><th>Avg Open</th><th>Avg Wait</th><th>Typical Advice</th><th>Peak Advice</th></tr>
      </thead>
      <tbody>{"".join(plan_rows_html)}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>5. 3-Model Regression Comparison (Linear Regression vs Decision Tree vs Random Forest)</h2>
    <table>
      <thead>
        <tr><th>Model</th><th>Training Mode</th><th>Train Rows</th><th>Test Rows</th><th>CV MAE</th><th>CV RMSE</th><th>Test MAE</th><th>Test RMSE</th><th>Test R&sup2;</th></tr>
      </thead>
      <tbody>{"".join(comp_rows_html)}</tbody>
    </table>
    <p class="note"><strong>Train-Only Bootstrap Policy:</strong> Bootstrap resampling is performed exclusively inside the training split after train/test splitting; all test metrics are measured on untouched real observations.</p>
    <br>
    <img class="img-full" src="/figures/model_comparison.png" alt="Model Comparison">
    <br><br>
    <img class="img-full" src="/figures/feature_importance.png" alt="Feature Importance">
  </section>
</main>
<script>
const ids = ['model','slot','dow','queue','counters','target'];
async function refreshAdvice() {{
  document.getElementById('q_val').textContent = document.getElementById('queue').value;
  document.getElementById('c_val').textContent = document.getElementById('counters').value;
  document.getElementById('t_val').textContent = Number(document.getElementById('target').value).toFixed(1);
  const params = new URLSearchParams({{
    model: document.getElementById('model').value,
    slot: document.getElementById('slot').value,
    day_of_week: document.getElementById('dow').value,
    queue_size: document.getElementById('queue').value,
    open_counter: document.getElementById('counters').value,
    target_wait: document.getElementById('target').value,
    max_counters: '{max_c}'
  }});
  const res = await fetch('/api/advise?' + params.toString());
  const data = await res.json();
  const banner = document.getElementById('advice_banner');
  banner.textContent = data.advice_text;
  banner.className = 'advice-banner ' + (
    data.action === 'OPEN_MORE' ? 'advice-open' :
    data.action === 'CAN_REDUCE' ? 'advice-red' : 'advice-opt'
  );
  document.getElementById('now_wait').textContent = data.current_predicted_wait.toFixed(1) + ' min';
  document.getElementById('rec_c').textContent = data.recommended_counters;
  document.getElementById('rec_wait').textContent = data.recommended_predicted_wait.toFixed(1) + ' min';

  const maxW = Math.max(1, ...data.scenarios.map(s => s.predicted_wait_min));
  const bars = document.getElementById('sim_bars');
  bars.innerHTML = data.scenarios.map(s => {{
    const pct = Math.max(8, Math.round((s.predicted_wait_min / maxW) * 100));
    const color = s.open_counter === data.recommended_counters ? '#2A9D8F'
                : (s.open_counter === data.current_counters ? '#E76F51' : '#7FA6C2');
    return `<div class="bar-col">
      <div class="bar-val">${{s.predicted_wait_min.toFixed(1)}}m</div>
      <div class="bar-fill" style="height:${{pct}}%;background:${{color}};"></div>
      <div class="bar-lbl">${{s.open_counter}} ctr</div>
    </div>`;
  }}).join('');
}}
ids.forEach(id => document.getElementById(id).addEventListener('input', refreshAdvice));
refreshAdvice();
</script>
</body></html>"""


def make_handler(state: DashboardState):
    """Create HTTP handler class bound to a DashboardState instance."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep terminal output clean

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = render_dashboard_html(state).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/health":
                self._send_json({"ready": state.ready, "error": state.error_message})
                return

            if parsed.path == "/api/advise":
                if not state.ready:
                    self._send_json({"error": state.error_message}, status=503)
                    return
                q = parse_qs(parsed.query)
                model_name = q.get("model", [state.models_bundle["best_model_name"]])[0]
                pipeline = state.models_bundle["standard"].get(
                    model_name, state.models_bundle["best_model"]
                )
                result = advise_staffed_counters(
                    pipeline=pipeline,
                    slot=q.get("slot", ["evening"])[0],
                    queue_size=float(q.get("queue_size", ["8"])[0]),
                    current_counters=int(q.get("open_counter", ["1"])[0]),
                    day_of_week=int(q.get("day_of_week", ["5"])[0]),
                    target_wait_min=float(q.get("target_wait", ["5.0"])[0]),
                    max_counters=int(q.get("max_counters", ["6"])[0]),
                )
                result["model_used"] = model_name
                self._send_json(result)
                return

            if parsed.path.startswith("/figures/"):
                fname = Path(parsed.path).name
                fpath = state.outputs_dir / "figures" / fname
                if fpath.exists() and fpath.suffix.lower() == ".png":
                    data = fpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_error(404, "Not Found")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Grocery Checkout Queues dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    state = DashboardState(project_root=args.root)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Grocery Checkout Queues Dashboard running at http://{args.host}:{args.port}")
    if not state.ready:
        print(f"Notice: {state.error_message}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
