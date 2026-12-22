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
            req_days = int(self.config.get("collection_days_required", 14))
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


def _safe_json(obj: Any) -> str:
    """Serialize JSON safely for inline <script> embedding."""
    return json.dumps(obj).replace("</", "<\\/")


def _build_ui_payload(state: DashboardState) -> dict[str, Any]:
    """Prepare lightweight structured data for interactive heatmap, presets, and data explorer."""
    df = state.df
    slots = order_slots(state.eda_summary["slots"])
    present_days = [d for d in DAY_ORDER if d in df["day_name"].unique()]

    # Interactive Day x Slot heatmap cells
    grouped = (
        df.groupby(["day_name", "slot"], as_index=False)
        .agg(
            avg_wait=("wait_min", "mean"),
            avg_queue=("queue_size", "mean"),
            avg_counters=("open_counter", "mean"),
            count=("wait_min", "count"),
        )
    )
    cell_map = {
        (row["day_name"], row["slot"]): {
            "day": row["day_name"],
            "dow": DAY_ORDER.index(row["day_name"]),
            "slot": row["slot"],
            "avg_wait": round(float(row["avg_wait"]), 1),
            "avg_queue": round(float(row["avg_queue"]), 1),
            "avg_counters": round(float(row["avg_counters"]), 1),
            "count": int(row["count"]),
        }
        for _, row in grouped.iterrows()
    }

    heatmap_rows = [
        {"day": d, "cells": [cell_map.get((d, s)) for s in slots]}
        for d in present_days
    ]

    # One-click realistic scenario presets derived directly from observed data
    peak_wait = grouped.sort_values("avg_wait", ascending=False).iloc[0]
    quietest = grouped.sort_values("avg_wait", ascending=True).iloc[0]
    heaviest_q = grouped.sort_values("avg_queue", ascending=False).iloc[0]

    def _preset(label: str, row: Any) -> dict[str, Any]:
        return {
            "label": label,
            "sub": f"{row['day_name']} {str(row['slot']).title()}",
            "slot": str(row["slot"]),
            "dow": DAY_ORDER.index(str(row["day_name"])),
            "queue": max(1, int(round(float(row["avg_queue"])))),
            "counters": max(1, int(round(float(row["avg_counters"])))),
        }

    presets = [
        _preset("Peak Wait", peak_wait),
        _preset("Heaviest Queue", heaviest_q),
        _preset("Quietest Slot", quietest),
    ]

    # Raw observation rows (newest first)
    records = [
        {
            "date": row["date_str"],
            "day": row["day_name"],
            "slot": row["slot"],
            "queue": int(row["queue_size"]),
            "counters": int(row["open_counter"]),
            "qpc": round(float(row["queue_per_counter"]), 2),
            "wait": round(float(row["wait_min"]), 1),
        }
        for _, row in df.sort_values(["date", "slot"], ascending=[False, True]).iterrows()
    ]

    return {
        "slots": slots,
        "heatmap": heatmap_rows,
        "maxWait": max(1.0, float(grouped["avg_wait"].max())),
        "minWait": float(grouped["avg_wait"].min()),
        "maxQueue": max(1.0, float(grouped["avg_queue"].max())),
        "minQueue": float(grouped["avg_queue"].min()),
        "presets": presets,
        "records": records,
    }


def render_dashboard_html(state: DashboardState) -> str:
    """Render a clean, minimal, fast interactive web dashboard."""
    cfg = state.config
    title = html.escape(cfg.get("project_title", "Grocery Checkout Queues"))
    course = html.escape(cfg.get("course", "DSC293 — Pakistan Field Capstone"))
    store = html.escape(cfg.get("store_name", "Local Grocery Store"))

    if not state.ready:
        err = html.escape(state.error_message)
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — Setup Required</title>
<style>
  body {{ font-family: system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:#F8FAFC; color:#0F172A; margin:0; padding:48px 20px; }}
  .box {{ max-width:640px; margin:0 auto; background:#fff; border:1px solid #E2E8F0; padding:32px; border-radius:16px; }}
  h1 {{ margin:0 0 6px; font-size:22px; color:#0F2942; }}
  .warn {{ background:#FEF2F2; border-left:4px solid #E05A47; color:#991B1B; padding:12px 16px; border-radius:8px; margin:18px 0; font-size:14px; }}
  code {{ background:#F1F5F9; padding:2px 6px; border-radius:4px; font-size:13px; }}
</style></head><body>
<div class="box">
  <h1>{title}</h1>
  <p style="margin:0;color:#64748B;font-size:14px;">{course}</p>
  <div class="warn"><strong>Setup needed:</strong> {err}</div>
  <ol style="line-height:1.8;font-size:14px;color:#334155;">
    <li>Add collected rows to <code>data/checkout_queues.csv</code>.</li>
    <li>Run <code>python3 run_all.py</code> to generate charts and trained models.</li>
    <li>Refresh this page.</li>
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
    target_w = float(cfg.get("target_wait_minutes", 5.0))
    max_c = int(cfg.get("max_counters_to_simulate", 6))
    req_days = int(cfg.get("collection_days_required", 14))
    members = cfg.get("members", [])
    members_str = html.escape("  •  ".join(f"{m['name']} ({m['reg_no']})" for m in members))

    ui_data = _build_ui_payload(state)
    default_preset = ui_data["presets"][0]
    max_q_slider = max(25, int(ov["max_queue"] * 1.5))

    slot_options = "".join(
        f'<option value="{html.escape(s)}"{" selected" if s == default_preset["slot"] else ""}>{html.escape(s.title())}</option>'
        for s in slots
    )
    day_options = "".join(
        f'<option value="{i}"{" selected" if i == default_preset["dow"] else ""}>{d}</option>'
        for i, d in enumerate(DAY_ORDER)
    )
    model_options = "".join(
        f'<option value="{html.escape(m)}"{" selected" if m == best_name else ""}>{html.escape(m)}</option>'
        for m in model_names
    )

    # Staffing schedule rows with one-click "Simulate" action
    plan_rows_html = []
    for item in state.staffing_plan:
        rep_dow = 2 if item["period"] == "Weekday" else 6
        sim_q = max(1, int(round(item["avg_queue"])))
        sim_c = max(1, int(round(item["observed_avg_counters"])))
        typ_ok = item["predicted_wait_typical"] <= target_w
        pk_ok = item["predicted_wait_peak"] <= target_w
        plan_rows_html.append(
            f"<tr>"
            f"<td><span class=\"pill pill-slate\">{html.escape(item['period'])}</span> {html.escape(item['slot'].title())}</td>"
            f"<td class=\"num\">{item['avg_queue']:.1f}</td>"
            f"<td class=\"num\">{item['peak_queue_p85']:.1f}</td>"
            f"<td class=\"num\">{item['observed_avg_counters']:.1f}</td>"
            f"<td class=\"num\">{item['observed_avg_wait']:.1f}m</td>"
            f"<td class=\"num\"><span class=\"pill {'pill-teal' if typ_ok else 'pill-coral'}\">{item['recommended_typical_counters']} ctrs • {item['predicted_wait_typical']:.1f}m</span></td>"
            f"<td class=\"num\"><span class=\"pill {'pill-teal' if pk_ok else 'pill-coral'}\">{item['recommended_peak_counters']} ctrs • {item['predicted_wait_peak']:.1f}m</span></td>"
            f"<td class=\"num\"><button class=\"btn-link\" onclick=\"applyScenario('{html.escape(item['slot'])}',{rep_dow},{sim_q},{sim_c})\">Try →</button></td>"
            f"</tr>"
        )

    # Model comparison rows
    comp_rows_html = []
    for row in ml.get("comparison", []):
        is_best = row["model"] == best_name and row["training_mode"] == "Standard (Real Only)"
        cls = ' class="best-row"' if is_best else ""
        cv_mae = "—" if row["cv_mae"] is None else f"{row['cv_mae']:.2f}m"
        cv_rmse = "—" if row["cv_rmse"] is None else f"{row['cv_rmse']:.2f}m"
        badge = ' <span class="pill pill-teal">BEST</span>' if is_best else ""
        comp_rows_html.append(
            f"<tr{cls}><td><strong>{html.escape(row['model'])}</strong>{badge}</td>"
            f"<td>{html.escape(row['training_mode'])}</td>"
            f"<td class=\"num\">{row['train_rows']} / {row['test_rows']}</td>"
            f"<td class=\"num\">{cv_mae}</td>"
            f"<td class=\"num\">{cv_rmse}</td>"
            f"<td class=\"num\"><strong>{row['test_mae']:.2f}m</strong></td>"
            f"<td class=\"num\"><strong>{row['test_rmse']:.2f}m</strong></td>"
            f"<td class=\"num\"><strong>{row['test_r2']:.2f}</strong></td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — Dashboard</title>
<style>
  :root {{
    --navy:#0F2942; --teal:#0D9488; --teal-soft:#E6F7F5;
    --coral:#E05A47; --coral-soft:#FEF2F2; --amber:#D97706;
    --bg:#F8FAFC; --card:#FFFFFF; --text:#0F172A; --muted:#64748B; --border:#E2E8F0;
    --radius:14px;
  }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; background:var(--bg); color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,'Inter','Segoe UI',Roboto,sans-serif;
    -webkit-font-smoothing:antialiased;
  }}
  .num {{ font-variant-numeric:tabular-nums; }}

  /* Sticky Clean Topbar */
  .topbar {{
    position:sticky; top:0; z-index:20;
    background:rgba(255,255,255,.92); backdrop-filter:blur(10px);
    border-bottom:1px solid var(--border);
  }}
  .topbar-inner {{
    max-width:1200px; margin:0 auto; padding:12px 24px;
    display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;
  }}
  .brand {{ display:flex; align-items:center; gap:12px; }}
  .brand-mark {{
    width:36px; height:36px; border-radius:10px; background:var(--navy); color:#fff;
    display:grid; place-items:center; font-weight:800; font-size:15px; letter-spacing:-.02em;
  }}
  .brand h1 {{ margin:0; font-size:16px; font-weight:700; color:var(--navy); line-height:1.2; }}
  .brand p {{ margin:2px 0 0; font-size:12px; color:var(--muted); }}

  /* Segmented Tab Navigation */
  .nav-tabs {{
    display:inline-flex; background:#F1F5F9; padding:4px; border-radius:10px; gap:2px;
  }}
  .nav-btn {{
    border:none; background:transparent; color:#475569; font:600 13px/1 inherit;
    padding:8px 14px; border-radius:8px; cursor:pointer; transition:all .15s ease;
  }}
  .nav-btn:hover {{ color:var(--navy); }}
  .nav-btn.active {{
    background:#fff; color:var(--navy); box-shadow:0 1px 3px rgba(15,23,42,.08);
  }}
  .btn-ghost {{
    text-decoration:none; color:var(--navy); background:#fff; border:1px solid var(--border);
    padding:7px 12px; border-radius:8px; font-size:12.5px; font-weight:600; transition:all .15s;
  }}
  .btn-ghost:hover {{ border-color:#CBD5E1; background:#F8FAFC; }}

  /* Layout */
  main {{ max-width:1200px; margin:24px auto 48px; padding:0 24px; }}

  /* KPI Strip */
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:22px; }}
  @media (max-width:900px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }} }}
  @media (max-width:520px) {{ .kpis {{ grid-template-columns:1fr; }} }}
  .kpi {{
    background:var(--card); border:1px solid var(--border); border-radius:var(--radius);
    padding:16px 18px;
  }}
  .kpi .lbl {{ font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); }}
  .kpi .val {{ font-size:24px; font-weight:700; color:var(--navy); margin-top:4px; letter-spacing:-.02em; }}
  .kpi .sub {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .kpi .sub strong {{ color:var(--teal); font-weight:600; }}

  /* Panels & Cards */
  .tab-panel {{ display:none; animation:fadeIn .16s ease; }}
  .tab-panel.active {{ display:block; }}
  @keyframes fadeIn {{ from {{ opacity:0; transform:translateY(3px); }} to {{ opacity:1; transform:none; }} }}

  .card {{
    background:var(--card); border:1px solid var(--border); border-radius:var(--radius);
    padding:22px 24px; margin-bottom:20px;
  }}
  .card-head {{
    display:flex; align-items:center; justify-content:space-between; gap:12px;
    flex-wrap:wrap; margin-bottom:16px;
  }}
  .card-head h2 {{ margin:0; font-size:16px; font-weight:700; color:var(--navy); }}
  .card-head p {{ margin:3px 0 0; font-size:12.5px; color:var(--muted); }}

  /* Scenario Preset Pills */
  .presets {{ display:flex; gap:8px; flex-wrap:wrap; }}
  .preset-btn {{
    border:1px solid var(--border); background:#F8FAFC; color:#334155;
    padding:6px 11px; border-radius:999px; font:600 12px/1.2 inherit; cursor:pointer;
    transition:all .15s;
  }}
  .preset-btn:hover {{ border-color:var(--teal); background:var(--teal-soft); color:var(--navy); }}
  .preset-btn span {{ color:var(--muted); font-weight:500; margin-left:4px; }}

  /* Advisor Grid */
  .advisor-grid {{ display:grid; grid-template-columns:310px 1fr; gap:26px; align-items:start; }}
  @media (max-width:860px) {{ .advisor-grid {{ grid-template-columns:1fr; }} }}

  .controls {{ background:#F8FAFC; border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .control {{ margin-bottom:14px; }}
  .control:last-child {{ margin-bottom:0; }}
  .control label {{
    display:flex; justify-content:space-between; align-items:center;
    font-size:12.5px; font-weight:600; color:#334155; margin-bottom:6px;
  }}
  .val-chip {{
    background:#fff; border:1px solid var(--border); color:var(--navy);
    padding:2px 8px; border-radius:6px; font-size:12px; font-weight:700;
  }}
  .control select {{
    width:100%; padding:8px 10px; border:1px solid var(--border); border-radius:8px;
    background:#fff; color:var(--text); font:500 13.5px inherit;
  }}
  .control input[type=range] {{
    width:100%; accent-color:var(--teal); cursor:pointer; height:6px;
  }}
  .control-row {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:14px; }}

  /* Recommendation Banner */
  .advice-box {{
    display:flex; align-items:flex-start; gap:12px;
    padding:14px 16px; border-radius:12px; margin-bottom:16px; font-size:14px; line-height:1.45;
  }}
  .advice-open {{ background:var(--coral-soft); border:1px solid #FECACA; color:#991B1B; }}
  .advice-opt {{ background:var(--teal-soft); border:1px solid #99F6E4; color:#115E59; }}
  .advice-red {{ background:#EFF6FF; border:1px solid #BFDBFE; color:#1E40AF; }}
  .status-tag {{
    flex-shrink:0; font-size:10.5px; font-weight:800; letter-spacing:.05em;
    padding:4px 8px; border-radius:6px; text-transform:uppercase; background:rgba(255,255,255,.75);
  }}

  .mini-kpis {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-bottom:16px; }}
  .mini-kpi {{
    background:#F8FAFC; border:1px solid var(--border); border-radius:10px; padding:12px 14px;
  }}
  .mini-kpi .lbl {{ font-size:11px; font-weight:600; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
  .mini-kpi .val {{ font-size:22px; font-weight:700; color:var(--navy); margin-top:4px; }}
  .mini-kpi .delta {{ font-size:11.5px; font-weight:600; color:var(--teal); margin-top:2px; min-height:15px; }}

  /* Bar Chart with Dashed Target Reference Line */
  .chart-wrap {{
    position:relative; height:220px; padding:26px 14px 30px;
    border:1px solid var(--border); border-radius:12px; background:#FAFCFE;
  }}
  .target-line {{
    position:absolute; left:12px; right:12px; border-top:2px dashed var(--navy);
    pointer-events:none; transition:bottom .2s ease; z-index:2;
  }}
  .target-tag {{
    position:absolute; right:4px; top:-20px; background:var(--navy); color:#fff;
    font-size:10.5px; font-weight:700; padding:2px 7px; border-radius:999px;
  }}
  .bars {{
    display:flex; align-items:flex-end; gap:12px; height:100%; position:relative; z-index:1;
  }}
  .bar-col {{
    flex:1; height:100%; display:flex; flex-direction:column; align-items:center; justify-content:flex-end;
    cursor:pointer; position:relative;
  }}
  .bar-col:hover .bar-fill {{ filter:brightness(.94); }}
  .bar-fill {{
    width:68%; max-width:54px; flex-shrink:0; border-radius:8px 8px 0 0; transition:height .22s ease, background .2s ease;
  }}
  .bar-val {{ font-size:12px; font-weight:700; color:var(--navy); margin-bottom:5px; }}
  .bar-lbl {{
    position:absolute; bottom:-24px; font-size:11.5px; font-weight:600; color:var(--muted); white-space:nowrap;
  }}
  .legend {{
    display:flex; gap:16px; flex-wrap:wrap; margin-top:10px; font-size:12px; color:var(--muted);
  }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; vertical-align:middle; }}

  /* Interactive Heatmap */
  .hm-table {{ width:100%; border-collapse:separate; border-spacing:6px; }}
  .hm-table th {{
    background:transparent; border:none; font-size:12px; font-weight:700; color:var(--muted);
    text-transform:uppercase; letter-spacing:.04em; text-align:center; padding:6px;
  }}
  .hm-table th.day-col {{ width:64px; text-align:left; }}
  .hm-cell {{
    border-radius:10px; padding:12px 10px; text-align:center; cursor:pointer;
    transition:transform .12s ease, box-shadow .12s ease; border:1px solid rgba(15,23,42,.06);
  }}
  .hm-cell:hover {{ transform:translateY(-2px); box-shadow:0 4px 12px rgba(15,23,42,.1); }}
  .hm-cell .big {{ font-size:16px; font-weight:700; line-height:1.2; }}
  .hm-cell .sm {{ font-size:11px; opacity:.82; margin-top:3px; }}
  .hm-empty {{ background:#F8FAFC; color:#94A3B8; text-align:center; border-radius:10px; padding:12px; }}

  /* Tables & Pills */
  .table-wrap {{ overflow-x:auto; }}
  table.clean {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  table.clean th, table.clean td {{ padding:10px 12px; border-bottom:1px solid var(--border); text-align:left; }}
  table.clean th {{
    background:#F8FAFC; color:#475569; font-size:11.5px; font-weight:700;
    text-transform:uppercase; letter-spacing:.04em;
  }}
  table.clean th.num, table.clean td.num {{ text-align:right; }}
  table.clean tr.best-row {{ background:#ECFDF5; }}
  table.clean tbody tr:hover {{ background:#F8FAFC; }}

  .pill {{
    display:inline-block; font-size:11.5px; font-weight:700; padding:3px 8px;
    border-radius:999px; white-space:nowrap;
  }}
  .pill-teal {{ background:var(--teal-soft); color:#0F766E; }}
  .pill-coral {{ background:var(--coral-soft); color:#B91C1C; }}
  .pill-slate {{ background:#F1F5F9; color:#334155; }}
  .btn-link {{
    border:none; background:transparent; color:var(--teal); font:700 12.5px inherit;
    cursor:pointer; padding:4px 6px; border-radius:6px;
  }}
  .btn-link:hover {{ background:var(--teal-soft); }}

  /* Charts Grid */
  .img-full {{ width:100%; height:auto; border-radius:10px; border:1px solid var(--border); display:block; }}
  .two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
  @media (max-width:900px) {{ .two-col {{ grid-template-columns:1fr; }} }}

  /* Data Filters */
  .filters {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
  .filter-pill {{
    border:1px solid var(--border); background:#fff; color:#475569;
    padding:6px 12px; border-radius:999px; font:600 12.5px inherit; cursor:pointer;
  }}
  .filter-pill.active {{ background:var(--navy); border-color:var(--navy); color:#fff; }}

  /* Footer */
  footer {{
    max-width:1200px; margin:0 auto 36px; padding:16px 24px 0;
    border-top:1px solid var(--border); display:flex; justify-content:space-between;
    gap:12px; flex-wrap:wrap; font-size:12px; color:var(--muted);
  }}
</style>
</head>
<body>

<div class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-mark">Q</div>
      <div>
        <h1>{title}</h1>
        <p>{store} &nbsp;•&nbsp; {eda['date_start']} to {eda['date_end']} ({eda['unique_days']} days)</p>
      </div>
    </div>
    <nav class="nav-tabs" role="tablist">
      <button class="nav-btn active" data-tab="advisor">Advisor</button>
      <button class="nav-btn" data-tab="analytics">Analytics</button>
      <button class="nav-btn" data-tab="models">Models</button>
      <button class="nav-btn" data-tab="data">Dataset ({eda['n_rows']})</button>
    </nav>
    <a class="btn-ghost" href="/api/data.csv" download="checkout_queues.csv">Download CSV</a>
  </div>
</div>

<main>
  <!-- Compact Always-Visible KPI Summary -->
  <section class="kpis">
    <div class="kpi">
      <div class="lbl">Collection Window</div>
      <div class="val num">{eda['unique_days']} / {req_days} days</div>
      <div class="sub">{eda['n_rows']} slot observations</div>
    </div>
    <div class="kpi">
      <div class="lbl">Average Wait</div>
      <div class="val num">{ov['avg_wait']:.1f} min</div>
      <div class="sub">Median {ov['median_wait']:.1f}m &nbsp;•&nbsp; P90 {ov['p90_wait']:.1f}m</div>
    </div>
    <div class="kpi">
      <div class="lbl">Peak Wait Window</div>
      <div class="val">{html.escape(busiest['day'])} {html.escape(busiest['slot'].title())}</div>
      <div class="sub">{busiest['avg_wait']:.1f}m avg &nbsp;•&nbsp; {busiest['avg_queue']:.1f} shoppers</div>
    </div>
    <div class="kpi">
      <div class="lbl">Best ML Model</div>
      <div class="val">{html.escape(best_name)}</div>
      <div class="sub"><strong>MAE &plusmn;{best_metrics['test_mae']:.2f}m</strong> &nbsp;•&nbsp; R&sup2; {best_metrics['test_r2']:.2f}</div>
    </div>
  </section>

  <!-- TAB 1: STAFFED-COUNTER ADVICE -->
  <div id="tab-advisor" class="tab-panel active">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Staffed-Counter Advice</h2>
          <p>Simulate open checkout counters in real time using the trained regression models.</p>
        </div>
        <div class="presets" id="presets"></div>
      </div>

      <div class="advisor-grid">
        <div class="controls">
          <div class="control">
            <label for="model">Regression Model</label>
            <select id="model">{model_options}</select>
          </div>
          <div class="control-row">
            <div class="control" style="margin:0;">
              <label for="slot">Time Slot</label>
              <select id="slot">{slot_options}</select>
            </div>
            <div class="control" style="margin:0;">
              <label for="dow">Day</label>
              <select id="dow">{day_options}</select>
            </div>
          </div>
          <div class="control">
            <label for="queue">Queue Size (shoppers) <span class="val-chip num" id="q_val">{default_preset['queue']}</span></label>
            <input id="queue" type="range" min="0" max="{max_q_slider}" value="{default_preset['queue']}">
          </div>
          <div class="control">
            <label for="counters">Open Counters Now <span class="val-chip num" id="c_val">{default_preset['counters']}</span></label>
            <input id="counters" type="range" min="1" max="{max_c}" value="{default_preset['counters']}">
          </div>
          <div class="control">
            <label for="target">Target Max Wait (min) <span class="val-chip num" id="t_val">{target_w:.1f}</span></label>
            <input id="target" type="range" min="2" max="15" step="0.5" value="{target_w:.1f}">
          </div>
        </div>

        <div>
          <div id="advice_banner" class="advice-box advice-opt">
            <span class="status-tag" id="advice_tag">READY</span>
            <span id="advice_text">Loading recommendation...</span>
          </div>

          <div class="mini-kpis">
            <div class="mini-kpi">
              <div class="lbl">Wait Now</div>
              <div class="val num" id="now_wait">—</div>
              <div class="delta" id="now_sub">Current setup</div>
            </div>
            <div class="mini-kpi">
              <div class="lbl">Recommended</div>
              <div class="val num" id="rec_c">—</div>
              <div class="delta">Open counters</div>
            </div>
            <div class="mini-kpi">
              <div class="lbl">Wait After Advice</div>
              <div class="val num" id="rec_wait">—</div>
              <div class="delta" id="saved_lbl"></div>
            </div>
          </div>

          <div class="chart-wrap">
            <div class="target-line" id="target_line"><span class="target-tag" id="target_tag">Target &le; {target_w:.1f}m</span></div>
            <div class="bars" id="sim_bars"></div>
          </div>
          <div class="legend">
            <span><span class="dot" style="background:var(--teal);"></span>Recommended</span>
            <span><span class="dot" style="background:var(--coral);"></span>Current Open</span>
            <span><span class="dot" style="background:#94A3B8;"></span>Other Levels (click any bar to test)</span>
          </div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>Recommended Counter Schedule</h2>
          <p>Minimum counters needed to keep typical and peak (P85) waits within {target_w:.1f} minutes.</p>
        </div>
      </div>
      <div class="table-wrap">
        <table class="clean">
          <thead>
            <tr>
              <th>Window</th><th class="num">Avg Queue</th><th class="num">Peak Q (P85)</th>
              <th class="num">Now Open</th><th class="num">Now Wait</th>
              <th class="num">Typical Advice</th><th class="num">Peak Advice</th><th class="num"></th>
            </tr>
          </thead>
          <tbody>{"".join(plan_rows_html)}</tbody>
        </table>
      </div>
    </section>
  </div>

  <!-- TAB 2: QUEUE & WAIT ANALYTICS -->
  <div id="tab-analytics" class="tab-panel">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Queue Heatmap (Day &times; Time Slot)</h2>
          <p>Click any cell to load that window directly into the Staffed-Counter Advisor.</p>
        </div>
        <div class="nav-tabs">
          <button class="nav-btn active" id="hm_wait_btn" onclick="setHeatmapMode('wait')">Avg Wait (min)</button>
          <button class="nav-btn" id="hm_queue_btn" onclick="setHeatmapMode('queue')">Avg Queue (shoppers)</button>
        </div>
      </div>
      <div class="table-wrap" id="interactive_heatmap"></div>
    </section>

    <div class="two-col">
      <section class="card">
        <div class="card-head">
          <div><h2>Waiting Time Distribution</h2><p>Overall spread and per-slot comparison.</p></div>
        </div>
        <img class="img-full" src="/figures/wait_distribution.png" alt="Wait Distribution">
      </section>
      <section class="card">
        <div class="card-head">
          <div><h2>Queue Load Drivers</h2><p>Queue per counter correlates at r = {eda['correlations']['queue_per_counter_vs_wait']:.2f}.</p></div>
        </div>
        <img class="img-full" src="/figures/queue_vs_wait.png" alt="Queue vs Wait">
      </section>
    </div>

    <section class="card">
      <div class="card-head">
        <div><h2>Daily Trend ({eda['date_start']} &rarr; {eda['date_end']})</h2><p>Chronological wait-time progression across slots.</p></div>
      </div>
      <img class="img-full" src="/figures/daily_trend.png" alt="Daily Trend">
    </section>
  </div>

  <!-- TAB 3: MODEL COMPARISON -->
  <div id="tab-models" class="tab-panel">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>3-Model Regression Comparison</h2>
          <p>Linear Regression vs Decision Tree vs Random Forest (Standard &amp; Leak-Free Train-Only Bootstrap).</p>
        </div>
        <span class="pill pill-teal">Zero Test Leakage</span>
      </div>
      <div class="table-wrap">
        <table class="clean">
          <thead>
            <tr>
              <th>Model</th><th>Training Mode</th><th class="num">Train / Test</th>
              <th class="num">5-Fold CV MAE</th><th class="num">CV RMSE</th>
              <th class="num">Test MAE</th><th class="num">Test RMSE</th><th class="num">Test R&sup2;</th>
            </tr>
          </thead>
          <tbody>{"".join(comp_rows_html)}</tbody>
        </table>
      </div>
    </section>

    <div class="two-col">
      <section class="card">
        <div class="card-head"><div><h2>Error &amp; Prediction Accuracy</h2></div></div>
        <img class="img-full" src="/figures/model_comparison.png" alt="Model Comparison">
      </section>
      <section class="card">
        <div class="card-head"><div><h2>Feature Importance</h2></div></div>
        <img class="img-full" src="/figures/feature_importance.png" alt="Feature Importance">
      </section>
    </div>
  </div>

  <!-- TAB 4: DATASET EXPLORER -->
  <div id="tab-data" class="tab-panel">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Collected Field Observations</h2>
          <p id="data_count_lbl">Showing all {eda['n_rows']} rows.</p>
        </div>
        <div class="filters" id="slot_filters"></div>
      </div>
      <div class="table-wrap">
        <table class="clean">
          <thead>
            <tr>
              <th>Date</th><th>Day</th><th>Slot</th>
              <th class="num">Queue Size</th><th class="num">Open Counters</th>
              <th class="num">Queue / Counter</th><th class="num">Wait Time</th>
            </tr>
          </thead>
          <tbody id="data_tbody"></tbody>
        </table>
      </div>
    </section>
  </div>
</main>

<footer>
  <div><strong>{course}</strong>{f' &nbsp;•&nbsp; {members_str}' if members_str else ''}</div>
  <div>Privacy Audited: No faces, receipts, or payment data</div>
</footer>

<script>
const UI = {_safe_json(ui_data)};
const TARGET_DEFAULT = {target_w};
const MAX_C = {max_c};
let hmMode = 'wait';
let activeSlotFilter = 'all';

// Tab switching
function switchTab(tabId) {{
  document.querySelectorAll('.topbar .nav-btn').forEach(b =>
    b.classList.toggle('active', b.dataset.tab === tabId)
  );
  document.querySelectorAll('.tab-panel').forEach(p =>
    p.classList.toggle('active', p.id === 'tab-' + tabId)
  );
}}
document.querySelectorAll('.topbar .nav-btn').forEach(btn =>
  btn.addEventListener('click', () => switchTab(btn.dataset.tab))
);

// Apply any scenario (from preset pill, heatmap cell, or schedule table)
function applyScenario(slot, dow, queue, counters) {{
  document.getElementById('slot').value = slot;
  document.getElementById('dow').value = String(dow);
  document.getElementById('queue').value = String(queue);
  document.getElementById('counters').value = String(Math.min(MAX_C, Math.max(1, counters)));
  switchTab('advisor');
  refreshAdvice();
}}

// Render one-click preset buttons
document.getElementById('presets').innerHTML = UI.presets.map(p =>
  `<button class="preset-btn" onclick="applyScenario('${{p.slot}}',${{p.dow}},${{p.queue}},${{p.counters}})">` +
  `${{p.label}}<span>${{p.sub}}</span></button>`
).join('');

// Live ML Advisor update
async function refreshAdvice() {{
  const qVal = document.getElementById('queue').value;
  const cVal = document.getElementById('counters').value;
  const tVal = Number(document.getElementById('target').value);
  document.getElementById('q_val').textContent = qVal;
  document.getElementById('c_val').textContent = cVal;
  document.getElementById('t_val').textContent = tVal.toFixed(1);

  const params = new URLSearchParams({{
    model: document.getElementById('model').value,
    slot: document.getElementById('slot').value,
    day_of_week: document.getElementById('dow').value,
    queue_size: qVal,
    open_counter: cVal,
    target_wait: tVal.toFixed(1),
    max_counters: String(MAX_C)
  }});

  const res = await fetch('/api/advise?' + params.toString());
  const data = await res.json();

  const banner = document.getElementById('advice_banner');
  const tag = document.getElementById('advice_tag');
  document.getElementById('advice_text').textContent = data.advice_text;
  if (data.action === 'OPEN_MORE') {{
    banner.className = 'advice-box advice-open'; tag.textContent = 'Open More';
  }} else if (data.action === 'CAN_REDUCE') {{
    banner.className = 'advice-box advice-red'; tag.textContent = 'Can Reduce';
  }} else {{
    banner.className = 'advice-box advice-opt'; tag.textContent = 'Optimal';
  }}

  document.getElementById('now_wait').textContent = data.current_predicted_wait.toFixed(1) + 'm';
  document.getElementById('now_sub').textContent = data.current_counters + ' counter(s) open';
  document.getElementById('rec_c').textContent = data.recommended_counters;
  document.getElementById('rec_wait').textContent = data.recommended_predicted_wait.toFixed(1) + 'm';
  document.getElementById('saved_lbl').textContent =
    data.minutes_saved > 0.05 ? `Saves ${{data.minutes_saved.toFixed(1)}} min` : 'Within target';

  // Bar chart scaled cleanly in pixels so the dashed target line aligns to the exact pixel
  const maxW = Math.max(tVal * 1.25, ...data.scenarios.map(s => s.predicted_wait_min), 1);
  const scaleH = 140; // exact bar plot height (220px box - 30px bottom - 50px top/label headroom)
  document.getElementById('target_line').style.bottom = (30 + Math.round((tVal / maxW) * scaleH)) + 'px';
  document.getElementById('target_tag').textContent = `Target ≤ ${{tVal.toFixed(1)}}m`;

  document.getElementById('sim_bars').innerHTML = data.scenarios.map(s => {{
    const barPx = Math.max(6, Math.round((s.predicted_wait_min / maxW) * scaleH));
    const isRec = s.open_counter === data.recommended_counters;
    const isCur = s.open_counter === data.current_counters;
    const color = isRec ? 'var(--teal)' : (isCur ? 'var(--coral)' : '#CBD5E1');
    return `<div class="bar-col" title="Set current open counters to ${{s.open_counter}}" onclick="setCurrentCounters(${{s.open_counter}})">
      <div class="bar-val num">${{s.predicted_wait_min.toFixed(1)}}m</div>
      <div class="bar-fill" style="height:${{barPx}}px;background:${{color}};"></div>
      <div class="bar-lbl">${{s.open_counter}} ctr</div>
    </div>`;
  }}).join('');
}}

function setCurrentCounters(n) {{
  document.getElementById('counters').value = String(n);
  refreshAdvice();
}}

['model','slot','dow','queue','counters','target'].forEach(id =>
  document.getElementById(id).addEventListener('input', refreshAdvice)
);

// Interactive Click-to-Simulate Heatmap
function heatColor(ratio, mode) {{
  const t = Math.max(0, Math.min(1, ratio));
  if (mode === 'wait') {{
    // Soft mint -> teal -> deep navy
    const r = Math.round(230 - t * 195);
    const g = Math.round(247 - t * 135);
    const b = Math.round(245 - t * 115);
    return {{ bg: `rgb(${{r}},${{g}},${{b}})`, fg: t > 0.52 ? '#FFFFFF' : '#0F2942' }};
  }}
  // Soft cream -> amber -> coral
  const r = Math.round(254 - t * 30);
  const g = Math.round(243 - t * 153);
  const b = Math.round(199 - t * 128);
  return {{ bg: `rgb(${{r}},${{g}},${{b}})`, fg: t > 0.58 ? '#FFFFFF' : '#0F2942' }};
}}

function setHeatmapMode(mode) {{
  hmMode = mode;
  document.getElementById('hm_wait_btn').classList.toggle('active', mode === 'wait');
  document.getElementById('hm_queue_btn').classList.toggle('active', mode === 'queue');
  renderHeatmap();
}}

function renderHeatmap() {{
  const headers = '<th class="day-col">Day</th>' + UI.slots.map(s => `<th>${{s}}</th>`).join('');
  const body = UI.heatmap.map(row => {{
    const cells = row.cells.map(c => {{
      if (!c) return '<td><div class="hm-empty">—</div></td>';
      const val = hmMode === 'wait' ? c.avg_wait : c.avg_queue;
      const lo = hmMode === 'wait' ? UI.minWait : UI.minQueue;
      const hi = hmMode === 'wait' ? UI.maxWait : UI.maxQueue;
      const ratio = hi > lo ? (val - lo) / (hi - lo) : 0.5;
      const sty = heatColor(ratio, hmMode);
      const mainTxt = hmMode === 'wait' ? `${{c.avg_wait.toFixed(1)}} min` : `${{c.avg_queue.toFixed(1)}} ppl`;
      const subTxt = hmMode === 'wait'
        ? `${{c.avg_queue.toFixed(1)}} ppl • ${{c.avg_counters.toFixed(1)}} ctr`
        : `${{c.avg_wait.toFixed(1)}}m wait • ${{c.avg_counters.toFixed(1)}} ctr`;
      const qInt = Math.max(1, Math.round(c.avg_queue));
      const cInt = Math.max(1, Math.round(c.avg_counters));
      return `<td><div class="hm-cell num" style="background:${{sty.bg}};color:${{sty.fg}};"
        onclick="applyScenario('${{c.slot}}',${{c.dow}},${{qInt}},${{cInt}})">
        <div class="big">${{mainTxt}}</div><div class="sm">${{subTxt}}</div></div></td>`;
    }}).join('');
    return `<tr><th class="day-col">${{row.day}}</th>${{cells}}</tr>`;
  }}).join('');
  document.getElementById('interactive_heatmap').innerHTML =
    `<table class="hm-table"><thead><tr>${{headers}}</tr></thead><tbody>${{body}}</tbody></table>`;
}}

// Dataset Explorer Table with Slot Filter Pills
function renderDataFilters() {{
  const opts = ['all', ...UI.slots];
  document.getElementById('slot_filters').innerHTML = opts.map(s =>
    `<button class="filter-pill ${{s === activeSlotFilter ? 'active' : ''}}" onclick="setSlotFilter('${{s}}')">` +
    `${{s === 'all' ? 'All Slots' : s.charAt(0).toUpperCase() + s.slice(1)}}</button>`
  ).join('');
}}

function setSlotFilter(slot) {{
  activeSlotFilter = slot;
  renderDataFilters();
  renderDataTable();
}}

function renderDataTable() {{
  const rows = activeSlotFilter === 'all'
    ? UI.records
    : UI.records.filter(r => r.slot === activeSlotFilter);
  document.getElementById('data_count_lbl').textContent = `Showing ${{rows.length}} of ${{UI.records.length}} observations.`;
  document.getElementById('data_tbody').innerHTML = rows.map(r => {{
    const ok = r.wait <= TARGET_DEFAULT;
    return `<tr>
      <td class="num">${{r.date}}</td><td>${{r.day}}</td>
      <td>${{r.slot.charAt(0).toUpperCase() + r.slot.slice(1)}}</td>
      <td class="num">${{r.queue}}</td><td class="num">${{r.counters}}</td>
      <td class="num">${{r.qpc.toFixed(2)}}</td>
      <td class="num"><span class="pill ${{ok ? 'pill-teal' : 'pill-coral'}}">${{r.wait.toFixed(1)}} min</span></td>
    </tr>`;
  }}).join('');
}}

refreshAdvice();
renderHeatmap();
renderDataFilters();
renderDataTable();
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

            if parsed.path == "/api/data.csv":
                if not state.csv_path.exists():
                    self.send_error(404, "CSV not found")
                    return
                data = state.csv_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="checkout_queues.csv"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path == "/api/advise":
                if not state.ready:
                    self._send_json({"error": state.error_message}, status=503)
                    return
                q = parse_qs(parsed.query)
                try:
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
                except (ValueError, TypeError) as exc:
                    self._send_json({"error": f"Invalid parameters: {exc}"}, status=400)
                    return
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
