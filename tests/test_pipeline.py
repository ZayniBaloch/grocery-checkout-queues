"""Automated end-to-end verification tests for Grocery Checkout Queues.

Uses an isolated temporary directory with a minimal deterministic math fixture
(dates in 1999) solely to verify code paths; never modifies data/checkout_queues.csv.
"""

from __future__ import annotations

import http.client
import json
import py_compile
import shutil
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd
from pptx import Presentation

from dashboard_server import DashboardState, make_handler
from src.advisor import advise_staffed_counters, load_trained_models
from src.data_utils import load_config, validate_and_load_dataset
from src.eda import run_eda
from src.generate_logbook import generate_printable_logbook
from src.generate_pdf import generate_pdf_report
from src.generate_ppt import generate_ppt_deck
from src.train_models import train_and_compare

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write_unit_test_fixture(csv_path: Path) -> None:
    """Create a tiny deterministic math-only fixture (year 1999) for unit testing."""
    rows = []
    slots = ["morning", "afternoon", "evening"]
    for day_idx in range(7):
        date_str = f"1999-01-{day_idx + 1:02d}"
        for s_idx, slot in enumerate(slots):
            q = 2 + (s_idx * 4) + (day_idx % 3) * 2
            c = 1 if s_idx == 0 else (2 if s_idx == 1 else (1 + (day_idx % 2)))
            w = round(1.5 + 0.9 * (q / c) + 0.3 * s_idx, 2)
            rows.append(
                {
                    "date": date_str,
                    "slot": slot,
                    "queue_size": q,
                    "open_counter": c,
                    "wait_min": w,
                }
            )
    pd.DataFrame(rows).to_csv(csv_path, index=False)


class PipelineEndToEndTest(unittest.TestCase):
    def test_empty_csv_rejected_and_project_csv_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_csv = Path(tmp) / "empty.csv"
            empty_csv.write_text("date,slot,queue_size,open_counter,wait_min\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                validate_and_load_dataset(empty_csv)
            self.assertIn("0 rows", str(ctx.exception))

        cfg = load_config(PROJECT_ROOT / "project_config.json")
        req_days = int(cfg.get("collection_days_required", 14))
        slots_per_day = int(cfg.get("slots_per_day", 3))
        project_csv = PROJECT_ROOT / "data/checkout_queues.csv"
        self.assertTrue(project_csv.exists())
        df, report = validate_and_load_dataset(
            project_csv, required_days=req_days, slots_per_day=slots_per_day
        )
        self.assertGreaterEqual(len(df), req_days * slots_per_day)
        self.assertTrue(report["meets_day_requirement"])

    def test_privacy_guard_rejects_pii_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad.csv"
            pd.DataFrame(
                [
                    {
                        "date": "1999-01-01",
                        "slot": "morning",
                        "queue_size": 4,
                        "open_counter": 1,
                        "wait_min": 3.0,
                        "receipt_no": "R123",
                    }
                ]
            ).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError) as ctx:
                validate_and_load_dataset(bad_csv)
            self.assertIn("Privacy rule violation", str(ctx.exception))

    def test_app_py_compiles_cleanly(self) -> None:
        py_compile.compile(str(PROJECT_ROOT / "app.py"), doraise=True)
        py_compile.compile(str(PROJECT_ROOT / "run_all.py"), doraise=True)
        py_compile.compile(str(PROJECT_ROOT / "dashboard_server.py"), doraise=True)

    def test_full_pipeline_and_dashboard_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            shutil.copy(PROJECT_ROOT / "project_config.json", root / "project_config.json")

            csv_path = root / "data/checkout_queues.csv"
            _write_unit_test_fixture(csv_path)

            # 1. Logbook PDF
            logbook_pdf = generate_printable_logbook(root)
            self.assertTrue(logbook_pdf.exists())
            self.assertGreater(logbook_pdf.stat().st_size, 4000)

            # 2. EDA
            eda = run_eda(
                csv_path=csv_path,
                output_dir=root / "outputs",
                required_days=7,
                slots_per_day=3,
            )
            self.assertEqual(eda["n_rows"], 21)
            for fig_path in eda["figures"].values():
                self.assertTrue(Path(fig_path).exists())

            # 3. Train & compare all 3 ML models (Standard + Train-Only Bootstrap)
            ml = train_and_compare(
                csv_path=csv_path,
                output_dir=root / "outputs",
                model_dir=root / "models",
                required_days=7,
                slots_per_day=3,
                bootstrap_size=60,
            )
            self.assertIn(ml["best_model_name"], {"Linear Regression", "Decision Tree", "Random Forest"})
            self.assertEqual(len(ml["comparison"]), 6)
            self.assertTrue(ml["split_info"]["leakage_free_train_only_bootstrap"])

            # 4. Staffed-counter advisor
            bundle = load_trained_models(root / "models")
            advice = advise_staffed_counters(
                pipeline=bundle["best_model"],
                slot="evening",
                queue_size=12,
                current_counters=1,
                day_of_week=5,
                target_wait_min=5.0,
                max_counters=5,
            )
            self.assertEqual(len(advice["scenarios"]), 5)
            self.assertIn(advice["action"], {"OPEN_MORE", "OPTIMAL", "CAN_REDUCE"})

            # 5. Automated PDF Report
            report_pdf = generate_pdf_report(root)
            self.assertTrue(report_pdf.exists())
            self.assertTrue(report_pdf.read_bytes().startswith(b"%PDF-"))
            self.assertGreater(report_pdf.stat().st_size, 20000)

            # 6. Automated PowerPoint Deck
            ppt_path = generate_ppt_deck(root)
            self.assertTrue(ppt_path.exists())
            self.assertGreater(ppt_path.stat().st_size, 20000)
            prs = Presentation(str(ppt_path))
            self.assertEqual(len(prs.slides), 10)

            # 7. Live HTTP Dashboard Server endpoints (direct localhost connection)
            state = DashboardState(project_root=root)
            self.assertTrue(state.ready)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                page_html = resp.read().decode("utf-8")
                self.assertIn("Staffed-Counter Advice", page_html)
                self.assertIn("Queue Heatmap", page_html)

                conn.request(
                    "GET",
                    "/api/advise?slot=evening&queue_size=12&open_counter=1&day_of_week=5",
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertIn("advice_text", payload)
                self.assertIn("recommended_counters", payload)

                conn.request("GET", "/figures/queue_heatmap.png")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertTrue(resp.read().startswith(b"\x89PNG"))
                conn.close()
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
