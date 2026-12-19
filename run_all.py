"""One-command end-to-end capstone pipeline runner.

Usage:
    python3 run_all.py                  # Run full pipeline (logbook + EDA + 3 models + PDF + PPT)
    python3 run_all.py --logbook-only   # Generate only the blank printable 18-day logbook PDF
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data_utils import load_config
from src.eda import run_eda
from src.generate_logbook import generate_printable_logbook
from src.generate_pdf import generate_pdf_report
from src.generate_ppt import generate_ppt_deck
from src.train_models import train_and_compare


def run_pipeline(project_root: str | Path = ".", logbook_only: bool = False) -> None:
    root = Path(project_root).resolve()
    cfg = load_config(root / "project_config.json")
    req_days = int(cfg.get("collection_days_required", 18))
    slots_per_day = int(cfg.get("slots_per_day", 3))

    print("=" * 68)
    print(f"  {cfg.get('course', 'DSC293')} — {cfg.get('project_title', 'Grocery Checkout Queues')}")
    print("=" * 68)

    # Step 1: Always generate the blank printable 18-day field logbook
    logbook_path = generate_printable_logbook(root)
    print(f"[1/5] Printable 18-day logbook ready: {logbook_path}")
    if logbook_only:
        return

    csv_path = root / "data/checkout_queues.csv"

    # Step 2: Validate & Run EDA
    print("[2/5] Validating dataset & generating EDA charts...")
    try:
        eda = run_eda(
            csv_path=csv_path,
            output_dir=root / "outputs",
            required_days=req_days,
            slots_per_day=slots_per_day,
        )
    except Exception as exc:
        print(f"\nPipeline paused: {exc}")
        print(
            "\nOnce you add your collected rows to data/checkout_queues.csv, re-run:\n"
            "    python3 run_all.py\n"
        )
        sys.exit(1)

    for warn in eda["validation"].get("warnings", []):
        print(f"      WARNING: {warn}")
    print(
        f"      Loaded {eda['n_rows']} rows across {eda['unique_days']} days "
        f"({eda['date_start']} to {eda['date_end']})."
    )

    # Step 3: Train & Compare Linear Regression, Decision Tree, Random Forest
    print("[3/5] Training & comparing 3 ML models (Standard + Train-Only Bootstrap)...")
    ml = train_and_compare(
        csv_path=csv_path,
        output_dir=root / "outputs",
        model_dir=root / "models",
        required_days=req_days,
        slots_per_day=slots_per_day,
    )
    bm = ml["best_model_metrics"]
    print(
        f"      Best model: {ml['best_model_name']} | "
        f"Test MAE = {bm['test_mae']:.2f} min | Test RMSE = {bm['test_rmse']:.2f} min | R2 = {bm['test_r2']:.2f}"
    )

    # Step 4: Generate PDF Report
    print("[4/5] Building Capstone PDF Report...")
    pdf_path = generate_pdf_report(root)
    print(f"      Saved: {pdf_path}")

    # Step 5: Generate PowerPoint Presentation
    print("[5/5] Building Capstone PowerPoint Presentation...")
    ppt_path = generate_ppt_deck(root)
    print(f"      Saved: {ppt_path}")

    print("\n" + "=" * 68)
    print("  ALL DELIVERABLES GENERATED SUCCESSFULLY")
    print("=" * 68)
    print("  Launch dashboard (zero extra installs):  python3 dashboard_server.py")
    print("  Launch Streamlit dashboard:              streamlit run app.py")
    print("=" * 68)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DSC293 Grocery Checkout Queues pipeline.")
    parser.add_argument(
        "--logbook-only",
        action="store_true",
        help="Generate only the printable blank 18-day field logbook PDF.",
    )
    args = parser.parse_args()
    run_pipeline(project_root=".", logbook_only=args.logbook_only)


if __name__ == "__main__":
    main()
