"""Automated Capstone PDF Report Generator using ReportLab."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.advisor import build_slot_staffing_plan, load_trained_models
from src.data_utils import load_config, validate_and_load_dataset

NAVY = colors.HexColor("#1B4965")
TEAL = colors.HexColor("#2A9D8F")
CORAL = colors.HexColor("#E76F51")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
DARK_TEXT = colors.HexColor("#1E293B")
MUTED_TEXT = colors.HexColor("#475569")


def _fit_image(img_path: Path, max_width: float, max_height: float) -> Image | None:
    if not img_path.exists():
        return None
    with PILImage.open(img_path) as im:
        w, h = im.size
    ratio = min(max_width / w, max_height / h)
    return Image(str(img_path), width=w * ratio, height=h * ratio)


def _styled_table(data: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 1), (-1, -1), DARK_TEXT),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    project_root: str | Path = ".",
    output_pdf: str | Path | None = None,
) -> Path:
    """Build the complete DSC293 Capstone PDF Report from computed EDA & ML artifacts."""
    root = Path(project_root)
    cfg = load_config(root / "project_config.json")
    out_dir = root / "outputs"
    fig_dir = out_dir / "figures"
    deliv_dir = root / "deliverables"
    deliv_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = Path(output_pdf) if output_pdf else deliv_dir / "Grocery_Checkout_Queues_Report.pdf"

    eda = json.loads((out_dir / "eda_summary.json").read_text(encoding="utf-8"))
    ml = json.loads((out_dir / "model_comparison.json").read_text(encoding="utf-8"))
    df, _ = validate_and_load_dataset(
        root / "data/checkout_queues.csv",
        required_days=int(cfg.get("collection_days_required", 14)),
        slots_per_day=int(cfg.get("slots_per_day", 3)),
    )
    bundle = load_trained_models(root / "models")
    staffing_plan = build_slot_staffing_plan(
        df,
        bundle["best_model"],
        target_wait_min=float(cfg.get("target_wait_minutes", 5.0)),
        max_counters=int(cfg.get("max_counters_to_simulate", 6)),
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.45 * cm,
        bottomMargin=1.45 * cm,
        title=f"{cfg.get('project_title', 'Grocery Checkout Queues')} — Report",
    )
    usable_w = A4[0] - 3.6 * cm

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "H1Custom",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13.5,
        textColor=NAVY,
        spaceBefore=9,
        spaceAfter=4,
    )
    h2 = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=TEAL,
        spaceBefore=8,
        spaceAfter=4,
    )
    body = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=DARK_TEXT,
        spaceAfter=6,
    )
    small = ParagraphStyle(
        "SmallCustom",
        parent=body,
        fontSize=8.5,
        leading=11.5,
        textColor=MUTED_TEXT,
    )

    story: list[Any] = []

    # Cover Banner
    banner_sub = ParagraphStyle(
        "BannerSub",
        parent=body,
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#CBD5E1"),
        spaceAfter=4,
    )
    banner_title = ParagraphStyle(
        "BannerTitle",
        parent=body,
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=24,
        textColor=colors.white,
        spaceAfter=4,
    )
    banner_desc = ParagraphStyle(
        "BannerDesc",
        parent=body,
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#E2E8F0"),
        spaceAfter=0,
    )
    cell_style = ParagraphStyle(
        "CellWrap",
        parent=body,
        fontSize=8.5,
        leading=11.5,
        spaceAfter=0,
    )
    banner = Table(
        [
            [
                [
                    Paragraph(
                        f"{cfg.get('course', 'DSC293 — Pakistan Field Capstone')} | {cfg.get('project_code', 'Project 10 / 35')}",
                        banner_sub,
                    ),
                    Paragraph(cfg.get("project_title", "Grocery Checkout Queues"), banner_title),
                    Paragraph(
                        f"Decision Question: {cfg.get('decision_question', 'Estimate customer waiting time.')}",
                        banner_desc,
                    ),
                ]
            ]
        ],
        colWidths=[usable_w],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.22 * cm))

    # Project Metadata Grid (wrapped & XML-escaped in Paragraphs to prevent overflow)
    group_name = html.escape(str(cfg.get("group_name", "")))
    member_lines = "<br/>".join(
        f"• {html.escape(m['name'])} ({html.escape(m['reg_no'])})" for m in cfg.get("members", [])
    )
    members_html = f"<b>{group_name}</b><br/>{member_lines}" if member_lines else group_name
    meta_rows = [
        ["Field", "Details"],
        ["Group / Members", Paragraph(members_html, cell_style)],
        ["Store Observed", Paragraph(html.escape(str(cfg.get("store_name", ""))), cell_style)],
        [
            "Collection Window",
            Paragraph(
                html.escape(
                    f"{eda['date_start']} to {eda['date_end']} ({eda['unique_days']} days, {eda['n_rows']} slot observations)"
                ),
                cell_style,
            ),
        ],
        [
            "Instructor / Submission",
            Paragraph(html.escape(f"{cfg.get('instructor_name', '')} | {cfg.get('submission_date', '')}"), cell_style),
        ],
        ["GitHub Repository", Paragraph(html.escape(str(cfg.get("github_url", ""))), cell_style)],
    ]
    story.append(_styled_table(meta_rows, col_widths=[4.2 * cm, usable_w - 4.2 * cm]))
    story.append(Spacer(1, 0.2 * cm))

    # Section 1: Executive Summary
    ov = eda["overall"]
    busiest = eda["busiest_window"]
    quietest = eda["quietest_window"]
    best_name = ml["best_model_name"]
    bm = ml["best_model_metrics"]

    story.append(Paragraph("1. Executive Summary", h1))
    story.append(
        Paragraph(
            f"This field capstone investigates checkout queue congestion and customer waiting times across "
            f"<b>{eda['unique_days']} days</b> ({eda['n_rows']} daily time-slot observations). "
            f"Customers waited an average of <b>{ov['avg_wait']:.1f} minutes</b> (median {ov['median_wait']:.1f} min, "
            f"90th percentile {ov['p90_wait']:.1f} min, max {ov['max_wait']:.1f} min) with an average queue of "
            f"<b>{ov['avg_queue']:.1f} shoppers</b> across <b>{ov['avg_counters']:.1f} open counters</b>. "
            f"Peak congestion occurred on <b>{busiest['day']} ({busiest['slot'].title()})</b> averaging "
            f"<b>{busiest['avg_wait']:.1f} min</b>, whereas the quietest period was "
            f"<b>{quietest['day']} ({quietest['slot'].title()})</b> at {quietest['avg_wait']:.1f} min.",
            body,
        )
    )
    story.append(
        Paragraph(
            f"We trained and compared three regression models — <b>Linear Regression</b>, <b>Decision Tree</b>, "
            f"and <b>Random Forest</b> — under both real-only training and leak-free train-only bootstrapping. "
            f"The top-performing model on the untouched real test set was <b>{best_name}</b> "
            f"(Test MAE = <b>{bm['test_mae']:.2f} min</b>, Test RMSE = <b>{bm['test_rmse']:.2f} min</b>, "
            f"R<super>2</super> = <b>{bm['test_r2']:.2f}</b>), which powers our interactive Staffed-Counter Advisor.",
            body,
        )
    )

    # Section 2: Data Collection & Privacy
    story.append(Paragraph("2. Field Data Collection & Privacy Protocol", h1))
    story.append(
        Paragraph(
            f"Following store manager permission, observations were logged manually across "
            f"<b>{cfg.get('slots_per_day', 3)} fixed daily slots</b> ({', '.join(eda['slots'])}) targeting "
            f"<b>{cfg.get('collection_days_required', 14)} days</b>. Each slot entry records five schema-validated fields: "
            f"<i>date, slot, queue_size, open_counter, wait_min</i>. Waiting time (<i>wait_min</i>) represents the "
            f"average stopwatch duration of multiple observed shoppers from joining the checkout line to reaching service.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Safety &amp; Privacy Compliance:</b> Strictly no customer faces, photographs of shoppers, itemized "
            "receipts, transaction values, or payment details were recorded at any stage. Raw field observations were "
            "maintained in physical handwritten log sheets before digitization into CSV.",
            body,
        )
    )

    # Section 3: EDA
    story.append(Paragraph("3. Exploratory Data Analysis (EDA)", h1))
    slot_rows = [["Slot", "Obs.", "Avg Queue", "Max Queue", "Avg Open Counters", "Avg Wait (m)", "Median Wait (m)", "Max Wait (m)"]]
    for s_name, vals in eda["per_slot"].items():
        slot_rows.append(
            [
                s_name.title(),
                str(vals["count"]),
                f"{vals['avg_queue']:.1f}",
                f"{vals['max_queue']:.0f}",
                f"{vals['avg_counters']:.1f}",
                f"{vals['avg_wait']:.1f}",
                f"{vals['median_wait']:.1f}",
                f"{vals['max_wait']:.1f}",
            ]
        )
    story.append(_styled_table(slot_rows))
    story.append(Spacer(1, 0.25 * cm))

    corr = eda["correlations"]
    story.append(
        Paragraph(
            f"<b>Key Correlations with Waiting Time:</b> Queue load per counter (<i>queue_size / open_counter</i>) "
            f"correlates at <b>r = {corr['queue_per_counter_vs_wait']:.2f}</b>, raw queue size at "
            f"<b>r = {corr['queue_size_vs_wait']:.2f}</b>, and open counter count at "
            f"<b>r = {corr['open_counter_vs_wait']:.2f}</b>.",
            body,
        )
    )

    story.append(PageBreak())

    img_hm = _fit_image(fig_dir / "queue_heatmap.png", usable_w, 7.2 * cm)
    if img_hm:
        story.append(img_hm)
        story.append(Paragraph("Figure 1: Checkout queue size and average wait time heatmap across Day of Week and Time Slot.", small))
        story.append(Spacer(1, 0.3 * cm))

    img_wd = _fit_image(fig_dir / "wait_distribution.png", usable_w, 7.2 * cm)
    if img_wd:
        story.append(img_wd)
        story.append(Paragraph("Figure 2: Overall waiting-time distribution and spread across daily slots.", small))
        story.append(Spacer(1, 0.3 * cm))

    img_qv = _fit_image(fig_dir / "queue_vs_wait.png", usable_w, 7.2 * cm)
    if img_qv:
        story.append(img_qv)
        story.append(Paragraph("Figure 3: Relationship between queue size, per-counter queue load, and waiting minutes.", small))
        story.append(Spacer(1, 0.3 * cm))

    img_dt = _fit_image(fig_dir / "daily_trend.png", usable_w, 6.2 * cm)
    if img_dt:
        story.append(img_dt)
        story.append(Paragraph("Figure 4: Chronological waiting-time trend across the field collection window.", small))
        story.append(Spacer(1, 0.2 * cm))

    # Section 4: Machine Learning & Model Comparison
    story.append(Paragraph("4. Regression Modeling & 3-Model Comparison", h1))
    si = ml["split_info"]
    story.append(
        Paragraph(
            f"We formulated waiting-time estimation as a supervised regression task predicting <i>wait_min</i> from "
            f"<i>slot</i> (one-hot encoded), <i>queue_size</i>, <i>open_counter</i>, and engineered features derived "
            f"strictly from the collected columns: <i>queue_per_counter</i>, <i>day_of_week</i>, and <i>is_weekend</i>. "
            f"Data ({si['total_rows']} real rows) was partitioned into <b>{si['train_rows']} training</b> and "
            f"<b>{si['test_rows']} untouched real test rows</b>, supplemented with {si['cv_folds']}-fold cross-validation.",
            body,
        )
    )
    story.append(
        Paragraph(
            f"<b>Train-Only Bootstrap Protocol (Optional Synthetic Rule):</b> To test small-sample stability without "
            f"inventing shoppers, we additionally evaluated bootstrap resampling ({si['bootstrap_train_rows']} resampled "
            f"rows drawn strictly with replacement from the training split <i>after</i> splitting). Test observations "
            f"remain 100% real and strictly disjoint from training.",
            body,
        )
    )

    comp_rows = [["Model", "Training Mode", "Train", "Test", "CV MAE", "CV RMSE", "Test MAE", "Test RMSE", "Test R2"]]
    for row in ml["comparison"]:
        comp_rows.append(
            [
                row["model"],
                row["training_mode"],
                str(row["train_rows"]),
                str(row["test_rows"]),
                "-" if row["cv_mae"] is None else f"{row['cv_mae']:.2f}",
                "-" if row["cv_rmse"] is None else f"{row['cv_rmse']:.2f}",
                f"{row['test_mae']:.2f}",
                f"{row['test_rmse']:.2f}",
                f"{row['test_r2']:.2f}",
            ]
        )
    story.append(_styled_table(comp_rows))
    story.append(Spacer(1, 0.3 * cm))

    img_mc = _fit_image(fig_dir / "model_comparison.png", usable_w, 7.0 * cm)
    if img_mc:
        story.append(img_mc)
        story.append(Paragraph("Figure 5: Test MAE, Test RMSE (Standard vs Train-Only Bootstrap), and Actual vs Predicted wait times.", small))
        story.append(Spacer(1, 0.25 * cm))

    img_fi = _fit_image(fig_dir / "feature_importance.png", usable_w, 6.2 * cm)
    if img_fi:
        story.append(img_fi)
        story.append(Paragraph("Figure 6: Random Forest feature importances and Linear Regression standardized effects.", small))
        story.append(Spacer(1, 0.25 * cm))

    # Section 5: Staffed-Counter Operational Advice & Dashboard
    story.append(Paragraph("5. Staffed-Counter Operational Advice & Dashboard", h1))
    story.append(
        Paragraph(
            f"Using the selected <b>{best_name}</b> model, we simulate checkout wait times across 1 to "
            f"{cfg.get('max_counters_to_simulate', 6)} open counters to recommend minimum staffing needed to keep "
            f"customer wait times within a <b>{cfg.get('target_wait_minutes', 5.0):.1f}-minute</b> service target.",
            body,
        )
    )

    plan_rows = [
        [
            "Period",
            "Slot",
            "Avg Q",
            "Peak Q (P85)",
            "Obs. Ctrs",
            "Obs. Wait",
            "Rec. Typical",
            "Rec. Peak",
        ]
    ]
    for item in staffing_plan:
        plan_rows.append(
            [
                item["period"],
                item["slot"].title(),
                f"{item['avg_queue']:.1f}",
                f"{item['peak_queue_p85']:.1f}",
                f"{item['observed_avg_counters']:.1f}",
                f"{item['observed_avg_wait']:.1f}m",
                f"{item['recommended_typical_counters']} ({item['predicted_wait_typical']:.1f}m)",
                f"{item['recommended_peak_counters']} ({item['predicted_wait_peak']:.1f}m)",
            ]
        )
    if len(plan_rows) > 1:
        story.append(_styled_table(plan_rows))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("Dashboard Capabilities", h2))
    story.append(
        Paragraph(
            "The project includes an interactive web dashboard (both Streamlit <i>app.py</i> and zero-dependency "
            "local server <i>dashboard_server.py</i>) delivering all three required views: (1) Day x Slot Queue Heatmap, "
            "(2) Wait-Time Distribution &amp; percentiles, and (3) Interactive Staffed-Counter Advice allowing store "
            "managers to simulate counter staffing in real time.",
            body,
        )
    )

    # Section 6: Limitations & Next Steps
    story.append(Paragraph("6. Limitations & Future Improvements", h1))
    story.append(
        Paragraph(
            "<b>Sample Size &amp; Unobserved Factors:</b> Manual collection captures slot-level averages across "
            f"{eda['unique_days']} days. Basket size (express vs. full-cart shoppers), barcode scanner hiccups, and "
            "individual cashier speed introduce natural residual variance. Future iterations can incorporate "
            "express-lane indicators, payday/holiday flags, and rolling multi-week retraining as new store logs arrive.",
            body,
        )
    )

    doc.build(story)
    return pdf_path


if __name__ == "__main__":
    out = generate_pdf_report()
    print(f"Generated PDF report: {out}")
