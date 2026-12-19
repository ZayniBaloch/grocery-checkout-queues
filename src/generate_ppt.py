"""Automated Capstone PowerPoint (.pptx) Presentation Generator using python-pptx."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.advisor import build_slot_staffing_plan, load_trained_models
from src.data_utils import load_config, validate_and_load_dataset

NAVY = RGBColor(0x1B, 0x49, 0x65)
DARK_NAVY = RGBColor(0x12, 0x32, 0x46)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
CORAL = RGBColor(0xE7, 0x6F, 0x51)
SLATE_BG = RGBColor(0xF4, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK_TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_ROW = RGBColor(0xEC, 0xF2, 0xF7)
BEST_ROW = RGBColor(0xE6, 0xF7, 0xF3)


def _set_bg(slide: Any, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide: Any, title: str, subtitle: str = "") -> None:
    _set_bg(slide, SLATE_BG)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(12.2), Inches(0.84))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        p2.text = subtitle
        p2.font.name = "Calibri"
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)


def _add_footer(slide: Any, slide_num: int, course: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(12.2), Inches(0.32))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = f"{course}  |  Project 10 / 35 — Grocery Checkout Queues"
    p.font.name = "Calibri"
    p.font.size = Pt(10)
    p.font.color.rgb = MUTED

    box_r = slide.shapes.add_textbox(Inches(11.6), Inches(7.05), Inches(1.2), Inches(0.32))
    p_r = box_r.text_frame.paragraphs[0]
    p_r.alignment = PP_ALIGN.RIGHT
    p_r.text = f"{slide_num} / 10"
    p_r.font.name = "Calibri"
    p_r.font.size = Pt(10)
    p_r.font.bold = True
    p_r.font.color.rgb = NAVY


def _add_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    lines: list[str],
    accent: RGBColor = TEAL,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    card.line.width = Pt(1)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.18), Inches(width - 0.44), Inches(height - 0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = heading
    p.font.name = "Calibri"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p.space_after = Pt(6)

    for line in lines:
        pl = tf.add_paragraph()
        pl.text = f"• {line}"
        pl.font.name = "Calibri"
        pl.font.size = Pt(12.5)
        pl.font.color.rgb = DARK_TEXT
        pl.space_after = Pt(4)


def _add_kpi_box(
    slide: Any,
    left: float,
    top: float,
    width: float,
    label: str,
    value: str,
    sub: str,
    accent: RGBColor = NAVY,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(1.45))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.06))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.14), Inches(width - 0.36), Inches(1.2))
    tf = tb.text_frame
    tf.word_wrap = True

    p1 = tf.paragraphs[0]
    p1.text = label.upper()
    p1.font.name = "Calibri"
    p1.font.size = Pt(10)
    p1.font.bold = True
    p1.font.color.rgb = MUTED

    p2 = tf.add_paragraph()
    p2.text = value
    p2.font.name = "Calibri"
    p2.font.size = Pt(24)
    p2.font.bold = True
    p2.font.color.rgb = accent
    p2.space_before = Pt(4)

    p3 = tf.add_paragraph()
    p3.text = sub
    p3.font.name = "Calibri"
    p3.font.size = Pt(11)
    p3.font.color.rgb = TEAL
    p3.space_before = Pt(3)


def _add_image_fit(slide: Any, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    if not img_path.exists():
        return
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_table(
    slide: Any,
    rows: list[list[str]],
    left: float,
    top: float,
    width: float,
    height: float,
    highlight_row: int | None = None,
    font_size: int = 11,
) -> None:
    n_rows = len(rows)
    n_cols = len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = str(val)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_row is not None and r_idx == highlight_row:
                cell.fill.fore_color.rgb = BEST_ROW
            elif r_idx % 2 == 0:
                cell.fill.fore_color.rgb = LIGHT_ROW
            else:
                cell.fill.fore_color.rgb = WHITE

            for p in cell.text_frame.paragraphs:
                p.font.name = "Calibri"
                p.font.size = Pt(font_size)
                if r_idx == 0:
                    p.font.bold = True
                    p.font.color.rgb = WHITE
                else:
                    p.font.bold = highlight_row is not None and r_idx == highlight_row
                    p.font.color.rgb = DARK_TEXT


def generate_ppt_deck(
    project_root: str | Path = ".",
    output_pptx: str | Path | None = None,
) -> Path:
    """Build the 10-slide DSC293 Capstone PowerPoint deck."""
    root = Path(project_root)
    cfg = load_config(root / "project_config.json")
    out_dir = root / "outputs"
    fig_dir = out_dir / "figures"
    deliv_dir = root / "deliverables"
    deliv_dir.mkdir(parents=True, exist_ok=True)

    pptx_path = Path(output_pptx) if output_pptx else deliv_dir / "Grocery_Checkout_Queues_Presentation.pptx"

    eda = json.loads((out_dir / "eda_summary.json").read_text(encoding="utf-8"))
    ml = json.loads((out_dir / "model_comparison.json").read_text(encoding="utf-8"))
    df, _ = validate_and_load_dataset(
        root / "data/checkout_queues.csv",
        required_days=int(cfg.get("collection_days_required", 18)),
        slots_per_day=int(cfg.get("slots_per_day", 3)),
    )
    bundle = load_trained_models(root / "models")
    staffing_plan = build_slot_staffing_plan(
        df,
        bundle["best_model"],
        target_wait_min=float(cfg.get("target_wait_minutes", 5.0)),
        max_counters=int(cfg.get("max_counters_to_simulate", 6)),
    )

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    course = cfg.get("course", "DSC293 — Pakistan Field Capstone")
    ov = eda["overall"]
    busiest = eda["busiest_window"]
    quietest = eda["quietest_window"]
    best_name = ml["best_model_name"]
    bm = ml["best_model_metrics"]

    # ---------------- SLIDE 1: TITLE ----------------
    s1 = prs.slides.add_slide(blank_layout)
    _set_bg(s1, DARK_NAVY)

    accent_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.32), Inches(7.5))
    accent_band.fill.solid()
    accent_band.fill.fore_color.rgb = TEAL
    accent_band.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.2), Inches(11.4), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = f"{course.upper()}  |  {cfg.get('project_code', 'PROJECT 10 / 35').upper()}"
    p.font.name = "Calibri"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = TEAL

    p2 = tf.add_paragraph()
    p2.text = cfg.get("project_title", "Grocery Checkout Queues")
    p2.font.name = "Calibri"
    p2.font.size = Pt(44)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_before = Pt(12)

    p3 = tf.add_paragraph()
    p3.text = f"Decision Question: {cfg.get('decision_question', 'Estimate customer waiting time.')}"
    p3.font.name = "Calibri"
    p3.font.size = Pt(20)
    p3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    p3.space_before = Pt(10)

    members_text = "   |   ".join(f"{m['name']} ({m['reg_no']})" for m in cfg.get("members", []))
    p4 = tf.add_paragraph()
    p4.text = f"\nGroup: {cfg.get('group_name', '')}\nMembers: {members_text}"
    p4.font.name = "Calibri"
    p4.font.size = Pt(15)
    p4.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    p4.space_before = Pt(28)

    p5 = tf.add_paragraph()
    p5.text = f"Store: {cfg.get('store_name', '')}   |   Period: {eda['date_start']} to {eda['date_end']} ({eda['unique_days']} days)"
    p5.font.name = "Calibri"
    p5.font.size = Pt(14)
    p5.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    p5.space_before = Pt(10)

    # ---------------- SLIDE 2: PROBLEM & PLAN ----------------
    s2 = prs.slides.add_slide(blank_layout)
    _add_header(s2, "Problem Statement & 4-Week Execution Plan", "Why predicting grocery checkout wait time helps local retail stores")
    _add_card(
        s2,
        0.55,
        1.35,
        5.9,
        5.4,
        "Decision Question & Business Value",
        [
            "Core question: Estimate customer waiting time (minutes) given queue length, open counters, day, and time slot.",
            "Long checkout queues frustrate shoppers and cause abandoned baskets during evening and weekend peaks.",
            "Overstaffing idle counters during quiet morning slots wastes cashier hours.",
            "Goal: Turn real 18-day field measurements into an interpretable ML wait predictor + staffed-counter advisor.",
        ],
        accent=NAVY,
    )
    _add_card(
        s2,
        6.8,
        1.35,
        5.95,
        5.4,
        "4-Week Capstone Roadmap (18-Day Data)",
        [
            "Week 1: Obtain store manager permission & teacher approval; start daily 3-slot handwritten logs.",
            "Week 2: Continue consistent Morning / Afternoon / Evening stopwatch observations.",
            "Week 3: Complete Day 18 (54+ rows), digitize CSV, run EDA, and compare 3 regression models.",
            "Week 4: Build working dashboard (heatmap, distribution, counter advice), push GitHub, finalize PDF & PPT.",
        ],
        accent=TEAL,
    )
    _add_footer(s2, 2, course)

    # ---------------- SLIDE 3: DATA COLLECTION & PRIVACY ----------------
    s3 = prs.slides.add_slide(blank_layout)
    _add_header(s3, "Field Collection Protocol & Privacy Compliance", "Manual store observation design following DSC293 safety rules")
    _add_card(
        s3,
        0.55,
        1.35,
        5.9,
        5.4,
        "Manual Collection & Exact Schema",
        [
            f"Target scope: {cfg.get('collection_days_required', 18)} days x {cfg.get('slots_per_day', 3)} daily slots ({', '.join(eda['slots'])}).",
            "Required 5 fields: date, slot, queue_size, open_counter, wait_min.",
            "wait_min is averaged from stopwatch timings of multiple shoppers per slot.",
            "Derived ML features: queue_per_counter, day_of_week, is_weekend (strictly from the 5 fields).",
            "Raw handwritten field log sheets preserved as primary collection proof.",
        ],
        accent=TEAL,
    )
    _add_card(
        s3,
        6.8,
        1.35,
        5.95,
        5.4,
        "Safety, Privacy & Synthetic Data Policy",
        [
            "Store manager permission obtained before any observation began.",
            "ZERO customer faces photographed or filmed.",
            "ZERO receipts, product prices, or payment/card details recorded.",
            "No invented or fabricated shoppers — every test row is a genuine field observation.",
            "Optional bootstrapping restricted strictly to the training split after train/test split.",
        ],
        accent=CORAL,
    )
    _add_footer(s3, 3, course)

    # ---------------- SLIDE 4: DATASET OVERVIEW ----------------
    s4 = prs.slides.add_slide(blank_layout)
    _add_header(s4, "Collected Dataset Overview", f"Observed period: {eda['date_start']} to {eda['date_end']}")
    _add_kpi_box(s4, 0.55, 1.32, 2.85, "Days Collected", f"{eda['unique_days']} days", f"{eda['n_rows']} slot rows", NAVY)
    _add_kpi_box(s4, 3.65, 1.32, 2.85, "Average Wait", f"{ov['avg_wait']:.1f} min", f"Median {ov['median_wait']:.1f}m | P90 {ov['p90_wait']:.1f}m", TEAL)
    _add_kpi_box(s4, 6.75, 1.32, 2.85, "Average Queue", f"{ov['avg_queue']:.1f}", f"Max observed: {ov['max_queue']:.0f} shoppers", CORAL)
    _add_kpi_box(s4, 9.85, 1.32, 2.9, "Busiest Window", f"{busiest['day']} {busiest['slot'].title()}", f"{busiest['avg_wait']:.1f} min avg wait", NAVY)

    slot_tbl = [["Slot", "Observations", "Avg Queue", "Max Queue", "Avg Open Counters", "Avg Wait (min)", "Median Wait", "Max Wait"]]
    for s_name, vals in eda["per_slot"].items():
        slot_tbl.append(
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
    _add_table(s4, slot_tbl, 0.55, 3.15, 12.2, 3.3, font_size=12)
    _add_footer(s4, 4, course)

    # ---------------- SLIDE 5: QUEUE HEATMAP ----------------
    s5 = prs.slides.add_slide(blank_layout)
    _add_header(s5, "EDA — Queue Congestion Heatmap", "Identifying peak rush days and time slots")
    _add_image_fit(s5, fig_dir / "queue_heatmap.png", 0.5, 1.25, 12.3, 4.7)
    _add_card(
        s5,
        0.55,
        6.02,
        12.2,
        0.92,
        f"Peak vs Quietest Window: Peak = {busiest['day']} {busiest['slot'].title()} ({busiest['avg_queue']:.1f} shoppers, {busiest['avg_wait']:.1f} min)  |  Quietest = {quietest['day']} {quietest['slot'].title()} ({quietest['avg_wait']:.1f} min)",
        [],
        accent=CORAL,
    )
    _add_footer(s5, 5, course)

    # ---------------- SLIDE 6: WAIT DISTRIBUTION ----------------
    s6 = prs.slides.add_slide(blank_layout)
    _add_header(s6, "EDA — Customer Waiting Time Distribution", "Spread, skewness, and slot-level variability")
    _add_image_fit(s6, fig_dir / "wait_distribution.png", 0.5, 1.25, 12.3, 4.75)
    _add_card(
        s6,
        0.55,
        6.05,
        12.2,
        0.88,
        f"Wait Range: {ov['min_wait']:.1f} min (min)  |  {ov['median_wait']:.1f} min (median)  |  {ov['p90_wait']:.1f} min (90th pct)  |  {ov['max_wait']:.1f} min (max)",
        [],
        accent=TEAL,
    )
    _add_footer(s6, 6, course)

    # ---------------- SLIDE 7: QUEUE LOAD & TREND ----------------
    s7 = prs.slides.add_slide(blank_layout)
    _add_header(s7, f"EDA — Queue Drivers & {eda['unique_days']}-Day Trend", "How queue length and open counters govern wait duration")
    _add_image_fit(s7, fig_dir / "queue_vs_wait.png", 0.45, 1.25, 6.2, 4.7)
    _add_image_fit(s7, fig_dir / "daily_trend.png", 6.7, 1.25, 6.2, 4.7)
    corr = eda["correlations"]
    _add_card(
        s7,
        0.55,
        6.05,
        12.2,
        0.88,
        f"Correlations with wait_min: queue_per_counter r = {corr['queue_per_counter_vs_wait']:.2f}  |  queue_size r = {corr['queue_size_vs_wait']:.2f}  |  open_counter r = {corr['open_counter_vs_wait']:.2f}",
        [],
        accent=NAVY,
    )
    _add_footer(s7, 7, course)

    # ---------------- SLIDE 8: ML COMPARISON TABLE ----------------
    s8 = prs.slides.add_slide(blank_layout)
    _add_header(s8, "3-Model Regression Comparison", "Linear Regression vs Decision Tree vs Random Forest (Standard & Train-Only Bootstrap)")
    comp_tbl = [["Model", "Training Mode", "Train", "Test", "CV MAE", "CV RMSE", "Test MAE", "Test RMSE", "Test R2"]]
    best_idx = None
    for idx, row in enumerate(ml["comparison"], start=1):
        if row["model"] == best_name and row["training_mode"] == "Standard (Real Only)":
            best_idx = idx
        comp_tbl.append(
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
    _add_table(s8, comp_tbl, 0.55, 1.35, 12.2, 3.85, highlight_row=best_idx, font_size=11)
    _add_card(
        s8,
        0.55,
        5.38,
        12.2,
        1.5,
        f"Selected Model: {best_name} (Test MAE = {bm['test_mae']:.2f} min, RMSE = {bm['test_rmse']:.2f} min, R2 = {bm['test_r2']:.2f})",
        [
            "Train-only bootstrap resamples ONLY the training split after splitting — zero test leakage and zero fabricated shoppers.",
        ],
        accent=TEAL,
    )
    _add_footer(s8, 8, course)

    # ---------------- SLIDE 9: MODEL PLOTS & FEATURE IMPORTANCE ----------------
    s9 = prs.slides.add_slide(blank_layout)
    _add_header(s9, "Model Diagnostics & Feature Importance", "Actual vs Predicted accuracy and top drivers of wait time")
    _add_image_fit(s9, fig_dir / "model_comparison.png", 0.45, 1.22, 12.4, 2.85)
    _add_image_fit(s9, fig_dir / "feature_importance.png", 0.45, 4.15, 12.4, 2.8)
    _add_footer(s9, 9, course)

    # ---------------- SLIDE 10: STAFFING ADVICE & DEMO ----------------
    s10 = prs.slides.add_slide(blank_layout)
    _add_header(s10, "Staffed-Counter Advice & Live Dashboard", f"Target Service Level: <= {cfg.get('target_wait_minutes', 5.0):.1f} minutes")

    plan_tbl = [["Period", "Slot", "Avg Queue", "Peak Q (P85)", "Obs. Open", "Obs. Wait", "Rec. Typical", "Rec. Peak"]]
    for item in staffing_plan[:6]:
        plan_tbl.append(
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
    if len(plan_tbl) > 1:
        _add_table(s10, plan_tbl, 0.55, 1.32, 12.2, 3.65, font_size=11)

    _add_card(
        s10,
        0.55,
        5.15,
        12.2,
        1.75,
        "Live Interactive Dashboard & Submission Deliverables",
        [
            "Dashboard includes Queue Heatmap, Wait Distribution, and interactive Staffed-Counter Simulator (app.py & dashboard_server.py).",
            f"GitHub Repository: {cfg.get('github_url', '')}  |  All 6 deliverables complete (GitHub, Dashboard, Comparison, PDF, PPT, Handwritten Logs).",
        ],
        accent=TEAL,
    )
    _add_footer(s10, 10, course)

    prs.save(str(pptx_path))
    return pptx_path


if __name__ == "__main__":
    out = generate_ppt_deck()
    print(f"Generated PowerPoint deck: {out}")
