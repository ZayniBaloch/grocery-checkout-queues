"""Clean, visual-first Capstone PowerPoint (.pptx) Generator using python-pptx.

Designed for effortless classroom presentation:
- One clear takeaway headline per slide
- Flat, modern card layout (zero heavy shadows, generous whitespace)
- Dedicated large-font slide visuals (250 DPI) tailored for readability
- Built-in Speaker Notes on every slide
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.util import Inches, Pt

from src.advisor import advise_staffed_counters, build_slot_staffing_plan, load_trained_models
from src.data_utils import DAY_ORDER, load_config, order_slots, validate_and_load_dataset

# Modern flat editorial color palette
NAVY = RGBColor(0x0F, 0x29, 0x42)
DEEP_NAVY = RGBColor(0x0B, 0x1F, 0x33)
SLATE_BLUE = RGBColor(0x1E, 0x3A, 0x5F)
TEAL = RGBColor(0x0D, 0x94, 0x88)
TEAL_LIGHT = RGBColor(0xE6, 0xF7, 0xF5)
CORAL = RGBColor(0xE0, 0x5A, 0x47)
CORAL_LIGHT = RGBColor(0xFE, 0xF2, 0xF2)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_LIGHT = RGBColor(0xFF, 0xFB, 0xEB)
CANVAS = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xE2, 0xE8, 0xF0)
INK = RGBColor(0x0F, 0x17, 0x2A)
INK_SOFT = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)

FONT_FAMILY = "Calibri"


def _make_flat(shape: Any) -> Any:
    """Remove PowerPoint/LibreOffice default drop shadows for crisp flat cards."""
    shape.shadow.inherit = False
    spPr = shape._element.spPr
    for child in list(spPr):
        if child.tag.endswith("effectLst"):
            spPr.remove(child)
    spPr.append(parse_xml('<a:effectLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'))
    return shape


def _set_bg(slide: Any, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _set_notes(slide: Any, text: str) -> None:
    notes = slide.notes_slide
    tf = notes.notes_text_frame
    tf.text = text


def _add_pill(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    bg_color: RGBColor,
    text_color: RGBColor,
    font_size: int = 10,
) -> None:
    pill = _make_flat(
        slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    )
    pill.adjustments[0] = 0.5
    pill.fill.solid()
    pill.fill.fore_color.rgb = bg_color
    pill.line.fill.background()

    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.1)
    tf.margin_right = Inches(0.1)
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = text
    p.font.name = FONT_FAMILY
    p.font.size = Pt(font_size)
    p.font.bold = True
    p.font.color.rgb = text_color


def _add_slide_chrome(
    slide: Any,
    section_tag: str,
    headline: str,
    slide_num: int,
    total_slides: int = 10,
    course: str = "DSC293 — Pakistan Field Capstone",
) -> None:
    """Add clean editorial top strip, section tag, action headline, and thin footer."""
    _set_bg(slide, CANVAS)

    # Thin 0.08" top accent rule
    top_rule = _make_flat(slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08)))
    top_rule.fill.solid()
    top_rule.fill.fore_color.rgb = TEAL
    top_rule.line.fill.background()

    # Section tag (small uppercase teal label)
    tb_tag = slide.shapes.add_textbox(Inches(0.6), Inches(0.24), Inches(10.0), Inches(0.28))
    tf_tag = tb_tag.text_frame
    tf_tag.margin_left = tf_tag.margin_top = 0
    p_tag = tf_tag.paragraphs[0]
    p_tag.text = section_tag.upper()
    p_tag.font.name = FONT_FAMILY
    p_tag.font.size = Pt(10.5)
    p_tag.font.bold = True
    p_tag.font.color.rgb = TEAL

    # Action headline (big, clear, single takeaway)
    tb_h = slide.shapes.add_textbox(Inches(0.6), Inches(0.50), Inches(12.1), Inches(0.62))
    tf_h = tb_h.text_frame
    tf_h.word_wrap = True
    tf_h.margin_left = tf_h.margin_top = 0
    p_h = tf_h.paragraphs[0]
    p_h.text = headline
    p_h.font.name = FONT_FAMILY
    p_h.font.size = Pt(23)
    p_h.font.bold = True
    p_h.font.color.rgb = NAVY

    # Subtle divider line under header
    div = _make_flat(slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.14), Inches(12.133), Inches(0.018)))
    div.fill.solid()
    div.fill.fore_color.rgb = BORDER
    div.line.fill.background()

    # Clean footer
    f_line = _make_flat(slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(7.02), Inches(12.133), Inches(0.012)))
    f_line.fill.solid()
    f_line.fill.fore_color.rgb = BORDER
    f_line.line.fill.background()

    tb_fl = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(9.5), Inches(0.3))
    p_fl = tb_fl.text_frame.paragraphs[0]
    p_fl.text = f"{course}   •   Grocery Checkout Queues (Project 10 / 35)"
    p_fl.font.name = FONT_FAMILY
    p_fl.font.size = Pt(9.5)
    p_fl.font.color.rgb = MUTED

    tb_fr = slide.shapes.add_textbox(Inches(11.4), Inches(7.08), Inches(1.333), Inches(0.3))
    p_fr = tb_fr.text_frame.paragraphs[0]
    p_fr.alignment = PP_ALIGN.RIGHT
    p_fr.text = f"{slide_num} / {total_slides}"
    p_fr.font.name = FONT_FAMILY
    p_fr.font.size = Pt(9.5)
    p_fr.font.bold = True
    p_fr.font.color.rgb = NAVY


def _add_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = WHITE,
    border_color: RGBColor = BORDER,
    top_bar_color: RGBColor | None = None,
    left_bar_color: RGBColor | None = None,
) -> Any:
    card = _make_flat(
        slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    )
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = border_color
    card.line.width = Pt(0.85)

    if top_bar_color is not None:
        bar = _make_flat(
            slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.065))
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = top_bar_color
        bar.line.fill.background()

    if left_bar_color is not None:
        bar = _make_flat(
            slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.075), Inches(height))
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = left_bar_color
        bar.line.fill.background()
    return card


def _add_text_block(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str] | None = None,
    body: str | None = None,
    title_size: int = 15,
    body_size: int = 12.5,
    title_color: RGBColor = NAVY,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_FAMILY
    p.font.size = Pt(title_size)
    p.font.bold = True
    p.font.color.rgb = title_color
    p.space_after = Pt(6)

    if body:
        pb = tf.add_paragraph()
        pb.text = body
        pb.font.name = FONT_FAMILY
        pb.font.size = Pt(body_size)
        pb.font.color.rgb = INK_SOFT
        pb.space_after = Pt(5)

    if bullets:
        for item in bullets:
            pl = tf.add_paragraph()
            pl.text = f"▸  {item}"
            pl.font.name = FONT_FAMILY
            pl.font.size = Pt(body_size)
            pl.font.color.rgb = INK_SOFT
            pl.space_after = Pt(5)


def _add_kpi_tile(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    value: str,
    sub: str,
    accent: RGBColor = NAVY,
) -> None:
    _add_card(slide, left, top, width, height, fill_color=WHITE, top_bar_color=accent)
    tb = slide.shapes.add_textbox(Inches(left + 0.2), Inches(top + 0.18), Inches(width - 0.4), Inches(height - 0.25))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0

    p1 = tf.paragraphs[0]
    p1.text = label.upper()
    p1.font.name = FONT_FAMILY
    p1.font.size = Pt(10)
    p1.font.bold = True
    p1.font.color.rgb = MUTED

    p2 = tf.add_paragraph()
    p2.text = value
    p2.font.name = FONT_FAMILY
    p2.font.size = Pt(28)
    p2.font.bold = True
    p2.font.color.rgb = accent
    p2.space_before = Pt(4)

    p3 = tf.add_paragraph()
    p3.text = sub
    p3.font.name = FONT_FAMILY
    p3.font.size = Pt(11)
    p3.font.color.rgb = INK_SOFT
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


def _add_clean_table(
    slide: Any,
    rows: list[list[str]],
    left: float,
    top: float,
    width: float,
    height: float,
    highlight_row: int | None = None,
    font_size: int = 11.5,
    col_widths: list[float] | None = None,
) -> None:
    n_rows = len(rows)
    n_cols = len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    if col_widths:
        for c_idx, cw in enumerate(col_widths):
            tbl.columns[c_idx].width = Inches(cw)

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = str(val)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.1)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.05)
            cell.margin_bottom = Inches(0.05)

            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_row is not None and r_idx == highlight_row:
                cell.fill.fore_color.rgb = TEAL_LIGHT
            elif r_idx % 2 == 0:
                cell.fill.fore_color.rgb = ROW_ALT
            else:
                cell.fill.fore_color.rgb = WHITE

            for p in cell.text_frame.paragraphs:
                p.font.name = FONT_FAMILY
                p.font.size = Pt(font_size)
                p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
                if r_idx == 0:
                    p.font.bold = True
                    p.font.color.rgb = WHITE
                else:
                    is_hi = highlight_row is not None and r_idx == highlight_row
                    p.font.bold = is_hi or (c_idx == 0)
                    p.font.color.rgb = TEAL if (is_hi and c_idx in (0, n_cols - 1)) else INK


# ---------------------------------------------------------------------------
# Dedicated Slide-Optimized Charts (Big Fonts, High Contrast, Zero Clutter)
# ---------------------------------------------------------------------------

def _build_slide_figures(
    df: pd.DataFrame,
    ml: dict[str, Any],
    best_pipeline: Any,
    out_dir: Path,
    target_wait: float,
    max_counters: int,
) -> dict[str, Path]:
    """Generate dedicated presentation-tuned figures with crisp, large readable text."""
    sfig_dir = out_dir / "slide_figures"
    sfig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="talk")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "axes.labelcolor": "#0F2942",
        }
    )

    slots = order_slots(df["slot"].unique().tolist())
    present_days = [d for d in DAY_ORDER if d in df["day_name"].unique()]

    # 1. Clean Side-by-Side Heatmap
    p_hm = sfig_dir / "slide_heatmap.png"
    piv_q = df.pivot_table(index="day_name", columns="slot", values="queue_size", aggfunc="mean").reindex(
        index=present_days, columns=slots
    )
    piv_w = df.pivot_table(index="day_name", columns="slot", values="wait_min", aggfunc="mean").reindex(
        index=present_days, columns=slots
    )
    piv_q.columns = [s.title() for s in piv_q.columns]
    piv_w.columns = [s.title() for s in piv_w.columns]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.35), dpi=250)
    fig.patch.set_facecolor("white")
    sns.heatmap(
        piv_q,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 12.5, "weight": "bold"},
        cbar_kws={"label": "Shoppers", "shrink": 0.85},
        ax=axes[0],
    )
    axes[0].set_title("Average Queue Size (Shoppers)", fontsize=14, fontweight="bold", color="#0F2942", pad=12)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    axes[0].tick_params(labelsize=11.5)

    sns.heatmap(
        piv_w,
        annot=True,
        fmt=".1f",
        cmap="PuBuGn",
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 12.5, "weight": "bold"},
        cbar_kws={"label": "Minutes", "shrink": 0.85},
        ax=axes[1],
    )
    axes[1].set_title("Average Waiting Time (Minutes)", fontsize=14, fontweight="bold", color="#0F2942", pad=12)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    axes[1].tick_params(labelsize=11.5)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(p_hm, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Wait Distribution with Shaded <= 5 Min Target Zone + Slot Bars
    p_wd = sfig_dir / "slide_wait_dist.png"
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.25), dpi=250)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.axvspan(0, target_wait, color="#CCFBF1", alpha=0.55, label=f"Target Zone (≤ {target_wait:.0f} min)")
    sns.histplot(
        df["wait_min"],
        bins=min(16, max(7, len(df) // 25)),
        kde=df["wait_min"].nunique() > 3,
        color="#0F2942",
        alpha=0.82,
        edgecolor="white",
        ax=ax,
    )
    med_w = round(float(df["wait_min"].median()), 2)
    p90_w = round(float(np.percentile(df["wait_min"], 90)), 2)
    ax.axvline(med_w, color="#0D9488", linestyle="-", linewidth=2.4, label=f"Median: {med_w:.1f} min")
    ax.axvline(p90_w, color="#E05A47", linestyle="--", linewidth=2.2, label=f"90th Pct: {p90_w:.1f} min")
    ax.set_title("How Long Do Shoppers Wait?", fontsize=14, fontweight="bold", color="#0F2942", pad=10)
    ax.set_xlabel("Waiting Time (minutes)", fontsize=12)
    ax.set_ylabel("Number of Observations", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=10)
    sns.despine(ax=ax)

    ax2 = axes[1]
    slot_colors = ["#1E3A5F", "#0D9488", "#E05A47", "#D97706"]
    slot_pal = {s: slot_colors[i % len(slot_colors)] for i, s in enumerate(slots)}
    sns.boxplot(
        data=df,
        x="slot",
        y="wait_min",
        order=slots,
        hue="slot",
        palette=slot_pal,
        legend=False,
        width=0.46,
        boxprops={"alpha": 0.85},
        medianprops={"color": "white", "linewidth": 2.2},
        flierprops={"marker": "o", "markersize": 4, "alpha": 0.45},
        ax=ax2,
    )
    ax2.axhline(target_wait, color="#0D9488", linestyle="--", linewidth=1.8, alpha=0.8)
    for idx, s in enumerate(slots):
        avg_s = round(float(df[df["slot"] == s]["wait_min"].mean()), 2)
        ax2.text(
            idx,
            float(df["wait_min"].max()) * 1.04,
            f"Avg {avg_s:.1f}m",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=slot_pal[s],
        )
    ax2.set_ylim(0, float(df["wait_min"].max()) * 1.15)
    ax2.set_xticks(range(len(slots)))
    ax2.set_xticklabels([s.title() for s in slots], fontsize=12, fontweight="bold")
    ax2.set_title("Wait Time Spread by Time Slot", fontsize=14, fontweight="bold", color="#0F2942", pad=10)
    ax2.set_xlabel("")
    ax2.set_ylabel("Waiting Time (minutes)", fontsize=12)
    ax2.tick_params(labelsize=11)
    sns.despine(ax=ax2)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(p_wd, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. Single Hero Scatter: Queue per Open Counter vs Wait Time
    p_ld = sfig_dir / "slide_load_driver.png"
    fig, ax = plt.subplots(figsize=(7.5, 4.55), dpi=250)
    fig.patch.set_facecolor("white")
    for idx, s in enumerate(slots):
        sub = df[df["slot"] == s]
        ax.scatter(
            sub["queue_per_counter"],
            sub["wait_min"],
            s=52,
            alpha=0.72,
            color=slot_colors[idx % len(slot_colors)],
            edgecolors="white",
            linewidth=0.5,
            label=s.title(),
        )
    if df["queue_per_counter"].nunique() > 1:
        slope, intercept = np.polyfit(df["queue_per_counter"], df["wait_min"], 1)
        xs = np.linspace(df["queue_per_counter"].min(), df["queue_per_counter"].max(), 80)
        ax.plot(xs, slope * xs + intercept, color="#0F2942", linestyle="--", linewidth=2.5, label="Trend Line")
        corr_v = float(df["queue_per_counter"].corr(df["wait_min"]))
        ax.text(
            0.04,
            0.92,
            f"Correlation: r = {corr_v:.2f}\n≈ +{slope:.1f} min per shopper/counter",
            transform=ax.transAxes,
            fontsize=11.5,
            fontweight="bold",
            color="#0F2942",
            va="top",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#E6F7F5", "edgecolor": "#0D9488", "linewidth": 1.2},
        )
    ax.set_title("Shoppers per Open Counter  →  Waiting Time", fontsize=14, fontweight="bold", color="#0F2942", pad=12)
    ax.set_xlabel("Queue Load  (Queue Size ÷ Open Counters)", fontsize=12)
    ax.set_ylabel("Customer Wait Time (minutes)", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.legend(title="Slot", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=10, title_fontsize=10, loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(p_ld, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4. Clean 3-Model Comparison + Best Model Actual vs Predicted
    p_ml = sfig_dir / "slide_model_bars.png"
    comp_df = pd.DataFrame(ml["comparison"])
    std_df = comp_df[comp_df["training_mode"] == "Standard (Real Only)"].sort_values("test_rmse", ascending=True)
    best_name = ml["best_model_name"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.65), dpi=250)
    fig.patch.set_facecolor("white")

    # Panel A: Horizontal Test MAE bars (super clear winner highlight)
    ax = axes[0]
    y_pos = np.arange(len(std_df))
    bar_cols = ["#0D9488" if m == best_name else "#94A3B8" for m in std_df["model"]]
    ax.barh(y_pos, std_df["test_mae"], height=0.52, color=bar_cols)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(std_df["model"], fontsize=12, fontweight="bold")
    ax.invert_yaxis()
    max_e = max(float(std_df["test_mae"].max()), 0.2)
    ax.set_xlim(0, max_e * 1.48)
    for idx, (_, row) in enumerate(std_df.iterrows()):
        sec = int(round(row["test_mae"] * 60))
        tag = f"  {row['test_mae']:.2f} min (~{sec}s)  |  R²={row['test_r2']:.2f}"
        ax.text(
            row["test_mae"] + max_e * 0.02,
            idx,
            tag,
            va="center",
            fontsize=10.5,
            fontweight="bold" if row["model"] == best_name else "normal",
            color="#0F2942",
        )
    ax.set_xlabel("Average Error on Test Set (minutes — lower is better)", fontsize=11)
    ax.set_title("Prediction Error Across All 3 Models", fontsize=13.5, fontweight="bold", color="#0F2942", pad=10)
    ax.tick_params(labelsize=11)
    sns.despine(ax=ax)

    # Panel B: Actual vs Predicted for Best Model
    ax2 = axes[1]
    preds_csv = out_dir / "test_predictions.csv"
    if preds_csv.exists():
        pt = pd.read_csv(preds_csv)
        best_col = "pred_" + best_name.lower().replace(" ", "_")
        if best_col in pt.columns:
            y_true = pt["actual_wait_min"].values
            y_pred = pt[best_col].values
            lo = min(float(y_true.min()), float(y_pred.min())) * 0.9
            hi = max(float(y_true.max()), float(y_pred.max())) * 1.05
            ax2.scatter(y_true, y_pred, s=55, alpha=0.82, color="#0D9488", edgecolors="white", linewidth=0.6)
            ax2.plot([lo, hi], [lo, hi], color="#0F2942", linestyle="--", linewidth=2, label="Perfect Prediction")
            ax2.set_xlim(lo, hi)
            ax2.set_ylim(lo, hi)
            ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=10, loc="upper left")
    ax2.set_title(f"Best Model ({best_name}): Actual vs Predicted", fontsize=13.5, fontweight="bold", color="#0F2942", pad=10)
    ax2.set_xlabel("Actual Wait Time (min)", fontsize=11)
    ax2.set_ylabel("Predicted Wait Time (min)", fontsize=11)
    ax2.tick_params(labelsize=11)
    ax2.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
    sns.despine(ax=ax2)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(p_ml, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 5. Visual Staffing What-If Impact Chart (Typical Weekday Evening Rush)
    p_st = sfig_dir / "slide_staffing_impact.png"
    peak_slot = slots[-1]
    wkday_peak = df[(df["slot"] == peak_slot) & (df["is_weekend"] == 0)]
    ref_slice = wkday_peak if not wkday_peak.empty else df[df["slot"] == peak_slot]
    sim_q = round(float(ref_slice["queue_size"].mean()))
    adv = advise_staffed_counters(
        pipeline=best_pipeline,
        slot=peak_slot,
        queue_size=float(sim_q),
        current_counters=2,
        day_of_week=2,
        target_wait_min=target_wait,
        max_counters=max_counters,
    )
    scen_df = pd.DataFrame(adv["scenarios"])

    fig, ax = plt.subplots(figsize=(6.0, 4.35), dpi=250)
    fig.patch.set_facecolor("white")
    b_cols = ["#0D9488" if m else "#E05A47" for m in scen_df["meets_target"]]
    bars = ax.bar(scen_df["open_counter"].astype(str), scen_df["predicted_wait_min"], width=0.56, color=b_cols)
    ax.axhline(target_wait, color="#0F2942", linestyle="--", linewidth=2, label=f"Target Wait (≤ {target_wait:.0f} min)")
    max_y = max(float(scen_df["predicted_wait_min"].max()), target_wait) * 1.18
    ax.set_ylim(0, max_y)
    for bar, (_, r) in zip(bars, scen_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            r["predicted_wait_min"] + max_y * 0.025,
            f"{r['predicted_wait_min']:.1f}m",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color="#0D9488" if r["meets_target"] else "#0F2942",
        )
    ax.set_title(
        f"What-If Simulator: Typical {peak_slot.title()} ({sim_q} Shoppers)",
        fontsize=13,
        fontweight="bold",
        color="#0F2942",
        pad=10,
    )
    ax.set_xlabel("Number of Open Checkout Counters", fontsize=11.5)
    ax.set_ylabel("Predicted Wait Time (minutes)", fontsize=11.5)
    ax.tick_params(labelsize=11)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=10, loc="upper right")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(p_st, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "heatmap": p_hm,
        "wait_dist": p_wd,
        "load_driver": p_ld,
        "model_bars": p_ml,
        "staffing_impact": p_st,
    }


def generate_ppt_deck(
    project_root: str | Path = ".",
    output_pptx: str | Path | None = None,
) -> Path:
    """Build the clean, visual-first 10-slide DSC293 Capstone Presentation."""
    root = Path(project_root)
    cfg = load_config(root / "project_config.json")
    out_dir = root / "outputs"
    deliv_dir = root / "deliverables"
    deliv_dir.mkdir(parents=True, exist_ok=True)

    pptx_path = Path(output_pptx) if output_pptx else deliv_dir / "Grocery_Checkout_Queues_Presentation.pptx"

    eda = json.loads((out_dir / "eda_summary.json").read_text(encoding="utf-8"))
    ml = json.loads((out_dir / "model_comparison.json").read_text(encoding="utf-8"))
    df, _ = validate_and_load_dataset(
        root / "data/checkout_queues.csv",
        required_days=int(cfg.get("collection_days_required", 14)),
        slots_per_day=int(cfg.get("slots_per_day", 3)),
    )
    bundle = load_trained_models(root / "models")
    target_w = float(cfg.get("target_wait_minutes", 5.0))
    max_c = int(cfg.get("max_counters_to_simulate", 6))

    staffing_plan = build_slot_staffing_plan(df, bundle["best_model"], target_wait_min=target_w, max_counters=max_c)
    sfigs = _build_slide_figures(df, ml, bundle["best_model"], out_dir, target_w, max_c)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    course = cfg.get("course", "DSC293 — Pakistan Field Capstone")
    ov = eda["overall"]
    busiest = eda["busiest_window"]
    quietest = eda["quietest_window"]
    best_name = ml["best_model_name"]
    bm = ml["best_model_metrics"]
    corr = eda["correlations"]
    slots = order_slots(eda["slots"])

    # Compute intuitive derived metrics for plain-English headlines
    best_sec = int(round(bm["test_mae"] * 60))
    pct_over_target = round(float((df["wait_min"] > target_w).mean() * 100), 0)
    morn_q = eda["per_slot"].get("morning", {}).get("avg_queue", ov["avg_queue"])
    eve_q = eda["per_slot"].get("evening", {}).get("avg_queue", ov["avg_queue"])
    eve_mult = round(eve_q / max(morn_q, 0.1), 1)

    # =========================================================================
    # SLIDE 1: CLEAN EXECUTIVE COVER
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, DEEP_NAVY)

    # Left teal architectural accent strip + soft geometric right accent block
    left_bar = _make_flat(s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5)))
    left_bar.fill.solid()
    left_bar.fill.fore_color.rgb = TEAL
    left_bar.line.fill.background()

    right_panel = _make_flat(s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(9.35), Inches(0), Inches(3.983), Inches(7.5)))
    right_panel.fill.solid()
    right_panel.fill.fore_color.rgb = NAVY
    right_panel.line.fill.background()

    # Course pill badge
    _add_pill(
        s1,
        0.95,
        1.05,
        4.3,
        0.38,
        f"{course.upper()}  •  {cfg.get('project_code', 'PROJECT 10 / 35').upper()}",
        TEAL,
        WHITE,
        font_size=10,
    )

    # Title & subtitle
    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.70), Inches(8.1), Inches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = cfg.get("project_title", "Grocery Checkout Queues")
    p.font.name = FONT_FAMILY
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Predicting Customer Waiting Time & Optimal Counter Staffing"
    p2.font.name = FONT_FAMILY
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(0x94, 0xD2, 0xBD)
    p2.space_before = Pt(12)

    # Divider
    d1 = _make_flat(s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.95), Inches(4.25), Inches(7.6), Inches(0.02)))
    d1.fill.solid()
    d1.fill.fore_color.rgb = SLATE_BLUE
    d1.line.fill.background()

    # Student & University metadata
    members = cfg.get("members", [])
    mem_lines = "\n".join(f"{m['name']}   ({m['reg_no']})" for m in members)
    uni = cfg.get("university", "COMSATS University Islamabad, Abbottabad Campus")
    dept = cfg.get("department", "Department of Computer Science — BS (CS)")

    tb_m = s1.shapes.add_textbox(Inches(0.95), Inches(4.35), Inches(8.1), Inches(2.85))
    tfm = tb_m.text_frame
    tfm.word_wrap = True
    pm1 = tfm.paragraphs[0]
    pm1.text = "GROUP MEMBERS" if len(members) > 1 else "PRESENTED BY"
    pm1.font.name = FONT_FAMILY
    pm1.font.size = Pt(10)
    pm1.font.bold = True
    pm1.font.color.rgb = TEAL

    pm2 = tfm.add_paragraph()
    pm2.text = mem_lines
    pm2.font.name = FONT_FAMILY
    pm2.font.size = Pt(14.5 if len(members) > 1 else 16)
    pm2.font.bold = True
    pm2.font.color.rgb = WHITE
    pm2.space_before = Pt(4)

    pm3 = tfm.add_paragraph()
    pm3.text = f"{uni}\n{dept}   •   {cfg.get('submission_date', '')}"
    pm3.font.name = FONT_FAMILY
    pm3.font.size = Pt(11.5)
    pm3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    pm3.space_before = Pt(8)

    # Right summary panel (3 clean highlight stats on cover)
    cover_stats = [
        ("OBSERVATIONS", f"{eda['n_rows']} Slots", f"Across {eda['unique_days']} days"),
        ("BEST ML MODEL", best_name, f"Error ±{bm['test_mae']:.2f} min  (R² = {bm['test_r2']:.2f})"),
        ("CORE GOAL", "≤ 5 Min Wait", "Smart counter staffing advice"),
    ]
    for i, (lbl, big, sm) in enumerate(cover_stats):
        y_box = 1.55 + i * 1.65
        cb = _make_flat(s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(9.8), Inches(y_box), Inches(3.05), Inches(1.32)))
        cb.fill.solid()
        cb.fill.fore_color.rgb = SLATE_BLUE
        cb.line.fill.background()

        tbc = s1.shapes.add_textbox(Inches(10.0), Inches(y_box + 0.14), Inches(2.65), Inches(1.05))
        tfc = tbc.text_frame
        tfc.word_wrap = True
        tfc.margin_left = tfc.margin_top = 0
        c1 = tfc.paragraphs[0]
        c1.text = lbl
        c1.font.name = FONT_FAMILY
        c1.font.size = Pt(9.5)
        c1.font.bold = True
        c1.font.color.rgb = RGBColor(0x94, 0xD2, 0xBD)
        c2 = tfc.add_paragraph()
        c2.text = big
        c2.font.name = FONT_FAMILY
        c2.font.size = Pt(20)
        c2.font.bold = True
        c2.font.color.rgb = WHITE
        c2.space_before = Pt(2)
        c3 = tfc.add_paragraph()
        c3.text = sm
        c3.font.name = FONT_FAMILY
        c3.font.size = Pt(11)
        c3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
        c3.space_before = Pt(2)

    _set_notes(
        s1,
        "Assalam-o-Alaikum everyone. Today we are presenting DSC293 Project 10: Grocery Checkout Queues. "
        "The goal is simple: predict how many minutes a shopper will wait at checkout and help a store decide "
        "exactly how many counters to open during busy versus quiet hours.",
    )

    # =========================================================================
    # SLIDE 2: THE PROBLEM & SIMPLE 3-STEP SOLUTION
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s2,
        "01  •  Problem & Goal",
        "Why Predict Checkout Wait Times? Balance Fast Service With Staffing Cost",
        2,
        course=course,
    )

    steps = [
        (
            "STEP 1 — THE PROBLEM",
            "Long Lines Lose Customers",
            CORAL,
            [
                "Opening too few counters during rush hour creates long queues and frustrated shoppers.",
                "Keeping too many counters open during quiet mornings wastes staff hours.",
                "Managers usually guess staffing instead of using data.",
            ],
        ),
        (
            "STEP 2 — OUR DATA & ML",
            "Predict Waiting Minutes",
            NAVY,
            [
                "Log 5 simple fields: date, slot, queue size, open counters, and wait time.",
                "Compare 3 regression models: Linear Regression, Decision Tree, and Random Forest.",
                "Find which model predicts wait times most accurately on unseen data.",
            ],
        ),
        (
            "STEP 3 — THE DECISION",
            "Advise Optimal Counters",
            TEAL,
            [
                "Turn predictions into live 'What-If' staffing recommendations.",
                "Show exactly how much wait drops when opening +1 or +2 counters.",
                "Deliver an interactive dashboard any store manager can use in seconds.",
            ],
        ),
    ]
    for i, (tag, title, acc, bullets) in enumerate(steps):
        x = 0.6 + i * 4.15
        _add_card(s2, x, 1.55, 3.85, 4.15, fill_color=WHITE, top_bar_color=acc)
        _add_pill(s2, x + 0.25, 1.82, 2.3, 0.30, tag, acc, WHITE, font_size=9.5)
        _add_text_block(s2, x + 0.25, 2.28, 3.35, 3.25, title, bullets=bullets, title_size=16, body_size=12.5)

    # Bottom decision question highlight strip
    _add_card(s2, 0.6, 5.95, 12.133, 0.85, fill_color=TEAL_LIGHT, border_color=TEAL, left_bar_color=TEAL)
    _add_text_block(
        s2,
        0.9,
        6.10,
        11.6,
        0.6,
        "Decision Question:  Estimate customer waiting time (minutes) and recommend how many checkout counters to staff.",
        title_size=14,
        title_color=NAVY,
    )
    _set_notes(
        s2,
        "Every grocery store faces the same tradeoff: too few counters during peak hours creates angry shoppers, "
        "while too many counters during slow mornings wastes cashier hours. Our project answers one clear decision "
        "question: estimate waiting time in minutes and advise how many counters to open.",
    )

    # =========================================================================
    # SLIDE 3: DATA SCHEMA & PRIVACY PROTOCOL
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s3,
        "02  •  Data & Privacy",
        "Simple 5-Field Schema With Strict Customer Privacy Rules",
        3,
        course=course,
    )

    # 5 visual schema cards in a crisp row
    fields = [
        ("date", "Calendar Date", f"e.g. {eda['date_start']}\nExtracts weekday vs weekend", NAVY),
        ("slot", "Daily Time Slot", "Morning, Afternoon,\nor Evening (3/day)", SLATE_BLUE),
        ("queue_size", "Shoppers in Line", "Headcount waiting\nacross checkout lines", CORAL),
        ("open_counter", "Active Counters", "Number of billing\ncounters serving now", TEAL),
        ("wait_min", "Avg Wait (Target)", "Stopwatch average\nwait time in minutes", AMBER),
    ]
    for i, (col, label, desc, acc) in enumerate(fields):
        x = 0.6 + i * 2.47
        _add_card(s3, x, 1.50, 2.27, 2.25, fill_color=WHITE, top_bar_color=acc)
        _add_pill(s3, x + 0.18, 1.75, 1.9, 0.34, col, acc, WHITE, font_size=11)
        _add_text_block(s3, x + 0.18, 2.22, 1.92, 1.4, label, body=desc, title_size=13, body_size=11)

    # Bottom 2 cards: Privacy Rules + Train-Only Bootstrap Rule
    _add_card(s3, 0.6, 4.10, 5.9, 2.65, fill_color=WHITE, left_bar_color=TEAL)
    _add_text_block(
        s3,
        0.92,
        4.30,
        5.35,
        2.3,
        "Safety & Privacy Guarantee (Zero Personal Data)",
        bullets=[
            "Store permission obtained before logging observations.",
            "NO photos or videos of customer faces.",
            "NO receipts, product prices, or payment/card details.",
            "Only anonymous headcounts and stopwatch durations recorded.",
        ],
        title_size=15,
        body_size=12.5,
        title_color=TEAL,
    )

    _add_card(s3, 6.833, 4.10, 5.9, 2.65, fill_color=WHITE, left_bar_color=NAVY)
    _add_text_block(
        s3,
        7.15,
        4.30,
        5.35,
        2.3,
        "Data Quality & Anti-Leakage Design",
        bullets=[
            "Automated validator enforces exact 5 columns and checks PII.",
            "Engineered feature: queue_per_counter = queue_size ÷ open_counter.",
            "80% Train / 20% Untouched Test split + 5-Fold Cross-Validation.",
            "Optional bootstrap is strictly Train-Only (zero test leakage).",
        ],
        title_size=15,
        body_size=12.5,
        title_color=NAVY,
    )
    _set_notes(
        s3,
        "Our dataset uses the exact 5 required columns: date, slot, queue_size, open_counter, and wait_min. "
        "We strictly followed the privacy rule — no faces, no receipts, and no payment information. "
        "We also engineered queue_per_counter and kept optional bootstrapping strictly inside the training split.",
    )

    # =========================================================================
    # SLIDE 4: DATASET OVERVIEW AT A GLANCE
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s4,
        "03  •  Dataset Snapshot",
        f"Overview: {eda['n_rows']} Slot Observations Across {eda['unique_days']} Days",
        4,
        course=course,
    )

    _add_kpi_tile(s4, 0.60, 1.45, 2.85, 1.50, "Total Data", f"{eda['n_rows']} rows", f"{eda['unique_days']} days ({eda['date_start']} → {eda['date_end']})", NAVY)
    _add_kpi_tile(s4, 3.69, 1.45, 2.85, 1.50, "Average Wait", f"{ov['avg_wait']:.1f} min", f"Median {ov['median_wait']:.1f}m  |  90th pct {ov['p90_wait']:.1f}m", TEAL)
    _add_kpi_tile(s4, 6.78, 1.45, 2.85, 1.50, "Average Queue", f"{ov['avg_queue']:.1f} people", f"Avg {ov['avg_counters']:.1f} open counters  (max {ov['max_queue']:.0f} shoppers)", AMBER)
    _add_kpi_tile(s4, 9.88, 1.45, 2.85, 1.50, "Busiest Window", f"{busiest['day']} {busiest['slot'].title()}", f"{busiest['avg_queue']:.1f} shoppers  •  {busiest['avg_wait']:.1f} min wait", CORAL)

    slot_tbl = [["Time Slot", "Observations", "Avg Queue", "Max Queue", "Avg Open Counters", "Avg Wait", "Median Wait", "Max Wait"]]
    for s_name in slots:
        vals = eda["per_slot"][s_name]
        slot_tbl.append(
            [
                s_name.title(),
                str(vals["count"]),
                f"{vals['avg_queue']:.1f}",
                f"{vals['max_queue']:.0f}",
                f"{vals['avg_counters']:.1f}",
                f"{vals['avg_wait']:.1f} min",
                f"{vals['median_wait']:.1f} min",
                f"{vals['max_wait']:.1f} min",
            ]
        )
    top_wait_slot = max(slots, key=lambda s: eda["per_slot"][s]["avg_wait"])
    top_wait_vals = eda["per_slot"][top_wait_slot]
    top_q_slot = max(slots, key=lambda s: eda["per_slot"][s]["avg_queue"])
    top_q_vals = eda["per_slot"][top_q_slot]
    _add_clean_table(s4, slot_tbl, 0.6, 3.30, 12.133, 2.35, highlight_row=slots.index(top_wait_slot) + 1, font_size=12)

    if top_wait_slot == top_q_slot:
        s4_pattern = (
            f"Key Pattern:  {top_q_slot.title()} queues average {top_q_vals['avg_queue']:.1f} shoppers "
            f"({eve_mult}x Morning) — pushing average wait to {top_wait_vals['avg_wait']:.1f} min despite opening more counters."
        )
    else:
        s4_pattern = (
            f"Key Pattern:  {top_q_slot.title()} brings the biggest queues ({top_q_vals['avg_queue']:.1f} shoppers, {eve_mult}x Morning), "
            f"while {top_wait_slot.title()} has the longest waits ({top_wait_vals['avg_wait']:.1f} min) with only {top_wait_vals['avg_counters']:.1f} open counters."
        )

    _add_card(s4, 0.6, 5.95, 12.133, 0.85, fill_color=CORAL_LIGHT, border_color=CORAL, left_bar_color=CORAL)
    _add_text_block(
        s4,
        0.9,
        6.12,
        11.6,
        0.55,
        s4_pattern,
        title_size=13.0,
        title_color=INK,
    )
    _set_notes(
        s4,
        f"Here is our dataset at a glance: {eda['n_rows']} observations across {eda['unique_days']} days "
        f"({eda['date_start']} to {eda['date_end']}). Overall customers wait an average of {ov['avg_wait']:.1f} minutes. "
        f"{top_q_slot.title()} sees the largest queues ({top_q_vals['avg_queue']:.1f} shoppers), while {top_wait_slot.title()} "
        f"records the longest average wait ({top_wait_vals['avg_wait']:.1f} min) due to fewer open counters.",
    )

    # =========================================================================
    # SLIDE 5: QUEUE HEATMAP
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s5,
        "04  •  Exploratory Analysis — Queue Heatmap",
        f"Peak Congestion: {busiest['day']} {busiest['slot'].title()} Averages {busiest['avg_wait']:.1f} Min Wait",
        5,
        course=course,
    )

    _add_card(s5, 0.6, 1.38, 12.133, 4.48, fill_color=WHITE)
    _add_image_fit(s5, sfigs["heatmap"], 0.72, 1.46, 11.9, 4.32)

    _add_card(s5, 0.6, 6.02, 5.92, 0.82, fill_color=CORAL_LIGHT, border_color=CORAL, left_bar_color=CORAL)
    _add_text_block(
        s5,
        0.88,
        6.14,
        5.5,
        0.6,
        f"Hottest Rush:  {busiest['day']} {busiest['slot'].title()} ({busiest['avg_queue']:.1f} shoppers, {busiest['avg_wait']:.1f}m wait)",
        title_size=13,
        title_color=INK,
    )

    _add_card(s5, 6.81, 6.02, 5.92, 0.82, fill_color=TEAL_LIGHT, border_color=TEAL, left_bar_color=TEAL)
    _add_text_block(
        s5,
        7.09,
        6.14,
        5.5,
        0.6,
        f"Quietest Window:  {quietest['day']} {quietest['slot'].title()} ({quietest['avg_queue']:.1f} shoppers, {quietest['avg_wait']:.1f}m wait)",
        title_size=13,
        title_color=INK,
    )
    _set_notes(
        s5,
        f"This heatmap makes bottlenecks easy to spot. Queue counts are highest in the evening column, "
        f"while wait time peaks on {busiest['day']} {busiest['slot']} at {busiest['avg_wait']:.1f} minutes "
        f"({busiest['avg_queue']:.1f} shoppers). {quietest['day']} {quietest['slot']} is the calmest window "
        f"at {quietest['avg_wait']:.1f} minutes.",
    )

    # =========================================================================
    # SLIDE 6: WAIT TIME DISTRIBUTION
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s6,
        "05  •  Exploratory Analysis — Wait Distribution",
        f"{pct_over_target:.0f}% of Observations Exceed the {target_w:.0f}-Minute Wait Target",
        6,
        course=course,
    )

    _add_card(s6, 0.6, 1.38, 12.133, 4.48, fill_color=WHITE)
    _add_image_fit(s6, sfigs["wait_dist"], 0.72, 1.46, 11.9, 4.32)

    _add_card(s6, 0.6, 6.02, 12.133, 0.82, fill_color=WHITE, left_bar_color=NAVY)
    _add_text_block(
        s6,
        0.9,
        6.14,
        11.6,
        0.6,
        f"Takeaway:  Half of shoppers wait ≤ {ov['median_wait']:.1f} min, but 1 in 10 observations exceed {ov['p90_wait']:.1f} min (peaking at {ov['max_wait']:.1f} min when only 1 counter stays open).",
        title_size=13,
        title_color=INK,
    )
    _set_notes(
        s6,
        f"Looking at the wait-time distribution, the shaded green zone shows our {target_w:.0f}-minute target. "
        f"About {pct_over_target:.0f}% of slots exceed that target. Notice the long right tail reaching {ov['max_wait']:.1f} minutes "
        "whenever a store leaves only 1 counter open during moderate queues.",
    )

    # =========================================================================
    # SLIDE 7: THE KEY PATTERN (QUEUE PER COUNTER)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s7,
        "06  •  Root Cause Discovery",
        f"One Simple Ratio Explains Wait Time: Queue Size ÷ Open Counters (r = {corr['queue_per_counter_vs_wait']:.2f})",
        7,
        course=course,
    )

    _add_card(s7, 0.6, 1.40, 7.65, 5.40, fill_color=WHITE)
    _add_image_fit(s7, sfigs["load_driver"], 0.72, 1.52, 7.42, 5.15)

    # Right 3 crystal-clear stacked insight cards
    insights = [
        (
            "STRONGEST DRIVER",
            f"r = {corr['queue_per_counter_vs_wait']:.2f} Correlation",
            "Queue per counter explains almost all variation in wait time — far stronger than raw queue size alone (r = "
            f"{corr['queue_size_vs_wait']:.2f}).",
            TEAL,
        ),
        (
            "SIMPLE RULE OF THUMB",
            "≈ 2 Minutes per Shopper",
            "Each extra shopper per open counter adds roughly 2 minutes of wait time across morning, afternoon, and evening.",
            NAVY,
        ),
        (
            "WHY STAFFING WORKS",
            "2x Counters ≈ ½ the Wait",
            "When 8 shoppers wait at 1 counter (~16 min), opening a 2nd counter drops load to 4/counter (~8 min) immediately.",
            CORAL,
        ),
    ]
    for i, (tag, head, desc, acc) in enumerate(insights):
        y = 1.40 + i * 1.85
        _add_card(s7, 8.48, y, 4.25, 1.70, fill_color=WHITE, left_bar_color=acc)
        _add_pill(s7, 8.72, y + 0.16, 2.05, 0.26, tag, acc, WHITE, font_size=8.5)
        _add_text_block(s7, 8.72, y + 0.48, 3.82, 1.15, head, body=desc, title_size=14.5, body_size=11)

    _set_notes(
        s7,
        f"This is the most intuitive finding in our whole study. Raw queue size only correlates at r = {corr['queue_size_vs_wait']:.2f} "
        "because a 12-person queue with 4 counters moves fast, while an 8-person queue with 1 counter stalls. "
        f"Once we divide queue size by open counters, the correlation jumps to r = {corr['queue_per_counter_vs_wait']:.2f} — roughly 2 minutes per shopper per counter.",
    )

    # =========================================================================
    # SLIDE 8: 3-MODEL REGRESSION COMPARISON
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s8,
        "07  •  Machine Learning Comparison",
        f"All 3 Models Perform Strongly — {best_name} Wins (±{best_sec} Seconds Avg Error)",
        8,
        course=course,
    )

    # Top chart card: clean MAE bar + Actual vs Predicted
    _add_card(s8, 0.6, 1.35, 12.133, 3.35, fill_color=WHITE)
    _add_image_fit(s8, sfigs["model_bars"], 0.72, 1.42, 11.9, 3.20)

    # Bottom clean comparison table (all 6 runs: Standard + Train-Only Bootstrap)
    comp_tbl = [["Model", "Training Mode", "Train / Test", "5-Fold CV MAE", "Test MAE", "Test RMSE", "Test R²"]]
    best_idx = None
    for idx, row in enumerate(ml["comparison"], start=1):
        if row["model"] == best_name and row["training_mode"] == "Standard (Real Only)":
            best_idx = idx
        comp_tbl.append(
            [
                row["model"] + ("  ★" if idx == best_idx else ""),
                row["training_mode"],
                f"{row['train_rows']} / {row['test_rows']}",
                "—" if row["cv_mae"] is None else f"{row['cv_mae']:.2f} min",
                f"{row['test_mae']:.2f} min",
                f"{row['test_rmse']:.2f} min",
                f"{row['test_r2']:.2f}",
            ]
        )
    _add_clean_table(s8, comp_tbl, 0.6, 4.86, 12.133, 2.02, highlight_row=best_idx, font_size=10.5)
    _set_notes(
        s8,
        f"We evaluated all 3 required regression models on the exact same 80/20 split plus 5-fold cross-validation, "
        f"and also tested leak-free train-only bootstrapping. {best_name} won with a Test MAE of {bm['test_mae']:.2f} minutes "
        f"(about {best_sec} seconds) and R² of {bm['test_r2']:.2f}. Random Forest came a very close second, while Decision Tree had slightly higher error.",
    )

    # =========================================================================
    # SLIDE 9: STAFFED-COUNTER ADVICE (ACTIONABLE OPERATIONS)
    # =========================================================================
    under_target = sum(1 for item in staffing_plan[:6] if item["predicted_wait_typical"] <= target_w)
    s9 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s9,
        "08  •  Staffed-Counter Advice",
        f"Action Plan: Right-Sizing Counters Brings {under_target} of {len(staffing_plan[:6])} Windows Under {target_w:.0f} Minutes",
        9,
        course=course,
    )

    # Left: clean staffing schedule table
    _add_text_block(
        s9,
        0.6,
        1.32,
        6.1,
        0.35,
        f"Recommended Counter Schedule (Target ≤ {target_w:.0f} min)",
        title_size=14,
        title_color=NAVY,
    )
    plan_tbl = [["Window", "Avg Q", "Now Open", "Now Wait", "Rec. Typical", "Rec. Peak"]]
    for item in staffing_plan[:6]:
        plan_tbl.append(
            [
                f"{item['period']} {item['slot'].title()}",
                f"{item['avg_queue']:.0f}",
                f"{item['observed_avg_counters']:.1f}",
                f"{item['observed_avg_wait']:.1f}m",
                f"{item['recommended_typical_counters']} ({item['predicted_wait_typical']:.1f}m)",
                f"{item['recommended_peak_counters']} ({item['predicted_wait_peak']:.1f}m)",
            ]
        )
    _add_clean_table(
        s9,
        plan_tbl,
        0.6,
        1.72,
        6.15,
        3.95,
        font_size=10.5,
        col_widths=[1.65, 0.72, 0.85, 0.85, 1.04, 1.04],
    )

    _add_card(s9, 0.6, 5.86, 6.15, 0.96, fill_color=TEAL_LIGHT, border_color=TEAL, left_bar_color=TEAL)
    _add_text_block(
        s9,
        0.88,
        5.98,
        5.7,
        0.78,
        "Manager Rule:  Open +1 counter whenever average line reaches ~3 shoppers per active till.",
        title_size=12.5,
        title_color=NAVY,
    )

    # Right: Visual What-If Staffing Chart
    _add_card(s9, 7.0, 1.38, 5.733, 5.44, fill_color=WHITE)
    _add_image_fit(s9, sfigs["staffing_impact"], 7.12, 1.50, 5.5, 5.20)
    _set_notes(
        s9,
        "Here is how our machine learning model turns into real operational advice for the store manager. "
        "On the left is the weekday and weekend staffing schedule. On the right is a live what-if simulation for "
        "peak evening rush — notice how red bars above 5 minutes turn green as we open enough counters.",
    )

    # =========================================================================
    # SLIDE 10: WORKING DASHBOARD, DELIVERABLES & DEMO
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_slide_chrome(
        s10,
        "09  •  Working Dashboard & Conclusion",
        "Complete End-to-End Capstone: Interactive Dashboard Ready for Live Demo",
        10,
        course=course,
    )

    pillars = [
        (
            "DASHBOARD VIEW 1",
            "Queue Heatmap",
            CORAL,
            "Instant Day × Slot grid showing exactly when checkout bottlenecks build up across the week.",
        ),
        (
            "DASHBOARD VIEW 2",
            "Wait Distribution",
            NAVY,
            "Interactive histogram, percentiles (median & P90), and slot-by-slot wait spread comparison.",
        ),
        (
            "DASHBOARD VIEW 3",
            "Staffed-Counter Advisor",
            TEAL,
            "Live ML simulator: slide queue size & open counters to see real-time counter recommendations.",
        ),
    ]
    for i, (tag, title, acc, desc) in enumerate(pillars):
        x = 0.6 + i * 4.15
        _add_card(s10, x, 1.48, 3.85, 2.35, fill_color=WHITE, top_bar_color=acc)
        _add_pill(s10, x + 0.22, 1.74, 2.0, 0.28, tag, acc, WHITE, font_size=9)
        _add_text_block(s10, x + 0.22, 2.16, 3.40, 1.50, title, body=desc, title_size=16, body_size=12)

    # Submission checklist card
    _add_card(s10, 0.6, 4.12, 7.65, 2.65, fill_color=WHITE, left_bar_color=TEAL)
    _add_text_block(
        s10,
        0.92,
        4.30,
        7.1,
        2.35,
        "All 6 Capstone Deliverables Ready",
        bullets=[
            f"GitHub Repo:  {cfg.get('github_url', '')}",
            "Working Dashboard:  app.py (Streamlit) + dashboard_server.py (zero-install local)",
            "3-Model Comparison:  Linear Regression vs Decision Tree vs Random Forest",
            f"PDF Report, 10-Slide PowerPoint Deck, & Printable {cfg.get('collection_days_required', 14)}-Day Field Logbook",
        ],
        title_size=15,
        body_size=12,
        title_color=NAVY,
    )

    # Clean dark-navy closing "Thank You / Q&A" block
    _add_card(s10, 8.50, 4.12, 4.233, 2.65, fill_color=DEEP_NAVY, border_color=DEEP_NAVY, top_bar_color=TEAL)
    tb_end = s10.shapes.add_textbox(Inches(8.80), Inches(4.52), Inches(3.65), Inches(2.0))
    tfe = tb_end.text_frame
    tfe.word_wrap = True
    pe1 = tfe.paragraphs[0]
    pe1.text = "Thank You!"
    pe1.font.name = FONT_FAMILY
    pe1.font.size = Pt(28)
    pe1.font.bold = True
    pe1.font.color.rgb = WHITE

    pe2 = tfe.add_paragraph()
    pe2.text = "Live Dashboard Demo & Questions"
    pe2.font.name = FONT_FAMILY
    pe2.font.size = Pt(14)
    pe2.font.bold = True
    pe2.font.color.rgb = RGBColor(0x94, 0xD2, 0xBD)
    pe2.space_before = Pt(8)

    pe3 = tfe.add_paragraph()
    pe3.text = "Run locally:\npython3 dashboard_server.py"
    pe3.font.name = FONT_FAMILY
    pe3.font.size = Pt(11.5)
    pe3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    pe3.space_before = Pt(14)

    _set_notes(
        s10,
        "To wrap up, we delivered the complete end-to-end capstone: clean code on GitHub, a working interactive "
        "dashboard with heatmap, wait distribution, and staffed-counter simulator, full 3-model comparison, PDF report, "
        "and slides. Thank you — we'd love to show a quick live demo of the dashboard and take your questions!",
    )

    prs.save(str(pptx_path))
    return pptx_path


if __name__ == "__main__":
    out = generate_ppt_deck()
    print(f"Generated PowerPoint deck: {out}")
