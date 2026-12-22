"""Generate a printable Field Logbook & Store Manager Permission Slip (PDF)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.data_utils import load_config

NAVY = colors.HexColor("#1B4965")
TEAL = colors.HexColor("#2A9D8F")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#94A3B8")
DARK_TEXT = colors.HexColor("#1E293B")


def _dataset_date_bounds(csv_path: Path) -> tuple[str, str]:
    """Return (start_date, end_date) from the dataset CSV if populated, else blank lines."""
    blank = "_____________________________________"
    if not csv_path.exists():
        return blank, blank
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        dates = sorted(row["date"].strip() for row in csv.DictReader(f) if row.get("date", "").strip())
    return (dates[0], dates[-1]) if dates else (blank, blank)


def generate_printable_logbook(
    project_root: str | Path = ".",
    output_pdf: str | Path | None = None,
) -> Path:
    """Create a printable PDF logbook for genuine field notes matching project_config.json."""
    root = Path(project_root)
    cfg = load_config(root / "project_config.json")
    deliv_dir = root / "deliverables"
    deliv_dir.mkdir(parents=True, exist_ok=True)

    n_days = int(cfg.get("collection_days_required", 14))
    pdf_path = Path(output_pdf) if output_pdf else deliv_dir / f"Printable_{n_days}Day_Field_Logbook.pdf"
    slots = cfg.get("slots", ["morning", "afternoon", "evening"])
    slot_windows = cfg.get("slot_windows", {})

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=landscape(A4),
        leftMargin=1.2 * cm,
        rightMargin=1.2 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
        title=f"DSC293 — {n_days}-Day Printable Field Logbook",
    )
    usable_w = landscape(A4)[0] - 2.4 * cm

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleLog",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.white,
    )
    h2 = ParagraphStyle(
        "H2Log",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=NAVY,
        spaceBefore=8,
        spaceAfter=4,
    )
    body = ParagraphStyle(
        "BodyLog",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=DARK_TEXT,
    )

    story: list[Any] = []

    # ---------------- PAGE 1: STORE PERMISSION & PRIVACY COVER SHEET ----------------
    banner = Table(
        [
            [
                Paragraph(
                    f"{cfg.get('course', 'DSC293 — Pakistan Field Capstone')} | {cfg.get('project_code', 'Project 10 / 35')}<br/>"
                    f"<b>Grocery Checkout Queues — Store Permission Slip &amp; {n_days}-Day Handwritten Field Logbook</b>",
                    title_style,
                )
            ]
        ],
        colWidths=[usable_w],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("1. Student Group & Store Permission Details", h2))
    blank = "_____________________________________"
    members = cfg.get("members", [])

    def _member_text(idx: int) -> str:
        if idx < len(members):
            return f"{members[idx]['name']} ({members[idx]['reg_no']})"
        return blank

    start_date, end_date = _dataset_date_bounds(root / "data/checkout_queues.csv")
    info_table = Table(
        [
            ["Group Name:", cfg.get("group_name") or blank, "Store Name & Branch:", cfg.get("store_name") or blank],
            ["Member 1 (Reg #):", _member_text(0), "Campus / City:", "Abbottabad"],
            ["Member 2 (Reg #):", _member_text(1), "Start Date (Day 1):", start_date],
            ["Member 3 (Reg #):", _member_text(2), f"End Date (Day {n_days}):", end_date],
        ],
        colWidths=[3.6 * cm, 9.6 * cm, 3.8 * cm, usable_w - 17.0 * cm],
    )
    info_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
            ]
        )
    )
    story.append(info_table)
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("2. Strict Privacy & Ethics Guarantee (Read to Store Manager)", h2))
    story.append(
        Paragraph(
            "• We are university students conducting an academic queue-waiting-time study for <b>DSC293</b>.<br/>"
            "• We do <b>NOT</b> request any store POS records, sales figures, inventory data, or private business info.<br/>"
            "• We will <b>NEVER</b> photograph or record customer faces, itemized receipts, product prices, or cash/card payment information.<br/>"
            "• During each ~10-minute slot, one student stands quietly out of customers' way and records only: "
            "<b>queue headcount (queue_size)</b>, <b>active billing counters (open_counter)</b>, and <b>stopwatch wait durations (wait_min)</b>.",
            body,
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    slot_desc = "   |   ".join(f"{s.title()}: {slot_windows.get(s, '__________')}" for s in slots)
    story.append(Paragraph(f"<b>Agreed Daily Observation Slots:</b>  {slot_desc}", body))
    story.append(Spacer(1, 0.4 * cm))

    sign_tbl = Table(
        [
            ["Manager Approval (Day 1)", f"Completion Confirmation (Day {n_days} — Optional)"],
            [
                "Manager Name: ______________________________\n\nSignature / Shop Stamp: ______________________\n\nDate: ___________________",
                "Manager Name: ______________________________\n\nSignature / Shop Stamp: ______________________\n\nDate: ___________________",
            ],
        ],
        colWidths=[usable_w / 2, usable_w / 2],
    )
    sign_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.7, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(sign_tbl)
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            "<b>How to fill each row:</b> Time 3 to 5 shoppers with a phone stopwatch from joining the back of the billing queue "
            "until they start/finish checkout (write individual times S1-S5 in minutes, then write their average in <i>wait_min</i>). "
            "Snap a photo of each completed day's page into your group WhatsApp chat right after logging.",
            body,
        )
    )

    # ---------------- LOG TABLES (3 DAYS / PAGE) ----------------
    days_per_page = 3
    headers = [
        "Day",
        "Date\n(YYYY-MM-DD)",
        "Slot",
        "Clock Time\n(e.g. 7:05-7:18)",
        "queue_size\n(headcount)",
        "open_counter\n(active tills)",
        "Raw Stopwatch Timings (min)\nS1   |   S2   |   S3   |   S4   |   S5",
        "wait_min\n(Avg)",
        "Observer\nInitials",
        "Real-World Margin Notes\n(rush / rain / shift change)",
    ]
    col_widths = [
        1.1 * cm,
        2.6 * cm,
        2.0 * cm,
        2.7 * cm,
        2.1 * cm,
        2.2 * cm,
        5.9 * cm,
        1.9 * cm,
        1.6 * cm,
        usable_w - 22.1 * cm,
    ]

    for start_day in range(1, n_days + 1, days_per_page):
        story.append(PageBreak())
        end_day = min(n_days, start_day + days_per_page - 1)
        story.append(
            Paragraph(
                f"<b>DSC293 Grocery Checkout Queues — Raw Handwritten Field Log (Days {start_day} to {end_day} of {n_days})</b>",
                h2,
            )
        )

        rows: list[list[str]] = [headers]
        for day_num in range(start_day, end_day + 1):
            for s_idx, slot in enumerate(slots):
                rows.append(
                    [
                        f"D{day_num}" if s_idx == 0 else "",
                        "" if s_idx > 0 else "202__-__-__",
                        slot.title(),
                        "",
                        "",
                        "",
                        "     |       |       |       |",
                        "",
                        "",
                        "",
                    ]
                )

        row_heights = [1.15 * cm] + [1.55 * cm] * (len(rows) - 1)
        tbl = Table(rows, colWidths=col_widths, rowHeights=row_heights, repeatRows=1)

        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 8.5),
            ("ALIGN", (0, 0), (8, -1), "CENTER"),
            ("ALIGN", (9, 0), (9, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.55, BORDER),
            ("TEXTCOLOR", (6, 1), (6, -1), colors.HexColor("#94A3B8")),
            ("TEXTCOLOR", (1, 1), (1, -1), colors.HexColor("#94A3B8")),
        ]

        # Subtle shading on alternating days + heavier day separator lines
        n_slots = len(slots)
        for day_offset in range(end_day - start_day + 1):
            r_start = 1 + day_offset * n_slots
            r_end = r_start + n_slots - 1
            if day_offset % 2 == 1:
                style_cmds.append(("BACKGROUND", (0, r_start), (-1, r_end), LIGHT_BG))
            style_cmds.append(("LINEABOVE", (0, r_start), (-1, r_start), 1.3, NAVY))

        tbl.setStyle(TableStyle(style_cmds))
        story.append(tbl)

    doc.build(story)
    return pdf_path


if __name__ == "__main__":
    out = generate_printable_logbook()
    print(f"Generated printable field logbook: {out}")
