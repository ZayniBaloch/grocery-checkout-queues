"""Data loading, schema validation, privacy checks, and feature engineering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["date", "slot", "queue_size", "open_counter", "wait_min"]
FORBIDDEN_PRIVACY_KEYWORDS = (
    "face",
    "photo",
    "image",
    "receipt",
    "invoice",
    "payment",
    "card",
    "cash",
    "cnic",
    "phone",
    "mobile",
    "customer_name",
    "shopper_name",
    "email",
)
PREFERRED_SLOT_ORDER = ["morning", "afternoon", "evening"]
DAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_config(config_path: str | Path = "project_config.json") -> dict[str, Any]:
    """Load project configuration JSON."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def order_slots(slots: list[str]) -> list[str]:
    """Return slots in logical time-of-day order when standard names are used."""
    unique = list(dict.fromkeys(slots))
    ordered = [s for s in PREFERRED_SLOT_ORDER if s in unique]
    remaining = sorted(s for s in unique if s not in ordered)
    return ordered + remaining


def validate_and_load_dataset(
    csv_path: str | Path,
    required_days: int = 14,
    slots_per_day: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load and validate the grocery checkout queues CSV.

    Raises ValueError on fatal schema, emptiness, or privacy violations.
    Returns (enriched_dataframe, validation_report).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place your collected CSV there with "
            f"columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    raw_df = pd.read_csv(path)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    # Privacy check: disallow PII / receipt / payment columns
    flagged_privacy = [
        col
        for col in raw_df.columns
        if any(kw in col.lower() for kw in FORBIDDEN_PRIVACY_KEYWORDS)
    ]
    if flagged_privacy:
        raise ValueError(
            "Privacy rule violation (Do not record faces, receipts, or payment "
            f"information). Remove disallowed columns: {flagged_privacy}"
        )

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected exact fields: {REQUIRED_COLUMNS}"
        )

    if len(raw_df) == 0:
        raise ValueError(
            f"Dataset '{path}' has headers only (0 rows). Add your real collected "
            f"observations ({required_days} days x {slots_per_day} slots/day = "
            f"{required_days * slots_per_day} rows) and re-run."
        )

    df = raw_df[REQUIRED_COLUMNS].copy()
    warnings: list[str] = []

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    if bad_dates > 0:
        raise ValueError(
            f"Found {bad_dates} invalid/missing date value(s). Use YYYY-MM-DD format."
        )

    # Normalize slots
    df["slot"] = df["slot"].astype(str).str.strip().str.lower()
    if (df["slot"] == "").any() or df["slot"].isin(["nan", "none"]).any():
        raise ValueError("Found blank or missing values in 'slot'.")

    # Numeric conversions
    for col in ("queue_size", "open_counter", "wait_min"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"Found non-numeric or missing values in '{col}'.")

    if (df["queue_size"] < 0).any():
        raise ValueError("'queue_size' cannot be negative.")
    if (df["open_counter"] <= 0).any():
        raise ValueError("'open_counter' must be >= 1 for every observation.")
    if (df["wait_min"] < 0).any():
        raise ValueError("'wait_min' cannot be negative.")

    # Duplicate date+slot check
    dup_mask = df.duplicated(subset=["date", "slot"], keep=False)
    dup_count = int(dup_mask.sum())
    if dup_count > 0:
        warnings.append(
            f"Found {dup_count} rows sharing the same (date, slot). "
            "Confirm whether multiple observations per slot were intentional."
        )

    # Coverage check against configured day requirement (e.g. 14 days x 3 slots = 42 rows)
    unique_days = int(df["date"].dt.date.nunique())
    unique_slots = order_slots(df["slot"].unique().tolist())
    expected_rows = required_days * slots_per_day

    if unique_days < required_days:
        warnings.append(
            f"Collected {unique_days} unique day(s), below the teacher's "
            f"{required_days}-day requirement ({len(df)}/{expected_rows} rows)."
        )
    if len(unique_slots) != slots_per_day:
        warnings.append(
            f"Found {len(unique_slots)} distinct slot label(s) {unique_slots}; "
            f"expected {slots_per_day} slots/day."
        )

    # Sort chronologically and engineer standard features
    slot_rank = {s: idx for idx, s in enumerate(unique_slots)}
    df["_slot_rank"] = df["slot"].map(slot_rank)
    df = df.sort_values(["date", "_slot_rank"]).drop(columns=["_slot_rank"]).reset_index(drop=True)

    df = add_derived_features(df)

    report = {
        "source_path": str(path),
        "n_rows": int(len(df)),
        "unique_days": unique_days,
        "required_days": required_days,
        "expected_rows": expected_rows,
        "meets_day_requirement": unique_days >= required_days,
        "date_start": df["date"].min().strftime("%Y-%m-%d"),
        "date_end": df["date"].max().strftime("%Y-%m-%d"),
        "slots": unique_slots,
        "privacy_check_passed": True,
        "warnings": warnings,
    }
    return df, report


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive ML & EDA features strictly from the 5 required fields."""
    out = df.copy()
    out["date_str"] = out["date"].dt.strftime("%Y-%m-%d")
    out["day_of_week"] = out["date"].dt.dayofweek.astype(int)  # 0=Mon .. 6=Sun
    out["day_name"] = out["date"].dt.day_name().str[:3]
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["queue_per_counter"] = (out["queue_size"] / out["open_counter"]).astype(float)
    return out


def build_inference_frame(
    slot: str,
    queue_size: float,
    open_counter: int,
    day_of_week: int,
) -> pd.DataFrame:
    """Create a single-row feature DataFrame matching the trained ML pipeline."""
    open_c = max(int(open_counter), 1)
    q_size = max(float(queue_size), 0.0)
    dow = int(day_of_week) % 7
    return pd.DataFrame(
        [
            {
                "slot": str(slot).strip().lower(),
                "queue_size": q_size,
                "open_counter": open_c,
                "queue_per_counter": q_size / open_c,
                "day_of_week": dow,
                "is_weekend": int(dow in (5, 6)),
            }
        ]
    )


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core descriptive metrics for EDA, dashboards, PDF, and PPT."""
    slots = order_slots(df["slot"].unique().tolist())

    per_slot = {}
    for s in slots:
        sub = df[df["slot"] == s]
        per_slot[s] = {
            "count": int(len(sub)),
            "avg_queue": round(float(sub["queue_size"].mean()), 2),
            "max_queue": round(float(sub["queue_size"].max()), 2),
            "avg_counters": round(float(sub["open_counter"].mean()), 2),
            "avg_wait": round(float(sub["wait_min"].mean()), 2),
            "median_wait": round(float(sub["wait_min"].median()), 2),
            "max_wait": round(float(sub["wait_min"].max()), 2),
        }

    # Day x Slot averages for peak identification
    day_slot = (
        df.groupby(["day_name", "slot"], as_index=False)
        .agg(
            avg_queue=("queue_size", "mean"),
            avg_wait=("wait_min", "mean"),
            avg_counters=("open_counter", "mean"),
        )
    )
    busiest_row = day_slot.sort_values("avg_wait", ascending=False).iloc[0]
    quietest_row = day_slot.sort_values("avg_wait", ascending=True).iloc[0]

    # Correlations with wait_min
    corr_queue = float(df["queue_size"].corr(df["wait_min"])) if df["queue_size"].nunique() > 1 else 0.0
    corr_counters = float(df["open_counter"].corr(df["wait_min"])) if df["open_counter"].nunique() > 1 else 0.0
    corr_qpc = float(df["queue_per_counter"].corr(df["wait_min"])) if df["queue_per_counter"].nunique() > 1 else 0.0

    return {
        "n_rows": int(len(df)),
        "unique_days": int(df["date"].dt.date.nunique()),
        "date_start": df["date"].min().strftime("%Y-%m-%d"),
        "date_end": df["date"].max().strftime("%Y-%m-%d"),
        "slots": slots,
        "overall": {
            "avg_queue": round(float(df["queue_size"].mean()), 2),
            "max_queue": round(float(df["queue_size"].max()), 2),
            "avg_counters": round(float(df["open_counter"].mean()), 2),
            "min_counters": int(df["open_counter"].min()),
            "max_counters": int(df["open_counter"].max()),
            "avg_wait": round(float(df["wait_min"].mean()), 2),
            "median_wait": round(float(df["wait_min"].median()), 2),
            "std_wait": round(float(df["wait_min"].std(ddof=1)) if len(df) > 1 else 0.0, 2),
            "min_wait": round(float(df["wait_min"].min()), 2),
            "max_wait": round(float(df["wait_min"].max()), 2),
            "p90_wait": round(float(np.percentile(df["wait_min"], 90)), 2),
        },
        "per_slot": per_slot,
        "busiest_window": {
            "day": str(busiest_row["day_name"]),
            "slot": str(busiest_row["slot"]),
            "avg_queue": round(float(busiest_row["avg_queue"]), 2),
            "avg_wait": round(float(busiest_row["avg_wait"]), 2),
        },
        "quietest_window": {
            "day": str(quietest_row["day_name"]),
            "slot": str(quietest_row["slot"]),
            "avg_queue": round(float(quietest_row["avg_queue"]), 2),
            "avg_wait": round(float(quietest_row["avg_wait"]), 2),
        },
        "correlations": {
            "queue_size_vs_wait": round(corr_queue, 3),
            "open_counter_vs_wait": round(corr_counters, 3),
            "queue_per_counter_vs_wait": round(corr_qpc, 3),
        },
    }
