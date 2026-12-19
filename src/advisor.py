"""Staffed-counter decision engine powered by the trained wait-time regression models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_utils import DAY_ORDER, build_inference_frame, order_slots


def load_trained_models(model_dir: str | Path = "models") -> dict[str, Any]:
    """Load saved best model, all models bundle, and metadata."""
    m_dir = Path(model_dir)
    all_path = m_dir / "all_models.joblib"
    best_path = m_dir / "best_model.joblib"
    meta_path = m_dir / "metadata.json"

    if not all_path.exists() or not best_path.exists():
        raise FileNotFoundError(
            "Trained models not found. Run 'python3 run_all.py' after populating data/checkout_queues.csv."
        )

    bundle = joblib.load(all_path)
    best_model = joblib.load(best_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    return {
        "best_model": best_model,
        "best_model_name": bundle.get("best_model_name", metadata.get("best_model_name", "Random Forest")),
        "standard": bundle.get("standard", {}),
        "train_only_bootstrap": bundle.get("train_only_bootstrap", {}),
        "metadata": metadata,
    }


def predict_wait_time(
    pipeline: Any,
    slot: str,
    queue_size: float,
    open_counter: int,
    day_of_week: int = 0,
) -> float:
    """Predict customer waiting time (minutes) for a single checkout scenario."""
    if queue_size <= 0:
        return 0.0
    frame = build_inference_frame(
        slot=slot,
        queue_size=queue_size,
        open_counter=open_counter,
        day_of_week=day_of_week,
    )
    pred = float(pipeline.predict(frame)[0])
    return round(max(0.0, pred), 2)


def advise_staffed_counters(
    pipeline: Any,
    slot: str,
    queue_size: float,
    current_counters: int,
    day_of_week: int = 0,
    target_wait_min: float = 5.0,
    max_counters: int = 6,
) -> dict[str, Any]:
    """
    Simulate 1..max_counters open checkout counters and recommend optimal staffing.
    """
    current_c = max(1, int(current_counters))
    max_c = max(int(max_counters), current_c)
    target = max(0.5, float(target_wait_min))

    scenarios: list[dict[str, Any]] = []
    for c in range(1, max_c + 1):
        pred_w = predict_wait_time(
            pipeline=pipeline,
            slot=slot,
            queue_size=queue_size,
            open_counter=c,
            day_of_week=day_of_week,
        )
        scenarios.append(
            {
                "open_counter": c,
                "predicted_wait_min": pred_w,
                "meets_target": pred_w <= target,
            }
        )

    current_wait = next(s["predicted_wait_min"] for s in scenarios if s["open_counter"] == current_c)

    # Pick minimum counter count that satisfies the target wait threshold
    meeting = [s for s in scenarios if s["meets_target"]]
    if meeting:
        best_scenario = meeting[0]
    else:
        # None meet the target: pick lowest wait time, breaking ties with fewest counters
        # Also avoid adding counters for negligible (<0.25 min) gain
        min_wait = min(s["predicted_wait_min"] for s in scenarios)
        near_best = [s for s in scenarios if s["predicted_wait_min"] <= min_wait + 0.25]
        best_scenario = near_best[0]

    rec_c = best_scenario["open_counter"]
    rec_wait = best_scenario["predicted_wait_min"]
    delta_wait = round(current_wait - rec_wait, 2)

    if rec_c > current_c:
        action = "OPEN_MORE"
        extra = rec_c - current_c
        advice_text = (
            f"Open +{extra} counter(s) (from {current_c} to {rec_c}). "
            f"Estimated wait drops from {current_wait:.1f} min to {rec_wait:.1f} min "
            f"(saves ~{max(0.0, delta_wait):.1f} min)."
        )
    elif rec_c < current_c and rec_wait <= target:
        action = "CAN_REDUCE"
        spare = current_c - rec_c
        advice_text = (
            f"Staffing looks comfortable: {rec_c} counter(s) already keep wait near "
            f"{rec_wait:.1f} min (<= {target:.1f} min target). Up to {spare} cashier(s) "
            "can rotate to restocking or break."
        )
    else:
        action = "OPTIMAL"
        if current_wait <= target:
            advice_text = (
                f"Current staffing ({current_c} counter(s)) is optimal: estimated wait "
                f"is {current_wait:.1f} min (within your {target:.1f} min target)."
            )
        else:
            advice_text = (
                f"Keep {current_c} counter(s) active (~{current_wait:.1f} min wait). "
                "Additional counters show limited further reduction based on observed data."
            )

    return {
        "slot": str(slot).strip().lower(),
        "day_of_week": int(day_of_week) % 7,
        "day_name": DAY_ORDER[int(day_of_week) % 7],
        "queue_size": float(queue_size),
        "current_counters": current_c,
        "current_predicted_wait": current_wait,
        "target_wait_min": target,
        "recommended_counters": rec_c,
        "recommended_predicted_wait": rec_wait,
        "minutes_saved": max(0.0, delta_wait),
        "action": action,
        "advice_text": advice_text,
        "scenarios": scenarios,
    }


def build_slot_staffing_plan(
    df: pd.DataFrame,
    pipeline: Any,
    target_wait_min: float = 5.0,
    max_counters: int = 6,
) -> list[dict[str, Any]]:
    """Build an operational staffing table per slot across Weekday vs Weekend."""
    slots = order_slots(df["slot"].unique().tolist())
    plan: list[dict[str, Any]] = []

    for period_label, is_wknd, rep_dow in [("Weekday", 0, 2), ("Weekend", 1, 6)]:
        sub_period = df[df["is_weekend"] == is_wknd]
        if sub_period.empty:
            continue
        for slot in slots:
            sub = sub_period[sub_period["slot"] == slot]
            if sub.empty:
                continue
            typical_q = round(float(sub["queue_size"].mean()), 1)
            peak_q = round(float(np.percentile(sub["queue_size"], 85)), 1)
            typical_c = max(1, int(round(float(sub["open_counter"].mean()))))

            rec_typical = advise_staffed_counters(
                pipeline=pipeline,
                slot=slot,
                queue_size=typical_q,
                current_counters=typical_c,
                day_of_week=rep_dow,
                target_wait_min=target_wait_min,
                max_counters=max_counters,
            )
            rec_peak = advise_staffed_counters(
                pipeline=pipeline,
                slot=slot,
                queue_size=peak_q,
                current_counters=typical_c,
                day_of_week=rep_dow,
                target_wait_min=target_wait_min,
                max_counters=max_counters,
            )
            plan.append(
                {
                    "period": period_label,
                    "slot": slot,
                    "avg_queue": typical_q,
                    "peak_queue_p85": peak_q,
                    "observed_avg_counters": round(float(sub["open_counter"].mean()), 1),
                    "observed_avg_wait": round(float(sub["wait_min"].mean()), 1),
                    "recommended_typical_counters": rec_typical["recommended_counters"],
                    "predicted_wait_typical": rec_typical["recommended_predicted_wait"],
                    "recommended_peak_counters": rec_peak["recommended_counters"],
                    "predicted_wait_peak": rec_peak["recommended_predicted_wait"],
                    "advice_summary": rec_peak["advice_text"],
                }
            )
    return plan
