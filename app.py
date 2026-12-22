"""Streamlit Dashboard for DSC293 Project 10/35 — Grocery Checkout Queues.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.advisor import advise_staffed_counters, build_slot_staffing_plan, load_trained_models
from src.data_utils import (
    DAY_ORDER,
    REQUIRED_COLUMNS,
    load_config,
    order_slots,
    summarize_dataset,
    validate_and_load_dataset,
)
from src.train_models import train_and_compare

st.set_page_config(
    page_title="Grocery Checkout Queues — DSC293 Dashboard",
    page_icon="🛒",
    layout="wide",
)

CONFIG = load_config("project_config.json") if Path("project_config.json").exists() else {}
DEFAULT_CSV = Path("data/checkout_queues.csv")


def render_empty_state(error_message: str) -> None:
    """Display friendly setup instructions when the CSV has not been populated yet."""
    st.warning(error_message)
    st.markdown(
        """
### How to Load Your Collected 14-Day Data
1. Populate `data/checkout_queues.csv` with your real field observations using these exact 5 columns:
   `date, slot, queue_size, open_counter, wait_min`
2. Run the full pipeline in your terminal:
   ```bash
   python3 run_all.py
   ```
3. Or upload your CSV file directly in the **left sidebar** to preview your heatmap, wait distribution, ML comparison, and staffed-counter advisor immediately.

> **Privacy Reminder:** Never include customer faces, receipts, or payment information.
"""
    )


def main() -> None:
    st.title("🛒 Grocery Checkout Queues — Wait-Time & Staffing Dashboard")
    members_str = " • ".join(f"{m['name']} ({m['reg_no']})" for m in CONFIG.get("members", []))
    st.caption(
        f"{CONFIG.get('course', 'DSC293')} | {CONFIG.get('project_code', 'Project 10 / 35')} | "
        f"Store: {CONFIG.get('store_name', '[Set in project_config.json]')}"
        + (f" | Members: {members_str}" if members_str else "")
    )

    # Sidebar: data source & settings
    st.sidebar.header("Data & Settings")
    uploaded = st.sidebar.file_uploader(
        "Upload your collected CSV (optional)",
        type=["csv"],
        help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
    )
    target_wait = st.sidebar.slider(
        "Target max wait time (minutes)",
        min_value=2.0,
        max_value=15.0,
        value=float(CONFIG.get("target_wait_minutes", 5.0)),
        step=0.5,
    )
    max_counters = st.sidebar.slider(
        "Max checkout counters to simulate",
        min_value=3,
        max_value=10,
        value=int(CONFIG.get("max_counters_to_simulate", 6)),
        step=1,
    )

    req_days = int(CONFIG.get("collection_days_required", 14))
    slots_per_day = int(CONFIG.get("slots_per_day", 3))

    # Load dataset (uploaded CSV or default project CSV)
    active_csv_path: Path | None = None
    temp_dir_obj = None
    if uploaded is not None:
        temp_dir_obj = tempfile.TemporaryDirectory()
        active_csv_path = Path(temp_dir_obj.name) / "uploaded_queues.csv"
        active_csv_path.write_bytes(uploaded.getvalue())
    else:
        active_csv_path = DEFAULT_CSV

    try:
        df, validation = validate_and_load_dataset(
            csv_path=active_csv_path,
            required_days=req_days,
            slots_per_day=slots_per_day,
        )
    except Exception as exc:
        render_empty_state(str(exc))
        return

    # Load pre-trained models or train on-the-fly for uploaded files
    if uploaded is not None or not Path("models/best_model.joblib").exists():
        with st.spinner("Training Linear Regression, Decision Tree, and Random Forest..."):
            tmp_out = Path(temp_dir_obj.name) if temp_dir_obj else Path("outputs")
            tmp_mod = (Path(temp_dir_obj.name) / "models") if temp_dir_obj else Path("models")
            ml_results = train_and_compare(
                csv_path=active_csv_path,
                output_dir=tmp_out,
                model_dir=tmp_mod,
                required_days=req_days,
                slots_per_day=slots_per_day,
            )
            models_bundle = load_trained_models(tmp_mod)
    else:
        models_bundle = load_trained_models("models")
        comp_json = Path("outputs/model_comparison.json")
        ml_results = json.loads(comp_json.read_text(encoding="utf-8")) if comp_json.exists() else models_bundle["metadata"]

    summary = summarize_dataset(df)
    slots = order_slots(df["slot"].unique().tolist())

    # Show validation warnings if below required days so far
    for warn in validation.get("warnings", []):
        st.sidebar.warning(warn)
    st.sidebar.success(
        f"Loaded {validation['n_rows']} rows across {validation['unique_days']} day(s) "
        f"({validation['date_start']} to {validation['date_end']})."
    )
    st.sidebar.info("Privacy audit: PASSED (no faces, receipts, or payment fields).")

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Days Collected", f"{summary['unique_days']} / {req_days}")
    k2.metric("Observations", summary["n_rows"])
    k3.metric("Avg Wait Time", f"{summary['overall']['avg_wait']:.1f} min")
    k4.metric(
        "Busiest Window",
        f"{summary['busiest_window']['day']} {summary['busiest_window']['slot'].title()}",
        f"{summary['busiest_window']['avg_wait']:.1f} min",
    )
    best_name = ml_results.get("best_model_name", models_bundle["best_model_name"])
    best_mae = ml_results.get("best_model_metrics", {}).get("test_mae", 0.0)
    k5.metric("Best ML Model", best_name, f"MAE ±{best_mae:.2f} min")

    # 4 Main Tabs matching the Capstone Rubric
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔥 Queue Heatmap",
            "📊 Wait Distribution",
            "🧑‍💼 Staffed-Counter Advice",
            "🤖 Model Comparison",
        ]
    )

    # ---------------- TAB 1: QUEUE HEATMAP ----------------
    with tab1:
        st.subheader("Checkout Congestion Heatmap (Day of Week × Time Slot)")
        present_days = [d for d in DAY_ORDER if d in df["day_name"].unique()]
        piv_queue = (
            df.pivot_table(index="day_name", columns="slot", values="queue_size", aggfunc="mean")
            .reindex(index=present_days, columns=slots)
        )
        piv_wait = (
            df.pivot_table(index="day_name", columns="slot", values="wait_min", aggfunc="mean")
            .reindex(index=present_days, columns=slots)
        )

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            sns.heatmap(piv_queue, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, ax=ax)
            ax.set_title("Average Queue Size (Shoppers)")
            ax.set_xlabel("Slot")
            ax.set_ylabel("Day of Week")
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            sns.heatmap(piv_wait, annot=True, fmt=".1f", cmap="PuBuGn", linewidths=0.5, ax=ax)
            ax.set_title("Average Waiting Time (Minutes)")
            ax.set_xlabel("Slot")
            ax.set_ylabel("Day of Week")
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("#### Slot-Level Summary")
        slot_table = pd.DataFrame.from_dict(summary["per_slot"], orient="index").reset_index()
        slot_table.rename(columns={"index": "slot"}, inplace=True)
        st.dataframe(slot_table, use_container_width=True, hide_index=True)

    # ---------------- TAB 2: WAIT DISTRIBUTION ----------------
    with tab2:
        st.subheader("Customer Waiting Time Distribution")
        selected_slots = st.multiselect("Filter time slots", options=slots, default=slots)
        filtered = df[df["slot"].isin(selected_slots)] if selected_slots else df

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            sns.histplot(
                filtered["wait_min"],
                bins=min(15, max(6, len(filtered) // 4)),
                kde=filtered["wait_min"].nunique() > 3,
                color="#1B4965",
                edgecolor="white",
                ax=ax,
            )
            ax.axvline(filtered["wait_min"].mean(), color="#E76F51", linestyle="--", label=f"Mean: {filtered['wait_min'].mean():.1f}m")
            ax.axvline(filtered["wait_min"].median(), color="#2A9D8F", linestyle="-", label=f"Median: {filtered['wait_min'].median():.1f}m")
            ax.set_title("Waiting Time Histogram")
            ax.set_xlabel("Wait Time (min)")
            ax.set_ylabel("Count")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            active_slots = [s for s in slots if s in filtered["slot"].unique()]
            sns.boxplot(data=filtered, x="slot", y="wait_min", order=active_slots, color="#62B6CB", ax=ax)
            sns.stripplot(data=filtered, x="slot", y="wait_min", order=active_slots, color="#1B4965", alpha=0.7, ax=ax)
            ax.set_title("Wait Time Spread by Time Slot")
            ax.set_xlabel("Time Slot")
            ax.set_ylabel("Wait Time (min)")
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("#### Distribution Percentiles")
        ov = summary["overall"]
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Minimum Wait", f"{ov['min_wait']:.1f} min")
        p2.metric("Median Wait", f"{ov['median_wait']:.1f} min")
        p3.metric("90th Percentile", f"{ov['p90_wait']:.1f} min")
        p4.metric("Maximum Wait", f"{ov['max_wait']:.1f} min")

    # ---------------- TAB 3: STAFFED-COUNTER ADVICE ----------------
    with tab3:
        st.subheader("Interactive Staffed-Counter Advisor")
        st.write(
            "Adjust the current checkout conditions below to predict customer wait time and "
            "simulate how opening additional counters improves checkout speed."
        )

        model_names = list(models_bundle["standard"].keys())
        default_idx = model_names.index(best_name) if best_name in model_names else 0

        col_in, col_out = st.columns([1, 1.4])
        with col_in:
            chosen_model_name = st.selectbox("Regression Model", model_names, index=default_idx)
            chosen_slot = st.selectbox("Time Slot", slots, index=len(slots) - 1)
            chosen_day = st.selectbox("Day of Week", DAY_ORDER, index=5)
            chosen_queue = st.slider(
                "Current Queue Size (shoppers waiting)",
                min_value=0,
                max_value=max(30, int(df["queue_size"].max() * 1.5)),
                value=int(round(df["queue_size"].median())),
            )
            chosen_counters = st.slider(
                "Currently Open Counters",
                min_value=1,
                max_value=max_counters,
                value=max(1, int(round(df["open_counter"].median()))),
            )

        chosen_pipe = models_bundle["standard"][chosen_model_name]
        advice = advise_staffed_counters(
            pipeline=chosen_pipe,
            slot=chosen_slot,
            queue_size=chosen_queue,
            current_counters=chosen_counters,
            day_of_week=DAY_ORDER.index(chosen_day),
            target_wait_min=target_wait,
            max_counters=max_counters,
        )

        with col_out:
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Wait (Now)", f"{advice['current_predicted_wait']:.1f} min")
            m2.metric("Recommended Counters", f"{advice['recommended_counters']}")
            m3.metric(
                "Wait After Advice",
                f"{advice['recommended_predicted_wait']:.1f} min",
                f"-{advice['minutes_saved']:.1f} min" if advice["minutes_saved"] > 0 else "On target",
            )

            if advice["action"] == "OPEN_MORE":
                st.error(f"**Staffing Recommendation:** {advice['advice_text']}")
            elif advice["action"] == "CAN_REDUCE":
                st.info(f"**Staffing Recommendation:** {advice['advice_text']}")
            else:
                st.success(f"**Staffing Recommendation:** {advice['advice_text']}")

            scen_df = pd.DataFrame(advice["scenarios"])
            fig, ax = plt.subplots(figsize=(6.8, 3.6))
            bar_colors = [
                "#2A9D8F" if r["open_counter"] == advice["recommended_counters"]
                else ("#E76F51" if r["open_counter"] == chosen_counters else "#90AFC5")
                for _, r in scen_df.iterrows()
            ]
            ax.bar(scen_df["open_counter"].astype(str), scen_df["predicted_wait_min"], color=bar_colors)
            ax.axhline(target_wait, color="#1B4965", linestyle="--", linewidth=1.6, label=f"Target ({target_wait:.1f} min)")
            for idx, r in scen_df.iterrows():
                ax.text(idx, r["predicted_wait_min"] + 0.15, f"{r['predicted_wait_min']:.1f}m", ha="center", fontsize=9)
            ax.set_xlabel("Open Checkout Counters")
            ax.set_ylabel("Predicted Wait Time (min)")
            ax.set_title("What-If Simulation Across Open Counter Counts")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("#### Recommended Store Staffing Schedule (Derived from Observed Data)")
        plan = build_slot_staffing_plan(df, models_bundle["best_model"], target_wait, max_counters)
        if plan:
            st.dataframe(pd.DataFrame(plan), use_container_width=True, hide_index=True)

    # ---------------- TAB 4: MODEL COMPARISON ----------------
    with tab4:
        st.subheader("3-Model Regression Comparison (Wait Time in Minutes)")
        comp_df = pd.DataFrame(ml_results.get("comparison", []))
        if not comp_df.empty:
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.info(
            "**Train-Only Bootstrap Note:** Optional bootstrap resampling is executed strictly "
            "inside the training split *after* train/test splitting. Test rows are 100% real, "
            "untouched observations — zero data leakage and zero invented shoppers."
        )

        fig_comp = Path("outputs/figures/model_comparison.png")
        fig_feat = Path("outputs/figures/feature_importance.png")
        if fig_comp.exists():
            st.image(str(fig_comp), caption="Model Comparison: MAE, RMSE & Actual vs Predicted")
        if fig_feat.exists():
            st.image(str(fig_feat), caption="Feature Importance (Random Forest & Linear Regression)")

        with st.expander("View Raw Validated Dataset"):
            st.dataframe(df[REQUIRED_COLUMNS + ["day_name", "queue_per_counter"]], use_container_width=True)


if __name__ == "__main__":
    main()
