"""Exploratory Data Analysis (EDA) and chart generation for Grocery Checkout Queues."""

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

from src.data_utils import DAY_ORDER, order_slots, summarize_dataset, validate_and_load_dataset

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = ["#1B4965", "#2A9D8F", "#E76F51", "#F4A261", "#6D597A"]


def plot_queue_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    """Save Day-of-Week x Slot heatmaps for average queue size and average wait time."""
    slots = order_slots(df["slot"].unique().tolist())
    present_days = [d for d in DAY_ORDER if d in df["day_name"].unique()]

    piv_queue = (
        df.pivot_table(index="day_name", columns="slot", values="queue_size", aggfunc="mean")
        .reindex(index=present_days, columns=slots)
    )
    piv_wait = (
        df.pivot_table(index="day_name", columns="slot", values="wait_min", aggfunc="mean")
        .reindex(index=present_days, columns=slots)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

    sns.heatmap(
        piv_queue,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.6,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Avg Shoppers in Queue"},
        ax=axes[0],
    )
    axes[0].set_title("Average Queue Size (Day x Slot)", fontsize=12, fontweight="bold", pad=10)
    axes[0].set_xlabel("Time Slot")
    axes[0].set_ylabel("Day of Week")

    sns.heatmap(
        piv_wait,
        annot=True,
        fmt=".1f",
        cmap="PuBuGn",
        linewidths=0.6,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Avg Wait Time (min)"},
        ax=axes[1],
    )
    axes[1].set_title("Average Checkout Wait Time (min)", fontsize=12, fontweight="bold", pad=10)
    axes[1].set_xlabel("Time Slot")
    axes[1].set_ylabel("")

    fig.suptitle("Checkout Congestion Heatmap", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_wait_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Save overall wait-time histogram/KDE and per-slot boxplot distribution."""
    slots = order_slots(df["slot"].unique().tolist())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)

    # Panel 1: Overall histogram + KDE
    mean_w = df["wait_min"].mean()
    median_w = df["wait_min"].median()
    use_kde = df["wait_min"].nunique() > 3

    sns.histplot(
        df["wait_min"],
        bins=min(15, max(6, len(df) // 4)),
        kde=use_kde,
        color="#1B4965",
        alpha=0.75,
        edgecolor="white",
        ax=axes[0],
    )
    axes[0].axvline(mean_w, color="#E76F51", linestyle="--", linewidth=2, label=f"Mean: {mean_w:.1f} min")
    axes[0].axvline(median_w, color="#2A9D8F", linestyle="-", linewidth=2, label=f"Median: {median_w:.1f} min")
    axes[0].set_title("Overall Waiting Time Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Waiting Time (minutes)")
    axes[0].set_ylabel("Observation Count")
    axes[0].legend(frameon=True)

    # Panel 2: Per-slot boxplot + raw points
    slot_palette = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(slots)}
    sns.boxplot(
        data=df,
        x="slot",
        y="wait_min",
        order=slots,
        hue="slot",
        palette=slot_palette,
        legend=False,
        width=0.5,
        boxprops={"alpha": 0.7},
        ax=axes[1],
    )
    sns.stripplot(
        data=df,
        x="slot",
        y="wait_min",
        order=slots,
        color="#222222",
        size=4.5,
        alpha=0.65,
        jitter=0.14,
        ax=axes[1],
    )
    axes[1].set_title("Waiting Time by Daily Time Slot", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Time Slot")
    axes[1].set_ylabel("Waiting Time (minutes)")

    fig.suptitle("Customer Checkout Waiting Time Distribution", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_queue_vs_wait(df: pd.DataFrame, output_path: Path) -> None:
    """Save scatter plots of queue size and queue-per-counter vs waiting time."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)

    counters = sorted(df["open_counter"].unique())
    counter_palette = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(counters)}

    sns.scatterplot(
        data=df,
        x="queue_size",
        y="wait_min",
        hue="open_counter",
        palette=counter_palette,
        s=70,
        alpha=0.85,
        ax=axes[0],
    )
    if df["queue_size"].nunique() > 1:
        z = np.polyfit(df["queue_size"], df["wait_min"], 1)
        xs = np.linspace(df["queue_size"].min(), df["queue_size"].max(), 50)
        axes[0].plot(xs, np.polyval(z, xs), color="#333333", linestyle="--", linewidth=1.6, label="Linear trend")
    axes[0].set_title("Queue Size vs Waiting Time", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Queue Size (shoppers)")
    axes[0].set_ylabel("Waiting Time (minutes)")
    axes[0].legend(title="Open Counters", frameon=True)

    sns.scatterplot(
        data=df,
        x="queue_per_counter",
        y="wait_min",
        hue="slot",
        hue_order=order_slots(df["slot"].unique().tolist()),
        palette=PALETTE[: df["slot"].nunique()],
        s=70,
        alpha=0.85,
        ax=axes[1],
    )
    if df["queue_per_counter"].nunique() > 1:
        z2 = np.polyfit(df["queue_per_counter"], df["wait_min"], 1)
        xs2 = np.linspace(df["queue_per_counter"].min(), df["queue_per_counter"].max(), 50)
        axes[1].plot(xs2, np.polyval(z2, xs2), color="#333333", linestyle="--", linewidth=1.6)
    axes[1].set_title("Queue Load per Counter vs Waiting Time", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Queue Size / Open Counter")
    axes[1].set_ylabel("Waiting Time (minutes)")
    axes[1].legend(title="Slot", frameon=True)

    fig.suptitle("How Queue Length & Counter Staffing Drive Wait Time", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_daily_trend(df: pd.DataFrame, output_path: Path) -> None:
    """Save chronological daily trend of wait time by slot (7-day rolling smooth for >35 days)."""
    slots = order_slots(df["slot"].unique().tolist())
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=200)
    use_rolling = df["date"].dt.date.nunique() > 35

    for idx, slot in enumerate(slots):
        sub = df[df["slot"] == slot].groupby("date", as_index=False)["wait_min"].mean().sort_values("date")
        color = PALETTE[idx % len(PALETTE)]
        if use_rolling:
            ax.plot(sub["date"], sub["wait_min"], linewidth=0.9, alpha=0.28, color=color)
            rolled = sub["wait_min"].rolling(7, min_periods=1).mean()
            ax.plot(sub["date"], rolled, linewidth=2.2, color=color, label=f"{slot.title()} (7-day avg)")
        else:
            ax.plot(
                sub["date"],
                sub["wait_min"],
                marker="o",
                linewidth=2,
                markersize=5,
                color=color,
                label=slot.title(),
            )

    title_suffix = " (with 7-Day Rolling Average)" if use_rolling else ""
    ax.set_title(f"Daily Checkout Waiting Time Across Collection Period{title_suffix}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Average Waiting Time (minutes)")
    ax.legend(title="Slot", frameon=True)
    fig.autofmt_xdate(rotation=35)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    csv_path: str | Path = "data/checkout_queues.csv",
    output_dir: str | Path = "outputs",
    required_days: int = 14,
    slots_per_day: int = 3,
) -> dict[str, Any]:
    """Execute full EDA and save figures + JSON summary."""
    df, validation = validate_and_load_dataset(
        csv_path=csv_path,
        required_days=required_days,
        slots_per_day=slots_per_day,
    )

    out_root = Path(output_dir)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_queue_heatmap(df, fig_dir / "queue_heatmap.png")
    plot_wait_distribution(df, fig_dir / "wait_distribution.png")
    plot_queue_vs_wait(df, fig_dir / "queue_vs_wait.png")
    plot_daily_trend(df, fig_dir / "daily_trend.png")

    summary = summarize_dataset(df)
    summary["validation"] = validation
    summary["figures"] = {
        "queue_heatmap": str(fig_dir / "queue_heatmap.png"),
        "wait_distribution": str(fig_dir / "wait_distribution.png"),
        "queue_vs_wait": str(fig_dir / "queue_vs_wait.png"),
        "daily_trend": str(fig_dir / "daily_trend.png"),
    }

    summary_path = out_root / "eda_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    result = run_eda()
    print(f"EDA complete on {result['n_rows']} rows ({result['unique_days']} days).")
    print("Saved figures to outputs/figures/ and summary to outputs/eda_summary.json")
