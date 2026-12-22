"""Train and compare Linear Regression, Decision Tree, and Random Forest models.

Includes optional train-only bootstrapping strictly inside the training split
(never before train/test splitting and never modifying test observations).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.data_utils import validate_and_load_dataset

sns.set_theme(style="whitegrid", context="notebook")

NUMERIC_FEATURES = [
    "queue_size",
    "open_counter",
    "queue_per_counter",
    "day_of_week",
    "is_weekend",
]
CATEGORICAL_FEATURES = ["slot"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "wait_min"


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Build preprocessing pipeline for tabular checkout queue features."""
    num_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def get_model_definitions(random_state: int = 42) -> dict[str, Pipeline]:
    """Return the 3 required regression models wrapped in sklearn Pipelines."""
    return {
        "Linear Regression": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                ("model", LinearRegression()),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    DecisionTreeRegressor(
                        max_depth=4,
                        min_samples_leaf=2,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=6,
                        min_samples_leaf=2,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def make_train_only_bootstrap(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_samples: int = 200,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Resample ONLY training rows with replacement (no fabricated shoppers).

    Test observations are completely excluded from this function by design.
    """
    rng = np.random.default_rng(random_state)
    n_boot = max(int(n_samples), len(X_train))
    indices = rng.integers(0, len(X_train), size=n_boot)
    return (
        X_train.iloc[indices].reset_index(drop=True),
        y_train.iloc[indices].reset_index(drop=True),
    )


def evaluate_predictions(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 regression metrics."""
    y_pred_clipped = np.clip(y_pred, 0.0, None)
    mae = float(mean_absolute_error(y_true, y_pred_clipped))
    rmse = float(root_mean_squared_error(y_true, y_pred_clipped))
    r2 = float(r2_score(y_true, y_pred_clipped)) if len(y_true) >= 2 else 0.0
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 3),
    }


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    y_test: pd.Series,
    test_preds: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Plot MAE/RMSE/R^2 comparison and Actual vs Predicted scatter for all 3 models."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), dpi=200)

    std_df = comparison_df[comparison_df["training_mode"] == "Standard (Real Only)"]
    boot_df = comparison_df[comparison_df["training_mode"] == "Train-Only Bootstrap"]

    # Panel 1: Test MAE & RMSE grouped bars (Standard vs Bootstrap)
    models = std_df["model"].tolist()
    x = np.arange(len(models))
    w = 0.34

    axes[0].bar(x - w / 2, std_df["test_mae"], width=w, color="#1B4965", label="Standard MAE")
    axes[0].bar(x + w / 2, boot_df["test_mae"], width=w, color="#62B6CB", label="Train-Bootstrap MAE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=12, ha="right")
    axes[0].set_ylabel("Error (minutes, lower is better)")
    axes[0].set_title("Test MAE Comparison", fontsize=12, fontweight="bold", pad=12)
    max_mae = max(float(std_df["test_mae"].max()), float(boot_df["test_mae"].max()), 0.1)
    axes[0].set_ylim(0, max_mae * 1.24)
    axes[0].legend(frameon=True, fontsize=8.5, loc="lower right")
    for idx, val in enumerate(std_df["test_mae"]):
        axes[0].text(idx - w / 2, val + max_mae * 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    for idx, val in enumerate(boot_df["test_mae"]):
        axes[0].text(idx + w / 2, val + max_mae * 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Panel 2: Test RMSE & R^2
    axes[1].bar(x - w / 2, std_df["test_rmse"], width=w, color="#E76F51", label="Standard RMSE")
    axes[1].bar(x + w / 2, boot_df["test_rmse"], width=w, color="#F4A261", label="Train-Bootstrap RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=12, ha="right")
    axes[1].set_ylabel("RMSE (minutes, lower is better)")
    axes[1].set_title("Test RMSE Comparison", fontsize=12, fontweight="bold", pad=12)
    max_rmse = max(float(std_df["test_rmse"].max()), float(boot_df["test_rmse"].max()), 0.1)
    axes[1].set_ylim(0, max_rmse * 1.24)
    axes[1].legend(frameon=True, fontsize=8.5, loc="lower right")
    for idx, val in enumerate(std_df["test_rmse"]):
        axes[1].text(idx - w / 2, val + max_rmse * 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    for idx, val in enumerate(boot_df["test_rmse"]):
        axes[1].text(idx + w / 2, val + max_rmse * 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Panel 3: Actual vs Predicted (Standard models)
    colors = ["#1B4965", "#2A9D8F", "#E76F51"]
    markers = ["o", "s", "^"]
    all_vals = list(y_test.values)
    for idx, (m_name, preds) in enumerate(test_preds.items()):
        clipped = np.clip(preds, 0.0, None)
        all_vals.extend(clipped.tolist())
        axes[2].scatter(
            y_test,
            clipped,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            s=65,
            alpha=0.82,
            label=m_name,
        )

    lo = min(all_vals) * 0.9
    hi = max(all_vals) * 1.05
    axes[2].plot([lo, hi], [lo, hi], color="#333333", linestyle="--", linewidth=1.5, label="Perfect fit")
    axes[2].set_title("Actual vs Predicted Wait (Test Set)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Actual Wait Time (min)")
    axes[2].set_ylabel("Predicted Wait Time (min)")
    axes[2].legend(frameon=True, fontsize=8.5)

    fig.suptitle("3-Model Regression Comparison (Wait Time in Minutes)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    rf_pipeline: Pipeline,
    lr_pipeline: Pipeline,
    output_path: Path,
) -> dict[str, Any]:
    """Save Random Forest importances and Linear Regression standardized coefficients."""
    prep_rf = rf_pipeline.named_steps["prep"]
    cat_names_rf = list(prep_rf.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    feat_names = NUMERIC_FEATURES + cat_names_rf
    rf_imp = rf_pipeline.named_steps["model"].feature_importances_

    lr_coefs = lr_pipeline.named_steps["model"].coef_
    prep_lr = lr_pipeline.named_steps["prep"]
    cat_names_lr = list(prep_lr.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    lr_names = NUMERIC_FEATURES + cat_names_lr

    rf_df = pd.DataFrame({"feature": feat_names, "importance": rf_imp}).sort_values("importance", ascending=True)
    lr_df = pd.DataFrame({"feature": lr_names, "coef": lr_coefs}).sort_values("coef", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=200)

    axes[0].barh(rf_df["feature"], rf_df["importance"], color="#2A9D8F")
    axes[0].set_title("Random Forest Feature Importance", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Relative Importance")

    bar_colors = ["#E76F51" if c >= 0 else "#1B4965" for c in lr_df["coef"]]
    axes[1].barh(lr_df["feature"], lr_df["coef"], color=bar_colors)
    axes[1].axvline(0, color="#333333", linewidth=1)
    axes[1].set_title("Linear Regression Effects (Standardized)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Effect on Waiting Minutes (+ increases wait)")

    fig.suptitle("Key Drivers of Checkout Waiting Time", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "random_forest_importance": {
            row["feature"]: round(float(row["importance"]), 4)
            for _, row in rf_df.sort_values("importance", ascending=False).iterrows()
        },
        "linear_regression_coefficients": {
            row["feature"]: round(float(row["coef"]), 4)
            for _, row in lr_df.sort_values("coef", ascending=False).iterrows()
        },
    }


def train_and_compare(
    csv_path: str | Path = "data/checkout_queues.csv",
    output_dir: str | Path = "outputs",
    model_dir: str | Path = "models",
    required_days: int = 14,
    slots_per_day: int = 3,
    test_size: float = 0.2,
    bootstrap_size: int = 200,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Linear Regression, Decision Tree, and Random Forest and save all artifacts."""
    df, validation = validate_and_load_dataset(
        csv_path=csv_path,
        required_days=required_days,
        slots_per_day=slots_per_day,
    )

    if len(df) < 10:
        raise ValueError(
            f"Need at least 10 observations to run train/test split & CV (got {len(df)}). "
            f"Target is {required_days * slots_per_day} rows ({required_days} days x {slots_per_day} slots)."
        )

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(float).copy()

    # Stratify by slot when each slot has at least 2 rows and test set can hold all slots
    slot_counts = X["slot"].value_counts()
    n_test = max(2, int(round(len(df) * test_size)))
    can_stratify = (slot_counts.min() >= 2) and (n_test >= len(slot_counts))
    stratify_col = X["slot"] if can_stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )

    # Leakage safety guard: confirm train and test indices are strictly disjoint
    assert set(X_train.index).isdisjoint(set(X_test.index)), "Train/Test leakage detected!"

    # Optional train-only bootstrap dataset (built STRICTLY from X_train, y_train)
    X_train_boot, y_train_boot = make_train_only_bootstrap(
        X_train,
        y_train,
        n_samples=bootstrap_size,
        random_state=random_state,
    )

    cv_splits = min(5, len(X_train))
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    standard_models = get_model_definitions(random_state=random_state)
    boot_models = get_model_definitions(random_state=random_state)

    rows: list[dict[str, Any]] = []
    fitted_standard: dict[str, Pipeline] = {}
    fitted_boot: dict[str, Pipeline] = {}
    std_test_preds: dict[str, np.ndarray] = {}

    for name in standard_models:
        # 1. Standard training on real training rows
        pipe = standard_models[name]
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=kf,
            scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error"),
        )
        pipe.fit(X_train, y_train)
        pred_test = pipe.predict(X_test)
        metrics = evaluate_predictions(y_test, pred_test)

        fitted_standard[name] = pipe
        std_test_preds[name] = pred_test

        rows.append(
            {
                "model": name,
                "training_mode": "Standard (Real Only)",
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "cv_mae": round(float(-cv_scores["test_neg_mean_absolute_error"].mean()), 3),
                "cv_rmse": round(float(-cv_scores["test_neg_root_mean_squared_error"].mean()), 3),
                "test_mae": metrics["mae"],
                "test_rmse": metrics["rmse"],
                "test_r2": metrics["r2"],
            }
        )

        # 2. Train-only bootstrap (evaluated on the EXACT SAME untouched real test set)
        b_pipe = boot_models[name]
        b_pipe.fit(X_train_boot, y_train_boot)
        b_pred_test = b_pipe.predict(X_test)
        b_metrics = evaluate_predictions(y_test, b_pred_test)
        fitted_boot[name] = b_pipe

        rows.append(
            {
                "model": name,
                "training_mode": "Train-Only Bootstrap",
                "train_rows": int(len(X_train_boot)),
                "test_rows": int(len(X_test)),
                "cv_mae": np.nan,
                "cv_rmse": np.nan,
                "test_mae": b_metrics["mae"],
                "test_rmse": b_metrics["rmse"],
                "test_r2": b_metrics["r2"],
            }
        )

    comparison_df = pd.DataFrame(rows)

    # Select best model from Standard (Real Only) runs by lowest Test RMSE, then Test MAE
    std_only = comparison_df[comparison_df["training_mode"] == "Standard (Real Only)"]
    best_row = std_only.sort_values(["test_rmse", "test_mae", "cv_rmse"], ascending=True).iloc[0]
    best_model_name = str(best_row["model"])
    best_pipeline = fitted_standard[best_model_name]

    # Save artifacts
    out_root = Path(output_dir)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    m_dir = Path(model_dir)
    m_dir.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(out_root / "model_comparison.csv", index=False)

    plot_model_comparison(
        comparison_df=comparison_df,
        y_test=y_test,
        test_preds=std_test_preds,
        output_path=fig_dir / "model_comparison.png",
    )
    feature_insights = plot_feature_importance(
        rf_pipeline=fitted_standard["Random Forest"],
        lr_pipeline=fitted_standard["Linear Regression"],
        output_path=fig_dir / "feature_importance.png",
    )

    joblib.dump(best_pipeline, m_dir / "best_model.joblib")
    joblib.dump(
        {
            "standard": fitted_standard,
            "train_only_bootstrap": fitted_boot,
            "best_model_name": best_model_name,
        },
        m_dir / "all_models.joblib",
    )

    # Test-set predictions table for transparency & dashboard plotting
    pred_table = X_test.copy()
    pred_table["actual_wait_min"] = y_test.values
    for name, preds in std_test_preds.items():
        col_key = "pred_" + name.lower().replace(" ", "_")
        pred_table[col_key] = np.round(np.clip(preds, 0.0, None), 2)
    pred_table.to_csv(out_root / "test_predictions.csv", index=False)

    results = {
        "best_model_name": best_model_name,
        "best_model_metrics": {
            "test_mae": float(best_row["test_mae"]),
            "test_rmse": float(best_row["test_rmse"]),
            "test_r2": float(best_row["test_r2"]),
            "cv_mae": float(best_row["cv_mae"]),
            "cv_rmse": float(best_row["cv_rmse"]),
        },
        "split_info": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "bootstrap_train_rows": int(len(X_train_boot)),
            "cv_folds": int(cv_splits),
            "stratified_by_slot": bool(can_stratify),
            "leakage_free_train_only_bootstrap": True,
        },
        "comparison": json.loads(comparison_df.to_json(orient="records")),
        "feature_insights": feature_insights,
        "slots": sorted(X["slot"].unique().tolist()),
        "validation": validation,
    }

    with (out_root / "model_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with (m_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    res = train_and_compare()
    print(f"Best model: {res['best_model_name']} | Metrics: {res['best_model_metrics']}")
    print("Saved models/best_model.joblib and outputs/model_comparison.csv")
