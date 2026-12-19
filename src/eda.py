"""Exploratory Data Analysis (EDA) module for Steel Plates Faults.

Generates reproducible charts under ``reports/figures/`` and statistical
summary tables under ``reports/``. All findings are computed strictly from
the processed dataset; no values are hardcoded.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing import (
    FEATURE_COLUMNS,
    REPORTS_DIR,
    TARGET_COLUMN_NAME,
    load_processed_dataset,
)

matplotlib.use("Agg")  # Non-interactive backend for reliable script execution.

logger = logging.getLogger(__name__)
FIGURES_DIR = REPORTS_DIR / "figures"

# Consistent visual palette and clean styling across charts.
sns.set_theme(style="whitegrid", context="notebook")
FAULT_PALETTE = "tab10"


def ensure_eda_dirs() -> None:
    """Create ``reports/figures/`` if missing."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_fault_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Plot class counts and percentages for the 7 steel fault categories."""
    ensure_eda_dirs()
    counts = df[TARGET_COLUMN_NAME].value_counts()
    percentages = (counts / len(df) * 100).round(2)
    summary_df = pd.DataFrame({"fault_type": counts.index, "count": counts.values, "percentage": percentages.values})

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.barplot(data=summary_df, x="fault_type", y="count", hue="fault_type", palette=FAULT_PALETTE, legend=False, ax=axes[0])
    axes[0].set_title("Fault Category Distribution (Count)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Fault Category")
    axes[0].set_ylabel("Number of Samples")
    axes[0].tick_params(axis="x", rotation=30)
    for idx, row in summary_df.iterrows():
        axes[0].text(idx, row["count"] + max(counts) * 0.015, f"{int(row['count'])}", ha="center", va="bottom", fontsize=9)

    sns.barplot(data=summary_df, x="fault_type", y="percentage", hue="fault_type", palette=FAULT_PALETTE, legend=False, ax=axes[1])
    axes[1].set_title("Fault Category Share (% of Inspected Samples)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Fault Category")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].tick_params(axis="x", rotation=30)
    for idx, row in summary_df.iterrows():
        axes[1].text(idx, row["percentage"] + max(percentages) * 0.02, f"{row['percentage']:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    out_path = FIGURES_DIR / "01_fault_category_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return summary_df


def plot_steel_type_vs_fault(df: pd.DataFrame) -> None:
    """Visualize stacked fault composition by steel type indicator (A300 vs A400)."""
    ensure_eda_dirs()
    if "steel_type" not in df.columns:
        return

    crosstab = pd.crosstab(df["steel_type"], df[TARGET_COLUMN_NAME], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(11, 5.5))
    crosstab.plot(kind="bar", stacked=True, colormap="tab10", ax=ax, width=0.65)
    ax.set_title("Fault Category Share by Steel Type (%)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Steel Type")
    ax.set_ylabel("Percentage within Steel Type (%)")
    ax.legend(title="Fault Category", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()

    out_path = FIGURES_DIR / "02_fault_by_steel_type.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_feature_distributions(df: pd.DataFrame, features: List[str] = FEATURE_COLUMNS) -> None:
    """Plot histograms with KDE curves for all 27 numeric input features."""
    ensure_eda_dirs()
    n_cols = 4
    n_rows = int(np.ceil(len(features) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 3.1))
    axes_flat = axes.flatten()

    for idx, col in enumerate(features):
        ax = axes_flat[idx]
        sns.histplot(df[col].dropna(), kde=True, bins=30, color="#2C7BB6", ax=ax, edgecolor="white", linewidth=0.3)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=8)

    for idx in range(len(features), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Distributions of All 27 Input Features", fontsize=15, fontweight="bold", y=1.005)
    plt.tight_layout()
    out_path = FIGURES_DIR / "03_feature_distributions.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_correlation_heatmap(df: pd.DataFrame, features: List[str] = FEATURE_COLUMNS) -> pd.DataFrame:
    """Plot Pearson correlation heatmap across all numeric features.

    Note: Correlation measures linear association only and does not prove causation.
    """
    ensure_eda_dirs()
    corr = df[features].corr()

    fig, ax = plt.subplots(figsize=(16, 13))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.75, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (Correlation != Causation)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = FIGURES_DIR / "04_correlation_heatmap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return corr


def plot_numerical_boxplots(df: pd.DataFrame) -> None:
    """Plot standardized boxplots to inspect outliers and spread across features."""
    ensure_eda_dirs()
    numeric_cols = [c for c in FEATURE_COLUMNS if c not in ("TypeOfSteel_A300", "TypeOfSteel_A400")]
    scaled = (df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std(ddof=0).replace(0, 1)

    fig, ax = plt.subplots(figsize=(15, 9))
    sns.boxplot(data=scaled, orient="h", color="#74ADD1", fliersize=2, ax=ax)
    ax.set_title("Standardized Feature Boxplots (Z-Score Scale for Outlier Inspection)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Standard Deviations from Mean (Z-Score)")
    ax.set_ylabel("Feature")
    ax.axvline(0, color="red", linestyle="--", linewidth=0.9, alpha=0.7)
    plt.tight_layout()

    out_path = FIGURES_DIR / "05_feature_boxplots_standardized.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_classwise_feature_comparisons(df: pd.DataFrame, top_features: List[str] | None = None) -> None:
    """Compare distributions of key geometric and luminosity features across fault types."""
    ensure_eda_dirs()
    if top_features is None:
        top_features = [
            "LogOfAreas",
            "Steel_Plate_Thickness",
            "Length_of_Conveyer",
            "Orientation_Index",
            "Luminosity_Index",
            "Edges_Index",
            "Empty_Index",
            "Square_Index",
            "Outside_X_Index",
        ]

    available = [col for col in top_features if col in df.columns]
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    axes_flat = axes.flatten()

    for idx, col in enumerate(available[:9]):
        ax = axes_flat[idx]
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN_NAME,
            y=col,
            hue=TARGET_COLUMN_NAME,
            palette=FAULT_PALETTE,
            legend=False,
            fliersize=2,
            ax=ax,
        )
        ax.set_title(f"{col} by Fault Category", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35, labelsize=8)

    for idx in range(len(available[:9]), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Selected Feature Distributions Across the 7 Fault Categories", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = FIGURES_DIR / "06_classwise_feature_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def compute_strong_correlations(corr: pd.DataFrame, threshold: float = 0.80) -> List[Dict[str, object]]:
    """Extract upper-triangle feature pairs whose absolute correlation >= threshold."""
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if abs(val) >= threshold:
                pairs.append(
                    {
                        "feature_1": cols[i],
                        "feature_2": cols[j],
                        "pearson_r": round(val, 4),
                    }
                )
    pairs.sort(key=lambda item: abs(float(item["pearson_r"])), reverse=True)
    return pairs


def run_eda() -> Dict[str, object]:
    """Execute complete EDA workflow and save charts and summary artifacts."""
    ensure_eda_dirs()
    df = load_processed_dataset()

    fault_summary = plot_fault_distribution(df)
    plot_steel_type_vs_fault(df)
    plot_feature_distributions(df)
    corr = plot_correlation_heatmap(df)
    plot_numerical_boxplots(df)
    plot_classwise_feature_comparisons(df)

    # Save tabular statistical summaries.
    desc_stats = df[FEATURE_COLUMNS].describe().T
    desc_stats["skewness"] = df[FEATURE_COLUMNS].skew()
    desc_stats["kurtosis"] = df[FEATURE_COLUMNS].kurtosis()
    desc_stats.to_csv(REPORTS_DIR / "feature_statistical_summary.csv")

    class_means = df.groupby(TARGET_COLUMN_NAME)[FEATURE_COLUMNS].mean().round(4)
    class_means.to_csv(REPORTS_DIR / "classwise_feature_means.csv")

    fault_summary.to_csv(REPORTS_DIR / "fault_category_summary.csv", index=False)

    strong_corr = compute_strong_correlations(corr, threshold=0.80)
    skewed_features = (
        desc_stats["skewness"].abs().sort_values(ascending=False).head(8).round(3).to_dict()
    )

    counts = fault_summary.set_index("fault_type")["count"].to_dict()
    imbalance_ratio = round(max(counts.values()) / min(counts.values()), 2)

    eda_summary = {
        "total_samples": int(len(df)),
        "feature_count": len(FEATURE_COLUMNS),
        "fault_categories": len(counts),
        "fault_counts": {k: int(v) for k, v in counts.items()},
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "most_frequent_fault": str(fault_summary.iloc[0]["fault_type"]),
        "least_frequent_fault": str(fault_summary.iloc[-1]["fault_type"]),
        "strong_correlations_abs_ge_0_80": strong_corr,
        "most_skewed_features_abs_skew": {k: float(v) for k, v in skewed_features.items()},
        "note": "Statistical correlations and feature distributions show associations only and do not establish causation.",
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    logger.info("Saved EDA summary tables and JSON to %s", REPORTS_DIR)
    return eda_summary


if __name__ == "__main__":
    summary = run_eda()
    print("\n=== EDA Summary ===")
    print(json.dumps(summary, indent=2))
