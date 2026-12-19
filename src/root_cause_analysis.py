"""Root cause investigation and statistical explainability module.

Uses:
- Random Forest impurity-based feature importance (from tuned model trained on train split).
- Permutation importance (computed on the held-out test split to avoid overfitting bias).
- Non-parametric Kruskal-Wallis H-test across the 7 fault categories.
- Class-wise feature medians, means, and standardized deviations.
- Correlation summaries.

CRITICAL NOTE:
The UCI Steel Plates Faults dataset contains geometric and luminosity measurements
extracted from plate images, NOT complete manufacturing process logs, machine IDs,
operator records, or time-series sensor histories. Therefore, this module reports
**statistical associations** with fault categories — NOT confirmed physical root causes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal
from sklearn.inspection import permutation_importance

from src.preprocessing import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    REPORTS_DIR,
    TARGET_COLUMN_NAME,
    load_processed_dataset,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = REPORTS_DIR / "figures"

RF_TUNED_MODEL_PATH = MODELS_DIR / "random_forest_tuned.joblib"
TEST_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "test_split_holdout.csv"

FEATURE_IMPORTANCE_CSV = REPORTS_DIR / "feature_importance_summary.csv"
CLASS_PROFILE_CSV = REPORTS_DIR / "classwise_feature_zscores.csv"
KRUSKAL_CSV = REPORTS_DIR / "kruskal_wallis_feature_tests.csv"
RCA_REPORT_MD = REPORTS_DIR / "root_cause_investigation.md"
RCA_SUMMARY_JSON = REPORTS_DIR / "root_cause_summary.json"


def ensure_dirs() -> None:
    """Create figures and reports directories if needed."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_kruskal_wallis(df: pd.DataFrame) -> pd.DataFrame:
    """Test whether feature distributions differ significantly across fault classes."""
    rows = []
    classes = sorted(df[TARGET_COLUMN_NAME].unique())
    for col in FEATURE_COLUMNS:
        groups = [df.loc[df[TARGET_COLUMN_NAME] == cls, col].dropna().values for cls in classes]
        # Guard against constant groups causing scipy errors.
        if all(len(g) > 0 for g in groups) and len(set(np.concatenate(groups))) > 1:
            stat, p_val = kruskal(*groups)
        else:
            stat, p_val = np.nan, np.nan
        rows.append(
            {
                "feature": col,
                "kruskal_h_stat": round(float(stat), 2) if pd.notna(stat) else None,
                "p_value": float(p_val) if pd.notna(p_val) else None,
                "significant_alpha_0_05": bool(p_val < 0.05) if pd.notna(p_val) else False,
            }
        )
    return pd.DataFrame(rows).sort_values("kruskal_h_stat", ascending=False).reset_index(drop=True)


def compute_classwise_zscores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean z-score of each feature per fault category relative to overall mean."""
    overall_mean = df[FEATURE_COLUMNS].mean()
    overall_std = df[FEATURE_COLUMNS].std(ddof=0).replace(0, 1)
    class_means = df.groupby(TARGET_COLUMN_NAME)[FEATURE_COLUMNS].mean()
    return ((class_means - overall_mean) / overall_std).round(3)


def plot_feature_importances(importance_df: pd.DataFrame, top_n: int = 15) -> None:
    """Plot top Random Forest impurity importance vs Permutation importance."""
    top_rf = importance_df.sort_values("rf_importance", ascending=False).head(top_n)
    top_perm = importance_df.sort_values("permutation_importance_mean", ascending=False).head(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.barplot(data=top_rf, x="rf_importance", y="feature", color="#2C7BB6", ax=axes[0])
    axes[0].set_title(f"Top {top_n} Random Forest Feature Importances (Gini)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Mean Decrease in Impurity")
    axes[0].set_ylabel("Feature")

    sns.barplot(data=top_perm, x="permutation_importance_mean", y="feature", color="#FDAE61", ax=axes[1])
    axes[1].set_title(f"Top {top_n} Permutation Importances (Test Set, Macro F1)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Mean Drop in Macro F1 When Shuffled")
    axes[1].set_ylabel("")

    plt.tight_layout()
    out_path = FIGURES_DIR / "12_feature_importance_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_classwise_zscore_heatmap(zscores: pd.DataFrame, top_features: list[str]) -> None:
    """Plot heatmap showing which features deviate most above/below average for each fault."""
    subset = zscores[top_features]
    fig, ax = plt.subplots(figsize=(15, 6.5))
    sns.heatmap(
        subset,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.4,
        cbar_kws={"label": "Mean Z-Score vs Overall Average"},
        ax=ax,
    )
    ax.set_title("Class-Wise Standardized Feature Profiles (Top Associated Features)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Fault Category")
    plt.tight_layout()
    out_path = FIGURES_DIR / "13_classwise_feature_zscores.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def write_markdown_report(
    importance_df: pd.DataFrame,
    kruskal_df: pd.DataFrame,
    zscores: pd.DataFrame,
    total_samples: int,
) -> None:
    """Generate a human-readable investigation report using actual computed statistics."""
    top10_rf = importance_df.sort_values("rf_importance", ascending=False).head(10)
    top10_perm = importance_df.sort_values("permutation_importance_mean", ascending=False).head(10)

    lines = [
        "# Root Cause Investigation & Statistical Association Report",
        "",
        "> **Methodological Caution:** The UCI Steel Plates Faults dataset provides geometric, spatial,",
        "> luminosity, plate-thickness, conveyer-length, and steel-type attributes extracted from inspection images.",
        "> It does **not** contain complete manufacturing process logs, rolling temperatures, equipment IDs,",
        "> operator shifts, maintenance records, or timestamps. Therefore, all findings below describe",
        "> **statistical associations** with fault labels — **not confirmed physical root causes**.",
        "",
        f"Total analyzed samples: **{total_samples}**",
        "",
        "## 1. Top 10 Features — Random Forest Impurity Importance",
        "",
        "| Rank | Feature | RF Importance | Permutation Importance (Macro F1) | Permutation Std |",
        "|---:|---|---:|---:|---:|",
    ]
    for rank, row in enumerate(top10_rf.itertuples(index=False), start=1):
        lines.append(
            f"| {rank} | `{row.feature}` | {row.rf_importance:.4f} | "
            f"{row.permutation_importance_mean:.4f} | {row.permutation_importance_std:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Top 10 Features — Held-Out Permutation Importance (Macro F1)",
            "",
            "Permutation importance measures how much test-set macro F1 drops when each feature is randomly shuffled,",
            "reducing the bias impurity importance can exhibit toward high-cardinality continuous features.",
            "",
            "| Rank | Feature | Mean F1 Drop | Std |",
            "|---:|---|---:|---:|",
        ]
    )
    for rank, row in enumerate(top10_perm.itertuples(index=False), start=1):
        lines.append(
            f"| {rank} | `{row.feature}` | {row.permutation_importance_mean:.4f} | {row.permutation_importance_std:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Most Distinctive Feature Deviations by Fault Category (Z-Scores)",
            "",
            "For each fault category, the table highlights the three features whose class mean differs most",
            "from the overall dataset average (positive = higher than average, negative = lower than average).",
            "",
        ]
    )
    for fault_cls in zscores.index:
        series = zscores.loc[fault_cls]
        top_devs = series.reindex(series.abs().sort_values(ascending=False).index).head(3)
        dev_str = ", ".join([f"`{feat}` ({val:+.2f} SD)" for feat, val in top_devs.items()])
        lines.append(f"- **{fault_cls}**: {dev_str}")

    sig_count = int(kruskal_df["significant_alpha_0_05"].sum())
    lines.extend(
        [
            "",
            "## 4. Kruskal-Wallis Non-Parametric Tests Across Fault Categories",
            "",
            f"- **{sig_count} out of {len(kruskal_df)}** features show statistically significant distribution differences",
            "  across the 7 fault categories at alpha = 0.05 (unadjusted).",
            "- Full results are saved in `reports/kruskal_wallis_feature_tests.csv`.",
            "",
            "## 5. Recommended Areas for Further Physical Quality Investigation",
            "",
            "Because statistical separation alone cannot identify why a defect occurred, engineering teams should",
            "pair these visual/geometric indicators with upstream process data:",
            "",
            "1. **Steel grade & thickness tracking:** Investigate whether specific defect signatures cluster around",
            "   A300 vs A400 production runs or certain `Steel_Plate_Thickness` ranges.",
            "2. **Conveyer / handling inspection:** Examine whether elevated `Length_of_Conveyer` values correspond",
            "   to specific rolling lines or mechanical contact zones.",
            "3. **Spatial defect mapping:** Cluster `X_Minimum`/`Y_Minimum` and `Edges_Index` measurements against",
            "   physical roller width/edge positions to check for localized mechanical wear.",
            "4. **Optical / surface luminosity calibration:** Review lighting and camera calibration when `Luminosity_Index`",
            "   or `Sum_of_Luminosity` shifts sharply for rare fault classes.",
            "5. **Collect missing process context:** Add timestamps, furnace/mill IDs, roll-change logs, and chemical",
            "   composition records before attempting true causal root-cause modeling.",
            "",
        ]
    )

    RCA_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved %s", RCA_REPORT_MD)


def run_root_cause_analysis() -> Dict[str, Any]:
    """Run explainability, statistical comparisons, chart generation, and markdown reporting."""
    ensure_dirs()
    df = load_processed_dataset()

    if not RF_TUNED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Tuned Random Forest not found at {RF_TUNED_MODEL_PATH}. Run 'python -m src.train_model' first."
        )
    if not TEST_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Holdout test split not found at {TEST_SPLIT_PATH}. Run 'python -m src.train_model' first."
        )

    rf_pipeline = joblib.load(RF_TUNED_MODEL_PATH)
    rf_estimator = rf_pipeline.named_steps["classifier"]

    test_df = pd.read_csv(TEST_SPLIT_PATH)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN_NAME]

    logger.info("Computing Random Forest and permutation importances (macro F1 on holdout test split)...")
    perm = permutation_importance(
        rf_pipeline,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=15,
        random_state=42,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "rf_importance": np.round(rf_estimator.feature_importances_, 5),
            "permutation_importance_mean": np.round(perm.importances_mean, 5),
            "permutation_importance_std": np.round(perm.importances_std, 5),
        }
    ).sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)
    importance_df.to_csv(FEATURE_IMPORTANCE_CSV, index=False)

    kruskal_df = compute_kruskal_wallis(df)
    kruskal_df.to_csv(KRUSKAL_CSV, index=False)

    zscores = compute_classwise_zscores(df)
    zscores.to_csv(CLASS_PROFILE_CSV)

    top_features = importance_df.sort_values("rf_importance", ascending=False).head(12)["feature"].tolist()
    plot_feature_importances(importance_df, top_n=15)
    plot_classwise_zscore_heatmap(zscores, top_features)
    write_markdown_report(importance_df, kruskal_df, zscores, len(df))

    summary = {
        "top_5_rf_features": importance_df.sort_values("rf_importance", ascending=False).head(5).to_dict(orient="records"),
        "top_5_permutation_features": importance_df.head(5).to_dict(orient="records"),
        "significant_kruskal_features_count": int(kruskal_df["significant_alpha_0_05"].sum()),
        "total_features_tested": int(len(kruskal_df)),
        "disclaimer": (
            "Dataset lacks process history, timestamps, and equipment logs. "
            "Results describe statistical associations, not confirmed physical root causes."
        ),
    }
    RCA_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Root cause investigation complete.")
    return summary


if __name__ == "__main__":
    out = run_root_cause_analysis()
    print("\n=== Root Cause Investigation Summary ===")
    print(json.dumps(out, indent=2))
