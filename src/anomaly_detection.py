"""Unsupervised Anomaly Detection module using Isolation Forest.

Important distinction:
- **Multiclass Classification** (``train_model.py``) is *supervised*: it learns
  from known fault labels to classify an observation into one of 7 categories.
- **Anomaly Detection** (this module) is *unsupervised*: it ignores fault labels
  and identifies observations whose numeric feature measurements look unusual
  compared to the bulk of the dataset.

An anomaly flag does NOT automatically mean a defective or unusable product.
It highlights unusual measurement patterns worth manual engineering review.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

ANOMALY_MODEL_PATH = MODELS_DIR / "isolation_forest_pipeline.joblib"
ANOMALY_RESULTS_CSV = PROJECT_ROOT / "data" / "processed" / "anomaly_results.csv"
ANOMALY_SUMMARY_JSON = REPORTS_DIR / "anomaly_summary.json"
ANOMALY_BY_FAULT_CSV = REPORTS_DIR / "anomaly_by_fault_type.csv"

# Exclude binary one-hot indicators from continuous distance/isolation scaling.
CONTINUOUS_ANOMALY_FEATURES = [
    col for col in FEATURE_COLUMNS if col not in ("TypeOfSteel_A300", "TypeOfSteel_A400")
]

DEFAULT_CONTAMINATION = 0.05
RANDOM_STATE = 42


def ensure_dirs() -> None:
    """Ensure output directories exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ANOMALY_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)


def build_isolation_forest_pipeline(
    contamination: float = DEFAULT_CONTAMINATION,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Create a scaled Isolation Forest pipeline for numerical anomaly detection."""
    if not (0.0 < contamination <= 0.5):
        raise ValueError("Contamination must be strictly greater than 0 and at most 0.5.")

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "detector",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def score_dataframe(
    df: pd.DataFrame,
    pipeline: Pipeline,
    feature_cols: list[str] = CONTINUOUS_ANOMALY_FEATURES,
) -> pd.DataFrame:
    """Score a dataframe using a fitted Isolation Forest pipeline."""
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required features for anomaly detection: {missing}")

    X = df[feature_cols].copy()
    for col in feature_cols:
        converted = pd.to_numeric(X[col], errors="coerce")
        if (converted.isna() & X[col].notna()).any():
            raise ValueError(f"Non-numeric values found in column '{col}'.")
        X[col] = converted

    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values detected in input data.")

    raw_preds = pipeline.predict(X)  # -1 = anomaly, +1 = normal
    decision_scores = pipeline.decision_function(X)  # Lower = more anomalous

    results = df.copy()
    results["anomaly_flag"] = raw_preds
    results["is_anomaly"] = (raw_preds == -1).astype(int)
    results["anomaly_label"] = np.where(raw_preds == -1, "Anomaly", "Normal")
    results["anomaly_score"] = np.round(decision_scores, 5)
    return results


def plot_anomaly_visualizations(results_df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Generate anomaly score distribution, fault-class comparison, and PCA projection."""
    ensure_dirs()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.histplot(
        data=results_df,
        x="anomaly_score",
        hue="anomaly_label",
        bins=40,
        palette={"Normal": "#2C7BB6", "Anomaly": "#D7191C"},
        kde=True,
        ax=axes[0],
    )
    axes[0].set_title("Isolation Forest Anomaly Score Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Decision Function Score (Lower = More Unusual)")
    axes[0].set_ylabel("Count")

    X_clean = SimpleImputer(strategy="median").fit_transform(results_df[feature_cols])
    X_scaled = StandardScaler().fit_transform(X_clean)
    coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)
    plot_df = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "anomaly_label": results_df["anomaly_label"].values,
        }
    )
    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="anomaly_label",
        palette={"Normal": "#91BFDB", "Anomaly": "#D7191C"},
        alpha=0.7,
        s=28,
        ax=axes[1],
    )
    axes[1].set_title("PCA 2D Projection of Normal vs Flagged Observations", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Principal Component 1")
    axes[1].set_ylabel("Principal Component 2")

    plt.tight_layout()
    out_path = FIGURES_DIR / "10_anomaly_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)

    if TARGET_COLUMN_NAME in results_df.columns:
        by_fault = (
            results_df.groupby(TARGET_COLUMN_NAME)["is_anomaly"]
            .agg(total_samples="count", anomaly_count="sum")
            .reset_index()
        )
        by_fault["anomaly_pct"] = (by_fault["anomaly_count"] / by_fault["total_samples"] * 100).round(2)
        by_fault = by_fault.sort_values("anomaly_pct", ascending=False)

        fig, ax = plt.subplots(figsize=(11, 5.5))
        sns.barplot(
            data=by_fault,
            x=TARGET_COLUMN_NAME,
            y="anomaly_pct",
            hue=TARGET_COLUMN_NAME,
            palette="Reds_r",
            legend=False,
            ax=ax,
        )
        ax.set_title("Share of Unusual Observations Flagged Within Each Fault Category (%)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Known Fault Category")
        ax.set_ylabel("Flagged as Unusual (%)")
        ax.tick_params(axis="x", rotation=30)
        for idx, row in enumerate(by_fault.itertuples(index=False)):
            ax.text(idx, row.anomaly_pct + 0.5, f"{row.anomaly_pct:.1f}%", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        out_path2 = FIGURES_DIR / "11_anomaly_rate_by_fault.png"
        fig.savefig(out_path2, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved %s", out_path2)


def run_anomaly_detection(
    df: pd.DataFrame | None = None,
    contamination: float = DEFAULT_CONTAMINATION,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fit Isolation Forest on processed dataset, save model, results, charts, and summary."""
    ensure_dirs()
    if df is None:
        df = load_processed_dataset()

    pipeline = build_isolation_forest_pipeline(contamination=contamination, random_state=RANDOM_STATE)
    pipeline.fit(df[CONTINUOUS_ANOMALY_FEATURES])
    results_df = score_dataframe(df, pipeline, CONTINUOUS_ANOMALY_FEATURES)

    joblib.dump(pipeline, ANOMALY_MODEL_PATH)
    results_df.to_csv(ANOMALY_RESULTS_CSV, index=False)

    total = len(results_df)
    flagged = int(results_df["is_anomaly"].sum())
    flagged_pct = round((flagged / total) * 100, 2) if total > 0 else 0.0

    by_fault_records = []
    if TARGET_COLUMN_NAME in results_df.columns:
        by_fault = (
            results_df.groupby(TARGET_COLUMN_NAME)["is_anomaly"]
            .agg(total_samples="count", anomaly_count="sum")
            .reset_index()
        )
        by_fault["anomaly_pct"] = (by_fault["anomaly_count"] / by_fault["total_samples"] * 100).round(2)
        by_fault = by_fault.sort_values("anomaly_pct", ascending=False)
        by_fault.to_csv(ANOMALY_BY_FAULT_CSV, index=False)
        by_fault_records = by_fault.to_dict(orient="records")

    plot_anomaly_visualizations(results_df, CONTINUOUS_ANOMALY_FEATURES)

    summary: Dict[str, Any] = {
        "algorithm": "Isolation Forest",
        "contamination_parameter": contamination,
        "features_used": CONTINUOUS_ANOMALY_FEATURES,
        "feature_count": len(CONTINUOUS_ANOMALY_FEATURES),
        "total_samples": int(total),
        "normal_count": int(total - flagged),
        "anomaly_count": flagged,
        "anomaly_percentage": flagged_pct,
        "anomaly_by_fault_type": by_fault_records,
        "interpretation_note": (
            "Flagged observations represent statistically unusual feature combinations relative to the dataset. "
            "An anomaly flag does not automatically confirm a defective product or physical machine failure."
        ),
    }
    ANOMALY_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Anomaly detection complete: %d / %d (%.2f%%) flagged.", flagged, total, flagged_pct)
    return results_df, summary


if __name__ == "__main__":
    _, summary_out = run_anomaly_detection()
    print("\n=== Isolation Forest Anomaly Summary ===")
    print(f"Total samples: {summary_out['total_samples']}")
    print(f"Flagged as unusual: {summary_out['anomaly_count']} ({summary_out['anomaly_percentage']:.2f}%)")
    if summary_out["anomaly_by_fault_type"]:
        print("\nAnomaly rate by known fault category:")
        print(pd.DataFrame(summary_out["anomaly_by_fault_type"]).to_string(index=False))
