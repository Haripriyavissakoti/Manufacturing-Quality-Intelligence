"""Cached artifact loaders and analytical helper functions for SteelSight AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.anomaly_detection import (
    ANOMALY_BY_FAULT_CSV,
    ANOMALY_MODEL_PATH,
    ANOMALY_RESULTS_CSV,
    ANOMALY_SUMMARY_JSON,
    CONTINUOUS_ANOMALY_FEATURES,
)
from src.predict import BEST_MODEL_PATH, MODEL_METADATA_PATH
from src.preprocessing import (
    FEATURE_COLUMNS,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TARGET_COLUMN_NAME,
    VALIDATION_REPORT_PATH,
)

TEST_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "test_split_holdout.csv"
RAW_METADATA_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_metadata.json"
FIGURES_DIR = REPORTS_DIR / "figures"
CLASSIFICATION_REPORTS_JSON = REPORTS_DIR / "classification_reports.json"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_CSV = REPORTS_DIR / "feature_importance_summary.csv"
CLASSWISE_MEANS_CSV = REPORTS_DIR / "classwise_feature_means.csv"
CLASSWISE_ZSCORES_CSV = REPORTS_DIR / "classwise_feature_zscores.csv"
KRUSKAL_CSV = REPORTS_DIR / "kruskal_wallis_feature_tests.csv"
EDA_SUMMARY_JSON = REPORTS_DIR / "eda_summary.json"
RCA_REPORT_MD = REPORTS_DIR / "root_cause_investigation.md"
RCA_SUMMARY_JSON = REPORTS_DIR / "root_cause_summary.json"


def load_json_safe(path: Path) -> Dict[str, Any] | None:
    """Safely load JSON, returning None if absent or unreadable."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_text_safe(path: Path) -> str | None:
    """Safely load UTF-8 text/markdown content."""
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


@st.cache_resource
def load_classifier_bundle() -> Tuple[Any, Dict[str, Any]] | Tuple[None, None]:
    """Load the saved best fault classifier and metadata once per session."""
    if not BEST_MODEL_PATH.exists() or not MODEL_METADATA_PATH.exists():
        return None, None
    try:
        model = joblib.load(BEST_MODEL_PATH)
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        return model, metadata
    except Exception:
        return None, None


@st.cache_resource
def load_anomaly_pipeline() -> Any | None:
    """Load the saved Isolation Forest pipeline once per session."""
    if not ANOMALY_MODEL_PATH.exists():
        return None
    try:
        return joblib.load(ANOMALY_MODEL_PATH)
    except Exception:
        return None


@st.cache_data
def load_csv_safe(path_str: str) -> pd.DataFrame | None:
    """Safely read a CSV file by path string."""
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def get_artifact_status() -> List[Dict[str, str]]:
    """Return live readiness rows for core datasets, models, and reports."""
    entries = [
        ("Raw UCI Dataset", RAW_DATA_PATH),
        ("Processed Dataset", PROCESSED_DATA_PATH),
        ("Holdout Test Split", TEST_SPLIT_PATH),
        ("Anomaly Scored Dataset", ANOMALY_RESULTS_CSV),
        ("Validation Summary", VALIDATION_REPORT_PATH),
        ("Best Classifier Pipeline", BEST_MODEL_PATH),
        ("Model Metadata & Stats", MODEL_METADATA_PATH),
        ("Isolation Forest Pipeline", ANOMALY_MODEL_PATH),
        ("Classification Reports", CLASSIFICATION_REPORTS_JSON),
        ("Feature Importance Summary", FEATURE_IMPORTANCE_CSV),
        ("Kruskal-Wallis Test Table", KRUSKAL_CSV),
        ("Investigation Report (MD)", RCA_REPORT_MD),
    ]
    return [
        {
            "Artifact": name,
            "Status": "Available" if path.exists() else "Missing",
            "Location": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        }
        for name, path in entries
    ]


def build_median_template_df(feature_cols: List[str], metadata: Dict[str, Any] | None) -> pd.DataFrame:
    """Generate a single-row CSV template initialized to training-set medians."""
    stats = (metadata or {}).get("feature_summary_stats", {})
    row = {col: round(float(stats.get(col, {}).get("median", 0.0)), 4) for col in feature_cols}
    return pd.DataFrame([row])


def check_out_of_range_features(
    values: Dict[str, float],
    metadata: Dict[str, Any] | None,
) -> List[Dict[str, Any]]:
    """Compare single-record input values against observed training min/max ranges."""
    stats = (metadata or {}).get("feature_summary_stats", {})
    warnings: List[Dict[str, Any]] = []
    for col, val in values.items():
        if col not in stats:
            continue
        f_min = float(stats[col]["min"])
        f_max = float(stats[col]["max"])
        if val < f_min or val > f_max:
            direction = "below training min" if val < f_min else "above training max"
            warnings.append(
                {
                    "Feature": col,
                    "Input Value": round(float(val), 4),
                    "Train Min": round(f_min, 4),
                    "Train Max": round(f_max, 4),
                    "Flag": direction,
                }
            )
    return warnings


def check_batch_out_of_range(
    upload_df: pd.DataFrame,
    feature_cols: List[str],
    metadata: Dict[str, Any] | None,
) -> pd.DataFrame:
    """Count rows falling outside observed training min/max bounds per feature."""
    stats = (metadata or {}).get("feature_summary_stats", {})
    rows = []
    for col in feature_cols:
        if col not in upload_df.columns or col not in stats:
            continue
        series = pd.to_numeric(upload_df[col], errors="coerce")
        f_min = float(stats[col]["min"])
        f_max = float(stats[col]["max"])
        below = int((series < f_min).sum())
        above = int((series > f_max).sum())
        if below > 0 or above > 0:
            rows.append(
                {
                    "Feature": col,
                    "Below Train Min": below,
                    "Above Train Max": above,
                    "Train Min": round(f_min, 4),
                    "Train Max": round(f_max, 4),
                }
            )
    return pd.DataFrame(rows)


def compute_record_deviation_profile(
    record: pd.Series,
    full_df: pd.DataFrame,
    feature_cols: List[str] = CONTINUOUS_ANOMALY_FEATURES,
) -> pd.DataFrame:
    """Compute exact z-scores comparing one record against full dataset & its fault class."""
    fault_label = str(record.get(TARGET_COLUMN_NAME, ""))
    class_subset = (
        full_df.loc[full_df[TARGET_COLUMN_NAME] == fault_label]
        if fault_label and TARGET_COLUMN_NAME in full_df.columns
        else pd.DataFrame()
    )

    rows = []
    for col in feature_cols:
        if col not in record.index or col not in full_df.columns:
            continue
        val = float(record[col])
        g_mean = float(full_df[col].mean())
        g_median = float(full_df[col].median())
        g_std = float(full_df[col].std(ddof=0))
        z_global = (val - g_mean) / g_std if g_std > 0 else 0.0

        if not class_subset.empty:
            c_mean = float(class_subset[col].mean())
            c_std = float(class_subset[col].std(ddof=0))
            z_class = (val - c_mean) / c_std if c_std > 0 else 0.0
        else:
            c_mean, z_class = np.nan, np.nan

        rows.append(
            {
                "feature": col,
                "record_value": round(val, 4),
                "dataset_mean": round(g_mean, 4),
                "dataset_median": round(g_median, 4),
                "z_vs_dataset": round(z_global, 3),
                "abs_z_dataset": round(abs(z_global), 3),
                "class_mean": round(c_mean, 4) if pd.notna(c_mean) else None,
                "z_vs_class": round(z_class, 3) if pd.notna(z_class) else None,
            }
        )
    return pd.DataFrame(rows).sort_values("abs_z_dataset", ascending=False).reset_index(drop=True)


def compute_strong_correlations(corr_df: pd.DataFrame, threshold: float = 0.70) -> pd.DataFrame:
    """Return upper-triangle correlation pairs with |r| >= threshold, sorted descending."""
    cols = list(corr_df.columns)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_df.iloc[i, j])
            if abs(val) >= threshold:
                pairs.append(
                    {
                        "Feature A": cols[i],
                        "Feature B": cols[j],
                        "Pearson r": round(val, 4),
                        "Strength": "Very Strong" if abs(val) >= 0.85 else "Strong" if abs(val) >= 0.70 else "Moderate",
                    }
                )
    if not pairs:
        return pd.DataFrame(columns=["Feature A", "Feature B", "Pearson r", "Strength"])
    return pd.DataFrame(pairs).sort_values("Pearson r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def build_command_center_observations(
    val_report: Dict[str, Any] | None,
    anomaly_summary: Dict[str, Any] | None,
    model_meta: Dict[str, Any] | None,
    rca_summary: Dict[str, Any] | None,
) -> List[str]:
    """Generate concise, strictly data-grounded investigation observations."""
    notes: List[str] = []
    if val_report:
        counts = val_report.get("class_counts", {})
        if counts:
            top_cls = max(counts, key=counts.get)
            low_cls = min(counts, key=counts.get)
            ratio = val_report.get("imbalance_ratio_max_to_min")
            ratio_txt = f" ({ratio:.2f}:1 max-to-min imbalance)" if ratio is not None else ""
            notes.append(
                f"<strong>Class imbalance:</strong> <code>{top_cls}</code> is the largest category "
                f"({counts[top_cls]:,} samples, {val_report['class_percentages'][top_cls]:.2f}%), while "
                f"<code>{low_cls}</code> has {counts[low_cls]:,} samples ({val_report['class_percentages'][low_cls]:.2f}%)"
                f"{ratio_txt}. Macro F1 is therefore tracked alongside accuracy."
            )
        notes.append(
            f"<strong>Data integrity:</strong> {val_report['total_missing_values']} missing values, "
            f"{val_report['duplicate_row_count']} exact duplicates, and "
            f"{val_report['target_row_sum_not_equal_to_1']} invalid target encodings detected across "
            f"{val_report['row_count']:,} records."
        )

    if anomaly_summary:
        by_fault = anomaly_summary.get("anomaly_by_fault_type", [])
        if by_fault:
            top_anom = max(by_fault, key=lambda r: float(r["anomaly_pct"]))
            zero_classes = [r["fault_type"] for r in by_fault if int(r["anomaly_count"]) == 0]
            zero_txt = (
                f" No records were flagged in {', '.join(f'<code>{c}</code>' for c in zero_classes)}."
                if zero_classes
                else ""
            )
            notes.append(
                f"<strong>Anomaly concentration:</strong> Isolation Forest flagged "
                f"{anomaly_summary['anomaly_count']:,} unusual records ({anomaly_summary['anomaly_percentage']:.2f}%). "
                f"<code>{top_anom['fault_type']}</code> shows the highest flagged share "
                f"({top_anom['anomaly_count']}/{top_anom['total_samples']}, {top_anom['anomaly_pct']:.2f}%).{zero_txt}"
            )

    if model_meta:
        best_name = model_meta["best_model_name"]
        best_cv = model_meta["best_model_metrics"]["cv_f1_macro_mean"]
        best_test = model_meta["best_model_metrics"]["test_f1_macro"]
        all_models = model_meta.get("all_model_metrics", [])
        top_test_entry = max(all_models, key=lambda m: float(m["test_f1_macro"])) if all_models else None
        if top_test_entry and top_test_entry["model"] != best_name:
            notes.append(
                f"<strong>CV vs. test selection:</strong> <code>{best_name}</code> leads 5-fold CV Macro F1 "
                f"({best_cv:.4f}) and is deployed; <code>{top_test_entry['model']}</code> scored slightly higher "
                f"on the single {model_meta['n_test_samples']}-row holdout test split "
                f"({top_test_entry['test_f1_macro']:.4f} vs. {best_test:.4f})."
            )
        else:
            notes.append(
                f"<strong>Model selection:</strong> <code>{best_name}</code> leads both CV Macro F1 "
                f"({best_cv:.4f}) and held-out test Macro F1 ({best_test:.4f})."
            )

    if rca_summary and rca_summary.get("top_5_permutation_features"):
        top_perm = rca_summary["top_5_permutation_features"][0]
        notes.append(
            f"<strong>Top discriminatory feature:</strong> <code>{top_perm['feature']}</code> produces the largest "
            f"permutation drop in held-out macro F1 ({top_perm['permutation_importance_mean']:.4f} &plusmn; "
            f"{top_perm['permutation_importance_std']:.4f}). All {rca_summary['significant_kruskal_features_count']} of "
            f"{rca_summary['total_features_tested']} features differ across classes (Kruskal-Wallis, alpha = 0.05)."
        )

    return notes


__all__ = [
    "ANOMALY_BY_FAULT_CSV",
    "ANOMALY_MODEL_PATH",
    "ANOMALY_RESULTS_CSV",
    "ANOMALY_SUMMARY_JSON",
    "BEST_MODEL_PATH",
    "CLASSIFICATION_REPORTS_JSON",
    "CLASSWISE_MEANS_CSV",
    "CLASSWISE_ZSCORES_CSV",
    "CONTINUOUS_ANOMALY_FEATURES",
    "EDA_SUMMARY_JSON",
    "FEATURE_COLUMNS",
    "FEATURE_IMPORTANCE_CSV",
    "FIGURES_DIR",
    "KRUSKAL_CSV",
    "MODEL_COMPARISON_CSV",
    "MODEL_METADATA_PATH",
    "PROCESSED_DATA_PATH",
    "PROJECT_ROOT",
    "RAW_DATA_PATH",
    "RAW_METADATA_PATH",
    "RCA_REPORT_MD",
    "RCA_SUMMARY_JSON",
    "TEST_SPLIT_PATH",
    "VALIDATION_REPORT_PATH",
    "build_command_center_observations",
    "build_median_template_df",
    "check_batch_out_of_range",
    "check_out_of_range_features",
    "compute_record_deviation_profile",
    "compute_strong_correlations",
    "get_artifact_status",
    "load_anomaly_pipeline",
    "load_classifier_bundle",
    "load_csv_safe",
    "load_json_safe",
    "load_text_safe",
]
