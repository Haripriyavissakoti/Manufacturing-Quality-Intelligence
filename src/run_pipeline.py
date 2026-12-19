"""End-to-end runner for the Manufacturing Quality Intelligence project.

Executes every stage in sequence:
1. Download, validate, clean, and save dataset (raw & processed).
2. Run Exploratory Data Analysis and generate charts.
3. Train, tune, evaluate, and save classification models.
4. Run Isolation Forest anomaly detection and save results.
5. Run root cause investigation / statistical explainability analysis.
6. Export Power BI-ready CSV datasets into ``data/processed/powerbi/``.

Usage from project root:
    python -m src.run_pipeline
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.anomaly_detection import run_anomaly_detection
from src.eda import run_eda
from src.preprocessing import DATA_PROCESSED_DIR, REPORTS_DIR, TARGET_COLUMN_NAME, run_preprocessing
from src.root_cause_analysis import run_root_cause_analysis
from src.train_model import train_and_evaluate

logger = logging.getLogger(__name__)
POWERBI_DIR = DATA_PROCESSED_DIR / "powerbi"


def export_powerbi_tables(anomaly_df: pd.DataFrame) -> None:
    """Create clean, Power BI-ready CSV tables with zero fabricated records."""
    POWERBI_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fact table combining cleaned features, fault category, and anomaly outputs.
    fact_path = POWERBI_DIR / "steel_plates_powerbi.csv"
    anomaly_df.to_csv(fact_path, index=False)

    # 2. Fault category summary table for KPI cards and comparisons.
    fault_summary = (
        anomaly_df.groupby(TARGET_COLUMN_NAME)
        .agg(
            sample_count=("sample_id", "count"),
            anomaly_count=("is_anomaly", "sum"),
            avg_plate_thickness=("Steel_Plate_Thickness", "mean"),
            avg_conveyer_length=("Length_of_Conveyer", "mean"),
            avg_log_area=("LogOfAreas", "mean"),
            avg_luminosity_index=("Luminosity_Index", "mean"),
        )
        .reset_index()
    )
    fault_summary["share_pct"] = (fault_summary["sample_count"] / len(anomaly_df) * 100).round(2)
    fault_summary["anomaly_rate_pct"] = (fault_summary["anomaly_count"] / fault_summary["sample_count"] * 100).round(2)
    fault_summary = fault_summary.sort_values("sample_count", ascending=False)
    fault_summary.to_csv(POWERBI_DIR / "fault_summary_powerbi.csv", index=False)

    # 3. Copy model comparison & feature importance tables into Power BI folder.
    for filename in ["model_comparison.csv", "feature_importance_summary.csv", "kruskal_wallis_feature_tests.csv"]:
        src_path = REPORTS_DIR / filename
        if src_path.exists():
            pd.read_csv(src_path).to_csv(POWERBI_DIR / filename, index=False)

    logger.info("Exported Power BI-ready CSV tables to %s", POWERBI_DIR)


def main() -> None:
    """Run all pipeline stages sequentially."""
    print("Stage 1/6: Downloading, validating, and preprocessing UCI Steel Plates Faults...")
    processed_df, validation = run_preprocessing()

    print("Stage 2/6: Running Exploratory Data Analysis & saving figures...")
    run_eda()

    print("Stage 3/6: Training & comparing ML classification models...")
    model_meta = train_and_evaluate(processed_df)

    print("Stage 4/6: Running Isolation Forest anomaly detection...")
    anomaly_df, anomaly_summary = run_anomaly_detection(processed_df)

    print("Stage 5/6: Running statistical root cause investigation...")
    run_root_cause_analysis()

    print("Stage 6/6: Exporting Power BI-ready datasets...")
    export_powerbi_tables(anomaly_df)

    print("\n=== Pipeline Completed Successfully ===")
    print(f"Raw rows: {validation['row_count']} | Processed rows: {len(processed_df)}")
    print(f"Best model (CV Macro F1): {model_meta['best_model_name']}")
    print(f"Best model test macro F1: {model_meta['best_model_metrics']['test_f1_macro']}")
    print(f"Best model test accuracy: {model_meta['best_model_metrics']['test_accuracy']}")
    print(f"Anomalies flagged: {anomaly_summary['anomaly_count']} ({anomaly_summary['anomaly_percentage']}%)")


if __name__ == "__main__":
    main()
