"""Workspace 1: Quality Inspection Command Center."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.charts import fault_distribution_chart, steel_type_composition_chart
from dashboard.data_loader import (
    ANOMALY_BY_FAULT_CSV,
    ANOMALY_SUMMARY_JSON,
    MODEL_METADATA_PATH,
    PROCESSED_DATA_PATH,
    RAW_METADATA_PATH,
    RCA_SUMMARY_JSON,
    VALIDATION_REPORT_PATH,
    build_command_center_observations,
    get_artifact_status,
    load_csv_safe,
    load_json_safe,
)
from dashboard.theme import (
    render_callout,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_panel_list,
    render_section,
)
from src.preprocessing import TARGET_COLUMN_NAME


def render_command_center() -> None:
    """Render the Quality Inspection Command Center workspace."""
    val_report = load_json_safe(VALIDATION_REPORT_PATH)
    raw_meta = load_json_safe(RAW_METADATA_PATH)
    model_meta = load_json_safe(MODEL_METADATA_PATH)
    anomaly_summary = load_json_safe(ANOMALY_SUMMARY_JSON)
    rca_summary = load_json_safe(RCA_SUMMARY_JSON)
    processed_df = load_csv_safe(str(PROCESSED_DATA_PATH))
    anomaly_by_fault = load_csv_safe(str(ANOMALY_BY_FAULT_CSV))

    render_page_header(
        eyebrow="Workspace 1 / Command Center",
        title="Quality Inspection Command Center",
        subtitle=(
            "Consolidated dataset snapshot, defect category distribution, unsupervised anomaly overview, "
            "and active model readiness derived strictly from saved UCI Steel Plates Faults artifacts."
        ),
        badge_text="UCI ID 198 · 7 Fault Classes",
    )

    if processed_df is None or val_report is None:
        render_empty_state(
            "Pipeline Artifacts Missing",
            "Processed data or validation summary files were not found. Run the pipeline from the project root.",
            command="python -m src.run_pipeline",
        )
        return

    top_class = max(val_report["class_counts"], key=val_report["class_counts"].get)
    top_count = int(val_report["class_counts"][top_class])
    top_pct = float(val_report["class_percentages"][top_class])

    render_metric_strip(
        [
            {
                "label": "Total Records",
                "value": f"{val_report['row_count']:,}",
                "note": f"{val_report['total_missing_values']} missing · {val_report['duplicate_row_count']} duplicates",
                "accent": "teal",
            },
            {
                "label": "Measurement Features",
                "value": str(val_report["expected_feature_count"]),
                "note": "25 continuous · 2 steel-type binary",
                "accent": "navy",
            },
            {
                "label": "Largest Defect Class",
                "value": top_class,
                "note": f"{top_count:,} records ({top_pct:.2f}%)",
                "accent": "slate",
            },
            {
                "label": "Flagged Unusual Patterns",
                "value": f"{anomaly_summary['anomaly_count']:,}" if anomaly_summary else "Pending",
                "note": (
                    f"{anomaly_summary['anomaly_percentage']:.2f}% via Isolation Forest"
                    if anomaly_summary
                    else "Run anomaly detection"
                ),
                "accent": "amber",
            },
            {
                "label": "Deployed Model CV F1",
                "value": (
                    f"{model_meta['best_model_metrics']['cv_f1_macro_mean']:.4f}"
                    if model_meta
                    else "Pending"
                ),
                "note": model_meta["best_model_name"] if model_meta else "Run training",
                "accent": "navy",
            },
        ]
    )

    col_left, col_right = st.columns([1.22, 1], gap="medium")
    with col_left:
        st.altair_chart(fault_distribution_chart(processed_df, TARGET_COLUMN_NAME), width="stretch")
    with col_right:
        if "steel_type" in processed_df.columns:
            st.altair_chart(steel_type_composition_chart(processed_df, TARGET_COLUMN_NAME), width="stretch")

    render_section(
        "Class Counts, Shares & Anomaly Exposure",
        "Combined breakdown across all seven mutually exclusive target categories.",
    )
    summary_df = (
        processed_df.groupby(TARGET_COLUMN_NAME)
        .size()
        .reset_index(name="Count")
        .sort_values("Count", ascending=False)
    )
    summary_df["Share (%)"] = (summary_df["Count"] / len(processed_df) * 100).round(2)
    if anomaly_by_fault is not None and not anomaly_by_fault.empty:
        summary_df = summary_df.merge(
            anomaly_by_fault[["fault_type", "anomaly_count", "anomaly_pct"]],
            left_on=TARGET_COLUMN_NAME,
            right_on="fault_type",
            how="left",
        ).drop(columns=["fault_type"])
        summary_df = summary_df.rename(
            columns={
                TARGET_COLUMN_NAME: "Defect Category",
                "anomaly_count": "Flagged Unusual",
                "anomaly_pct": "Anomaly Rate (%)",
            }
        )
    else:
        summary_df = summary_df.rename(columns={TARGET_COLUMN_NAME: "Defect Category"})

    st.dataframe(summary_df, width="stretch", hide_index=True)

    obs_col, scope_col = st.columns([1.25, 1], gap="medium")
    with obs_col:
        observations = build_command_center_observations(val_report, anomaly_summary, model_meta, rca_summary)
        render_panel_list("Data-Driven Observations", observations)
    with scope_col:
        creators = ", ".join(raw_meta["creators"]) if raw_meta and raw_meta.get("creators") else "M Buscema, S Terzi, W Tastle"
        year = str(raw_meta["year_of_dataset_creation"]) if raw_meta and raw_meta.get("year_of_dataset_creation") else "2010"
        render_panel_list(
            "Dataset Disclosure & Boundaries",
            [
                f"<strong>Source:</strong> UCI Steel Plates Faults (ID: 198, {year}). Creators: {creators}.",
                "<strong>Not time-series:</strong> No production dates, shifts, machine IDs, operators, batch costs, or rejected-lot counts exist.",
                "<strong>Interpretive caution:</strong> Feature patterns represent statistical associations only, not confirmed physical root causes.",
                "<strong>Anomaly semantics:</strong> Isolation Forest flags unusual multivariate feature vectors, not verified physical defects.",
            ],
        )

    render_section(
        "Platform Data & Model Readiness",
        "Operational verification across saved datasets, trained pipelines, and analytical reports.",
    )
    tab_status, tab_checks = st.tabs(["Artifact Readiness", "Schema & Integrity Checks"])
    with tab_status:
        rows = get_artifact_status()
        available = sum(1 for r in rows if r["Status"] == "Available")
        st.caption(f"{available} of {len(rows)} artifacts available locally.")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with tab_checks:
        checks = [
            ("Raw dataset records", f"{val_report['row_count']:,}"),
            ("Processed records after cleaning", f"{val_report.get('cleaning_summary', {}).get('rows_final', val_report['row_count']):,}"),
            ("Missing values (raw)", str(val_report["total_missing_values"])),
            ("Infinite numeric values", str(val_report["infinite_values_count"])),
            ("Exact duplicate rows", str(val_report["duplicate_row_count"])),
            ("One-hot target rows with sum != 1", str(val_report["target_row_sum_not_equal_to_1"])),
            ("Steel-type indicator violations (A300 + A400 != 1)", str(val_report["steel_type_indicator_issues"])),
            ("Invalid X coordinate bounds (X_Max < X_Min)", str(val_report["x_max_lt_x_min_count"])),
            ("Invalid Y coordinate bounds (Y_Max < Y_Min)", str(val_report["y_max_lt_y_min_count"])),
        ]
        st.dataframe(
            pd.DataFrame(checks, columns=["Validation Check", "Observed Result"]),
            width="stretch",
            hide_index=True,
        )

    if model_meta:
        render_callout(
            "Model Governance",
            (
                f"Active classifier is {model_meta['best_model_name']}, chosen via {model_meta['selection_criterion']}. "
                f"Train/test split: {model_meta['n_train_samples']:,} / {model_meta['n_test_samples']:,} stratified rows "
                f"(random_state={model_meta['random_state']})."
            ),
            variant="neutral",
        )
