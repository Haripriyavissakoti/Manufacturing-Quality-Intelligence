"""Workspace 3: Anomaly Investigation Center."""

from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.charts import (
    anomaly_rate_by_fault_chart,
    anomaly_score_histogram,
    record_deviation_chart,
)
from dashboard.data_loader import (
    ANOMALY_BY_FAULT_CSV,
    ANOMALY_RESULTS_CSV,
    ANOMALY_SUMMARY_JSON,
    CONTINUOUS_ANOMALY_FEATURES,
    MODEL_METADATA_PATH,
    build_median_template_df,
    compute_record_deviation_profile,
    load_anomaly_pipeline,
    load_csv_safe,
    load_json_safe,
)
from dashboard.theme import (
    render_callout,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section,
)
from src.anomaly_detection import score_dataframe
from src.preprocessing import TARGET_COLUMN_NAME


def render_anomaly_center() -> None:
    """Render the Anomaly Investigation Center workspace."""
    render_page_header(
        eyebrow="Workspace 3 / Investigation",
        title="Anomaly Investigation Center",
        subtitle=(
            "Investigate statistically unusual plate measurement profiles ranked by Isolation Forest "
            "decision score. Filter the queue, inspect individual feature deviations, or score external CSVs."
        ),
        badge_text="Unsupervised · 25 Continuous Features",
    )

    render_callout(
        "Analytical Interpretation Warning",
        (
            "Isolation Forest identifies records whose numeric measurements are rare or isolated relative "
            "to the bulk of the dataset. An anomaly flag does NOT prove a physical defect, scrap event, "
            "or machine failure — it prioritizes unusual patterns for secondary analyst inspection."
        ),
        variant="info",
    )

    anomaly_df = load_csv_safe(str(ANOMALY_RESULTS_CSV))
    summary = load_json_safe(ANOMALY_SUMMARY_JSON)
    by_fault_df = load_csv_safe(str(ANOMALY_BY_FAULT_CSV))
    pipeline = load_anomaly_pipeline()
    model_meta = load_json_safe(MODEL_METADATA_PATH)

    if anomaly_df is None or anomaly_df.empty:
        render_empty_state(
            "Anomaly Results Missing",
            "Run the anomaly detection module to score the processed dataset and enable investigation workflows.",
            command="python -m src.anomaly_detection",
        )
        return

    render_metric_strip(
        [
            {
                "label": "Records Screened",
                "value": f"{len(anomaly_df):,}",
                "note": "Full UCI processed dataset",
                "accent": "navy",
            },
            {
                "label": "Flagged Unusual",
                "value": f"{int(anomaly_df['is_anomaly'].sum()):,}",
                "note": f"Contamination: {summary['contamination_parameter'] if summary else 'N/A'}",
                "accent": "crimson",
            },
            {
                "label": "Flagged Rate",
                "value": f"{anomaly_df['is_anomaly'].mean() * 100:.2f}%",
                "note": f"{int((anomaly_df['is_anomaly'] == 0).sum()):,} normal observations",
                "accent": "amber",
            },
            {
                "label": "Lowest Score Observed",
                "value": f"{float(anomaly_df['anomaly_score'].min()):.4f}",
                "note": "Lower = more isolated",
                "accent": "slate",
            },
        ]
    )

    tab_queue, tab_overview, tab_external = st.tabs(
        ["Investigation Queue & Record Inspector", "Distribution & Fault Rates", "Score External CSV"]
    )

    with tab_queue:
        # Filter bar
        f1, f2, f3, f4 = st.columns([1.1, 1.3, 0.9, 1.1])
        status_filter = f1.selectbox(
            "Anomaly Status",
            options=["Flagged Unusual Only", "All Records", "Normal Only"],
            index=0,
        )
        fault_opts = sorted(anomaly_df[TARGET_COLUMN_NAME].unique().tolist())
        selected_faults = f2.multiselect("Defect Category", options=fault_opts, default=fault_opts)
        steel_opts = sorted(anomaly_df["steel_type"].unique().tolist()) if "steel_type" in anomaly_df.columns else []
        selected_steel = (
            f3.multiselect("Steel Type", options=steel_opts, default=steel_opts)
            if steel_opts
            else []
        )
        score_min = math.floor(float(anomaly_df["anomaly_score"].min()) * 1000) / 1000
        score_max = math.ceil(float(anomaly_df["anomaly_score"].max()) * 1000) / 1000
        max_score_cutoff = f4.slider(
            "Max Anomaly Score",
            min_value=score_min,
            max_value=score_max,
            value=score_max,
            step=0.005,
        )

        filtered = anomaly_df.copy()
        if status_filter == "Flagged Unusual Only":
            filtered = filtered[filtered["is_anomaly"] == 1]
        elif status_filter == "Normal Only":
            filtered = filtered[filtered["is_anomaly"] == 0]
        filtered = filtered[filtered[TARGET_COLUMN_NAME].isin(selected_faults)]
        if selected_steel and "steel_type" in filtered.columns:
            filtered = filtered[filtered["steel_type"].isin(selected_steel)]
        filtered = filtered[filtered["anomaly_score"] <= max_score_cutoff]
        filtered = filtered.sort_values("anomaly_score", ascending=True).reset_index(drop=True)

        if filtered.empty:
            render_callout(
                "No Matching Records",
                "Relax the anomaly status, defect category, steel type, or score threshold filters above.",
                variant="warning",
            )
        else:
            filtered["score_rank"] = np.arange(1, len(filtered) + 1)
            q_col1, q_col2 = st.columns([2.2, 1])
            with q_col1:
                st.caption(f"Showing {len(filtered):,} record(s), ranked from most unusual (lowest score) to least unusual.")
            with q_col2:
                st.download_button(
                    "Export Filtered Queue (CSV)",
                    data=filtered.to_csv(index=False).encode("utf-8"),
                    file_name="steelsight_anomaly_queue.csv",
                    mime="text/csv",
                    width="stretch",
                )

            display_cols = [
                c
                for c in [
                    "score_rank",
                    "sample_id",
                    "anomaly_label",
                    "anomaly_score",
                    TARGET_COLUMN_NAME,
                    "steel_type",
                    "Steel_Plate_Thickness",
                    "Length_of_Conveyer",
                    "Pixels_Areas",
                    "LogOfAreas",
                    "Luminosity_Index",
                    "Orientation_Index",
                ]
                if c in filtered.columns
            ]
            st.dataframe(
                filtered[display_cols].rename(
                    columns={
                        "score_rank": "Rank",
                        "sample_id": "Sample ID",
                        "anomaly_label": "Status",
                        "anomaly_score": "Score",
                        TARGET_COLUMN_NAME: "Known Fault",
                        "steel_type": "Steel Type",
                    }
                ),
                width="stretch",
                hide_index=True,
                height=280,
            )

            # Individual Record Inspector
            render_section(
                "Individual Record Inspector",
                "Select a record from the filtered queue to compare its measurements against the full dataset and its known fault class.",
            )
            sample_ids = filtered["sample_id"].tolist()
            label_lookup = {
                row.sample_id: f"Sample #{int(row.sample_id)} — {getattr(row, TARGET_COLUMN_NAME)} | Score: {row.anomaly_score:.5f}"
                for row in filtered[["sample_id", TARGET_COLUMN_NAME, "anomaly_score"]].itertuples(index=False)
            }
            selected_id = st.selectbox(
                "Inspect Sample ID",
                options=sample_ids,
                format_func=lambda sid: label_lookup[sid],
            )
            record = filtered.loc[filtered["sample_id"] == selected_id].iloc[0]
            global_pct_rank = float((anomaly_df["anomaly_score"] <= record["anomaly_score"]).mean() * 100)

            st.markdown(
                f'<div class="ss-result-banner">'
                f'<div><div class="ss-result-label">Inspecting Record</div>'
                f'<div class="ss-result-title">Sample #{int(record["sample_id"])} · {html.escape(str(record["anomaly_label"]))}</div></div>'
                f'<div class="ss-result-meta">'
                f'<div><div class="ss-result-label">Decision Score</div>'
                f'<div class="ss-result-stat-val">{float(record["anomaly_score"]):.5f}</div></div>'
                f'<div><div class="ss-result-label">Score Percentile</div>'
                f'<div class="ss-result-stat-val">{global_pct_rank:.1f}%</div></div>'
                f'<div><div class="ss-result-label">Known Fault</div>'
                f'<div class="ss-result-stat-val">{html.escape(str(record[TARGET_COLUMN_NAME]))}</div></div>'
                f'<div><div class="ss-result-label">Steel Type</div>'
                f'<div class="ss-result-stat-val">{html.escape(str(record.get("steel_type", "N/A")))}</div></div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            profile_df = compute_record_deviation_profile(record, anomaly_df, CONTINUOUS_ANOMALY_FEATURES)
            top_n = st.slider("Number of most-deviating features to plot", min_value=6, max_value=20, value=12, step=2)

            p_chart, p_tbl = st.columns([1.2, 1], gap="medium")
            with p_chart:
                st.altair_chart(record_deviation_chart(profile_df, top_n=top_n), width="stretch")
            with p_tbl:
                st.caption("All 25 continuous features sorted by |Z-score| vs full dataset average.")
                st.dataframe(
                    profile_df.drop(columns=["abs_z_dataset"]).rename(
                        columns={
                            "feature": "Feature",
                            "record_value": "Record",
                            "dataset_mean": "Dataset Mean",
                            "dataset_median": "Median",
                            "z_vs_dataset": "Z (Dataset)",
                            "class_mean": "Class Mean",
                            "z_vs_class": "Z (Class)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                    height=330,
                )

    with tab_overview:
        c_hist, c_rate = st.columns([1.1, 1], gap="medium")
        with c_hist:
            st.altair_chart(anomaly_score_histogram(anomaly_df), width="stretch")
        with c_rate:
            if by_fault_df is not None and not by_fault_df.empty:
                st.altair_chart(anomaly_rate_by_fault_chart(by_fault_df), width="stretch")

        if by_fault_df is not None and not by_fault_df.empty:
            render_section("Flagged Observations by Known Defect Category")
            st.dataframe(
                by_fault_df.rename(
                    columns={
                        "fault_type": "Defect Category",
                        "total_samples": "Total Records",
                        "anomaly_count": "Flagged Unusual",
                        "anomaly_pct": "Flagged Rate (%)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    with tab_external:
        if pipeline is None:
            render_empty_state(
                "Isolation Forest Pipeline Missing",
                "Run anomaly detection to generate models/isolation_forest_pipeline.joblib before scoring external CSVs.",
                command="python -m src.anomaly_detection",
            )
            return

        render_section(
            "Score External Measurement CSV",
            f"Upload a CSV containing all {len(CONTINUOUS_ANOMALY_FEATURES)} required continuous numeric features.",
        )
        t_left, t_right = st.columns([1, 2])
        with t_left:
            tpl = build_median_template_df(CONTINUOUS_ANOMALY_FEATURES, model_meta)
            st.download_button(
                "Download Anomaly Input Template",
                data=tpl.to_csv(index=False).encode("utf-8"),
                file_name="steelsight_anomaly_template.csv",
                mime="text/csv",
                width="stretch",
            )
        with t_right:
            with st.expander("View required 25 column names"):
                st.write(", ".join(CONTINUOUS_ANOMALY_FEATURES))

        uploaded = st.file_uploader("Upload CSV for anomaly scoring", type=["csv"], key="anom_ext_uploader")
        if uploaded is not None:
            try:
                ext_df = pd.read_csv(uploaded)
                if ext_df.empty:
                    st.error("Uploaded CSV contains no rows.")
                    return
                scored = score_dataframe(ext_df, pipeline, CONTINUOUS_ANOMALY_FEATURES)
                flagged = int(scored["is_anomaly"].sum())
                render_metric_strip(
                    [
                        {"label": "Rows Scored", "value": f"{len(scored):,}", "accent": "navy"},
                        {"label": "Flagged Unusual", "value": f"{flagged:,}", "accent": "crimson"},
                        {"label": "Flagged Rate", "value": f"{flagged / len(scored) * 100:.2f}%", "accent": "amber"},
                    ]
                )
                st.altair_chart(anomaly_score_histogram(scored, height=250), width="stretch")
                st.dataframe(scored.sort_values("anomaly_score", ascending=True), width="stretch", hide_index=True)
                st.download_button(
                    "Download Scored CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="steelsight_external_anomaly_scores.csv",
                    mime="text/csv",
                )
            except ValueError as exc:
                st.error(f"Validation error: {exc}")
            except Exception as exc:
                st.error(f"Could not score uploaded file: {exc}")
