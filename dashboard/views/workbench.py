"""Workspace 2: Defect Classification Workbench."""

from __future__ import annotations

import html
from typing import Dict, List

import pandas as pd
import streamlit as st

from dashboard.charts import fault_distribution_chart, probability_breakdown_chart
from dashboard.data_loader import (
    PROCESSED_DATA_PATH,
    TEST_SPLIT_PATH,
    build_median_template_df,
    check_batch_out_of_range,
    check_out_of_range_features,
    load_classifier_bundle,
    load_csv_safe,
)
from dashboard.theme import (
    render_callout,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section,
)
from src.predict import predict_batch, predict_single
from src.preprocessing import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS, TARGET_COLUMN_NAME

FEATURE_GROUPS: List[tuple[str, List[str]]] = [
    (
        "Spatial Bounding Box & Defect Area",
        [
            "X_Minimum",
            "X_Maximum",
            "Y_Minimum",
            "Y_Maximum",
            "Pixels_Areas",
            "X_Perimeter",
            "Y_Perimeter",
        ],
    ),
    (
        "Luminosity, Conveyer & Plate Properties",
        [
            "Sum_of_Luminosity",
            "Minimum_of_Luminosity",
            "Maximum_of_Luminosity",
            "Length_of_Conveyer",
            "Steel_Plate_Thickness",
            "TypeOfSteel_A300",
            "TypeOfSteel_A400",
            "Luminosity_Index",
        ],
    ),
    (
        "Shape, Edge & Transformed Indices",
        [
            "Edges_Index",
            "Empty_Index",
            "Square_Index",
            "Outside_X_Index",
            "Edges_X_Index",
            "Edges_Y_Index",
            "Outside_Global_Index",
            "LogOfAreas",
            "Log_X_Index",
            "Log_Y_Index",
            "Orientation_Index",
            "SigmoidOfAreas",
        ],
    ),
]


def _seed_input_state(values: Dict[str, float]) -> None:
    """Write preset feature values into Streamlit session state widgets."""
    for feat in FEATURE_COLUMNS:
        key = f"wb_feat_{feat}"
        if feat in ("TypeOfSteel_A300", "TypeOfSteel_A400"):
            st.session_state[key] = int(round(float(values[feat])))
        else:
            st.session_state[key] = float(values[feat])


def render_classification_workbench() -> None:
    """Render the Defect Classification Workbench workspace."""
    render_page_header(
        eyebrow="Workspace 2 / Inference",
        title="Defect Classification Workbench",
        subtitle=(
            "Run single-record or batch CSV classification across all 27 validated UCI inspection features. "
            "Inputs are checked against observed training-set bounds and logical coordinate constraints."
        ),
        badge_text="27 Features · 7 Classes",
    )

    model, metadata = load_classifier_bundle()
    if model is None or metadata is None:
        render_empty_state(
            "Trained Classifier Unavailable",
            "Model artifacts were not found. Run the training pipeline from the project root first.",
            command="python -m src.run_pipeline",
        )
        return

    stats = metadata.get("feature_summary_stats", {})
    medians = {feat: float(stats.get(feat, {}).get("median", 0.0)) for feat in FEATURE_COLUMNS}
    has_proba = hasattr(model, "predict_proba")

    render_callout(
        f"Active Pipeline: {metadata['best_model_name']}",
        (
            f"Selected by {metadata['selection_criterion']}. "
            f"Probability estimates {'enabled' if has_proba else 'not supported by this model'}. "
            "All feature defaults initialize to training-split medians."
        ),
        variant="info",
    )

    tab_single, tab_batch, tab_ref = st.tabs(
        ["Single-Record Classification", "Batch CSV Prediction", "Feature Reference & Bounds"]
    )

    with tab_single:
        holdout_df = load_csv_safe(str(TEST_SPLIT_PATH))
        processed_df = load_csv_safe(str(PROCESSED_DATA_PATH))

        # Preset loader so analysts can inspect real records from the dataset
        with st.container():
            p_col1, p_col2, p_col3 = st.columns([1.4, 0.8, 0.8])
            preset_source = "Holdout Test Split (Unseen)" if holdout_df is not None else "Processed Dataset"
            source_df = holdout_df if holdout_df is not None else processed_df

            selected_label = None
            loaded_true_label = None
            if source_df is not None and not source_df.empty:
                option_indices = list(range(len(source_df)))
                labels = [
                    f"Row #{i + 1} — Actual: {source_df.iloc[i][TARGET_COLUMN_NAME]}"
                    if TARGET_COLUMN_NAME in source_df.columns
                    else f"Row #{i + 1}"
                    for i in option_indices
                ]
                chosen_idx = p_col1.selectbox(
                    f"Preload real record ({preset_source})",
                    options=option_indices,
                    format_func=lambda idx: labels[idx],
                    key="wb_preset_idx",
                )
                with p_col2:
                    st.write("")
                    st.write("")
                    if st.button("Load Selected Record", width="stretch"):
                        rec = source_df.iloc[chosen_idx]
                        _seed_input_state({col: float(rec[col]) for col in FEATURE_COLUMNS})
                        st.session_state["wb_loaded_actual"] = str(rec.get(TARGET_COLUMN_NAME, ""))
                        st.session_state["wb_loaded_source"] = f"{preset_source}, Row #{chosen_idx + 1}"
                        st.rerun()
                with p_col3:
                    st.write("")
                    st.write("")
                    if st.button("Reset to Medians", width="stretch"):
                        _seed_input_state(medians)
                        st.session_state.pop("wb_loaded_actual", None)
                        st.session_state.pop("wb_loaded_source", None)
                        st.rerun()

                loaded_true_label = st.session_state.get("wb_loaded_actual")
                selected_label = st.session_state.get("wb_loaded_source")

        if selected_label:
            actual_note = f" (Actual label: {loaded_true_label})" if loaded_true_label else ""
            st.caption(f"Loaded values from: {selected_label}{actual_note}. Note: actual label is never passed to the model.")

        with st.form("ss_single_predict_form"):
            inputs: Dict[str, float] = {}
            for group_title, group_features in FEATURE_GROUPS:
                st.markdown(f'<div class="ss-form-group">{html.escape(group_title)}</div>', unsafe_allow_html=True)
                cols = st.columns(3)
                for idx, feat in enumerate(group_features):
                    col = cols[idx % 3]
                    f_stat = stats.get(feat, {})
                    f_min = float(f_stat.get("min", 0.0))
                    f_max = float(f_stat.get("max", 0.0))
                    default_val = float(medians[feat])
                    key = f"wb_feat_{feat}"
                    help_text = (
                        f"{FEATURE_DESCRIPTIONS.get(feat, '')} "
                        f"Training range: [{f_min:.4g}, {f_max:.4g}], median: {default_val:.4g}."
                    )
                    if feat in ("TypeOfSteel_A300", "TypeOfSteel_A400"):
                        if key not in st.session_state:
                            st.session_state[key] = int(round(default_val))
                        inputs[feat] = float(
                            col.selectbox(
                                feat,
                                options=[0, 1],
                                key=key,
                                help=help_text,
                            )
                        )
                    else:
                        if key not in st.session_state:
                            st.session_state[key] = default_val
                        inputs[feat] = float(
                            col.number_input(
                                feat,
                                format="%.4f",
                                key=key,
                                help=help_text,
                            )
                        )
                        col.caption(f"Train: {f_min:.3g} – {f_max:.3g}")

            submitted = st.form_submit_button("Classify Observation", type="primary")

        if submitted:
            # Logical validation checks
            errors = []
            if inputs["X_Maximum"] < inputs["X_Minimum"]:
                errors.append("X_Maximum must be greater than or equal to X_Minimum.")
            if inputs["Y_Maximum"] < inputs["Y_Minimum"]:
                errors.append("Y_Maximum must be greater than or equal to Y_Minimum.")
            if inputs["Maximum_of_Luminosity"] < inputs["Minimum_of_Luminosity"]:
                errors.append("Maximum_of_Luminosity must be greater than or equal to Minimum_of_Luminosity.")
            if errors:
                for err in errors:
                    st.error(f"Validation error: {err}")
                return

            if inputs["TypeOfSteel_A300"] + inputs["TypeOfSteel_A400"] != 1:
                render_callout(
                    "Steel Grade Indicator Warning",
                    "In the UCI dataset, TypeOfSteel_A300 + TypeOfSteel_A400 always equals 1. Review your binary selections.",
                    variant="warning",
                )

            oor_warnings = check_out_of_range_features(inputs, metadata)
            if oor_warnings:
                render_callout(
                    "Out-of-Range Input Warning",
                    (
                        f"{len(oor_warnings)} feature(s) fall outside observed training-set bounds. "
                        "Predictions in extrapolation regions may be less reliable."
                    ),
                    variant="warning",
                )
                with st.expander("View out-of-range inputs"):
                    st.dataframe(pd.DataFrame(oor_warnings), width="stretch", hide_index=True)

            try:
                result = predict_single(inputs, model=model, metadata=metadata)
                probs = result.get("probabilities", {})
                sorted_probs = list(probs.items())
                top_prob = f"{result['confidence'] * 100:.1f}%" if result["confidence"] is not None else "N/A"
                margin_txt = (
                    f"{(sorted_probs[0][1] - sorted_probs[1][1]) * 100:.1f} pp"
                    if len(sorted_probs) >= 2
                    else "N/A"
                )
                actual_html = ""
                if loaded_true_label:
                    match_str = "Match" if loaded_true_label == result["predicted_fault"] else "Mismatch"
                    actual_html = (
                        f'<div><div class="ss-result-label">Loaded Actual ({match_str})</div>'
                        f'<div class="ss-result-stat-val">{html.escape(loaded_true_label)}</div></div>'
                    )

                st.markdown(
                    f'<div class="ss-result-banner">'
                    f'<div><div class="ss-result-label">Predicted Fault Category</div>'
                    f'<div class="ss-result-title">{html.escape(result["predicted_fault"])}</div></div>'
                    f'<div class="ss-result-meta">'
                    f'<div><div class="ss-result-label">Top Class Probability</div>'
                    f'<div class="ss-result-stat-val">{html.escape(top_prob)}</div></div>'
                    f'<div><div class="ss-result-label">Margin Over #2 Class</div>'
                    f'<div class="ss-result-stat-val">{html.escape(margin_txt)}</div></div>'
                    f'{actual_html}'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

                if probs:
                    prob_df = pd.DataFrame(
                        [{"Fault Category": k, "Probability": v} for k, v in probs.items()]
                    )
                    c_chart, c_tbl = st.columns([1.45, 1], gap="medium")
                    with c_chart:
                        st.altair_chart(probability_breakdown_chart(prob_df), width="stretch")
                    with c_tbl:
                        display_prob = prob_df.copy()
                        display_prob["Probability (%)"] = (display_prob["Probability"] * 100).round(2)
                        display_prob["Rank"] = range(1, len(display_prob) + 1)
                        st.dataframe(
                            display_prob[["Rank", "Fault Category", "Probability (%)"]],
                            width="stretch",
                            hide_index=True,
                        )
                        st.caption(
                            "Margin Over #2 Class shows how decisively the model separates the top class "
                            "from the runner-up. Small margins warrant manual analyst review."
                        )
            except ValueError as exc:
                st.error(f"Prediction validation error: {exc}")

    with tab_batch:
        render_section(
            "Batch CSV Prediction",
            "Upload a CSV file containing all 27 feature columns. Extra metadata columns (e.g., sample_id) are preserved in output.",
        )
        t_col1, t_col2 = st.columns([1, 1.4])
        with t_col1:
            template_df = build_median_template_df(FEATURE_COLUMNS, metadata)
            st.download_button(
                "Download 27-Feature CSV Template",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="steelsight_prediction_template.csv",
                mime="text/csv",
                width="stretch",
            )
        with t_col2:
            if holdout_df is not None and not holdout_df.empty:
                st.download_button(
                    "Download Sample Holdout CSV (25 Real Rows, Features Only)",
                    data=holdout_df[FEATURE_COLUMNS].head(25).to_csv(index=False).encode("utf-8"),
                    file_name="steelsight_holdout_sample_25.csv",
                    mime="text/csv",
                    width="stretch",
                )

        uploaded = st.file_uploader("Upload measurement CSV", type=["csv"], key="wb_batch_uploader")
        if uploaded is not None:
            try:
                upload_df = pd.read_csv(uploaded)
                if upload_df.empty:
                    st.error("The uploaded CSV contains zero rows.")
                    return

                pred_df = predict_batch(upload_df, model=model, metadata=metadata)
                oor_df = check_batch_out_of_range(upload_df, FEATURE_COLUMNS, metadata)

                top_pred = str(pred_df["predicted_fault"].value_counts().idxmax())
                mean_conf = (
                    f"{pred_df['confidence'].mean() * 100:.1f}%"
                    if "confidence" in pred_df.columns
                    else "N/A"
                )
                low_conf_cnt = (
                    int((pred_df["confidence"] < 0.60).sum())
                    if "confidence" in pred_df.columns
                    else 0
                )

                render_metric_strip(
                    [
                        {"label": "Records Classified", "value": f"{len(pred_df):,}", "accent": "teal"},
                        {"label": "Most Predicted Class", "value": top_pred, "accent": "navy"},
                        {"label": "Mean Top Probability", "value": mean_conf, "accent": "slate"},
                        {
                            "label": "Low-Confidence (<60%)",
                            "value": f"{low_conf_cnt:,}",
                            "note": "Review candidates",
                            "accent": "amber",
                        },
                    ]
                )

                if not oor_df.empty:
                    render_callout(
                        "Training Range Check",
                        f"{len(oor_df)} feature column(s) contain values outside observed training bounds.",
                        variant="warning",
                    )
                    with st.expander("View out-of-range summary"):
                        st.dataframe(oor_df, width="stretch", hide_index=True)

                st.altair_chart(fault_distribution_chart(pred_df, "predicted_fault", height=250), width="stretch")
                st.dataframe(pred_df, width="stretch", hide_index=True)
                st.download_button(
                    "Download Classified Results CSV",
                    data=pred_df.to_csv(index=False).encode("utf-8"),
                    file_name="steelsight_batch_predictions.csv",
                    mime="text/csv",
                )
            except ValueError as exc:
                st.error(f"Input validation failed: {exc}")
            except Exception as exc:
                st.error(f"Failed to read or classify CSV: {exc}")

    with tab_ref:
        render_section(
            "Input Feature Reference & Training Bounds",
            "Descriptions and exact training-split summary statistics used for input range validation.",
        )
        ref_rows = []
        for col in FEATURE_COLUMNS:
            s = stats.get(col, {})
            ref_rows.append(
                {
                    "Feature": col,
                    "Description": FEATURE_DESCRIPTIONS.get(col, ""),
                    "Train Min": round(float(s.get("min", 0.0)), 4),
                    "Train Median": round(float(s.get("median", 0.0)), 4),
                    "Train Mean": round(float(s.get("mean", 0.0)), 4),
                    "Train Max": round(float(s.get("max", 0.0)), 4),
                }
            )
        st.dataframe(pd.DataFrame(ref_rows), width="stretch", hide_index=True)
