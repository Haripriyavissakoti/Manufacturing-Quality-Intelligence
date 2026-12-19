"""Workspace 5: ML Model Evaluation Lab."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.charts import (
    confusion_matrix_chart,
    cv_stability_chart,
    model_comparison_chart,
    per_class_metric_chart,
)
from dashboard.data_loader import (
    CLASSIFICATION_REPORTS_JSON,
    MODEL_METADATA_PATH,
    load_json_safe,
)
from dashboard.theme import (
    render_callout,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section,
)


def render_evaluation_lab() -> None:
    """Render the ML Model Evaluation Lab workspace."""
    render_page_header(
        eyebrow="Workspace 5 / Validation",
        title="ML Model Evaluation Lab",
        subtitle=(
            "Compare Logistic Regression, Decision Tree, tuned Random Forest, and Gradient Boosting "
            "using saved 5-fold stratified cross-validation and untouched holdout test-split results."
        ),
        badge_text="Stratified 80/20 Split",
    )

    metadata = load_json_safe(MODEL_METADATA_PATH)
    reports = load_json_safe(CLASSIFICATION_REPORTS_JSON)
    if metadata is None:
        render_empty_state(
            "Evaluation Artifacts Missing",
            "Run the training pipeline to generate cross-validation and held-out test metrics.",
            command="python -m src.train_model",
        )
        return

    comp_df = pd.DataFrame(metadata["all_model_metrics"])
    best_name = metadata["best_model_name"]
    best_m = metadata["best_model_metrics"]

    # Honest note comparing CV winner vs test-split top scorer
    top_test_row = comp_df.sort_values("test_f1_macro", ascending=False).iloc[0]
    selection_note = (
        f"Selected strictly by {metadata['selection_criterion']} "
        f"({metadata['n_train_samples']:,} train / {metadata['n_test_samples']:,} test records). "
        "The test split was never used for model selection or tuning."
    )
    if str(top_test_row["model"]) != best_name:
        selection_note += (
            f" Note: {top_test_row['model']} recorded slightly higher single-split test Macro F1 "
            f"({top_test_row['test_f1_macro']:.4f} vs. {best_m['test_f1_macro']:.4f}), "
            f"but {best_name} achieved stronger 5-fold CV Macro F1 ({best_m['cv_f1_macro_mean']:.4f})."
        )
    render_callout(f"Deployed Model: {best_name}", selection_note, variant="success")

    render_metric_strip(
        [
            {
                "label": "CV Macro F1",
                "value": f"{best_m['cv_f1_macro_mean']:.4f}",
                "note": f"± {best_m['cv_f1_macro_std']:.4f} ({metadata['cv_folds']}-fold)",
                "accent": "navy",
            },
            {
                "label": "Test Macro F1",
                "value": f"{best_m['test_f1_macro']:.4f}",
                "note": "Primary imbalanced metric",
                "accent": "teal",
            },
            {
                "label": "Test Accuracy",
                "value": f"{best_m['test_accuracy']:.4f}",
                "note": f"Weighted F1: {best_m['test_f1_weighted']:.4f}",
                "accent": "slate",
            },
            {
                "label": "Test Macro Precision",
                "value": f"{best_m['test_precision_macro']:.4f}",
                "note": "Unweighted class mean",
                "accent": "slate",
            },
            {
                "label": "Test Macro Recall",
                "value": f"{best_m['test_recall_macro']:.4f}",
                "note": "Unweighted class mean",
                "accent": "slate",
            },
        ]
    )

    c_main, c_cv = st.columns([1.45, 1], gap="medium")
    with c_main:
        st.altair_chart(model_comparison_chart(comp_df), width="stretch")
    with c_cv:
        st.altair_chart(cv_stability_chart(comp_df, height=315), width="stretch")

    render_section(
        "Complete Evaluation Matrix",
        "All four models sorted by training-split cross-validation Macro F1-score.",
    )
    table_cols = [
        "model",
        "cv_f1_macro_mean",
        "cv_f1_macro_std",
        "cv_accuracy_mean",
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "test_f1_macro",
        "test_f1_weighted",
    ]
    st.dataframe(
        comp_df[table_cols].rename(
            columns={
                "model": "Model",
                "cv_f1_macro_mean": "CV Macro F1",
                "cv_f1_macro_std": "CV Std",
                "cv_accuracy_mean": "CV Accuracy",
                "test_accuracy": "Test Accuracy",
                "test_precision_macro": "Test Precision",
                "test_recall_macro": "Test Recall",
                "test_f1_macro": "Test Macro F1",
                "test_f1_weighted": "Test Weighted F1",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    tab_inspect, tab_compare, tab_config = st.tabs(
        ["Single-Model Diagnostic", "Head-to-Head Class Comparison", "Training Configuration"]
    )

    model_options = list(metadata["confusion_matrices"].keys())
    default_idx = model_options.index(best_name) if best_name in model_options else 0
    class_names = metadata["class_names"]

    with tab_inspect:
        s1, s2, s3 = st.columns([1.2, 1, 1])
        selected_model = s1.selectbox("Inspect Model", options=model_options, index=default_idx)
        matrix_mode = s2.radio("Confusion Matrix Mode", options=["Counts", "Row-Normalized Recall"], horizontal=True)
        metric_choice = s3.selectbox(
            "Per-Class Bar Metric",
            options=["f1-score", "precision", "recall"],
            format_func=lambda m: {"f1-score": "F1-Score", "precision": "Precision", "recall": "Recall"}[m],
        )

        cm = np.array(metadata["confusion_matrices"][selected_model])
        left_cm, right_rep = st.columns([1.15, 1], gap="medium")
        with left_cm:
            st.altair_chart(
                confusion_matrix_chart(
                    cm,
                    class_names=class_names,
                    model_name=selected_model,
                    normalize=(matrix_mode == "Row-Normalized Recall"),
                ),
                width="stretch",
            )
        with right_rep:
            if reports and selected_model in reports:
                st.altair_chart(
                    per_class_metric_chart(
                        reports[selected_model],
                        class_names=class_names,
                        metric_key=metric_choice,
                        model_name=selected_model,
                    ),
                    width="stretch",
                )

        if reports and selected_model in reports:
            rep_df = pd.DataFrame(reports[selected_model]).T.round(4)
            st.dataframe(rep_df, width="stretch")

        if "selection_rationale" in comp_df.columns:
            rat = comp_df.loc[comp_df["model"] == selected_model, "selection_rationale"]
            if not rat.empty:
                render_callout("Selection Rationale", str(rat.iloc[0]), variant="neutral")

    with tab_compare:
        if not reports:
            st.caption("Per-class classification reports not found.")
        else:
            b1, b2 = st.columns(2)
            model_a = b1.selectbox("Model A", options=model_options, index=default_idx, key="cmp_a")
            alt_idx = model_options.index("Random Forest") if "Random Forest" in model_options and model_a != "Random Forest" else 0
            model_b = b2.selectbox("Model B", options=model_options, index=alt_idx, key="cmp_b")

            diff_rows = []
            for cls in class_names:
                ra = reports[model_a].get(cls, {})
                rb = reports[model_b].get(cls, {})
                diff_rows.append(
                    {
                        "Defect Category": cls,
                        "Support": int(ra.get("support", 0)),
                        f"{model_a} F1": round(float(ra.get("f1-score", 0.0)), 4),
                        f"{model_b} F1": round(float(rb.get("f1-score", 0.0)), 4),
                        "F1 Delta (A - B)": round(float(ra.get("f1-score", 0.0)) - float(rb.get("f1-score", 0.0)), 4),
                        f"{model_a} Recall": round(float(ra.get("recall", 0.0)), 4),
                        f"{model_b} Recall": round(float(rb.get("recall", 0.0)), 4),
                    }
                )
            st.dataframe(pd.DataFrame(diff_rows), width="stretch", hide_index=True)
            st.caption("Positive F1 Delta indicates Model A outperforms Model B on that defect category on the holdout test split.")

    with tab_config:
        cfg_rows = [
            ("Selection criterion", str(metadata.get("selection_criterion", ""))),
            ("Cross-validation folds", str(metadata.get("cv_folds", ""))),
            ("Test split fraction", str(metadata.get("test_size", ""))),
            ("Training samples", f"{metadata.get('n_train_samples', 0):,}"),
            ("Holdout test samples", f"{metadata.get('n_test_samples', 0):,}"),
            ("Random state", str(metadata.get("random_state", ""))),
            ("Feature count", str(len(metadata.get("feature_columns", [])))),
        ]
        st.dataframe(pd.DataFrame(cfg_rows, columns=["Setting", "Value"]), width="stretch", hide_index=True)
        if metadata.get("random_forest_best_params"):
            render_section("Tuned Random Forest Hyperparameters (GridSearchCV)")
            st.json(metadata["random_forest_best_params"])
