"""Workspace 4: Defect Intelligence & Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.charts import (
    classwise_zscore_heatmap,
    correlation_heatmap_chart,
    feature_by_fault_boxplot,
    feature_importance_chart,
    feature_overlay_histogram,
    feature_scatter_chart,
)
from dashboard.data_loader import (
    CLASSWISE_ZSCORES_CSV,
    FEATURE_IMPORTANCE_CSV,
    KRUSKAL_CSV,
    PROCESSED_DATA_PATH,
    RCA_REPORT_MD,
    RCA_SUMMARY_JSON,
    compute_strong_correlations,
    load_csv_safe,
    load_json_safe,
    load_text_safe,
)
from dashboard.theme import (
    PALETTE,
    render_callout,
    render_empty_state,
    render_metric_strip,
    render_page_header,
    render_section,
)
from src.preprocessing import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS, TARGET_COLUMN_NAME

CORR_GROUPS = {
    "All 27 Features": FEATURE_COLUMNS,
    "Geometry & Perimeter": [
        "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum",
        "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
        "LogOfAreas", "Log_X_Index", "Log_Y_Index", "SigmoidOfAreas",
    ],
    "Shape & Edge Indices": [
        "Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index",
        "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index", "Orientation_Index",
    ],
    "Luminosity & Plate Attributes": [
        "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity",
        "Luminosity_Index", "Length_of_Conveyer", "Steel_Plate_Thickness",
        "TypeOfSteel_A300", "TypeOfSteel_A400",
    ],
}


def render_defect_intelligence() -> None:
    """Render the Defect Intelligence & Analysis workspace."""
    render_page_header(
        eyebrow="Workspace 4 / Analysis",
        title="Defect Intelligence & Analysis",
        subtitle=(
            "Interactive feature exploration, defect-class comparisons, live Pearson correlation analysis, "
            "and statistical feature-importance findings connected directly to the processed dataset."
        ),
        badge_text="Statistical Investigation",
    )

    df = load_csv_safe(str(PROCESSED_DATA_PATH))
    if df is None or df.empty:
        render_empty_state(
            "Processed Dataset Unavailable",
            "Run preprocessing or the full pipeline to enable interactive defect intelligence.",
            command="python -m src.run_pipeline",
        )
        return

    # Persistent workspace filters
    f1, f2 = st.columns([1, 2.2])
    steel_opts = sorted(df["steel_type"].unique().tolist()) if "steel_type" in df.columns else []
    selected_steel = (
        f1.multiselect("Steel Type Filter", options=steel_opts, default=steel_opts)
        if steel_opts
        else []
    )
    fault_opts = sorted(df[TARGET_COLUMN_NAME].unique().tolist())
    selected_faults = f2.multiselect("Defect Categories Included", options=fault_opts, default=fault_opts)

    filtered = df[df[TARGET_COLUMN_NAME].isin(selected_faults)].copy()
    if selected_steel and "steel_type" in filtered.columns:
        filtered = filtered[filtered["steel_type"].isin(selected_steel)]

    if filtered.empty:
        render_callout("No Matching Records", "Select at least one steel type and defect category.", variant="warning")
        return

    tab_explore, tab_corr, tab_imp = st.tabs(
        ["Feature Distributions & Comparisons", "Correlation Analysis", "Feature Importance & Associations"]
    )

    with tab_explore:
        c1, c2, c3 = st.columns(3)
        default_x = FEATURE_COLUMNS.index("LogOfAreas") if "LogOfAreas" in FEATURE_COLUMNS else 0
        default_y = FEATURE_COLUMNS.index("Luminosity_Index") if "Luminosity_Index" in FEATURE_COLUMNS else 1
        primary_feat = c1.selectbox("Primary Feature", options=FEATURE_COLUMNS, index=default_x)
        secondary_feat = c2.selectbox("Secondary Feature (Scatter Y)", options=FEATURE_COLUMNS, index=default_y)
        active_faults = sorted(filtered[TARGET_COLUMN_NAME].unique().tolist())
        focus_class = c3.selectbox("Highlight Class (Histogram)", options=active_faults, index=0)

        st.caption(f"{primary_feat}: {FEATURE_DESCRIPTIONS.get(primary_feat, '')}")

        left, right = st.columns(2, gap="medium")
        with left:
            st.altair_chart(
                feature_overlay_histogram(filtered, primary_feat, TARGET_COLUMN_NAME, focus_class),
                width="stretch",
            )
        with right:
            st.altair_chart(
                feature_by_fault_boxplot(filtered, TARGET_COLUMN_NAME, primary_feat),
                width="stretch",
            )

        st.altair_chart(
            feature_scatter_chart(filtered, primary_feat, secondary_feat, TARGET_COLUMN_NAME),
            width="stretch",
        )

        render_section(f"Class-Wise Summary Statistics: {primary_feat}")
        stats_tbl = (
            filtered.groupby(TARGET_COLUMN_NAME)[primary_feat]
            .agg(
                Count="count",
                Mean="mean",
                Median="median",
                Std="std",
                Min="min",
                Max="max",
            )
            .round(4)
            .reset_index()
            .rename(columns={TARGET_COLUMN_NAME: "Defect Category"})
            .sort_values("Count", ascending=False)
        )
        st.dataframe(stats_tbl, width="stretch", hide_index=True)

    with tab_corr:
        render_callout(
            "Association vs. Causation",
            "Pearson correlation measures linear co-variation within the active filter selection. High correlation does not imply physical causation.",
            variant="info",
        )
        ctrl_a, ctrl_b = st.columns([1.4, 1])
        group_name = ctrl_a.selectbox("Feature Group", options=list(CORR_GROUPS.keys()), index=0)
        corr_threshold = ctrl_b.slider("Strong-pair threshold (|r| >=)", min_value=0.40, max_value=0.95, value=0.75, step=0.05)

        group_cols = [c for c in CORR_GROUPS[group_name] if c in filtered.columns]
        corr_df = filtered[group_cols].corr()
        height = 470 if len(group_cols) > 15 else 340
        st.altair_chart(correlation_heatmap_chart(corr_df, height=height), width="stretch")

        strong_pairs = compute_strong_correlations(corr_df, threshold=corr_threshold)
        render_section(
            f"Correlated Feature Pairs (|r| >= {corr_threshold:.2f})",
            f"{len(strong_pairs)} pair(s) identified in the currently filtered {len(filtered):,}-row subset.",
        )
        if strong_pairs.empty:
            st.caption("No pairs meet the current threshold. Lower the slider to inspect weaker associations.")
        else:
            st.dataframe(strong_pairs, width="stretch", hide_index=True)

    with tab_imp:
        render_callout(
            "Investigation Findings Disclaimer",
            (
                "Importance scores quantify which visual/geometric attributes best separate defect labels statistically. "
                "Because furnace, rolling, shift, and maintenance histories are not recorded in the UCI dataset, "
                "these findings guide further engineering investigation rather than proving physical root causes."
            ),
            variant="warning",
        )

        imp_df = load_csv_safe(str(FEATURE_IMPORTANCE_CSV))
        rca_summary = load_json_safe(RCA_SUMMARY_JSON)
        zscores_df = load_csv_safe(str(CLASSWISE_ZSCORES_CSV))
        kruskal_df = load_csv_safe(str(KRUSKAL_CSV))

        if imp_df is None or imp_df.empty:
            render_empty_state(
                "Feature Importance Report Missing",
                "Run root cause analysis to compute Random Forest Gini and held-out permutation importances.",
                command="python -m src.root_cause_analysis",
            )
            return

        if rca_summary:
            top_perm = rca_summary["top_5_permutation_features"][0]
            top_rf = rca_summary["top_5_rf_features"][0]
            render_metric_strip(
                [
                    {
                        "label": "Top Permutation Feature",
                        "value": str(top_perm["feature"]),
                        "note": f"Mean F1 drop: {top_perm['permutation_importance_mean']:.4f}",
                        "accent": "teal",
                    },
                    {
                        "label": "Top RF Gini Feature",
                        "value": str(top_rf["feature"]),
                        "note": f"Impurity score: {top_rf['rf_importance']:.4f}",
                        "accent": "navy",
                    },
                    {
                        "label": "Kruskal-Wallis Significant",
                        "value": f"{rca_summary['significant_kruskal_features_count']} / {rca_summary['total_features_tested']}",
                        "note": "alpha = 0.05 (unadjusted)",
                        "accent": "slate",
                    },
                ]
            )

        top_n = st.slider("Top features to display", min_value=6, max_value=27, value=12, step=1)
        col_rf, col_perm = st.columns(2, gap="medium")
        with col_rf:
            st.altair_chart(
                feature_importance_chart(
                    imp_df,
                    value_col="rf_importance",
                    title=f"Top {top_n} — Random Forest Impurity (Gini)",
                    x_label="Mean Decrease in Impurity",
                    bar_color=PALETTE["navy"],
                    top_n=top_n,
                ),
                width="stretch",
            )
        with col_perm:
            st.altair_chart(
                feature_importance_chart(
                    imp_df,
                    value_col="permutation_importance_mean",
                    title=f"Top {top_n} — Permutation Importance (Test Macro F1 ± SD)",
                    x_label="Mean Drop in Macro F1",
                    bar_color=PALETTE["teal"],
                    std_col="permutation_importance_std",
                    top_n=top_n,
                ),
                width="stretch",
            )

        if zscores_df is not None and not zscores_df.empty:
            z_indexed = zscores_df.set_index("fault_type") if "fault_type" in zscores_df.columns else zscores_df
            top_feats = imp_df.sort_values("permutation_importance_mean", ascending=False).head(12)["feature"].tolist()
            st.altair_chart(classwise_zscore_heatmap(z_indexed, top_feats), width="stretch")

        t_imp, t_kw, t_md = st.tabs(["Importance Table", "Kruskal-Wallis Tests", "Full Report (Markdown)"])
        with t_imp:
            st.dataframe(
                imp_df.rename(
                    columns={
                        "feature": "Feature",
                        "rf_importance": "RF Impurity",
                        "permutation_importance_mean": "Perm Mean Drop (F1)",
                        "permutation_importance_std": "Perm Std",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        with t_kw:
            if kruskal_df is not None and not kruskal_df.empty:
                st.dataframe(
                    kruskal_df.rename(
                        columns={
                            "feature": "Feature",
                            "kruskal_h_stat": "H-Statistic",
                            "p_value": "p-value",
                            "significant_alpha_0_05": "Significant (p < 0.05)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("Kruskal-Wallis table not available.")
        with t_md:
            report_text = load_text_safe(RCA_REPORT_MD)
            if report_text:
                st.markdown(report_text)
            else:
                st.caption("Markdown investigation report not found.")
