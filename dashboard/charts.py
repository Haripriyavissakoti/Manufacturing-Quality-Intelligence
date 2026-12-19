"""Purposeful, data-connected Altair chart builders for SteelSight AI."""

from __future__ import annotations

from typing import List

import altair as alt
import numpy as np
import pandas as pd

from dashboard.theme import (
    FAULT_COLOR_RANGE,
    MODEL_METRIC_RANGE,
    PALETTE,
    style_chart,
)


def fault_distribution_chart(df: pd.DataFrame, target_col: str, height: int = 290) -> alt.Chart:
    """Horizontal bar chart of fault counts and dataset share (%)."""
    counts = (
        df[target_col]
        .value_counts()
        .rename_axis("fault_type")
        .reset_index(name="count")
    )
    total = max(int(counts["count"].sum()), 1)
    counts["share_pct"] = (counts["count"] / total * 100).round(2)
    counts["label_txt"] = counts.apply(lambda r: f"{int(r['count']):,} ({r['share_pct']:.1f}%)", axis=1)

    max_cnt = max(float(counts["count"].max()), 1.0)
    bars = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3, color=PALETTE["teal"])
        .encode(
            x=alt.X("count:Q", title="Sample Count", scale=alt.Scale(domain=[0, max_cnt * 1.24])),
            y=alt.Y("fault_type:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("fault_type:N", title="Fault Category"),
                alt.Tooltip("count:Q", title="Samples", format=","),
                alt.Tooltip("share_pct:Q", title="Share (%)", format=".2f"),
            ],
        )
    )
    labels = (
        alt.Chart(counts)
        .mark_text(align="left", dx=5, fontSize=10.5, fontWeight=600, color=PALETTE["ink_secondary"])
        .encode(
            x=alt.X("count:Q"),
            y=alt.Y("fault_type:N", sort="-x"),
            text="label_txt:N",
        )
    )
    return style_chart(bars + labels, height=height, title="Defect Category Distribution (Count & Share)")


def steel_type_composition_chart(df: pd.DataFrame, target_col: str, height: int = 290) -> alt.Chart:
    """100% stacked horizontal bar chart comparing fault mix across A300 and A400."""
    grouped = df.groupby(["steel_type", target_col]).size().reset_index(name="count")
    totals = grouped.groupby("steel_type")["count"].transform("sum")
    grouped["share_pct"] = (grouped["count"] / totals * 100).round(2)

    chart = (
        alt.Chart(grouped)
        .mark_bar()
        .encode(
            x=alt.X("count:Q", stack="normalize", title="Share within Steel Grade", axis=alt.Axis(format="%")),
            y=alt.Y("steel_type:N", title="Steel Grade"),
            color=alt.Color(
                f"{target_col}:N",
                title="Fault Category",
                scale=alt.Scale(range=FAULT_COLOR_RANGE),
            ),
            tooltip=[
                alt.Tooltip("steel_type:N", title="Steel Grade"),
                alt.Tooltip(f"{target_col}:N", title="Fault Category"),
                alt.Tooltip("count:Q", title="Samples", format=","),
                alt.Tooltip("share_pct:Q", title="Share within Grade (%)", format=".2f"),
            ],
        )
    )
    return style_chart(chart, height=height, title="Defect Mix by Steel Type (A300 vs A400)")


def probability_breakdown_chart(prob_df: pd.DataFrame, height: int = 275) -> alt.Chart:
    """Seven-class probability distribution highlighting the predicted top class."""
    data = prob_df.copy()
    top_class = str(data.sort_values("Probability", ascending=False).iloc[0]["Fault Category"])
    data["Probability_Pct"] = (data["Probability"] * 100).round(2)
    data["is_top"] = data["Fault Category"] == top_class

    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
        .encode(
            x=alt.X("Probability:Q", title="Predicted Probability", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1.0])),
            y=alt.Y("Fault Category:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.is_top,
                alt.value(PALETTE["teal"]),
                alt.value("#94A3B8"),
            ),
            tooltip=[
                alt.Tooltip("Fault Category:N", title="Fault Category"),
                alt.Tooltip("Probability_Pct:Q", title="Probability (%)", format=".2f"),
            ],
        )
    )
    text = (
        alt.Chart(data)
        .mark_text(align="left", dx=5, fontSize=10.5, fontWeight=600, color=PALETTE["ink_secondary"])
        .encode(
            x=alt.X("Probability:Q"),
            y=alt.Y("Fault Category:N", sort="-x"),
            text=alt.Text("Probability:Q", format=".1%"),
        )
    )
    return style_chart(bars + text, height=height, title="Seven-Class Predicted Probabilities")


def anomaly_score_histogram(scored_df: pd.DataFrame, height: int = 285) -> alt.Chart:
    """Histogram of Isolation Forest decision scores with zero-threshold marker."""
    hist = (
        alt.Chart(scored_df[["anomaly_score", "anomaly_label"]])
        .mark_bar(opacity=0.84)
        .encode(
            x=alt.X(
                "anomaly_score:Q",
                bin=alt.Bin(maxbins=36),
                title="Isolation Forest Decision Score (Lower = More Unusual)",
            ),
            y=alt.Y("count():Q", stack=None, title="Observations"),
            color=alt.Color(
                "anomaly_label:N",
                title="Status",
                scale=alt.Scale(
                    domain=["Normal", "Anomaly"],
                    range=["#475569", PALETTE["crimson"]],
                ),
            ),
            tooltip=[
                alt.Tooltip("anomaly_label:N", title="Flag"),
                alt.Tooltip("count():Q", title="Count", format=","),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [0.0]}))
        .mark_rule(color=PALETTE["navy"], strokeDash=[4, 4], strokeWidth=1.4)
        .encode(x="x:Q")
    )
    return style_chart(hist + rule, height=height, title="Anomaly Score Distribution (Dashed Line = Score 0.0)")


def anomaly_rate_by_fault_chart(by_fault_df: pd.DataFrame, height: int = 270) -> alt.Chart:
    """Horizontal bar chart showing flagged share (%) within each fault category."""
    max_pct = max(float(by_fault_df["anomaly_pct"].max()), 1.0)
    bars = (
        alt.Chart(by_fault_df)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3, color=PALETTE["crimson"])
        .encode(
            x=alt.X("anomaly_pct:Q", title="Flagged Unusual (%)", scale=alt.Scale(domain=[0, max_pct * 1.25])),
            y=alt.Y("fault_type:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("fault_type:N", title="Fault Category"),
                alt.Tooltip("anomaly_count:Q", title="Flagged", format=","),
                alt.Tooltip("total_samples:Q", title="Total Samples", format=","),
                alt.Tooltip("anomaly_pct:Q", title="Flagged Rate (%)", format=".2f"),
            ],
        )
    )
    labels = (
        alt.Chart(by_fault_df)
        .mark_text(align="left", dx=5, fontSize=10.5, fontWeight=600, color=PALETTE["ink_secondary"])
        .encode(
            x=alt.X("anomaly_pct:Q"),
            y=alt.Y("fault_type:N", sort="-x"),
            text=alt.Text("anomaly_pct:Q", format=".2f"),
        )
    )
    return style_chart(bars + labels, height=height, title="Flagged Share Within Each Defect Category (%)")


def record_deviation_chart(profile_df: pd.DataFrame, top_n: int = 12, height: int = 330) -> alt.Chart:
    """Diverging z-score bar chart highlighting features that deviate most for one record."""
    subset = profile_df.head(top_n).copy()
    subset["direction"] = np.where(subset["z_vs_dataset"] >= 0, "Above Dataset Mean", "Below Dataset Mean")

    bars = (
        alt.Chart(subset)
        .mark_bar(cornerRadius=2)
        .encode(
            x=alt.X("z_vs_dataset:Q", title="Z-Score vs Full Dataset Mean (Standard Deviations)"),
            y=alt.Y("feature:N", sort=alt.EncodingSortField(field="abs_z_dataset", order="descending"), title=None),
            color=alt.Color(
                "direction:N",
                title=None,
                scale=alt.Scale(
                    domain=["Above Dataset Mean", "Below Dataset Mean"],
                    range=[PALETTE["crimson"], "#0369A1"],
                ),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("record_value:Q", title="Record Value", format=".4f"),
                alt.Tooltip("dataset_mean:Q", title="Dataset Mean", format=".4f"),
                alt.Tooltip("class_mean:Q", title="Fault Class Mean", format=".4f"),
                alt.Tooltip("z_vs_dataset:Q", title="Z-Score (Dataset)", format=".2f"),
                alt.Tooltip("z_vs_class:Q", title="Z-Score (Class)", format=".2f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=PALETTE["ink"], strokeWidth=1).encode(x="x:Q")
    return style_chart(bars + zero_rule, height=height, title=f"Top {top_n} Feature Deviations for Selected Record")


def feature_overlay_histogram(
    df: pd.DataFrame,
    feature_col: str,
    target_col: str,
    highlight_class: str,
    height: int = 300,
) -> alt.Chart:
    """Density-comparable histogram contrasting one fault class against all filtered records."""
    base = df[[feature_col, target_col]].dropna().copy()
    base["Group"] = np.where(base[target_col] == highlight_class, highlight_class, "All Other Classes")

    chart = (
        alt.Chart(base)
        .mark_bar(opacity=0.68)
        .encode(
            x=alt.X(f"{feature_col}:Q", bin=alt.Bin(maxbins=32), title=feature_col),
            y=alt.Y("count():Q", stack=None, title="Sample Count"),
            color=alt.Color(
                "Group:N",
                title="Comparison Group",
                scale=alt.Scale(
                    domain=[highlight_class, "All Other Classes"],
                    range=[PALETTE["teal"], "#94A3B8"],
                ),
            ),
            tooltip=[
                alt.Tooltip("Group:N", title="Group"),
                alt.Tooltip("count():Q", title="Samples", format=","),
            ],
        )
    )
    return style_chart(chart, height=height, title=f"{feature_col}: {highlight_class} vs All Other Classes")


def feature_by_fault_boxplot(df: pd.DataFrame, target_col: str, feature_col: str, height: int = 310) -> alt.Chart:
    """Boxplot comparing a numeric feature across active fault categories."""
    chart = (
        alt.Chart(df[[target_col, feature_col]].dropna())
        .mark_boxplot(extent=1.5, size=32, median={"color": "#FFFFFF", "strokeWidth": 2})
        .encode(
            x=alt.X(f"{target_col}:N", title="Defect Category", axis=alt.Axis(labelAngle=-25)),
            y=alt.Y(f"{feature_col}:Q", title=feature_col, scale=alt.Scale(zero=False)),
            color=alt.Color(f"{target_col}:N", legend=None, scale=alt.Scale(range=FAULT_COLOR_RANGE)),
        )
    )
    return style_chart(chart, height=height, title=f"{feature_col} Spread Across Defect Categories")


def feature_scatter_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    target_col: str,
    height: int = 310,
) -> alt.Chart:
    """Interactive scatter plot connecting any two real numeric measurements."""
    cols = [c for c in ["sample_id", x_col, y_col, target_col, "steel_type"] if c in df.columns]
    plot_df = df[cols].dropna(subset=[x_col, y_col])
    tips = [alt.Tooltip(f"{target_col}:N", title="Fault")]
    if "sample_id" in plot_df.columns:
        tips.insert(0, alt.Tooltip("sample_id:Q", title="Sample ID"))
    if "steel_type" in plot_df.columns:
        tips.append(alt.Tooltip("steel_type:N", title="Steel Type"))
    tips.extend([
        alt.Tooltip(f"{x_col}:Q", title=x_col, format=".4f"),
        alt.Tooltip(f"{y_col}:Q", title=y_col, format=".4f"),
    ])

    chart = (
        alt.Chart(plot_df)
        .mark_circle(size=38, opacity=0.68)
        .encode(
            x=alt.X(f"{x_col}:Q", title=x_col, scale=alt.Scale(zero=False)),
            y=alt.Y(f"{y_col}:Q", title=y_col, scale=alt.Scale(zero=False)),
            color=alt.Color(f"{target_col}:N", title="Defect Category", scale=alt.Scale(range=FAULT_COLOR_RANGE)),
            tooltip=tips,
        )
        .interactive()
    )
    return style_chart(chart, height=height, title=f"{x_col} vs {y_col}")


def correlation_heatmap_chart(corr_df: pd.DataFrame, height: int = 440) -> alt.Chart:
    """Interactive Pearson correlation heatmap computed from the active filtered subset."""
    cols = list(corr_df.columns)
    idx_name = corr_df.index.name or "index"
    melted = (
        corr_df.reset_index()
        .rename(columns={idx_name: "Feature_Y"})
        .melt(id_vars=["Feature_Y"], var_name="Feature_X", value_name="Pearson_r")
    )
    melted["Pearson_r"] = melted["Pearson_r"].round(3)

    chart = (
        alt.Chart(melted)
        .mark_rect(stroke="#FFFFFF", strokeWidth=0.6)
        .encode(
            x=alt.X("Feature_X:N", sort=cols, title=None, axis=alt.Axis(labelAngle=-45, labelFontSize=9.5)),
            y=alt.Y("Feature_Y:N", sort=cols, title=None, axis=alt.Axis(labelFontSize=9.5)),
            color=alt.Color(
                "Pearson_r:Q",
                title="Pearson r",
                scale=alt.Scale(domain=[-1, 0, 1], range=["#1D4ED8", "#F8FAFC", "#B91C1C"]),
            ),
            tooltip=[
                alt.Tooltip("Feature_Y:N", title="Feature Y"),
                alt.Tooltip("Feature_X:N", title="Feature X"),
                alt.Tooltip("Pearson_r:Q", title="Pearson r", format=".3f"),
            ],
        )
    )
    return style_chart(chart, height=height, title="Interactive Pearson Correlation Matrix (Correlation ≠ Causation)")


def classwise_zscore_heatmap(zscores_df: pd.DataFrame, features: List[str], height: int = 330) -> alt.Chart:
    """Heatmap of standardized class means vs full dataset mean (from saved report)."""
    cols = [c for c in features if c in zscores_df.columns]
    melted = (
        zscores_df[cols]
        .reset_index()
        .melt(id_vars=[zscores_df.index.name or "fault_type"], var_name="feature", value_name="z_score")
        .rename(columns={zscores_df.index.name or "fault_type": "fault_type"})
    )
    melted["z_score"] = melted["z_score"].round(2)

    heatmap = (
        alt.Chart(melted)
        .mark_rect(stroke="#FFFFFF", strokeWidth=1)
        .encode(
            x=alt.X("feature:N", sort=cols, title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("fault_type:N", title=None),
            color=alt.Color(
                "z_score:Q",
                title="Z-Score",
                scale=alt.Scale(domain=[-1.7, 0, 1.7], range=["#1D4ED8", "#F8FAFC", "#B91C1C"]),
            ),
            tooltip=[
                alt.Tooltip("fault_type:N", title="Defect Category"),
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("z_score:Q", title="Mean Z-Score", format=".2f"),
            ],
        )
    )
    text = (
        alt.Chart(melted)
        .mark_text(fontSize=9.5, fontWeight=600)
        .encode(
            x=alt.X("feature:N", sort=cols),
            y=alt.Y("fault_type:N"),
            text=alt.Text("z_score:Q", format="+.2f"),
            color=alt.condition(
                "abs(datum.z_score) >= 0.9",
                alt.value("#FFFFFF"),
                alt.value(PALETTE["ink"]),
            ),
        )
    )
    return style_chart(
        heatmap + text,
        height=height,
        title="Standardized Class Feature Profiles (Mean Z-Score vs Dataset Average)",
    )


def feature_importance_chart(
    imp_df: pd.DataFrame,
    value_col: str,
    title: str,
    x_label: str,
    bar_color: str = PALETTE["teal"],
    std_col: str | None = None,
    top_n: int = 12,
    height: int = 340,
) -> alt.Chart:
    """Horizontal bar chart of top features with optional permutation std error bars."""
    subset = imp_df.sort_values(value_col, ascending=False).head(top_n).copy()
    tips = [
        alt.Tooltip("feature:N", title="Feature"),
        alt.Tooltip(f"{value_col}:Q", title=x_label, format=".4f"),
    ]
    if std_col and std_col in subset.columns:
        subset["ci_low"] = subset[value_col] - subset[std_col]
        subset["ci_high"] = subset[value_col] + subset[std_col]
        tips.append(alt.Tooltip(f"{std_col}:Q", title="Std (±)", format=".4f"))

    bars = (
        alt.Chart(subset)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3, color=bar_color)
        .encode(
            x=alt.X(f"{value_col}:Q", title=x_label),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=tips,
        )
    )
    layer = bars
    if std_col and std_col in subset.columns:
        err = (
            alt.Chart(subset)
            .mark_rule(color=PALETTE["navy"], strokeWidth=1.4)
            .encode(
                x=alt.X("ci_low:Q"),
                x2=alt.X2("ci_high:Q"),
                y=alt.Y("feature:N", sort="-x"),
            )
        )
        layer = bars + err
    return style_chart(layer, height=height, title=title)


def model_comparison_chart(comp_df: pd.DataFrame, height: int = 315) -> alt.Chart:
    """Grouped bar chart comparing CV Macro F1 and held-out test metrics across models."""
    metric_map = {
        "cv_f1_macro_mean": "CV Macro F1",
        "test_f1_macro": "Test Macro F1",
        "test_accuracy": "Test Accuracy",
        "test_precision_macro": "Test Macro Precision",
        "test_recall_macro": "Test Macro Recall",
    }
    melted = comp_df.melt(
        id_vars=["model"],
        value_vars=list(metric_map.keys()),
        var_name="metric_key",
        value_name="score",
    )
    melted["metric"] = melted["metric_key"].map(metric_map)
    model_order = comp_df["model"].tolist()
    metric_order = list(metric_map.values())

    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("model:N", sort=model_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("metric:N", sort=metric_order),
            y=alt.Y("score:Q", title="Score (0 – 1)", scale=alt.Scale(domain=[0, 1.0])),
            color=alt.Color(
                "metric:N",
                title="Metric",
                sort=metric_order,
                scale=alt.Scale(domain=metric_order, range=MODEL_METRIC_RANGE),
            ),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("score:Q", title="Score", format=".4f"),
            ],
        )
    )
    return style_chart(chart, height=height, title="Model Comparison: Cross-Validation vs Held-Out Test Metrics")


def cv_stability_chart(comp_df: pd.DataFrame, height: int = 230) -> alt.Chart:
    """Point + ±1 std error-bar plot illustrating 5-fold CV Macro F1 stability."""
    data = comp_df.copy()
    data["low"] = data["cv_f1_macro_mean"] - data["cv_f1_macro_std"]
    data["high"] = data["cv_f1_macro_mean"] + data["cv_f1_macro_std"]
    order = data["model"].tolist()

    domain_low = max(0.0, round(float(data["low"].min()) - 0.04, 2))
    domain_high = min(1.0, round(float(data["high"].max()) + 0.04, 2))

    bars = (
        alt.Chart(data)
        .mark_rule(color=PALETTE["navy"], strokeWidth=2)
        .encode(
            x=alt.X("low:Q", title="5-Fold CV Macro F1 (Mean ± 1 Std)", scale=alt.Scale(domain=[domain_low, domain_high])),
            x2=alt.X2("high:Q"),
            y=alt.Y("model:N", sort=order, title=None),
        )
    )
    pts = (
        alt.Chart(data)
        .mark_circle(size=95, color=PALETTE["teal"])
        .encode(
            x=alt.X("cv_f1_macro_mean:Q"),
            y=alt.Y("model:N", sort=order),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("cv_f1_macro_mean:Q", title="CV Macro F1 Mean", format=".4f"),
                alt.Tooltip("cv_f1_macro_std:Q", title="CV Std (±)", format=".4f"),
                alt.Tooltip("test_f1_macro:Q", title="Test Macro F1", format=".4f"),
            ],
        )
    )
    return style_chart(bars + pts, height=height, title="Cross-Validation Stability (Macro F1 Mean ± 1 SD)")


def confusion_matrix_chart(
    cm: np.ndarray,
    class_names: List[str],
    model_name: str,
    normalize: bool = False,
    height: int = 380,
) -> alt.Chart:
    """Interactive confusion matrix showing sample counts or row-normalized recall."""
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(float) / row_sums

    records = []
    for i, true_cls in enumerate(class_names):
        for j, pred_cls in enumerate(class_names):
            records.append(
                {
                    "True": true_cls,
                    "Predicted": pred_cls,
                    "Count": int(cm[i, j]),
                    "RowPct": round(float(cm_norm[i, j]), 4),
                    "Display": f"{cm_norm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}",
                }
            )
    data = pd.DataFrame(records)
    val_col = "RowPct" if normalize else "Count"
    max_val = float(data[val_col].max()) if not data.empty else 1.0
    threshold = max_val * 0.52 if not normalize else 0.52

    heatmap = (
        alt.Chart(data)
        .mark_rect(stroke="#FFFFFF", strokeWidth=1.5)
        .encode(
            x=alt.X("Predicted:N", sort=class_names, title="Predicted Label", axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("True:N", sort=class_names, title="True Label"),
            color=alt.Color(
                f"{val_col}:Q",
                title="Recall" if normalize else "Count",
                scale=alt.Scale(range=["#F0FDFA", "#5EEAD4", "#0D9488", "#0B1526"]),
            ),
            tooltip=[
                alt.Tooltip("True:N", title="True Label"),
                alt.Tooltip("Predicted:N", title="Predicted Label"),
                alt.Tooltip("Count:Q", title="Test Samples", format=","),
                alt.Tooltip("RowPct:Q", title="Row Recall", format=".1%"),
            ],
        )
    )
    text = (
        alt.Chart(data)
        .mark_text(fontSize=11.5, fontWeight=600)
        .encode(
            x=alt.X("Predicted:N", sort=class_names),
            y=alt.Y("True:N", sort=class_names),
            text="Display:N",
            color=alt.condition(
                alt.datum[val_col] >= threshold,
                alt.value("#FFFFFF"),
                alt.value(PALETTE["ink"]),
            ),
        )
    )
    suffix = "Row-Normalized Recall" if normalize else "Counts"
    return style_chart(heatmap + text, height=height, title=f"{model_name} — Confusion Matrix ({suffix})")


def per_class_metric_chart(
    report_dict: dict,
    class_names: List[str],
    metric_key: str = "f1-score",
    model_name: str = "",
    height: int = 270,
) -> alt.Chart:
    """Bar chart comparing per-class precision, recall, or F1-score for a model."""
    rows = []
    for cls in class_names:
        if cls in report_dict:
            rows.append(
                {
                    "Class": cls,
                    "Score": round(float(report_dict[cls][metric_key]), 4),
                    "Support": int(report_dict[cls]["support"]),
                }
            )
    df = pd.DataFrame(rows)
    pretty = {"precision": "Precision", "recall": "Recall", "f1-score": "F1-Score"}.get(metric_key, metric_key)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3, color=PALETTE["teal"])
        .encode(
            x=alt.X("Score:Q", title=pretty, scale=alt.Scale(domain=[0, 1.0])),
            y=alt.Y("Class:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Class:N", title="Fault Category"),
                alt.Tooltip("Score:Q", title=pretty, format=".4f"),
                alt.Tooltip("Support:Q", title="Test Support", format=","),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, fontSize=10.5, fontWeight=600, color=PALETTE["ink_secondary"])
        .encode(
            x=alt.X("Score:Q"),
            y=alt.Y("Class:N", sort="-x"),
            text=alt.Text("Score:Q", format=".3f"),
        )
    )
    return style_chart(bars + labels, height=height, title=f"{model_name} — Per-Class {pretty}")
