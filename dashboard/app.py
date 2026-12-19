"""SteelSight AI — Manufacturing Quality Intelligence & Defect Investigation Platform.

Five functional workspaces backed strictly by saved project datasets, pipelines,
and evaluation outputs from the UCI Steel Plates Faults dataset (ID: 198):
1. Quality Inspection Command Center
2. Defect Classification Workbench
3. Anomaly Investigation Center
4. Defect Intelligence & Analysis
5. ML Model Evaluation Lab

Launch from project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable regardless of launch directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_loader import (
    ANOMALY_SUMMARY_JSON,
    MODEL_METADATA_PATH,
    VALIDATION_REPORT_PATH,
    load_json_safe,
)
from dashboard.theme import inject_theme
from dashboard.views.anomaly_center import render_anomaly_center
from dashboard.views.command_center import render_command_center
from dashboard.views.defect_intelligence import render_defect_intelligence
from dashboard.views.evaluation_lab import render_evaluation_lab
from dashboard.views.workbench import render_classification_workbench

WORKSPACES = [
    "Quality Inspection Command Center",
    "Defect Classification Workbench",
    "Anomaly Investigation Center",
    "Defect Intelligence & Analysis",
    "ML Model Evaluation Lab",
]

st.set_page_config(
    page_title="SteelSight AI — Manufacturing Quality Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_sidebar(
    val_report: dict | None,
    model_meta: dict | None,
    anomaly_summary: dict | None,
) -> str:
    """Render the compact dark navy navigation sidebar with live metadata."""
    with st.sidebar:
        st.markdown(
            '<div class="ss-brand">'
            '<div class="ss-brand-tag">Industrial Analytics</div>'
            '<div class="ss-brand-name">SteelSight AI</div>'
            '<div class="ss-brand-desc">Manufacturing Quality Intelligence &amp; Defect Investigation Platform</div>'
            '</div>'
            '<div class="ss-nav-label">Workspaces</div>',
            unsafe_allow_html=True,
        )

        selected = st.radio(
            "Workspaces",
            options=WORKSPACES,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown('<div class="ss-nav-label">Platform Context</div>', unsafe_allow_html=True)

        records_txt = f"{val_report['row_count']:,} records" if val_report else "Dataset missing"
        model_txt = str(model_meta["best_model_name"]) if model_meta else "Not loaded"
        cv_txt = (
            f"{model_meta['best_model_metrics']['cv_f1_macro_mean']:.4f}"
            if model_meta
            else "N/A"
        )
        anom_txt = (
            f"{anomaly_summary['anomaly_count']:,} ({anomaly_summary['anomaly_percentage']:.1f}%)"
            if anomaly_summary
            else "N/A"
        )

        st.markdown(
            f'<div class="ss-sidebar-box">'
            f'<div><strong>Dataset:</strong> UCI Steel Plates Faults (198)</div>'
            f'<div><strong>Scope:</strong> {html.escape(records_txt)} · 27 features · 7 classes</div>'
            f'<div style="margin-top:0.4rem;"><strong>Model:</strong> {html.escape(model_txt)}</div>'
            f'<div><strong>CV Macro F1:</strong> {html.escape(cv_txt)}</div>'
            f'<div><strong>Unusual Flags:</strong> {html.escape(anom_txt)}</div>'
            f'</div>'
            f'<div class="ss-sidebar-foot">'
            f'Non-time-series inspection dataset. No fabricated factory, shift, machine, or cost metrics.'
            f'</div>',
            unsafe_allow_html=True,
        )
    return selected


def main() -> None:
    """Application entrypoint: inject theme, render sidebar, route selected workspace."""
    inject_theme()
    val_report = load_json_safe(VALIDATION_REPORT_PATH)
    model_meta = load_json_safe(MODEL_METADATA_PATH)
    anomaly_summary = load_json_safe(ANOMALY_SUMMARY_JSON)

    page = _render_sidebar(val_report, model_meta, anomaly_summary)

    if page == "Quality Inspection Command Center":
        render_command_center()
    elif page == "Defect Classification Workbench":
        render_classification_workbench()
    elif page == "Anomaly Investigation Center":
        render_anomaly_center()
    elif page == "Defect Intelligence & Analysis":
        render_defect_intelligence()
    elif page == "ML Model Evaluation Lab":
        render_evaluation_lab()


if __name__ == "__main__":
    main()
