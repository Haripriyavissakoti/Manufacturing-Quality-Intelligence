"""SteelSight AI design tokens, enterprise CSS theme, and reusable layout primitives.

Aesthetic: compact dark navy navigation sidebar, neutral industrial workspace,
restrained teal accents, crisp tabular typography, minimal decoration, zero emojis.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import altair as alt
import streamlit as st

PALETTE: Dict[str, str] = {
    "navy": "#0B1526",
    "navy_surface": "#122138",
    "navy_border": "#1E3250",
    "navy_text": "#E2E8F0",
    "navy_muted": "#94A3B8",
    "workspace": "#F5F7FA",
    "surface": "#FFFFFF",
    "surface_alt": "#F8FAFC",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "ink": "#0F172A",
    "ink_secondary": "#334155",
    "ink_muted": "#64748B",
    "teal": "#0D9488",
    "teal_dark": "#0F766E",
    "teal_tint": "#F0FDFA",
    "teal_border": "#99F6E4",
    "blue": "#1D4ED8",
    "slate": "#475569",
    "slate_light": "#94A3B8",
    "amber": "#B45309",
    "amber_bg": "#FFFBEB",
    "crimson": "#B91C1C",
    "crimson_bg": "#FEF2F2",
    "emerald": "#047857",
    "emerald_bg": "#ECFDF5",
    "info_bg": "#F0F9FF",
    "info_border": "#0369A1",
}

FAULT_COLOR_RANGE: List[str] = [
    "#0D9488",  # Teal
    "#0F172A",  # Industrial charcoal/navy
    "#0369A1",  # Steel blue
    "#64748B",  # Slate
    "#B45309",  # Industrial amber
    "#475569",  # Dark slate
    "#14B8A6",  # Bright teal
]

MODEL_METRIC_RANGE: List[str] = [
    "#0B1526",  # CV Macro F1
    "#0D9488",  # Test Macro F1
    "#0369A1",  # Test Accuracy
    "#64748B",  # Test Macro Precision
    "#94A3B8",  # Test Macro Recall
]


def inject_theme() -> None:
    """Inject compact enterprise industrial styling for SteelSight AI."""
    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {PALETTE["ink"]};
        }}

        [data-testid="stAppViewContainer"] {{
            background-color: {PALETTE["workspace"]};
        }}

        [data-testid="stHeader"] {{
            background-color: rgba(245, 247, 250, 0.9);
            backdrop-filter: blur(6px);
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}

        /* Compact Dark Navy Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["navy"]};
            border-right: 1px solid {PALETTE["navy_border"]};
            width: 270px !important;
        }}
        section[data-testid="stSidebar"] > div {{
            padding-top: 1.2rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label {{
            color: {PALETTE["navy_text"]};
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: {PALETTE["navy_border"]};
            margin: 0.85rem 0;
        }}

        /* Navigation menu items */
        section[data-testid="stSidebar"] div[data-baseweb="radio"] > div {{
            gap: 0.2rem;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="radio"] label {{
            background: transparent;
            border-radius: 5px;
            padding: 0.48rem 0.65rem;
            margin: 0;
            border-left: 3px solid transparent;
            font-size: 0.84rem;
            line-height: 1.3;
            transition: background-color 0.14s ease, border-color 0.14s ease;
            cursor: pointer;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="radio"] label:hover {{
            background-color: {PALETTE["navy_surface"]};
        }}
        section[data-testid="stSidebar"] div[data-baseweb="radio"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[data-baseweb="radio"] label:has(input:checked) {{
            background-color: {PALETTE["navy_surface"]};
            border-left-color: {PALETTE["teal"]};
            color: #FFFFFF;
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="radio"] label > div:first-child {{
            display: none;
        }}

        /* Sidebar identity block */
        .ss-brand {{
            padding: 0.1rem 0.2rem 0.9rem 0.2rem;
            border-bottom: 1px solid {PALETTE["navy_border"]};
            margin-bottom: 0.85rem;
        }}
        .ss-brand-tag {{
            display: inline-block;
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #5EEAD4;
            margin-bottom: 0.25rem;
        }}
        .ss-brand-name {{
            font-size: 1.18rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .ss-brand-desc {{
            font-size: 0.72rem;
            color: {PALETTE["navy_muted"]};
            margin-top: 0.22rem;
            line-height: 1.35;
        }}
        .ss-nav-label {{
            font-size: 0.65rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: {PALETTE["navy_muted"]};
            margin: 0.35rem 0 0.35rem 0.25rem;
        }}
        .ss-sidebar-box {{
            background-color: {PALETTE["navy_surface"]};
            border: 1px solid {PALETTE["navy_border"]};
            border-radius: 6px;
            padding: 0.65rem 0.75rem;
            font-size: 0.73rem;
            line-height: 1.5;
            color: {PALETTE["navy_muted"]};
        }}
        .ss-sidebar-box strong {{
            color: {PALETTE["navy_text"]};
            font-weight: 600;
        }}
        .ss-sidebar-foot {{
            font-size: 0.68rem;
            color: #7C8EA6;
            margin-top: 0.75rem;
            line-height: 1.4;
        }}

        /* Top workspace header */
        .ss-header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 0.75rem;
            padding-bottom: 0.85rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid {PALETTE["border_strong"]};
        }}
        .ss-eyebrow {{
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: {PALETTE["teal_dark"]};
            margin-bottom: 0.15rem;
        }}
        .ss-title {{
            font-size: 1.58rem;
            font-weight: 700;
            color: {PALETTE["ink"]};
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0;
        }}
        .ss-subtitle {{
            font-size: 0.87rem;
            color: {PALETTE["ink_secondary"]};
            margin: 0.25rem 0 0 0;
            max-width: 820px;
            line-height: 1.45;
        }}
        .ss-badge {{
            font-size: 0.72rem;
            font-weight: 600;
            color: {PALETTE["teal_dark"]};
            background-color: {PALETTE["teal_tint"]};
            border: 1px solid {PALETTE["teal_border"]};
            padding: 0.26rem 0.58rem;
            border-radius: 5px;
            white-space: nowrap;
        }}

        /* Restrained inline metrics strip */
        .ss-metric-strip {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.7rem;
            margin-bottom: 1rem;
        }}
        .ss-metric {{
            background-color: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 3px solid {PALETTE["teal"]};
            border-radius: 6px;
            padding: 0.72rem 0.9rem;
        }}
        .ss-metric.navy {{ border-left-color: {PALETTE["navy"]}; }}
        .ss-metric.amber {{ border-left-color: {PALETTE["amber"]}; }}
        .ss-metric.crimson {{ border-left-color: {PALETTE["crimson"]}; }}
        .ss-metric.slate {{ border-left-color: {PALETTE["slate"]}; }}
        .ss-metric-label {{
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETTE["ink_muted"]};
            margin-bottom: 0.22rem;
        }}
        .ss-metric-value {{
            font-size: 1.38rem;
            font-weight: 700;
            color: {PALETTE["ink"]};
            letter-spacing: -0.02em;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .ss-metric-note {{
            font-size: 0.73rem;
            color: {PALETTE["ink_muted"]};
            margin-top: 0.2rem;
        }}

        /* Section heading */
        .ss-section {{
            margin: 1.1rem 0 0.55rem 0;
        }}
        .ss-section-title {{
            font-size: 0.98rem;
            font-weight: 600;
            color: {PALETTE["ink"]};
            margin: 0;
        }}
        .ss-section-desc {{
            font-size: 0.8rem;
            color: {PALETTE["ink_muted"]};
            margin: 0.14rem 0 0 0;
        }}

        /* Clean surface panels */
        .ss-panel {{
            background-color: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 6px;
            padding: 0.95rem 1.1rem;
            height: 100%;
        }}
        .ss-panel-title {{
            font-size: 0.88rem;
            font-weight: 600;
            color: {PALETTE["ink"]};
            margin: 0 0 0.5rem 0;
            padding-bottom: 0.38rem;
            border-bottom: 1px solid {PALETTE["border"]};
        }}
        .ss-panel ul {{
            margin: 0.2rem 0 0 0;
            padding-left: 1.1rem;
            font-size: 0.82rem;
            color: {PALETTE["ink_secondary"]};
            line-height: 1.58;
        }}
        .ss-panel li {{
            margin-bottom: 0.25rem;
        }}

        /* Callout banners */
        .ss-callout {{
            border: 1px solid {PALETTE["border"]};
            border-left: 3px solid {PALETTE["info_border"]};
            background-color: {PALETTE["info_bg"]};
            color: {PALETTE["ink_secondary"]};
            border-radius: 5px;
            padding: 0.65rem 0.9rem;
            font-size: 0.81rem;
            line-height: 1.48;
            margin: 0.4rem 0 0.85rem 0;
        }}
        .ss-callout.warning {{
            border-left-color: {PALETTE["amber"]};
            background-color: {PALETTE["amber_bg"]};
        }}
        .ss-callout.success {{
            border-left-color: {PALETTE["emerald"]};
            background-color: {PALETTE["emerald_bg"]};
        }}
        .ss-callout.neutral {{
            border-left-color: {PALETTE["slate"]};
            background-color: {PALETTE["surface"]};
        }}
        .ss-callout strong {{
            color: {PALETTE["ink"]};
        }}

        /* Prediction / inspection highlight banner */
        .ss-result-banner {{
            background-color: {PALETTE["navy"]};
            color: #FFFFFF;
            border-radius: 6px;
            border-left: 4px solid {PALETTE["teal"]};
            padding: 0.95rem 1.2rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            margin: 0.5rem 0 0.85rem 0;
        }}
        .ss-result-label {{
            font-size: 0.66rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: {PALETTE["navy_muted"]};
        }}
        .ss-result-title {{
            font-size: 1.42rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-top: 0.12rem;
        }}
        .ss-result-meta {{
            display: flex;
            gap: 1.5rem;
            flex-wrap: wrap;
        }}
        .ss-result-stat-val {{
            font-size: 1.18rem;
            font-weight: 700;
            color: #5EEAD4;
            font-variant-numeric: tabular-nums;
        }}

        /* Form group headings */
        .ss-form-group {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {PALETTE["teal_dark"]};
            border-bottom: 1px solid {PALETTE["border"]};
            padding-bottom: 0.25rem;
            margin: 0.75rem 0 0.5rem 0;
        }}

        /* Controls */
        button[kind="primary"] {{
            background-color: {PALETTE["teal"]} !important;
            border-color: {PALETTE["teal"]} !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 5px !important;
        }}
        button[kind="primary"]:hover {{
            background-color: {PALETTE["teal_dark"]} !important;
            border-color: {PALETTE["teal_dark"]} !important;
        }}
        button[data-baseweb="tab"] {{
            font-size: 0.84rem;
            font-weight: 500;
            color: {PALETTE["ink_secondary"]};
            padding: 0.48rem 0.85rem;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {PALETTE["teal_dark"]} !important;
            font-weight: 600 !important;
        }}
        div[data-baseweb="tab-highlight"] {{
            background-color: {PALETTE["teal"]} !important;
        }}
        [data-testid="stForm"],
        div[data-testid="stExpander"] {{
            background-color: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 6px;
        }}
        div[data-testid="stVegaLiteChart"] {{
            background-color: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 6px;
            padding: 0.55rem 0.7rem 0.2rem 0.7rem;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {PALETTE["border"]};
            border-radius: 6px;
            overflow: hidden;
        }}
        footer {{
            visibility: hidden;
        }}
    </style>
    """
    clean_css = "\n".join(line.strip() for line in css.splitlines() if line.strip())
    st.markdown(clean_css, unsafe_allow_html=True)


def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    badge_text: Optional[str] = None,
) -> None:
    """Render a consistent industrial workspace header."""
    badge_html = f'<div class="ss-badge">{html.escape(badge_text)}</div>' if badge_text else ""
    st.markdown(
        f'<div class="ss-header">'
        f'<div>'
        f'<div class="ss-eyebrow">{html.escape(eyebrow)}</div>'
        f'<h1 class="ss-title">{html.escape(title)}</h1>'
        f'<p class="ss-subtitle">{html.escape(subtitle)}</p>'
        f'</div>'
        f'{badge_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_metric_strip(items: List[Dict[str, Any]]) -> None:
    """Render a compact horizontal row of restrained metric tiles."""
    blocks = []
    for item in items:
        accent = item.get("accent", "teal")
        cls = accent if accent in ("navy", "amber", "crimson", "slate") else ""
        note_html = (
            f'<div class="ss-metric-note">{html.escape(str(item["note"]))}</div>'
            if item.get("note")
            else ""
        )
        blocks.append(
            f'<div class="ss-metric {cls}">'
            f'<div class="ss-metric-label">{html.escape(str(item["label"]))}</div>'
            f'<div class="ss-metric-value">{html.escape(str(item["value"]))}</div>'
            f'{note_html}'
            f'</div>'
        )
    st.markdown(f'<div class="ss-metric-strip">{"".join(blocks)}</div>', unsafe_allow_html=True)


def render_section(title: str, description: Optional[str] = None) -> None:
    """Render a clean section title and optional concise description."""
    desc_html = f'<p class="ss-section-desc">{html.escape(description)}</p>' if description else ""
    st.markdown(
        f'<div class="ss-section"><h3 class="ss-section-title">{html.escape(title)}</h3>{desc_html}</div>',
        unsafe_allow_html=True,
    )


def render_callout(title: str, body: str, variant: str = "info") -> None:
    """Render a restrained left-bordered callout notice."""
    cls = variant if variant in ("warning", "success", "neutral") else ""
    st.markdown(
        f'<div class="ss-callout {cls}"><strong>{html.escape(title)}:</strong> {html.escape(body)}</div>',
        unsafe_allow_html=True,
    )


def render_panel_list(title: str, bullets: List[str]) -> None:
    """Render a clean bordered panel with structured bullet items."""
    items = "".join(f"<li>{b}</li>" for b in bullets)
    st.markdown(
        f'<div class="ss-panel"><div class="ss-panel-title">{html.escape(title)}</div><ul>{items}</ul></div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, command: Optional[str] = None) -> None:
    """Render an informative missing-artifact or empty-state message."""
    render_callout(title, message, variant="warning")
    if command:
        st.code(command, language="bash")


def style_chart(
    chart: alt.Chart | alt.LayerChart,
    height: int = 300,
    title: str = "",
) -> alt.Chart | alt.LayerChart:
    """Apply consistent typography, gridlines, background, and sizing to Altair charts."""
    configured = chart.properties(height=height)
    if title:
        configured = configured.properties(
            title=alt.TitleParams(
                text=title,
                anchor="start",
                fontSize=12.5,
                fontWeight=600,
                color=PALETTE["ink"],
                offset=10,
            )
        )
    return (
        configured.configure(
            font="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            background=PALETTE["surface"],
        )
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=PALETTE["ink_secondary"],
            titleColor=PALETTE["ink"],
            labelFontSize=10.5,
            titleFontSize=11,
            titleFontWeight=600,
            gridColor="#E2E8F0",
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
        )
        .configure_legend(
            titleColor=PALETTE["ink"],
            labelColor=PALETTE["ink_secondary"],
            titleFontSize=10.5,
            labelFontSize=10.5,
            orient="top",
            symbolSize=70,
        )
    )
