"""GraphiSense Streamlit Web Application.

A professional, visualization-first interface for handwriting image preprocessing,
feature extraction, and dysgraphia screening-support model inference.

Two analysis modes:
- Basic Analysis: Random Forest on 9 static handwriting features
- Advanced Analysis: CNN/ResNet (coming soon)
"""

from pathlib import Path
import sys

# Ensure repository root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

# Import page renderers
from app.page_renderers import (
    render_modelling_page,
    render_methodology_page,
    render_about_page_wrapper,
    render_comparison_page_wrapper,
    render_preprocessing_page_wrapper,
    render_repository_info_page_wrapper,
)

# Import navigation component
from app.components.navigation import render_sidebar


# =============================================================================
# Page Configuration & Styling
# =============================================================================
st.set_page_config(
    page_title="GraphiSense | Computer Vision-Based Handwriting Analysis",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional CSS with design system
st.markdown(
    """
    <style>
    /* Design tokens */
    :root {
        --color-primary: #0284C7;
        --color-primary-hover: #0369A1;
        --color-primary-light: #E0F2FE;
        --color-success: #16A34A;
        --color-success-light: #F0FDF4;
        --color-warning: #D97706;
        --color-warning-light: #FEF3C7;
        --color-danger: #DC2626;
        --color-danger-light: #FEF2F2;
        --color-text: #0F172A;
        --color-text-muted: #64748B;
        --color-border: #E2E8F0;
        --color-bg: #F8FAFC;
        --color-surface: #FFFFFF;
        --radius-sm: 4px;
        --radius-md: 8px;
        --radius-lg: 12px;
        --shadow-sm: 0 1px 2px rgba(0,0,0,0.05);
        --shadow-md: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -2px rgba(0,0,0,0.1);
        --shadow-lg: 0 10px 15px -3px rgba(0,0,0,0.1), 0 4px 6px -4px rgba(0,0,0,0.1);
        --spacing-xs: 4px;
        --spacing-sm: 8px;
        --spacing-md: 16px;
        --spacing-lg: 24px;
        --spacing-xl: 32px;
    }

    /* Global container */
    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Header bar */
    .header-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        padding: 16px 0;
        border-bottom: 1px solid var(--color-border);
        margin-bottom: 24px;
        flex-wrap: wrap;
    }
    .header-left {
        display: flex;
        align-items: baseline;
        gap: 12px;
        flex-wrap: wrap;
    }
    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--color-text);
        letter-spacing: -0.02em;
        margin: 0;
    }
    .app-subtitle {
        font-size: 1rem;
        color: var(--color-text-muted);
        font-weight: 400;
        margin: 0;
    }
    .prototype-badge {
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        color: #0369A1;
        background-color: var(--color-primary-light);
        padding: 4px 10px;
        border-radius: 999px;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .mode-badge {
        font-size: 0.7rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .mode-badge-basic { background: var(--color-success-light); color: var(--color-success); }
    .mode-badge-advanced { background: var(--color-warning-light); color: var(--color-warning); }

    /* Cards */
    .card {
        background: var(--color-surface);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-md);
        padding: 20px;
        box-shadow: var(--shadow-sm);
    }
    .card-header {
        font-size: 0.875rem;
        font-weight: 600;
        color: var(--color-text);
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Prediction cards */
    .pred-card {
        padding: 16px 20px;
        border-radius: var(--radius-md);
        margin-bottom: 16px;
        font-size: 1rem;
        line-height: 1.5;
    }
    .pred-card-pd {
        background-color: var(--color-warning-light);
        color: #92400E;
        border-top: 3px solid var(--color-warning);
    }
    .pred-card-lpd {
        background-color: var(--color-success-light);
        color: #166534;
        border-top: 3px solid var(--color-success);
    }

    /* Probability bars */
    .prob-container {
        background: var(--color-bg);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-md);
        padding: 16px;
        margin-bottom: 16px;
    }
    .prob-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.875rem;
        margin-bottom: 8px;
    }
    .prob-bar-bg {
        flex: 1;
        height: 8px;
        background: var(--color-border);
        border-radius: 4px;
        overflow: hidden;
        margin: 0 12px;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 4px;
    }
    .prob-bar-pd { background: linear-gradient(90deg, #FCD34D, #F59E0B); }
    .prob-bar-lpd { background: linear-gradient(90deg, #86EFAC, #16A34A); }

    /* Metric cards */
    .metric-card {
        background: var(--color-surface);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-md);
        padding: 16px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--color-primary);
        margin-bottom: 4px;
    }
    .metric-label {
        font-size: 0.75rem;
        color: var(--color-text-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Empty state */
    .empty-state {
        text-align: center;
        padding: 48px 24px;
        background: var(--color-bg);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-lg);
    }
    .empty-state-icon {
        font-size: 3rem;
        margin-bottom: 12px;
    }
    .empty-state-title {
        font-size: 1.125rem;
        font-weight: 600;
        color: var(--color-text);
        margin-bottom: 8px;
    }
    .empty-state-text {
        font-size: 0.875rem;
        color: var(--color-text-muted);
        line-height: 1.5;
    }

    /* Progress steps */
    .progress-step {
        background: var(--color-bg);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-md);
        padding: 12px 8px;
        text-align: center;
        min-height: 72px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 6px;
    }
    .progress-step.active {
        background: var(--color-primary-light);
        border-color: var(--color-primary);
    }
    .progress-step.complete {
        background: var(--color-success-light);
        border-color: var(--color-success);
        color: var(--color-success);
    }
    .progress-step-icon {
        width: 24px; height: 24px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 0.75rem; font-weight: 600;
    }
    .progress-step.active .progress-step-icon { background: var(--color-primary); color: white; }
    .progress-step.complete .progress-step-icon { background: var(--color-success); color: white; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        background: var(--color-bg);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-md);
        padding: 10px 20px;
        font-weight: 500;
        color: var(--color-text-muted);
    }
    .stTabs [aria-selected="true"] {
        background: var(--color-primary);
        border-color: var(--color-primary);
        color: white !important;
    }

    /* Sidebar */
    .sidebar-section {
        padding: 16px 0;
        border-bottom: 1px solid var(--color-border);
    }
    .sidebar-section:last-child { border-bottom: none; }

    /* Footer */
    .footer-note {
        font-size: 0.75rem;
        color: var(--color-text-muted);
        text-align: center;
        margin-top: 32px;
        padding-top: 16px;
        border-top: 1px solid var(--color-border);
    }

    /* Image caption */
    .image-caption {
        font-size: 0.75rem;
        color: var(--color-text-muted);
        text-align: center;
        margin-top: 8px;
        padding: 4px;
    }

    /* Expander */
    .stExpander { border: 1px solid var(--color-border); border-radius: var(--radius-md); }
    .stExpander summary { font-weight: 500; }

    /* Dataframe */
    .stDataFrame { border: 1px solid var(--color-border); border-radius: var(--radius-md); }

    /* Button */
    .stButton > button[kind="primary"] {
        background-color: var(--color-primary) !important;
        border-color: var(--color-primary) !important;
        color: white !important;
        font-weight: 600 !important;
        padding: 10px 24px !important;
        border-radius: var(--radius-md) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: var(--color-primary-hover) !important;
        border-color: var(--color-primary-hover) !important;
    }

    /* File uploader */
    .stFileUploader > div {
        border: 2px dashed var(--color-border);
        border-radius: var(--radius-md);
        padding: 16px 20px !important;
        min-height: 80px !important;
    }
    .stFileUploader > div:hover { border-color: var(--color-primary); }
    .stFileUploader [data-testid="stFileUploaderDropzone"] {
        padding: 8px 0 !important;
    }
    .stFileUploader [data-testid="stFileUploaderDropzone"] p {
        margin: 4px 0 !important;
        font-size: 0.875rem !important;
    }

    /* Radio */
    .stRadio > div { gap: 16px; }

    /* Selectbox */
    .stSelectbox > div > div { border-radius: var(--radius-md); }

    /* Status badge */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 500;
    }
    .status-badge.status-ready {
        background: var(--color-success-light);
        color: var(--color-success);
    }
    .status-badge.status-missing {
        background: var(--color-danger-light);
        color: var(--color-danger);
    }
    .status-dot {
        width: 8px; height: 8px; border-radius: 50%;
    }
    .status-ready .status-dot { background: var(--color-success); }
    .status-missing .status-dot { background: var(--color-danger); }

    /* GraphiSense 2026 visual system */
    :root {
        --gs-ink: #111827;
        --gs-muted: #635d52;
        --gs-line: rgba(39, 33, 25, 0.13);
        --gs-coral: #ff6b4a;
        --gs-lime: #dff34f;
        --gs-paper: #e9ddc9;
        --gs-surface: #f1e8d8;
        --gs-nav: #111827;
        --gs-nav-text: #e9e2d4;
        --gs-blue: #3157d5;
        --gs-page-background:
            radial-gradient(circle at 91% 7%, rgba(223,243,79,.2), transparent 20rem),
            radial-gradient(circle at 68% 28%, rgba(255,107,74,.08), transparent 30rem),
            linear-gradient(135deg, #e9ddc9 0%, #e3d5bf 100%);
    }
    html, body, #root, [data-testid="stApp"], .stApp {
        width: 100%;
        min-height: 100vh;
        background: var(--gs-page-background) !important;
        background-color: #e9dfce !important;
    }
    [data-testid="stAppViewContainer"] {
        min-height: 100vh;
        background: var(--gs-page-background) !important;
        color: var(--gs-ink);
        -webkit-font-smoothing: antialiased;
        text-rendering: optimizeLegibility;
    }
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background: transparent !important;
    }
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] label,
    [data-testid="stMain"] [data-testid="stRadioOption"],
    [data-testid="stMain"] [data-testid="stRadioOption"] p,
    [data-testid="stMain"] [data-testid="stSelectbox"] [role="combobox"] {
        color: var(--gs-ink) !important;
    }
    [data-testid="stMain"] [data-testid="stSelectbox"] [role="combobox"] {
        background: var(--gs-surface) !important;
        border-color: var(--gs-line) !important;
    }
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    .stCaption,
    .image-caption,
    .empty-state-text,
    .card,
    .card-header {
        color: var(--gs-ink) !important;
    }
    [data-testid="stCaptionContainer"] {
        color: var(--gs-muted) !important;
    }
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4,
    [data-testid="stAppViewContainer"] h5,
    [data-testid="stAppViewContainer"] h6 {
        color: var(--gs-ink);
    }
    .gs-hero,
    .gs-hero * {
        color: #fff;
    }
    .gs-hero h1 em {
        color: #ffad96;
    }
    .gs-hero-kicker {
        color: var(--gs-lime) !important;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1320px;
        padding: 1.25rem 3rem 3rem;
    }
    [data-testid="stSidebar"] {
        background: var(--gs-nav) !important;
        border-right: 1px solid rgba(255,255,255,.09);
    }
    [data-testid="stSidebar"] > div:first-child { padding: 1.25rem .9rem 1.5rem; }
    .gs-brand {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 4px 8px 22px;
    }
    .gs-brand-mark {
        width: 38px;
        height: 38px;
        display: grid;
        place-items: center;
        border-radius: 12px;
        background: var(--gs-lime);
        color: var(--gs-ink);
        font-size: 12px;
        letter-spacing: -.04em;
        font-weight: 800;
        transform: rotate(-3deg);
    }
    .gs-brand strong {
        display: block;
        color: #f8f3e9;
        font-size: 15px;
    }
    .gs-brand small {
        color: #b8b3a8;
        font-size: 11px;
    }
    .gs-nav-label {
        margin: 0 8px 7px;
        color: #a6a093;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 6px;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] {
        min-height: 44px;
        align-items: center;
        border: 1px solid transparent;
        border-radius: 11px;
        padding: 9px 12px;
        color: var(--gs-nav-text) !important;
        transition: background 160ms ease, border-color 160ms ease, transform 160ms ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
        background: rgba(255,255,255,.08);
        border-color: rgba(255,255,255,.1);
        transform: translateX(2px);
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
        background: var(--gs-lime);
        border-color: var(--gs-lime);
        color: var(--gs-ink) !important;
        box-shadow: 0 8px 22px rgba(223,243,79,.16);
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] p {
        color: var(--gs-nav-text) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {
        color: var(--gs-ink) !important;
    }
    .header-bar {
        margin: 0 0 18px;
        padding: 14px 0 12px;
        border: 0;
    }
    .app-title { font-size: 20px; }
    .app-subtitle { font-size: 13px; }
    .prototype-badge {
        background: rgba(17,24,39,.06);
        color: var(--gs-ink);
        border: 1px solid var(--gs-line);
        letter-spacing: .12em;
    }
    .gs-hero {
        position: relative;
        overflow: hidden;
        min-height: 280px;
        display: grid;
        grid-template-columns: 1.25fr .75fr;
        align-items: end;
        border-radius: 24px;
        background: var(--gs-ink);
        color: white;
        padding: 38px 42px 34px;
        margin: 6px 0 26px;
        animation: gs-hero-enter 700ms cubic-bezier(.2,.8,.2,1) both;
    }
    @keyframes gs-hero-enter {
        from { opacity: 0; transform: translateY(12px) scale(.985); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }
    .gs-hero:before {
        content: "";
        position: absolute;
        width: 330px;
        height: 330px;
        right: -70px;
        top: -150px;
        border: 1px solid rgba(255,255,255,.13);
        border-radius: 50%;
        box-shadow:
            0 0 0 48px rgba(255,255,255,.025),
            0 0 0 96px rgba(255,255,255,.018);
    }
    .gs-hero-kicker {
        color: var(--gs-lime);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin-bottom: 14px;
    }
    .gs-hero h1 {
        max-width: 720px;
        margin: 0;
        font-size: clamp(34px, 4vw, 52px);
        line-height: 1.02;
        letter-spacing: -.065em;
        font-weight: 780;
    }
    .gs-hero h1 em {
        color: #ffad96;
        font-family: Georgia, "Times New Roman", serif;
        font-weight: 400;
    }
    .gs-hero-side {
        position: relative;
        z-index: 1;
        justify-self: end;
        max-width: 250px;
        padding: 14px 16px;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 14px;
        background: rgba(255,255,255,.06);
        color: rgba(255,255,255,.72);
        font-size: 12px;
        line-height: 1.55;
    }
    .gs-facts {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin: -10px 0 24px;
    }
    .gs-fact {
        padding: 14px 16px;
        border: 1px solid var(--gs-line);
        border-radius: 14px;
        background: rgba(241,232,216,.94);
        animation: gs-fact-enter 520ms cubic-bezier(.2,.8,.2,1) both;
    }
    .gs-fact:nth-child(2) { animation-delay: 80ms; }
    .gs-fact:nth-child(3) { animation-delay: 160ms; }
    @keyframes gs-fact-enter {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .gs-fact strong {
        display: block;
        color: var(--gs-ink);
        font-size: 18px;
        letter-spacing: -.03em;
    }
    .gs-fact span {
        color: var(--gs-muted);
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: .08em;
    }
    .gs-image-preview {
        width: 100%;
        max-width: 220px;
        margin: 0 auto;
        overflow: hidden;
        border: 1px solid var(--gs-line);
        border-radius: 14px;
        background: #edf0e8;
        box-shadow: 0 10px 30px rgba(17,24,39,.08);
        transition: transform 220ms ease, box-shadow 220ms ease;
    }
    .gs-image-preview:hover {
        transform: translateY(-3px);
        box-shadow: 0 16px 36px rgba(17,24,39,.13);
    }
    .gs-image-preview img {
        width: 100%;
        height: 150px;
        object-fit: contain;
        display: block;
    }
    .gs-image-action {
        margin-top: 8px;
        text-align: center;
    }
    .stPlotlyChart, [data-testid="stExpander"], [data-testid="stFileUploaderDropzone"], .gs-fact {
        transition: transform 220ms ease, box-shadow 220ms ease;
    }
    [data-testid="stExpander"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 16px 40px rgba(17,24,39,.08) !important;
    }
    @media (prefers-reduced-motion: reduce) {
        .gs-hero, .gs-fact, [data-testid="stExpander"], .gs-image-preview {
            animation: none !important;
            transition: none !important;
        }
    }
    .card, [data-testid="stExpander"], [data-testid="stFileUploaderDropzone"] {
        border: 1px solid var(--gs-line) !important;
        border-radius: 16px !important;
        box-shadow: 0 12px 40px rgba(17,24,39,.055) !important;
    }
    [data-testid="stExpander"] {
        background: rgba(241,232,216,.92) !important;
    }
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] details summary {
        background: #f1e8d8 !important;
        color: var(--gs-ink) !important;
        border-radius: 16px;
    }
    [data-testid="stExpander"] details summary:hover {
        background: #e6d9c4 !important;
    }
    [data-testid="stExpander"] details summary p,
    [data-testid="stExpander"] details summary span {
        color: var(--gs-ink) !important;
    }
    .stButton > button[kind="primary"] {
        min-height: 48px;
        border-radius: 12px !important;
        background: var(--gs-coral) !important;
        border: 0 !important;
        box-shadow: 0 10px 24px rgba(255,107,74,.22) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: #e85a3b !important;
        transform: translateY(-1px);
    }
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(241,232,216,.96);
        color: var(--gs-ink) !important;
    }
    [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploader"] section {
        color: var(--gs-ink) !important;
    }
    .pred-card {
        border: 1px solid var(--gs-line);
        border-radius: 16px;
        background: #f1e8d8 !important;
        color: var(--gs-ink) !important;
        box-shadow: 0 12px 40px rgba(17,24,39,.055);
    }
    .footer-note { margin-top: 48px; }
    @media (max-width: 800px) {
        .block-container { padding: 1rem 1.1rem 2rem; }
        .gs-hero {
            grid-template-columns: 1fr;
            min-height: 260px;
            padding: 28px 24px;
        }
        .gs-hero-side { display: none; }
        .gs-facts { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# Main Application
# =============================================================================

def main():
    """Main application entry point."""

    # Render sidebar and get selected navigation
    selected_nav = render_sidebar()

    # Header
    st.markdown(
        f"""
        <div class="header-bar">
            <div class="header-left">
                <span class="app-title">GraphiSense</span>
                <span class="app-subtitle">Computer vision-based handwriting analysis</span>
            </div>
            <span class="prototype-badge">Research Prototype</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Route to the appropriate page
    if selected_nav == "Modelling":
        st.markdown(
            """
            <section class="gs-hero">
                <div>
                    <div class="gs-hero-kicker">GraphiSense / Research Prototype</div>
                    <h1>Computer Vision-Based<br><em>Handwriting Analysis</em><br>for Dysgraphia Screening Support</h1>
                </div>
                <div class="gs-hero-side">
                    A screening-support workspace for preprocessing, model analysis,
                    and transparent interpretation. Built for research, not diagnosis.
                </div>
            </section>
            <div class="gs-facts">
                <div class="gs-fact"><strong>25 features</strong><span>Geometric + spatial</span></div>
                <div class="gs-fact"><strong>2 models</strong><span>Random Forest + CNN</span></div>
                <div class="gs-fact"><strong>Static only</strong><span>No clinical claim</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_modelling_page()
    elif selected_nav == "Methodology":
        render_methodology_page()
    elif selected_nav == "RF vs CNN Comparison":
        render_comparison_page_wrapper()
    elif selected_nav == "Preprocessing":
        render_preprocessing_page_wrapper()
    elif selected_nav == "Repository Info":
        render_repository_info_page_wrapper()
    elif selected_nav == "About Dysgraphia":
        render_about_page_wrapper()


if __name__ == "__main__":
    main()