"""Sales Analytics Dashboard — Interactive Plotly & Matplotlib Visualizations.

Connects the navy-and-purple light-themed Streamlit UI to the existing
modular Python pipeline (`src.data_loader`, `src.data_cleaning`, and
`src.sales_analysis`) with interactive Date Range, Category, and Region
filters and six visualizations powered by Plotly and Matplotlib.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_cleaning import clean_dataset
from src.data_loader import load_multiple_csv, load_single_csv, normalize_column_names
from src.report_generator import generate_sales_report
from src.sales_analysis import (
    analyze_category_sales,
    analyze_city_sales,
    analyze_monthly_sales,
    analyze_region_sales,
    analyze_top_products,
    calculate_key_metrics,
    generate_business_insights,
)

# Project directory paths
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"

# Design palette (Clean light theme + Navy Blue & Purple accents)
NAVY_DARK = "#0F294A"
NAVY_MID = "#1B365D"
PURPLE_ACCENT = "#6D28D9"
PURPLE_MID = "#7C3AED"
PURPLE_LIGHT = "#EDE9FE"
BG_PAGE = "#F6F8FC"
CARD_BG = "#FFFFFF"
BORDER_COLOR = "#E2E8F0"
TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#64748B"

CHART_PALETTE = [NAVY_DARK, PURPLE_ACCENT, "#2563EB", "#9333EA", "#0EA5E9", "#4F46E5"]

NAV_SECTIONS: Tuple[str, ...] = (
    "Dashboard Overview",
    "Monthly Sales",
    "Product Analysis",
    "City Analysis",
    "Category & Region",
    "Data Explorer",
)


def configure_page() -> None:
    """Configure Streamlit page metadata and responsive wide layout."""
    st.set_page_config(
        page_title="Sales Analytics Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def inject_custom_css() -> None:
    """Apply clean business-analytics styling with navy and purple accents."""
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {BG_PAGE};
                color: {TEXT_PRIMARY};
                font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
            }}

            .block-container {{
                padding-top: 1.75rem;
                padding-bottom: 2.5rem;
                max-width: 1400px;
            }}

            /* Clean Midnight-Navy Minimal Sidebar (Reference Style) */
            section[data-testid="stSidebar"] {{
                background-color: #0F172A;
                border-right: 1px solid rgba(255, 255, 255, 0.06);
            }}

            section[data-testid="stSidebar"] > div:first-child {{
                padding-top: 1.4rem;
                padding-left: 1.1rem;
                padding-right: 1.1rem;
                display: flex;
                flex-direction: column;
                height: 100%;
            }}

            section[data-testid="stSidebar"] * {{
                color: #E2E8F0;
            }}

            /* Minimal Borderless Brand Header */
            .sidebar-brand {{
                padding: 0.2rem 0.35rem 1.65rem 0.35rem;
            }}

            .sidebar-brand-row {{
                display: flex;
                align-items: center;
                gap: 0.7rem;
            }}

            .sidebar-brand-title {{
                font-size: 1.48rem;
                font-weight: 700;
                color: #FFFFFF;
                line-height: 1.15;
                letter-spacing: -0.02em;
                margin: 0;
            }}

            .sidebar-brand-sub {{
                font-size: 0.84rem;
                color: #94A3B8;
                margin: 0.45rem 0 0 0;
                font-weight: 400;
            }}

            /* Clean Borderless Left-Aligned Nav Buttons */
            section[data-testid="stSidebar"] .stButton {{
                margin-bottom: 0.15rem;
            }}

            section[data-testid="stSidebar"] .stButton > button {{
                width: 100%;
                display: flex !important;
                justify-content: flex-start !important;
                align-items: center !important;
                gap: 0.65rem !important;
                text-align: left !important;
                border-radius: 10px;
                padding: 0.68rem 0.9rem;
                font-size: 0.94rem;
                font-weight: 500;
                border: none !important;
                box-shadow: none !important;
                transition: background-color 0.15s ease, color 0.15s ease;
            }}

            section[data-testid="stSidebar"] .stButton > button > div,
            section[data-testid="stSidebar"] .stButton > button p {{
                text-align: left !important;
                margin: 0 !important;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
                background-color: transparent !important;
                color: #CBD5E1 !important;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
                background-color: rgba(255, 255, 255, 0.05) !important;
                color: #FFFFFF !important;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
                background-color: #1E293B !important;
                color: #FFFFFF !important;
                font-weight: 600 !important;
            }}

            section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
                background-color: #263449 !important;
            }}

            /* Bottom Toggle & Subtle Dataset Meta */
            .sidebar-spacer {{
                height: 7rem;
            }}

            .sidebar-bottom-meta {{
                font-size: 0.75rem;
                color: #64748B;
                padding: 0.35rem 0.35rem 0 0.35rem;
                line-height: 1.4;
            }}

            .dashboard-header {{
                background:
                    radial-gradient(circle at 88% 18%, rgba(167, 139, 250, 0.35) 0%, transparent 42%),
                    radial-gradient(circle at 12% 85%, rgba(56, 189, 248, 0.18) 0%, transparent 38%),
                    linear-gradient(135deg, #09192F 0%, {NAVY_DARK} 48%, {NAVY_MID} 72%, {PURPLE_ACCENT} 100%);
                padding: 1.75rem 2.1rem;
                border-radius: 18px;
                color: #FFFFFF;
                margin-bottom: 1.35rem;
                box-shadow: 0 12px 30px rgba(15, 41, 74, 0.16);
                border: 1px solid rgba(255, 255, 255, 0.1);
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 1rem;
            }}

            .dashboard-title {{
                margin: 0;
                font-size: 1.85rem;
                font-weight: 700;
                letter-spacing: -0.02em;
                color: #FFFFFF;
            }}

            .dashboard-subtitle {{
                margin: 0.3rem 0 0 0;
                font-size: 0.98rem;
                color: #CBD5E1;
                font-weight: 400;
            }}

            .status-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.48rem 0.95rem;
                border-radius: 999px;
                font-size: 0.84rem;
                font-weight: 600;
                background: rgba(255, 255, 255, 0.14);
                border: 1px solid rgba(255, 255, 255, 0.25);
                color: #FFFFFF;
                backdrop-filter: blur(6px);
            }}

            .status-dot {{
                width: 9px;
                height: 9px;
                border-radius: 50%;
                display: inline-block;
            }}

            .status-dot-ready {{
                background-color: #34D399;
                box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.28);
            }}

            .status-dot-pending {{
                background-color: #FBBF24;
                box-shadow: 0 0 0 3px rgba(251, 191, 36, 0.28);
            }}

            .status-dot-error {{
                background-color: #F87171;
                box-shadow: 0 0 0 3px rgba(248, 113, 113, 0.28);
            }}

            .filter-bar-title {{
                font-size: 0.82rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {NAVY_MID};
                margin-bottom: 0.45rem;
            }}

            .kpi-card {{
                position: relative;
                overflow: hidden;
                background-color: {CARD_BG};
                border: 1px solid {BORDER_COLOR};
                border-radius: 16px;
                padding: 1.25rem 1.35rem 1.15rem 1.35rem;
                box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
                transition: transform 0.18s ease, box-shadow 0.18s ease;
                height: 100%;
            }}

            .kpi-card::before {{
                content: "";
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 4px;
                background: linear-gradient(90deg, {PURPLE_ACCENT}, #9333EA);
            }}

            .kpi-card-navy::before {{
                background: linear-gradient(90deg, {NAVY_DARK}, #2563EB);
            }}

            .kpi-card:hover {{
                transform: translateY(-3px);
                box-shadow: 0 10px 24px rgba(15, 41, 74, 0.10);
            }}

            .kpi-top-row {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.55rem;
            }}

            .kpi-icon-badge {{
                width: 36px;
                height: 36px;
                border-radius: 10px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
            }}

            .kpi-label {{
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {TEXT_MUTED};
                margin: 0;
            }}

            .kpi-value {{
                font-size: 1.85rem;
                font-weight: 800;
                color: {NAVY_DARK};
                line-height: 1.15;
                letter-spacing: -0.02em;
                margin-bottom: 0.55rem;
            }}

            .kpi-pill {{
                display: inline-block;
                font-size: 0.76rem;
                font-weight: 600;
                padding: 0.22rem 0.62rem;
                border-radius: 999px;
                background-color: #F1F5F9;
                color: {NAVY_MID};
            }}

            .kpi-pill-profit {{
                background-color: #ECFDF5;
                color: #047857;
            }}

            .kpi-pill-purple {{
                background-color: {PURPLE_LIGHT};
                color: {PURPLE_ACCENT};
            }}

            .panel-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                margin-bottom: 0.65rem;
                padding-bottom: 0.6rem;
                border-bottom: 1px solid {BORDER_COLOR};
            }}

            .panel-title {{
                font-size: 1.08rem !important;
                font-weight: 700 !important;
                color: {NAVY_DARK} !important;
                margin: 0 !important;
                padding: 0 !important;
                line-height: 1.3 !important;
            }}

            .panel-badge {{
                font-size: 0.74rem;
                font-weight: 600;
                color: {PURPLE_ACCENT};
                background-color: {PURPLE_LIGHT};
                padding: 0.24rem 0.72rem;
                border-radius: 999px;
                white-space: nowrap;
                flex-shrink: 0;
            }}

            .insight-item {{
                display: flex;
                align-items: flex-start;
                gap: 0.65rem;
                padding: 0.72rem 0.9rem;
                border-left: 3px solid {PURPLE_ACCENT};
                background: linear-gradient(90deg, #F8FAFC 0%, #FFFFFF 100%);
                border-top: 1px solid #EEF2F6;
                border-right: 1px solid #EEF2F6;
                border-bottom: 1px solid #EEF2F6;
                border-radius: 0 10px 10px 0;
                margin-bottom: 0.6rem;
                font-size: 0.89rem;
                line-height: 1.45;
                color: {TEXT_PRIMARY};
            }}

            .insight-icon {{
                font-size: 1rem;
                line-height: 1.35;
                flex-shrink: 0;
            }}

            /* Creative Spotlight Mini Cards used across all sub-pages */
            .spotlight-card {{
                background: linear-gradient(180deg, #FFFFFF 0%, #FAFBFD 100%);
                border: 1px solid {BORDER_COLOR};
                border-left: 4px solid {PURPLE_ACCENT};
                border-radius: 14px;
                padding: 1rem 1.2rem;
                box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
                margin-bottom: 1rem;
                height: 100%;
            }}

            .spotlight-navy {{
                border-left-color: {NAVY_DARK};
            }}

            .spotlight-emerald {{
                border-left-color: #059669;
            }}

            .spotlight-amber {{
                border-left-color: #D97706;
            }}

            .spotlight-eyebrow {{
                font-size: 0.72rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.07em;
                color: {TEXT_MUTED};
                margin-bottom: 0.35rem;
            }}

            .spotlight-value {{
                font-size: 1.28rem;
                font-weight: 800;
                color: {NAVY_DARK};
                line-height: 1.25;
                margin-bottom: 0.25rem;
                word-break: break-word;
            }}

            .spotlight-sub {{
                font-size: 0.8rem;
                color: {TEXT_MUTED};
            }}

            /* Executive Pulse Ribbon & Progress Bars */
            .pulse-card {{
                background: {CARD_BG};
                border: 1px solid {BORDER_COLOR};
                border-radius: 14px;
                padding: 1rem 1.2rem;
                box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
                margin-bottom: 1rem;
                height: 100%;
            }}

            .pulse-top {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.45rem;
            }}

            .pulse-label {{
                font-size: 0.74rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.07em;
                color: {TEXT_MUTED};
            }}

            .pulse-badge {{
                font-size: 0.72rem;
                font-weight: 700;
                padding: 0.16rem 0.55rem;
                border-radius: 999px;
                background: {PURPLE_LIGHT};
                color: {PURPLE_ACCENT};
            }}

            .pulse-badge-green {{
                background: #ECFDF5;
                color: #047857;
            }}

            .pulse-main {{
                font-size: 1.22rem;
                font-weight: 800;
                color: {NAVY_DARK};
                margin-bottom: 0.45rem;
            }}

            .progress-track {{
                width: 100%;
                height: 7px;
                background-color: #EEF2F6;
                border-radius: 999px;
                overflow: hidden;
                margin-bottom: 0.4rem;
            }}

            .progress-fill {{
                height: 100%;
                border-radius: 999px;
                background: linear-gradient(90deg, {NAVY_DARK} 0%, {PURPLE_ACCENT} 100%);
            }}

            .progress-fill-green {{
                background: linear-gradient(90deg, #059669 0%, #34D399 100%);
            }}

            .pulse-sub {{
                font-size: 0.78rem;
                color: {TEXT_MUTED};
            }}

            /* Visual Ranked Leaderboard */
            .leader-row {{
                margin-bottom: 0.82rem;
            }}

            .leader-top {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.6rem;
                margin-bottom: 0.3rem;
            }}

            .leader-left {{
                display: flex;
                align-items: center;
                gap: 0.55rem;
                min-width: 0;
            }}

            .leader-rank {{
                width: 24px;
                height: 24px;
                border-radius: 7px;
                background: {PURPLE_LIGHT};
                color: {PURPLE_ACCENT};
                font-size: 0.72rem;
                font-weight: 800;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
            }}

            .leader-rank-top {{
                background: linear-gradient(135deg, {NAVY_DARK} 0%, {PURPLE_ACCENT} 100%);
                color: #FFFFFF;
            }}

            .leader-name {{
                font-size: 0.87rem;
                font-weight: 600;
                color: {TEXT_PRIMARY};
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}

            .leader-val {{
                font-size: 0.86rem;
                font-weight: 700;
                color: {NAVY_DARK};
                white-space: nowrap;
                flex-shrink: 0;
            }}

            .empty-state-box {{
                border: 1.5px dashed #CBD5E1;
                border-radius: 12px;
                background-color: #F8FAFC;
                padding: 2rem 1.5rem;
                text-align: center;
                color: {TEXT_MUTED};
            }}

            .empty-state-title {{
                font-size: 0.98rem;
                font-weight: 600;
                color: {NAVY_MID};
                margin-bottom: 0.3rem;
            }}

            .empty-state-desc {{
                font-size: 0.86rem;
                color: {TEXT_MUTED};
                margin: 0;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _list_raw_csv_files() -> List[Path]:
    """Return sorted CSV files found inside data/raw/."""
    if not RAW_DATA_DIR.exists():
        return []
    return sorted(f for f in RAW_DATA_DIR.iterdir() if f.is_file() and f.suffix.lower() == ".csv")


@st.cache_data(show_spinner="Loading and cleaning sales dataset...")
def load_and_clean_sales_data(
    file_signatures: Tuple[Tuple[str, float, int], ...],
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """Load CSV data from data/raw/ and clean it using existing src/ modules."""
    csv_files = [Path(sig[0]) for sig in file_signatures]
    if len(csv_files) == 1:
        raw_df = load_single_csv(csv_files[0])
        source_desc = csv_files[0].name
    else:
        raw_df = load_multiple_csv(RAW_DATA_DIR)
        source_desc = f"{len(csv_files)} CSV files"

    normalized_df = normalize_column_names(raw_df)
    cleaned_df, cleaning_summary = clean_dataset(normalized_df)
    return cleaned_df, cleaning_summary, source_desc


def get_pipeline_data() -> Dict[str, Any]:
    """Attempt to load and clean dataset from data/raw/ with safe error handling."""
    csv_files = _list_raw_csv_files()
    if not csv_files:
        return {
            "status": "missing",
            "files_found": 0,
            "file_names": [],
            "df": pd.DataFrame(),
            "cleaning_summary": {},
            "source_desc": "",
            "error": (
                f"No CSV files were found in `{RAW_DATA_DIR}`. "
                "Please place one or more sales `.csv` files in `data/raw/` and refresh."
            ),
        }

    file_signatures = tuple((str(f), f.stat().st_mtime, f.stat().st_size) for f in csv_files)
    try:
        cleaned_df, cleaning_summary, source_desc = load_and_clean_sales_data(file_signatures)
        return {
            "status": "connected",
            "files_found": len(csv_files),
            "file_names": [f.name for f in csv_files],
            "df": cleaned_df,
            "cleaning_summary": cleaning_summary,
            "source_desc": source_desc,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "files_found": len(csv_files),
            "file_names": [f.name for f in csv_files],
            "df": pd.DataFrame(),
            "cleaning_summary": {},
            "source_desc": "",
            "error": f"Failed to load or clean dataset: {exc}",
        }


def render_sidebar(data_bundle: Dict[str, Any]) -> Tuple[str, str]:
    """Render a clean midnight-navy sidebar with thin Material outline icons."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = NAV_SECTIONS[0]
    if "use_plotly" not in st.session_state:
        st.session_state["use_plotly"] = True

    nav_items = [
        (":material/grid_view:", "Dashboard Overview"),
        (":material/trending_up:", "Monthly Sales"),
        (":material/inventory_2:", "Product Analysis"),
        (":material/location_city:", "City Analysis"),
        (":material/donut_large:", "Category & Region"),
        (":material/table_chart:", "Data Explorer"),
    ]

    with st.sidebar:
        # Clean Minimal Brand Header (no box)
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-row">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M3 3v18h18"/>
                        <path d="M7 15l4-4 3 3 6-7"/>
                    </svg>
                    <span class="sidebar-brand-title">Sales Analytics</span>
                </div>
                <p class="sidebar-brand-sub">Business Performance Analyzer</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Borderless Left-Aligned Navigation Items with Thin Monochrome Icons
        for icon_name, section_name in nav_items:
            is_active = st.session_state["active_page"] == section_name
            if st.button(
                section_name,
                key=f"nav_{section_name}",
                icon=icon_name,
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = section_name
                st.rerun()

        # Spacer & Clean Bottom Toggle
        st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)

        use_plotly = st.toggle(
            "Interactive Plotly",
            value=st.session_state["use_plotly"],
            key="plotly_toggle",
        )
        st.session_state["use_plotly"] = use_plotly
        chart_engine = "Interactive (Plotly)" if use_plotly else "Print-Ready (Matplotlib)"

        status = data_bundle["status"]
        if status == "connected":
            meta_text = f"{data_bundle['source_desc']} · {len(data_bundle['df']):,} rows"
        elif status == "missing":
            meta_text = "No CSV detected in data/raw/"
        else:
            meta_text = "Dataset load error"

        st.markdown(
            f'<div class="sidebar-bottom-meta">{meta_text}</div>',
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"], chart_engine


def render_header(data_bundle: Dict[str, Any], filtered_rows: int) -> None:
    """Render the Sales Analytics Dashboard header with live dataset status badge."""
    status = data_bundle["status"]
    if status == "connected":
        dot_class = "status-dot-ready"
        status_label = f"Connected · {data_bundle['source_desc']} ({filtered_rows:,} records)"
    elif status == "missing":
        dot_class = "status-dot-pending"
        status_label = "No Dataset Found in data/raw/"
    else:
        dot_class = "status-dot-error"
        status_label = "Dataset Error"

    st.markdown(
        f"""
        <div class="dashboard-header">
            <div>
                <h1 class="dashboard-title">Sales Analytics Dashboard</h1>
                <p class="dashboard-subtitle">Business Performance &amp; Insights</p>
            </div>
            <div class="status-pill">
                <span class="status-dot {dot_class}"></span>
                <span>{status_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_filter_bar(df: pd.DataFrame) -> pd.DataFrame:
    """Render interactive Date Range, Category, and Region filters and return filtered df."""
    if df.empty:
        return df

    filtered_df = df.copy()

    has_date = (
        "order_date" in df.columns
        and pd.api.types.is_datetime64_any_dtype(df["order_date"])
        and df["order_date"].notna().any()
    )
    has_category = "category" in df.columns and df["category"].notna().any()
    has_region = "region" in df.columns and df["region"].notna().any()

    with st.container(border=True):
        st.markdown('<div class="filter-bar-title">Dashboard Filters</div>', unsafe_allow_html=True)
        col_date, col_cat, col_reg = st.columns([1.4, 1.3, 1.3], gap="medium")

        with col_date:
            if has_date:
                min_date = df["order_date"].min().date()
                max_date = df["order_date"].max().date()
                selected_dates = st.date_input(
                    "Order Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                )
                if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
                    start_date, end_date = selected_dates
                    if start_date <= end_date:
                        mask = (
                            filtered_df["order_date"].dt.date >= start_date
                        ) & (
                            filtered_df["order_date"].dt.date <= end_date
                        )
                        filtered_df = filtered_df[mask]
                    else:
                        st.warning("Start date must be on or before end date.")
            else:
                st.date_input("Order Date Range", value=(), disabled=True)
                st.caption("`order_date` column unavailable.")

        with col_cat:
            if has_category:
                categories = sorted(df["category"].dropna().astype(str).unique().tolist())
                selected_categories = st.multiselect(
                    "Category",
                    options=categories,
                    default=categories,
                    placeholder="Select one or more categories",
                )
                if selected_categories:
                    filtered_df = filtered_df[
                        filtered_df["category"].astype(str).isin(selected_categories)
                    ]
                else:
                    filtered_df = filtered_df.iloc[0:0]
            else:
                st.multiselect("Category", options=[], default=[], disabled=True)
                st.caption("`category` column unavailable.")

        with col_reg:
            if has_region:
                regions = sorted(df["region"].dropna().astype(str).unique().tolist())
                selected_regions = st.multiselect(
                    "Region",
                    options=regions,
                    default=regions,
                    placeholder="Select one or more regions",
                )
                if selected_regions:
                    filtered_df = filtered_df[
                        filtered_df["region"].astype(str).isin(selected_regions)
                    ]
                else:
                    filtered_df = filtered_df.iloc[0:0]
            else:
                st.multiselect("Region", options=[], default=[], disabled=True)
                st.caption("`region` column unavailable.")

    return filtered_df


def render_kpi_cards(key_metrics: Dict[str, Any]) -> None:
    """Render the four primary KPI cards using actual calculated values."""
    total_sales = key_metrics.get("total_revenue")
    total_profit = key_metrics.get("total_profit")
    total_orders = key_metrics.get("total_orders")
    total_quantity = key_metrics.get("total_quantity")
    aov = key_metrics.get("average_order_value")

    profit_caption = "Profit column unavailable"
    if total_profit is not None:
        if total_sales and total_sales != 0:
            margin_pct = (total_profit / total_sales) * 100
            profit_caption = f"Profit Margin: {margin_pct:.2f}%"
        else:
            profit_caption = "Net profit across filtered records"

    orders_caption = (
        f"Avg. Order Value: {aov:,.2f}" if aov is not None else "Unique orders in selection"
    )

    svg_sales = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#1D4ED8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>'
    svg_profit = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#6D28D9" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>'
    svg_orders = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0F294A" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 2L3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4z"/><line x1="3" y1="6" x2="21" y2="6"/><path d="M16 10a4 4 0 0 1-8 0"/></svg>'
    svg_qty = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/></svg>'

    kpis = [
        (
            "Total Sales",
            f"${total_sales:,.2f}" if total_sales is not None else "N/A",
            "Gross sales revenue" if total_sales is not None else "`sales` column unavailable",
            "kpi-card-navy",
            svg_sales,
            "#EFF6FF",
            "kpi-pill",
        ),
        (
            "Total Profit",
            f"${total_profit:,.2f}" if total_profit is not None else "N/A",
            profit_caption,
            "",
            svg_profit,
            PURPLE_LIGHT,
            "kpi-pill kpi-pill-profit" if total_profit is not None else "kpi-pill",
        ),
        (
            "Total Orders",
            f"{total_orders:,}" if total_orders is not None else "N/A",
            orders_caption if total_orders is not None else "`order_id` column unavailable",
            "kpi-card-navy",
            svg_orders,
            "#F1F5F9",
            "kpi-pill kpi-pill-purple" if aov is not None else "kpi-pill",
        ),
        (
            "Total Quantity",
            f"{total_quantity:,.0f}" if total_quantity is not None else "N/A",
            "Total units sold" if total_quantity is not None else "`quantity` column unavailable",
            "",
            svg_qty,
            PURPLE_LIGHT,
            "kpi-pill",
        ),
    ]

    cols = st.columns(4, gap="medium")
    for col, (label, value, caption, variant_class, icon_svg, icon_bg, pill_class) in zip(cols, kpis):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card {variant_class}">
                    <div class="kpi-top-row">
                        <div class="kpi-label">{label}</div>
                        <div class="kpi-icon-badge" style="background-color: {icon_bg};">{icon_svg}</div>
                    </div>
                    <div class="kpi-value">{value}</div>
                    <span class="{pill_class}">{caption}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _panel_header(title: str, badge: str) -> None:
    st.markdown(
        f"""
        <div class="panel-header">
            <div class="panel-title">{title}</div>
            <span class="panel-badge">{badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _empty_notice(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state-box">
            <div class="empty-state-title">{title}</div>
            <p class="empty-state-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _apply_plotly_theme(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent light-mode navy/purple styling and title to Plotly charts."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=NAVY_DARK, family="Inter, Segoe UI, sans-serif"),
            x=0.0,
            xanchor="left",
        ),
        height=height,
        margin=dict(l=16, r=16, t=44, b=20),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT_PRIMARY, size=12),
        hoverlabel=dict(bgcolor=NAVY_DARK, font_color="#FFFFFF", font_size=12),
        xaxis=dict(gridcolor="#EEF2F6", linecolor=BORDER_COLOR),
        yaxis=dict(gridcolor="#EEF2F6", linecolor=BORDER_COLOR),
    )
    return fig


def _style_mpl_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply consistent light-mode styling to Matplotlib axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER_COLOR)
    ax.spines["bottom"].set_color(BORDER_COLOR)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)


def _thousands_fmt(val: float, _pos: int) -> str:
    return f"{val:,.0f}"


def _shorten(text: Any, max_len: int = 36) -> str:
    s = str(text).strip()
    return s if len(s) <= max_len else s[: max_len - 3].rstrip() + "..."


# ---------------------------------------------------------------------------
# 1. Monthly Sales Trend Line Chart (Plotly & Matplotlib)
# ---------------------------------------------------------------------------
def render_monthly_sales_chart(
    monthly_info: Dict[str, Any],
    chart_engine: str,
    height: int = 380,
) -> None:
    monthly_df = monthly_info.get("monthly_sales", pd.DataFrame())
    if monthly_df.empty or not {"year_month", "revenue"}.issubset(monthly_df.columns):
        _empty_notice("Monthly sales unavailable", "Requires valid `order_date` and `sales` columns.")
        return

    if chart_engine == "Interactive (Plotly)":
        fig = px.area(
            monthly_df,
            x="year_month",
            y="revenue",
            markers=True,
            labels={"year_month": "Month", "revenue": "Sales Revenue"},
        )
        fig.update_traces(
            line=dict(color=NAVY_DARK, width=2.8),
            fillcolor="rgba(109, 40, 217, 0.11)",
            marker=dict(color=PURPLE_ACCENT, size=7, line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>",
        )
        peak = monthly_info.get("highest_revenue_month")
        if isinstance(peak, dict) and peak.get("year_month"):
            fig.add_trace(
                go.Scatter(
                    x=[peak["year_month"]],
                    y=[peak["revenue"]],
                    mode="markers",
                    name="Peak Month",
                    marker=dict(color="#DC2626", size=12, symbol="diamond", line=dict(color="#FFFFFF", width=2)),
                    hovertemplate="<b>Peak: %{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>",
                    showlegend=False,
                )
            )
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Monthly Sales Revenue Trend", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(9, 4.4))
        try:
            labels = monthly_df["year_month"].astype(str).tolist()
            vals = monthly_df["revenue"].to_numpy(dtype=float)
            x_pos = list(range(len(labels)))
            ax.plot(x_pos, vals, color=NAVY_DARK, linewidth=2.2, marker="o", markersize=5, markerfacecolor=PURPLE_ACCENT)
            step = max(1, len(labels) // 10)
            ticks = x_pos[::step]
            tick_labels = labels[::step]
            ax.set_xticks(ticks)
            ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8.5)
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Monthly Sales Revenue Trend", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Month", fontsize=10)
            ax.set_ylabel("Sales Revenue", fontsize=10)
            _style_mpl_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Top 10 Selling Products Bar Chart (Plotly & Matplotlib)
# ---------------------------------------------------------------------------
def render_top_products_chart(
    top_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    title: str,
    color: str,
    chart_engine: str,
    height: int = 410,
) -> None:
    if top_df.empty or not {"product_name", metric_col}.issubset(top_df.columns):
        _empty_notice(
            f"{title} unavailable",
            f"Requires `product_name` and `{metric_col}` data.",
        )
        return

    plot_df = top_df.head(10).copy().iloc[::-1]
    plot_df["short_name"] = plot_df["product_name"].apply(lambda s: _shorten(s, 36))

    if chart_engine == "Interactive (Plotly)":
        fmt = ",.2f" if metric_col == "revenue" else ",.0f"
        fig = px.bar(
            plot_df,
            x=metric_col,
            y="short_name",
            orientation="h",
            custom_data=["product_name"],
            labels={metric_col: metric_label, "short_name": "Product"},
        )
        fig.update_traces(
            marker_color=color,
            hovertemplate=f"<b>%{{customdata[0]}}</b><br>{metric_label}: %{{x:{fmt}}}<extra></extra>",
        )
        fig.update_xaxes(tickformat=",.0f")
        st.plotly_chart(_apply_plotly_theme(fig, title, height=height), use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        try:
            ax.barh(plot_df["short_name"], plot_df[metric_col], color=color, height=0.68)
            ax.xaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title(title, fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel(metric_label, fontsize=10)
            ax.set_ylabel("Product", fontsize=10)
            ax.tick_params(axis="y", labelsize=8.5)
            _style_mpl_axes(ax, grid_axis="x")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Sales by City Bar Chart (Plotly & Matplotlib)
# ---------------------------------------------------------------------------
def render_city_sales_chart(
    city_df: pd.DataFrame,
    chart_engine: str,
    height: int = 420,
) -> None:
    if city_df.empty or not {"city", "revenue"}.issubset(city_df.columns):
        _empty_notice("City sales unavailable", "Requires `city` and `sales` columns.")
        return

    plot_df = city_df.head(10).copy().iloc[::-1]

    if chart_engine == "Interactive (Plotly)":
        fig = px.bar(
            plot_df,
            x="revenue",
            y="city",
            orientation="h",
            labels={"revenue": "Sales Revenue", "city": "City"},
        )
        fig.update_traces(
            marker_color=PURPLE_ACCENT,
            hovertemplate="<b>%{y}</b><br>Sales Revenue: %{x:,.2f}<extra></extra>",
        )
        fig.update_xaxes(tickformat=",.0f")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Top 10 Cities by Sales Revenue", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        try:
            ax.barh(plot_df["city"], plot_df["revenue"], color=PURPLE_ACCENT, height=0.68)
            ax.xaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Top 10 Cities by Sales Revenue", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Sales Revenue", fontsize=10)
            ax.set_ylabel("City", fontsize=10)
            _style_mpl_axes(ax, grid_axis="x")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Category Performance Chart (Plotly & Matplotlib)
# ---------------------------------------------------------------------------
def render_category_chart(
    category_df: pd.DataFrame,
    chart_engine: str,
    height: int = 380,
) -> None:
    if category_df.empty or not {"category", "revenue"}.issubset(category_df.columns):
        _empty_notice("Category performance unavailable", "Requires `category` and `sales` columns.")
        return

    if chart_engine == "Interactive (Plotly)":
        fig = px.bar(
            category_df,
            x="category",
            y="revenue",
            color="category",
            color_discrete_sequence=CHART_PALETTE,
            text_auto=",.0f",
            labels={"category": "Category", "revenue": "Sales Revenue"},
        )
        fig.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Revenue: %{y:,.2f}<extra></extra>",
        )
        fig.update_layout(showlegend=False)
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Category Sales Performance", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        try:
            colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(category_df))]
            bars = ax.bar(category_df["category"], category_df["revenue"], color=colors, width=0.55)
            for bar, val in zip(bars, category_df["revenue"]):
                ax.annotate(
                    f"{val:,.0f}",
                    xy=(bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Category Sales Performance", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Category", fontsize=10)
            ax.set_ylabel("Sales Revenue", fontsize=10)
            _style_mpl_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Regional Sales Comparison Chart (Plotly & Matplotlib)
# ---------------------------------------------------------------------------
def render_regional_comparison_chart(
    region_df: pd.DataFrame,
    chart_engine: str,
    height: int = 380,
) -> None:
    if region_df.empty or not {"region", "revenue"}.issubset(region_df.columns):
        _empty_notice("Regional comparison unavailable", "Requires `region` and `sales` columns.")
        return

    has_profit = "profit" in region_df.columns

    if chart_engine == "Interactive (Plotly)":
        if has_profit:
            melted = region_df.melt(
                id_vars="region",
                value_vars=["revenue", "profit"],
                var_name="Metric",
                value_name="Amount",
            )
            melted["Metric"] = melted["Metric"].map({"revenue": "Sales Revenue", "profit": "Profit"})
            fig = px.bar(
                melted,
                x="region",
                y="Amount",
                color="Metric",
                barmode="group",
                color_discrete_map={"Sales Revenue": NAVY_DARK, "Profit": PURPLE_ACCENT},
                labels={"region": "Region", "Amount": "Amount"},
            )
            fig.update_traces(hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:,.2f}<extra></extra>")
        else:
            fig = px.bar(
                region_df,
                x="region",
                y="revenue",
                color_discrete_sequence=[NAVY_DARK],
                labels={"region": "Region", "revenue": "Sales Revenue"},
            )
            fig.update_traces(hovertemplate="<b>%{x}</b><br>Revenue: %{y:,.2f}<extra></extra>")

        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Regional Sales & Profit Comparison", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        try:
            regions = region_df["region"].astype(str).tolist()
            x = list(range(len(regions)))
            if has_profit:
                width = 0.36
                ax.bar([i - width / 2 for i in x], region_df["revenue"], width=width, color=NAVY_DARK, label="Sales Revenue")
                ax.bar([i + width / 2 for i in x], region_df["profit"], width=width, color=PURPLE_ACCENT, label="Profit")
                ax.legend(frameon=True, facecolor="white", edgecolor=BORDER_COLOR)
            else:
                ax.bar(x, region_df["revenue"], width=0.52, color=NAVY_DARK, label="Sales Revenue")
            ax.set_xticks(x)
            ax.set_xticklabels(regions, fontsize=9.5)
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Regional Sales & Profit Comparison", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Region", fontsize=10)
            ax.set_ylabel("Amount", fontsize=10)
            _style_mpl_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Profit vs. Sales Visualization (Plotly & Matplotlib)
# ---------------------------------------------------------------------------
def render_profit_vs_sales_chart(
    df: pd.DataFrame,
    chart_engine: str,
    height: int = 400,
) -> None:
    if df.empty or not {"sales", "profit"}.issubset(df.columns):
        _empty_notice(
            "Profit vs. Sales visualization unavailable",
            "Requires both `sales` and `profit` columns in the dataset.",
        )
        return

    cols = ["sales", "profit"]
    color_col = "category" if "category" in df.columns else ("region" if "region" in df.columns else None)
    if color_col:
        cols.append(color_col)
    for extra in ("product_name", "city", "quantity", "discount"):
        if extra in df.columns and extra not in cols:
            cols.append(extra)

    plot_df = df[cols].copy()
    plot_df["sales"] = pd.to_numeric(plot_df["sales"], errors="coerce")
    plot_df["profit"] = pd.to_numeric(plot_df["profit"], errors="coerce")
    plot_df = plot_df.dropna(subset=["sales", "profit"])

    if plot_df.empty:
        _empty_notice("No valid Sales & Profit pairs", "Filtered records contain no numeric Sales and Profit values.")
        return

    if chart_engine == "Interactive (Plotly)":
        hover_cols = [c for c in ("product_name", "city", "quantity", "discount") if c in plot_df.columns]
        fig = px.scatter(
            plot_df,
            x="sales",
            y="profit",
            color=color_col,
            color_discrete_sequence=CHART_PALETTE,
            hover_data=hover_cols,
            opacity=0.72,
            labels={"sales": "Sales Revenue", "profit": "Profit"},
        )
        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="Break-even (Profit = 0)",
            annotation_position="bottom right",
            annotation_font_color="#DC2626",
        )
        fig.update_xaxes(tickformat=",.0f")
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Profit vs. Sales Relationship", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        try:
            if color_col:
                for idx, (group_name, group_df) in enumerate(plot_df.groupby(color_col)):
                    ax.scatter(
                        group_df["sales"],
                        group_df["profit"],
                        color=CHART_PALETTE[idx % len(CHART_PALETTE)],
                        alpha=0.65,
                        s=24,
                        label=str(group_name),
                    )
                ax.legend(title=color_col.title(), frameon=True, facecolor="white", edgecolor=BORDER_COLOR, fontsize=8.5)
            else:
                ax.scatter(plot_df["sales"], plot_df["profit"], color=NAVY_DARK, alpha=0.65, s=24)

            ax.axhline(0, color="#DC2626", linestyle="--", linewidth=1.2, label="Break-even")
            ax.xaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Profit vs. Sales Relationship", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Sales Revenue", fontsize=10)
            ax.set_ylabel("Profit", fontsize=10)
            _style_mpl_axes(ax, grid_axis="both")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def build_structured_business_insights(
    filtered_df: pd.DataFrame,
    results: Dict[str, Any],
) -> List[Tuple[str, str]]:
    """Build categorized, strictly data-backed business insights.

    Covers:
    - Highest-performing product
    - Highest-sales city
    - Best-performing month
    - Best-performing category
    - Profitability observations
    - Sales trends
    """
    structured: List[Tuple[str, str]] = []

    metrics = results.get("key_metrics", {})
    monthly_info = results.get("monthly_sales", {})
    top_products = results.get("top_products", {})
    city_df = results.get("city_sales", pd.DataFrame())
    category_df = results.get("category_sales", pd.DataFrame())
    region_df = results.get("region_sales", pd.DataFrame())

    # 1. Highest-performing product
    top_rev_df = top_products.get("top_by_revenue", pd.DataFrame())
    top_qty_df = top_products.get("top_by_quantity", pd.DataFrame())
    if isinstance(top_rev_df, pd.DataFrame) and not top_rev_df.empty and {"product_name", "revenue"}.issubset(top_rev_df.columns):
        best_prod = top_rev_df.iloc[0]
        prod_text = (
            f"'{best_prod['product_name']}' generated the highest revenue at "
            f"{float(best_prod['revenue']):,.2f}"
        )
        if isinstance(top_qty_df, pd.DataFrame) and not top_qty_df.empty and {"product_name", "quantity_sold"}.issubset(top_qty_df.columns):
            best_vol = top_qty_df.iloc[0]
            prod_text += (
                f", while '{best_vol['product_name']}' led unit volume with "
                f"{float(best_vol['quantity_sold']):,.0f} units sold."
            )
        else:
            prod_text += "."
        structured.append(("Highest-Performing Product", prod_text))

    # 2. Highest-sales city
    if isinstance(city_df, pd.DataFrame) and not city_df.empty and {"city", "revenue"}.issubset(city_df.columns):
        top_city = city_df.iloc[0]
        structured.append(
            (
                "Highest-Sales City",
                f"{top_city['city']} recorded the highest city-level sales at {float(top_city['revenue']):,.2f}.",
            )
        )

    # 3. Best-performing month
    highest_month = monthly_info.get("highest_revenue_month")
    lowest_month = monthly_info.get("lowest_revenue_month")
    if isinstance(highest_month, dict):
        month_text = (
            f"{highest_month['year_month']} was the best-performing month with "
            f"{float(highest_month['revenue']):,.2f} in sales"
        )
        if isinstance(lowest_month, dict) and lowest_month.get("year_month") != highest_month.get("year_month"):
            month_text += (
                f", compared to the lowest month {lowest_month['year_month']} "
                f"({float(lowest_month['revenue']):,.2f})."
            )
        else:
            month_text += "."
        structured.append(("Best-Performing Month", month_text))

    # 4. Best-performing category
    if isinstance(category_df, pd.DataFrame) and not category_df.empty and "category" in category_df.columns:
        top_cat = category_df.iloc[0]
        if "revenue" in category_df.columns and "quantity_sold" in category_df.columns:
            cat_text = (
                f"'{top_cat['category']}' led category performance with "
                f"{float(top_cat['revenue']):,.2f} in revenue across "
                f"{float(top_cat['quantity_sold']):,.0f} units sold."
            )
        elif "revenue" in category_df.columns:
            cat_text = (
                f"'{top_cat['category']}' led category performance with "
                f"{float(top_cat['revenue']):,.2f} in revenue."
            )
        else:
            cat_text = f"'{top_cat['category']}' led category volume."
        structured.append(("Best-Performing Category", cat_text))

    # 5. Profitability observations
    total_profit = metrics.get("total_profit")
    total_revenue = metrics.get("total_revenue")
    if total_profit is not None:
        profit_parts: List[str] = [f"Total profit reached {float(total_profit):,.2f}"]
        if total_revenue and total_revenue != 0:
            margin = (float(total_profit) / float(total_revenue)) * 100
            profit_parts[0] += f" ({margin:.2f}% overall profit margin)."
        else:
            profit_parts[0] += "."

        if "profit" in filtered_df.columns:
            profit_series = pd.to_numeric(filtered_df["profit"], errors="coerce").dropna()
            if not profit_series.empty:
                loss_count = int((profit_series < 0).sum())
                loss_pct = (loss_count / len(profit_series)) * 100
                profit_parts.append(
                    f"{loss_count:,} of {len(profit_series):,} records ({loss_pct:.1f}%) recorded negative profit."
                )

        if isinstance(region_df, pd.DataFrame) and not region_df.empty and {"region", "profit"}.issubset(region_df.columns):
            best_reg = region_df.sort_values("profit", ascending=False).iloc[0]
            profit_parts.append(
                f"Most profitable region: '{best_reg['region']}' ({float(best_reg['profit']):,.2f})."
            )

        structured.append(("Profitability Observations", " ".join(profit_parts)))

    # 6. Sales trends
    monthly_df = monthly_info.get("monthly_sales", pd.DataFrame())
    if isinstance(monthly_df, pd.DataFrame) and not monthly_df.empty and "revenue" in monthly_df.columns:
        avg_monthly = float(monthly_df["revenue"].mean())
        n_months = len(monthly_df)
        trend_text = f"Across {n_months} active month(s), average monthly revenue was {avg_monthly:,.2f}."
        if n_months >= 2:
            first_row = monthly_df.iloc[0]
            last_row = monthly_df.iloc[-1]
            first_val = float(first_row["revenue"])
            last_val = float(last_row["revenue"])
            if first_val != 0:
                pct_change = ((last_val - first_val) / abs(first_val)) * 100
                direction = "higher" if pct_change >= 0 else "lower"
                trend_text += (
                    f" Latest month {last_row['year_month']} ({last_val:,.2f}) was "
                    f"{abs(pct_change):.1f}% {direction} than opening month "
                    f"{first_row['year_month']} ({first_val:,.2f})."
                )
        structured.append(("Sales Trends", trend_text))

    return structured


def _render_spotlight_strip(cards: List[Tuple[str, str, str, str]]) -> None:
    """Render a responsive row of creative spotlight mini cards.

    Each tuple is ``(eyebrow, value, subtitle, variant_class)``.
    """
    if not cards:
        return
    cols = st.columns(len(cards), gap="medium")
    for col, (eyebrow, value, subtitle, variant) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="spotlight-card {variant}">
                    <div class="spotlight-eyebrow">{eyebrow}</div>
                    <div class="spotlight-value">{value}</div>
                    <div class="spotlight-sub">{subtitle}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_annual_sales_chart(
    monthly_df: pd.DataFrame,
    chart_engine: str,
    height: int = 360,
) -> None:
    """Render an Annual Revenue Comparison bar chart from monthly sales data."""
    if monthly_df.empty or not {"year", "revenue"}.issubset(monthly_df.columns):
        _empty_notice("Annual comparison unavailable", "Requires valid `order_date` and `sales` columns.")
        return

    annual_df = (
        monthly_df.groupby("year", as_index=False)["revenue"]
        .sum()
        .sort_values("year")
    )
    annual_df["year_str"] = annual_df["year"].astype(str)

    if chart_engine == "Interactive (Plotly)":
        fig = px.bar(
            annual_df,
            x="year_str",
            y="revenue",
            color="year_str",
            color_discrete_sequence=CHART_PALETTE,
            text_auto=",.0f",
            labels={"year_str": "Year", "revenue": "Annual Revenue"},
        )
        fig.update_traces(
            textposition="outside",
            hovertemplate="<b>Year %{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>",
        )
        fig.update_layout(showlegend=False)
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Annual Sales Revenue Comparison", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        try:
            colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(annual_df))]
            bars = ax.bar(annual_df["year_str"], annual_df["revenue"], color=colors, width=0.52)
            for bar, val in zip(bars, annual_df["revenue"]):
                ax.annotate(
                    f"{val:,.0f}",
                    xy=(bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Annual Sales Revenue Comparison", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Year", fontsize=10)
            ax.set_ylabel("Annual Revenue", fontsize=10)
            _style_mpl_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_city_share_chart(
    city_df: pd.DataFrame,
    chart_engine: str,
    height: int = 430,
) -> None:
    """Render a creative Treemap (Plotly) or Donut (Matplotlib) of top 10 cities."""
    if city_df.empty or not {"city", "revenue"}.issubset(city_df.columns):
        _empty_notice("City share unavailable", "Requires `city` and `sales` columns.")
        return

    pos_df = city_df.head(10)
    pos_df = pos_df[pos_df["revenue"] > 0]
    if pos_df.empty:
        _empty_notice("No positive city revenue", "Requires positive revenue values.")
        return

    if chart_engine == "Interactive (Plotly)":
        fig = px.treemap(
            pos_df,
            path=["city"],
            values="revenue",
            color="revenue",
            color_continuous_scale=[[0.0, "#DDD6FE"], [0.5, PURPLE_ACCENT], [1.0, NAVY_DARK]],
        )
        fig.update_traces(
            texttemplate="<b>%{label}</b><br>$%{value:,.0f}",
            hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.2f}<extra></extra>",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(
            _apply_plotly_theme(fig, "Top 10 Cities Revenue Share", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        try:
            colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(pos_df))]
            wedges, _ = ax.pie(
                pos_df["revenue"],
                colors=colors,
                startangle=140,
                wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 1.5},
            )
            ax.legend(
                wedges,
                [f"{c} (${v:,.0f})" for c, v in zip(pos_df["city"], pos_df["revenue"])],
                loc="center left",
                bbox_to_anchor=(1.0, 0.5),
                fontsize=8,
                frameon=False,
            )
            ax.set_title("Top 10 Cities Revenue Share", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.axis("equal")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_region_share_donut(
    region_df: pd.DataFrame,
    chart_engine: str,
    height: int = 390,
) -> None:
    """Render a clean Regional Market Share Donut chart (Plotly & Matplotlib)."""
    if region_df.empty or not {"region", "revenue"}.issubset(region_df.columns):
        _empty_notice("Regional share unavailable", "Requires `region` and `sales` columns.")
        return

    pos_df = region_df[region_df["revenue"] > 0]
    if pos_df.empty:
        _empty_notice("No positive regional revenue", "Requires positive revenue values.")
        return

    if chart_engine == "Interactive (Plotly)":
        fig = px.pie(
            pos_df,
            names="region",
            values="revenue",
            hole=0.52,
            color_discrete_sequence=CHART_PALETTE,
        )
        fig.update_traces(
            textinfo="percent+label",
            hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.2f} (%{percent})<extra></extra>",
        )
        st.plotly_chart(
            _apply_plotly_theme(fig, "Regional Market Share", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        try:
            colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(pos_df))]
            wedges, _, autotexts = ax.pie(
                pos_df["revenue"],
                colors=colors,
                autopct="%1.1f%%",
                startangle=140,
                pctdistance=0.76,
                wedgeprops={"width": 0.48, "edgecolor": "white", "linewidth": 1.6},
            )
            for t in autotexts:
                t.set_color("white")
                t.set_fontsize(9)
                t.set_fontweight("bold")
            ax.legend(
                wedges,
                [f"{r} (${v:,.0f})" for r, v in zip(pos_df["region"], pos_df["revenue"])],
                loc="center left",
                bbox_to_anchor=(1.0, 0.5),
                fontsize=8.5,
                frameon=False,
            )
            ax.set_title("Regional Market Share", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.axis("equal")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def _render_executive_pulse(filtered_df: pd.DataFrame, results: Dict[str, Any]) -> None:
    """Render a 3-card Executive Performance Pulse ribbon with live progress indicators."""
    metrics = results.get("key_metrics", {})
    monthly_info = results.get("monthly_sales", {})
    category_df = results.get("category_sales", pd.DataFrame())
    region_df = results.get("region_sales", pd.DataFrame())

    total_rev = metrics.get("total_revenue") or 0.0
    total_profit = metrics.get("total_profit")

    # Pulse 1: Profitability Health
    profitable_rate = 0.0
    profitable_sub = "Profit column unavailable"
    margin_badge = "N/A"
    if total_profit is not None and total_rev > 0:
        margin_badge = f"{(total_profit / total_rev) * 100:.1f}% Margin"
    if "profit" in filtered_df.columns:
        p_series = pd.to_numeric(filtered_df["profit"], errors="coerce").dropna()
        if not p_series.empty:
            profitable_rate = float((p_series > 0).mean() * 100)
            profitable_sub = f"{int((p_series > 0).sum()):,} of {len(p_series):,} orders profitable"

    # Pulse 2: Peak Momentum
    mdf = monthly_info.get("monthly_sales", pd.DataFrame())
    peak = monthly_info.get("highest_revenue_month")
    peak_title = "N/A"
    peak_badge = "No date data"
    peak_sub = "Requires order_date & sales"
    peak_bar_pct = 0.0
    if isinstance(peak, dict) and not mdf.empty:
        avg_m = float(mdf["revenue"].mean())
        peak_val = float(peak["revenue"])
        peak_title = f"{peak['year_month']} · ${peak_val:,.0f}"
        if avg_m > 0:
            lift = ((peak_val - avg_m) / avg_m) * 100
            peak_badge = f"+{lift:.0f}% vs Avg"
            peak_bar_pct = min(100.0, max(15.0, (avg_m / peak_val) * 100))
        peak_sub = f"Monthly average: ${avg_m:,.0f} across {len(mdf)} months"

    # Pulse 3: Market Leaders
    leader_title = "N/A"
    leader_badge = "Top Share"
    leader_sub = "Requires category or region data"
    leader_bar_pct = 0.0
    if not category_df.empty and {"category", "revenue"}.issubset(category_df.columns):
        top_cat = category_df.iloc[0]
        cat_share = (float(top_cat["revenue"]) / total_rev * 100) if total_rev > 0 else 0.0
        leader_title = f"{top_cat['category']}"
        leader_badge = f"{cat_share:.1f}% Share"
        leader_bar_pct = min(100.0, max(5.0, cat_share))
        if not region_df.empty and {"region", "revenue"}.issubset(region_df.columns):
            top_reg = region_df.iloc[0]
            reg_share = (float(top_reg["revenue"]) / total_rev * 100) if total_rev > 0 else 0.0
            leader_sub = f"Top Region: {top_reg['region']} ({reg_share:.1f}% of sales)"
        else:
            leader_sub = f"Category revenue: ${float(top_cat['revenue']):,.0f}"

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class="pulse-card">
                <div class="pulse-top">
                    <span class="pulse-label">Profitability Health</span>
                    <span class="pulse-badge pulse-badge-green">{margin_badge}</span>
                </div>
                <div class="pulse-main">{profitable_rate:.1f}% Profitable Orders</div>
                <div class="progress-track"><div class="progress-fill progress-fill-green" style="width: {min(100.0, profitable_rate):.1f}%;"></div></div>
                <div class="pulse-sub">{profitable_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="pulse-card">
                <div class="pulse-top">
                    <span class="pulse-label">Peak Sales Momentum</span>
                    <span class="pulse-badge">{peak_badge}</span>
                </div>
                <div class="pulse-main">{peak_title}</div>
                <div class="progress-track"><div class="progress-fill" style="width: {peak_bar_pct:.1f}%;"></div></div>
                <div class="pulse-sub">{peak_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="pulse-card">
                <div class="pulse-top">
                    <span class="pulse-label">Market Leader</span>
                    <span class="pulse-badge">{leader_badge}</span>
                </div>
                <div class="pulse-main">{leader_title}</div>
                <div class="progress-track"><div class="progress-fill" style="width: {leader_bar_pct:.1f}%;"></div></div>
                <div class="pulse-sub">{leader_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_dual_revenue_profit_trend(
    filtered_df: pd.DataFrame,
    monthly_info: Dict[str, Any],
    chart_engine: str,
    height: int = 365,
) -> None:
    """Render an executive hero chart overlaying Monthly Revenue and Monthly Profit."""
    monthly_df = monthly_info.get("monthly_sales", pd.DataFrame())
    if monthly_df.empty or not {"year_month", "revenue"}.issubset(monthly_df.columns):
        _empty_notice("Monthly trend unavailable", "Requires valid `order_date` and `sales` columns.")
        return

    merged = monthly_df.copy()
    has_profit = (
        "order_date" in filtered_df.columns
        and "profit" in filtered_df.columns
        and pd.api.types.is_datetime64_any_dtype(filtered_df["order_date"])
    )
    if has_profit:
        p_df = filtered_df[["order_date", "profit"]].dropna().copy()
        p_df["profit"] = pd.to_numeric(p_df["profit"], errors="coerce")
        p_df = p_df.dropna(subset=["profit"])
        if not p_df.empty:
            p_df["year_month"] = p_df["order_date"].dt.strftime("%Y-%m")
            monthly_profit = p_df.groupby("year_month", as_index=False)["profit"].sum()
            merged = merged.merge(monthly_profit, on="year_month", how="left")
        else:
            has_profit = False

    if chart_engine == "Interactive (Plotly)":
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=merged["year_month"],
                y=merged["revenue"],
                name="Sales Revenue",
                mode="lines+markers",
                line=dict(color=NAVY_DARK, width=2.8),
                fill="tozeroy",
                fillcolor="rgba(15, 41, 74, 0.08)",
                marker=dict(color=NAVY_DARK, size=6),
                hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>",
            )
        )
        if has_profit and "profit" in merged.columns:
            fig.add_trace(
                go.Scatter(
                    x=merged["year_month"],
                    y=merged["profit"],
                    name="Profit",
                    mode="lines+markers",
                    line=dict(color=PURPLE_ACCENT, width=2.4),
                    fill="tozeroy",
                    fillcolor="rgba(109, 40, 217, 0.10)",
                    marker=dict(color=PURPLE_ACCENT, size=5),
                    hovertemplate="<b>%{x}</b><br>Profit: $%{y:,.2f}<extra></extra>",
                )
            )
        fig.update_yaxes(tickformat=",.0f", title="Amount ($)")
        fig.update_xaxes(title="Month")
        fig.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0)
        )
        st.plotly_chart(
            _apply_plotly_theme(fig, "Revenue & Profit Trajectory", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(9, 4.3))
        try:
            labels = merged["year_month"].astype(str).tolist()
            x_pos = list(range(len(labels)))
            ax.fill_between(x_pos, merged["revenue"], color=NAVY_DARK, alpha=0.08)
            ax.plot(x_pos, merged["revenue"], color=NAVY_DARK, linewidth=2.2, marker="o", markersize=4, label="Sales Revenue")
            if has_profit and "profit" in merged.columns:
                ax.fill_between(x_pos, merged["profit"].fillna(0), color=PURPLE_ACCENT, alpha=0.10)
                ax.plot(x_pos, merged["profit"].fillna(0), color=PURPLE_ACCENT, linewidth=2.0, marker="s", markersize=3.5, label="Profit")
            step = max(1, len(labels) // 10)
            ax.set_xticks(x_pos[::step])
            ax.set_xticklabels(labels[::step], rotation=45, ha="right", fontsize=8.5)
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Revenue & Profit Trajectory", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Month", fontsize=10)
            ax.set_ylabel("Amount ($)", fontsize=10)
            ax.legend(frameon=True, facecolor="white", edgecolor=BORDER_COLOR, fontsize=8.5)
            _style_mpl_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_category_donut_with_total(
    category_df: pd.DataFrame,
    chart_engine: str,
    height: int = 365,
) -> None:
    """Render a creative Category Revenue Donut with centered total revenue callout."""
    if category_df.empty or not {"category", "revenue"}.issubset(category_df.columns):
        _empty_notice("Category mix unavailable", "Requires `category` and `sales` columns.")
        return

    pos_df = category_df[category_df["revenue"] > 0]
    if pos_df.empty:
        _empty_notice("No positive category revenue", "Requires positive revenue values.")
        return

    total_rev = float(pos_df["revenue"].sum())

    if chart_engine == "Interactive (Plotly)":
        fig = px.pie(
            pos_df,
            names="category",
            values="revenue",
            hole=0.62,
            color_discrete_sequence=CHART_PALETTE,
        )
        fig.update_traces(
            textinfo="percent",
            textfont_size=12,
            hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.2f} (%{percent})<extra></extra>",
        )
        fig.update_layout(
            annotations=[
                dict(
                    text=f"<b>${total_rev / 1e6:.2f}M</b><br><span style='font-size:11px;color:#64748B'>Total Sales</span>"
                    if total_rev >= 1_000_000
                    else f"<b>${total_rev:,.0f}</b><br><span style='font-size:11px;color:#64748B'>Total Sales</span>",
                    x=0.5,
                    y=0.5,
                    font_size=16,
                    font_color=NAVY_DARK,
                    showarrow=False,
                )
            ],
            legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),
        )
        st.plotly_chart(
            _apply_plotly_theme(fig, "Category Revenue Share", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(6.2, 4.3))
        try:
            colors = [CHART_PALETTE[i % len(CHART_PALETTE)] for i in range(len(pos_df))]
            wedges, _ = ax.pie(
                pos_df["revenue"],
                colors=colors,
                startangle=140,
                wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 2},
            )
            center_label = f"${total_rev / 1e6:.2f}M" if total_rev >= 1_000_000 else f"${total_rev:,.0f}"
            ax.text(0, 0.04, center_label, ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY_DARK)
            ax.text(0, -0.15, "Total Sales", ha="center", va="center", fontsize=8.5, color=TEXT_MUTED)
            ax.legend(
                wedges,
                [f"{c} (${v:,.0f})" for c, v in zip(pos_df["category"], pos_df["revenue"])],
                loc="lower center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=1,
                frameon=False,
                fontsize=8.5,
            )
            ax.set_title("Category Revenue Share", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.axis("equal")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def _render_visual_leaderboard(df: pd.DataFrame, name_col: str, val_col: str, top_n: int = 5) -> None:
    """Render a sleek ranked leaderboard with proportional gradient progress bars."""
    if df.empty or not {name_col, val_col}.issubset(df.columns):
        _empty_notice("Leaderboard unavailable", f"Requires `{name_col}` and `{val_col}` data.")
        return

    top_df = df.head(top_n)
    max_val = float(top_df[val_col].max()) if not top_df.empty else 1.0
    max_val = max_val if max_val > 0 else 1.0

    for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
        val = float(row[val_col])
        pct = max(4.0, min(100.0, (val / max_val) * 100))
        rank_cls = "leader-rank leader-rank-top" if rank == 1 else "leader-rank"
        display_name = _shorten(row[name_col], 42)
        st.markdown(
            f"""
            <div class="leader-row">
                <div class="leader-top">
                    <div class="leader-left">
                        <span class="{rank_cls}">0{rank}</span>
                        <span class="leader-name" title="{row[name_col]}">{display_name}</span>
                    </div>
                    <span class="leader-val">${val:,.2f}</span>
                </div>
                <div class="progress-track">
                    <div class="progress-fill" style="width: {pct:.1f}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_seasonality_heatmap(
    monthly_df: pd.DataFrame,
    chart_engine: str,
    height: int = 360,
) -> None:
    """Render a Year x Month sales seasonality heatmap."""
    if monthly_df.empty or not {"year", "month", "revenue"}.issubset(monthly_df.columns):
        _empty_notice("Seasonality heatmap unavailable", "Requires valid `order_date` and `sales` columns.")
        return

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot = (
        monthly_df.pivot_table(index="year", columns="month", values="revenue", aggfunc="sum")
        .reindex(columns=range(1, 13))
    )
    pivot.columns = month_names
    pivot.index = pivot.index.astype(str)

    if chart_engine == "Interactive (Plotly)":
        fig = px.imshow(
            pivot,
            text_auto=",.0f",
            aspect="auto",
            color_continuous_scale=[[0.0, "#F5F3FF"], [0.45, "#A78BFA"], [0.8, PURPLE_ACCENT], [1.0, NAVY_DARK]],
            labels=dict(x="Month", y="Year", color="Revenue ($)"),
        )
        fig.update_traces(hovertemplate="<b>%{y} %{x}</b><br>Revenue: $%{z:,.2f}<extra></extra>")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Sales Seasonality Matrix (Year × Month)", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(8.8, 4.0))
        try:
            data_mat = pivot.fillna(0).to_numpy(dtype=float)
            im = ax.imshow(data_mat, aspect="auto", cmap="Purples")
            ax.set_xticks(range(12))
            ax.set_xticklabels(month_names, fontsize=8.5)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index.tolist(), fontsize=9)
            ax.set_title("Sales Seasonality Matrix (Year × Month)", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            fig.colorbar(im, ax=ax, format=FuncFormatter(_thousands_fmt))
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_mom_growth_chart(
    monthly_df: pd.DataFrame,
    chart_engine: str,
    height: int = 360,
) -> None:
    """Render Month-over-Month revenue percentage change diverging bar chart."""
    if monthly_df.empty or len(monthly_df) < 2 or not {"year_month", "revenue"}.issubset(monthly_df.columns):
        _empty_notice("MoM growth unavailable", "Requires at least 2 months of sales data.")
        return

    mom_df = monthly_df[["year_month", "revenue"]].copy()
    mom_df["mom_pct"] = mom_df["revenue"].pct_change() * 100
    mom_df = mom_df.dropna(subset=["mom_pct"])
    if mom_df.empty:
        _empty_notice("MoM growth unavailable", "Insufficient sequential months.")
        return

    mom_df["direction"] = mom_df["mom_pct"].apply(lambda v: "Growth" if v >= 0 else "Decline")

    if chart_engine == "Interactive (Plotly)":
        fig = px.bar(
            mom_df,
            x="year_month",
            y="mom_pct",
            color="direction",
            color_discrete_map={"Growth": "#059669", "Decline": "#DC2626"},
            labels={"year_month": "Month", "mom_pct": "MoM Change (%)"},
        )
        fig.add_hline(y=0, line_color="#94A3B8", line_width=1)
        fig.update_traces(hovertemplate="<b>%{x}</b><br>MoM Change: %{y:+.1f}%<extra></extra>")
        fig.update_layout(legend_title_text="")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Month-over-Month Revenue Growth (%)", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(8.8, 4.0))
        try:
            colors = ["#059669" if v >= 0 else "#DC2626" for v in mom_df["mom_pct"]]
            x_pos = list(range(len(mom_df)))
            ax.bar(x_pos, mom_df["mom_pct"], color=colors, width=0.65)
            ax.axhline(0, color="#94A3B8", linewidth=1)
            step = max(1, len(mom_df) // 10)
            ax.set_xticks(x_pos[::step])
            ax.set_xticklabels(mom_df["year_month"].astype(str).tolist()[::step], rotation=45, ha="right", fontsize=8)
            ax.set_title("Month-over-Month Revenue Growth (%)", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_ylabel("MoM Change (%)", fontsize=9.5)
            _style_mpl_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_product_profit_matrix(
    filtered_df: pd.DataFrame,
    chart_engine: str,
    height: int = 410,
) -> None:
    """Render Top 25 Products Revenue vs. Profit Bubble Matrix."""
    if filtered_df.empty or not {"product_name", "sales", "profit"}.issubset(filtered_df.columns):
        _empty_notice("Product profitability matrix unavailable", "Requires `product_name`, `sales`, and `profit` columns.")
        return

    agg_dict: Dict[str, tuple[str, str]] = {
        "revenue": ("sales", "sum"),
        "profit": ("profit", "sum"),
    }
    if "quantity" in filtered_df.columns:
        agg_dict["quantity"] = ("quantity", "sum")

    prod_df = filtered_df.groupby("product_name", as_index=False).agg(**agg_dict)
    prod_df = prod_df.sort_values("revenue", ascending=False).head(25)
    if prod_df.empty:
        _empty_notice("No product records", "No matching product rows available.")
        return

    prod_df["status"] = prod_df["profit"].apply(lambda p: "Profitable" if p >= 0 else "Loss-Making")
    prod_df["short_name"] = prod_df["product_name"].apply(lambda s: _shorten(s, 30))

    if chart_engine == "Interactive (Plotly)":
        size_col = "quantity" if "quantity" in prod_df.columns else None
        fig = px.scatter(
            prod_df,
            x="revenue",
            y="profit",
            size=size_col,
            color="status",
            color_discrete_map={"Profitable": "#059669", "Loss-Making": "#DC2626"},
            hover_name="product_name",
            size_max=34,
            labels={"revenue": "Total Product Revenue ($)", "profit": "Total Product Profit ($)"},
        )
        fig.add_hline(y=0, line_dash="dash", line_color="#64748B", annotation_text="Break-even")
        fig.update_xaxes(tickformat=",.0f")
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Top 25 Products: Revenue vs. Profit Matrix", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(8.8, 4.4))
        try:
            for label, color in (("Profitable", "#059669"), ("Loss-Making", "#DC2626")):
                sub = prod_df[prod_df["status"] == label]
                if not sub.empty:
                    sizes = (sub["quantity"] * 8).clip(30, 320) if "quantity" in sub.columns else 70
                    ax.scatter(sub["revenue"], sub["profit"], s=sizes, color=color, alpha=0.72, label=label)
            ax.axhline(0, color="#64748B", linestyle="--", linewidth=1.2)
            ax.xaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Top 25 Products: Revenue vs. Profit Matrix", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Total Product Revenue ($)", fontsize=10)
            ax.set_ylabel("Total Product Profit ($)", fontsize=10)
            ax.legend(frameon=True, facecolor="white", edgecolor=BORDER_COLOR)
            _style_mpl_axes(ax, grid_axis="both")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_state_sales_chart(
    filtered_df: pd.DataFrame,
    chart_engine: str,
    height: int = 390,
) -> None:
    """Render Top 10 States by Sales & Profit when the `state` column exists."""
    if filtered_df.empty or not {"state", "sales"}.issubset(filtered_df.columns):
        _empty_notice("State analysis unavailable", "Requires `state` and `sales` columns.")
        return

    agg_dict: Dict[str, tuple[str, str]] = {"revenue": ("sales", "sum")}
    has_profit = "profit" in filtered_df.columns
    if has_profit:
        agg_dict["profit"] = ("profit", "sum")

    state_df = (
        filtered_df.groupby("state", as_index=False)
        .agg(**agg_dict)
        .sort_values("revenue", ascending=False)
        .head(10)
    )
    if state_df.empty:
        _empty_notice("No state data", "No matching state records found.")
        return

    if chart_engine == "Interactive (Plotly)":
        if has_profit:
            melted = state_df.melt(id_vars="state", value_vars=["revenue", "profit"], var_name="Metric", value_name="Amount")
            melted["Metric"] = melted["Metric"].map({"revenue": "Sales Revenue", "profit": "Profit"})
            fig = px.bar(
                melted,
                x="state",
                y="Amount",
                color="Metric",
                barmode="group",
                color_discrete_map={"Sales Revenue": NAVY_DARK, "Profit": PURPLE_ACCENT},
                labels={"state": "State", "Amount": "Amount ($)"},
            )
            fig.update_traces(hovertemplate="<b>%{x}</b><br>%{fullData.name}: $%{y:,.2f}<extra></extra>")
        else:
            fig = px.bar(state_df, x="state", y="revenue", color_discrete_sequence=[NAVY_DARK])
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Top 10 States: Sales & Profit", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(8.8, 4.2))
        try:
            states = state_df["state"].astype(str).tolist()
            x = list(range(len(states)))
            if has_profit:
                w = 0.36
                ax.bar([i - w / 2 for i in x], state_df["revenue"], width=w, color=NAVY_DARK, label="Sales Revenue")
                ax.bar([i + w / 2 for i in x], state_df["profit"], width=w, color=PURPLE_ACCENT, label="Profit")
                ax.legend(frameon=True, facecolor="white", edgecolor=BORDER_COLOR)
            else:
                ax.bar(x, state_df["revenue"], width=0.55, color=NAVY_DARK)
            ax.set_xticks(x)
            ax.set_xticklabels(states, rotation=35, ha="right", fontsize=8.5)
            ax.yaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Top 10 States: Sales & Profit", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_ylabel("Amount ($)", fontsize=10)
            _style_mpl_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_subcategory_profit_chart(
    filtered_df: pd.DataFrame,
    chart_engine: str,
    height: int = 430,
) -> None:
    """Render a Sub-Category Profitability Diverging Bar Chart (Profitable vs. Loss-Making)."""
    if filtered_df.empty or not {"sub_category", "profit"}.issubset(filtered_df.columns):
        _empty_notice("Sub-category profitability unavailable", "Requires `sub_category` and `profit` columns.")
        return

    sub_df = (
        filtered_df.groupby("sub_category", as_index=False)
        .agg(profit=("profit", "sum"), revenue=("sales", "sum") if "sales" in filtered_df.columns else ("profit", "count"))
        .sort_values("profit", ascending=True)
    )
    if sub_df.empty:
        _empty_notice("No sub-category data", "No matching sub-category records.")
        return

    sub_df["status"] = sub_df["profit"].apply(lambda p: "Profitable" if p >= 0 else "Loss-Making")

    if chart_engine == "Interactive (Plotly)":
        fig = px.bar(
            sub_df,
            x="profit",
            y="sub_category",
            orientation="h",
            color="status",
            color_discrete_map={"Profitable": "#059669", "Loss-Making": "#DC2626"},
            labels={"profit": "Total Profit ($)", "sub_category": "Sub-Category"},
        )
        fig.add_vline(x=0, line_color="#64748B", line_width=1.2)
        fig.update_traces(hovertemplate="<b>%{y}</b><br>Profit: $%{x:,.2f}<extra></extra>")
        fig.update_xaxes(tickformat=",.0f")
        fig.update_layout(legend_title_text="")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Sub-Category Profitability (Profit vs. Loss)", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        try:
            colors = ["#059669" if v >= 0 else "#DC2626" for v in sub_df["profit"]]
            ax.barh(sub_df["sub_category"], sub_df["profit"], color=colors, height=0.68)
            ax.axvline(0, color="#64748B", linewidth=1.2)
            ax.xaxis.set_major_formatter(FuncFormatter(_thousands_fmt))
            ax.set_title("Sub-Category Profitability (Profit vs. Loss)", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            ax.set_xlabel("Total Profit ($)", fontsize=10)
            ax.tick_params(axis="y", labelsize=8.5)
            _style_mpl_axes(ax, grid_axis="x")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_category_region_heatmap(
    filtered_df: pd.DataFrame,
    chart_engine: str,
    height: int = 430,
) -> None:
    """Render a Category × Region revenue matrix heatmap."""
    if filtered_df.empty or not {"category", "region", "sales"}.issubset(filtered_df.columns):
        _empty_notice("Category × Region matrix unavailable", "Requires `category`, `region`, and `sales` columns.")
        return

    pivot = filtered_df.pivot_table(index="category", columns="region", values="sales", aggfunc="sum", fill_value=0.0)
    if pivot.empty:
        _empty_notice("Empty matrix", "No overlapping Category × Region sales.")
        return

    if chart_engine == "Interactive (Plotly)":
        fig = px.imshow(
            pivot,
            text_auto=",.0f",
            aspect="auto",
            color_continuous_scale=[[0.0, "#EFF6FF"], [0.5, PURPLE_ACCENT], [1.0, NAVY_DARK]],
            labels=dict(x="Region", y="Category", color="Revenue ($)"),
        )
        fig.update_traces(hovertemplate="<b>%{y} · %{x}</b><br>Revenue: $%{z:,.2f}<extra></extra>")
        st.plotly_chart(
            _apply_plotly_theme(fig, "Category × Region Revenue Matrix", height=height),
            use_container_width=True,
        )
    else:
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        try:
            im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="PuBu")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns.tolist(), fontsize=9)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index.tolist(), fontsize=9)
            ax.set_title("Category × Region Revenue Matrix", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=10)
            fig.colorbar(im, ax=ax, format=FuncFormatter(_thousands_fmt))
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)


def render_numeric_distribution_profiler(
    filtered_df: pd.DataFrame,
    chart_engine: str,
) -> None:
    """Interactive distribution histogram & quick stats for numeric columns in Data Explorer."""
    candidate_cols = [
        c for c in ("sales", "profit", "quantity", "discount")
        if c in filtered_df.columns and pd.api.types.is_numeric_dtype(filtered_df[c])
    ]
    if not candidate_cols:
        _empty_notice("Distribution profiler unavailable", "No numeric sales columns available.")
        return

    p_col1, p_col2 = st.columns([1, 2.6], gap="medium")
    with p_col1:
        chosen = st.selectbox(
            "Profile Numeric Column",
            options=candidate_cols,
            format_func=lambda s: s.replace("_", " ").title(),
        )
        series = pd.to_numeric(filtered_df[chosen], errors="coerce").dropna()
        if not series.empty:
            st.metric("Mean", f"{series.mean():,.2f}")
            st.metric("Median", f"{series.median():,.2f}")
            st.metric("Min / Max", f"{series.min():,.2f} / {series.max():,.2f}")
    with p_col2:
        series = pd.to_numeric(filtered_df[chosen], errors="coerce").dropna()
        if series.empty:
            _empty_notice("No numeric values", f"Column `{chosen}` has no valid numeric values.")
            return
        if chart_engine == "Interactive (Plotly)":
            fig = px.histogram(
                series.to_frame(name=chosen),
                x=chosen,
                nbins=35,
                color_discrete_sequence=[PURPLE_ACCENT],
                labels={chosen: chosen.replace("_", " ").title()},
            )
            fig.update_layout(yaxis_title="Order Count", bargap=0.06)
            st.plotly_chart(
                _apply_plotly_theme(fig, f"{chosen.replace('_', ' ').title()} Distribution", height=300),
                use_container_width=True,
            )
        else:
            fig, ax = plt.subplots(figsize=(7.5, 3.3))
            try:
                ax.hist(series, bins=30, color=PURPLE_ACCENT, edgecolor="white", alpha=0.85)
                ax.set_title(f"{chosen.replace('_', ' ').title()} Distribution", fontsize=11, fontweight="bold", color=NAVY_DARK)
                ax.set_xlabel(chosen.replace("_", " ").title(), fontsize=9.5)
                ax.set_ylabel("Order Count", fontsize=9.5)
                _style_mpl_axes(ax, grid_axis="y")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
            finally:
                plt.close(fig)


def build_downloadable_report_text(
    results: Dict[str, Any],
    cleaning_summary: Dict[str, Any],
    source_desc: str,
) -> str:
    """Generate the formatted plain-text report via src.report_generator for download."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_report = Path(tmp_dir) / "sales_analysis_report.txt"
        saved_path = generate_sales_report(
            key_metrics=results["key_metrics"],
            monthly_sales_data=results["monthly_sales"],
            product_analysis=results["top_products"],
            city_analysis=results["city_sales"],
            category_analysis=results["category_sales"],
            region_analysis=results["region_sales"],
            business_insights=results["business_insights"],
            cleaning_summary=cleaning_summary,
            output_path=tmp_report,
            dataset_info={"source": source_desc},
        )
        return saved_path.read_text(encoding="utf-8")


def render_page_content(
    selected_page: str,
    chart_engine: str,
    full_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    results: Dict[str, Any],
    cleaning_summary: Dict[str, Any],
    source_desc: str,
) -> None:
    """Render live interactive analytics for the selected sidebar section."""
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    monthly_info = results["monthly_sales"]
    top_products = results["top_products"]
    city_df = results["city_sales"]
    category_df = results["category_sales"]
    region_df = results["region_sales"]
    insights = results["business_insights"]
    engine_badge = "Plotly" if chart_engine == "Interactive (Plotly)" else "Matplotlib"

    if selected_page == "Dashboard Overview":
        # 1. Executive Performance Pulse Ribbon
        _render_executive_pulse(filtered_df, results)

        # 2. Hero Bento Row: Dual Revenue & Profit Trajectory + Category Donut with Center Total
        col_left, col_right = st.columns([1.65, 1], gap="medium")
        with col_left:
            with st.container(border=True):
                _panel_header("Revenue & Profit Momentum", f"Dual Trend · {engine_badge}")
                render_dual_revenue_profit_trend(filtered_df, monthly_info, chart_engine, height=365)
        with col_right:
            with st.container(border=True):
                _panel_header("Category Revenue Mix", f"Donut · {engine_badge}")
                render_category_donut_with_total(category_df, chart_engine, height=365)

        # 3. Mid Bento Row: Regional Sales & Profit + Profit vs. Sales Scatter
        col_mid1, col_mid2 = st.columns([1, 1.2], gap="medium")
        with col_mid1:
            with st.container(border=True):
                _panel_header("Regional Performance", f"Sales & Profit · {engine_badge}")
                render_regional_comparison_chart(region_df, chart_engine, height=360)
        with col_mid2:
            with st.container(border=True):
                _panel_header("Profit vs. Sales Analysis", f"Break-Even Scatter · {engine_badge}")
                render_profit_vs_sales_chart(filtered_df, chart_engine, height=360)

        # 4. Bottom Bento Row: Switchable Visual Leaderboard + Executive Insights Feed
        col_b1, col_b2 = st.columns([1.15, 1], gap="medium")
        with col_b1:
            with st.container(border=True):
                _panel_header("Top Performers Leaderboard", "Ranked Snapshot")
                tab_prod, tab_city, tab_chart = st.tabs(
                    ["Top 5 Products", "Top 5 Cities", "Top 10 Bar Chart"]
                )
                with tab_prod:
                    _render_visual_leaderboard(
                        top_products.get("top_by_revenue", pd.DataFrame()),
                        name_col="product_name",
                        val_col="revenue",
                        top_n=5,
                    )
                with tab_city:
                    _render_visual_leaderboard(
                        city_df,
                        name_col="city",
                        val_col="revenue",
                        top_n=5,
                    )
                with tab_chart:
                    render_top_products_chart(
                        top_products.get("top_by_revenue", pd.DataFrame()),
                        metric_col="revenue",
                        metric_label="Sales Revenue",
                        title="Top 10 Products by Revenue",
                        color=NAVY_DARK,
                        chart_engine=chart_engine,
                        height=350,
                    )
        with col_b2:
            with st.container(border=True):
                _panel_header("Executive Business Insights", "Calculated Findings")
                structured_insights = build_structured_business_insights(filtered_df, results)
                insight_icons = {
                    "Highest-Performing Product": "🏆",
                    "Highest-Sales City": "📍",
                    "Best-Performing Month": "📅",
                    "Best-Performing Category": "🏷️",
                    "Profitability Observations": "💰",
                    "Sales Trends": "📈",
                }
                if structured_insights:
                    for label, text in structured_insights:
                        icon = insight_icons.get(label, "✨")
                        st.markdown(
                            f'<div class="insight-item"><span class="insight-icon">{icon}</span><div><strong>{label}:</strong> {text}</div></div>',
                            unsafe_allow_html=True,
                        )
                else:
                    _empty_notice("No insights available", "Adjust your filters to include matching records.")

    elif selected_page == "Monthly Sales":
        mdf = monthly_info.get("monthly_sales", pd.DataFrame())
        highest = monthly_info.get("highest_revenue_month")
        lowest = monthly_info.get("lowest_revenue_month")

        spotlight_cards: List[Tuple[str, str, str, str]] = []
        if highest:
            spotlight_cards.append(
                (
                    "🔥 Peak Revenue Month",
                    str(highest["year_month"]),
                    f"${float(highest['revenue']):,.2f} in monthly sales",
                    "spotlight-emerald",
                )
            )
        if lowest:
            spotlight_cards.append(
                (
                    "📉 Lowest Revenue Month",
                    str(lowest["year_month"]),
                    f"${float(lowest['revenue']):,.2f} in monthly sales",
                    "spotlight-amber",
                )
            )
        if not mdf.empty and "revenue" in mdf.columns:
            spotlight_cards.append(
                (
                    "📊 Average Monthly Revenue",
                    f"${float(mdf['revenue'].mean()):,.2f}",
                    f"Across {len(mdf)} active month(s)",
                    "spotlight-navy",
                )
            )
        _render_spotlight_strip(spotlight_cards)

        col_m1, col_m2 = st.columns([1.65, 1], gap="medium")
        with col_m1:
            with st.container(border=True):
                _panel_header("Monthly Sales Trend", f"Chronological · {engine_badge}")
                render_monthly_sales_chart(monthly_info, chart_engine, height=370)
        with col_m2:
            with st.container(border=True):
                _panel_header("Annual Revenue Growth", f"Yearly · {engine_badge}")
                render_annual_sales_chart(mdf, chart_engine, height=370)

        col_m3, col_m4 = st.columns(2, gap="medium")
        with col_m3:
            with st.container(border=True):
                _panel_header("Seasonality Matrix", f"Year × Month · {engine_badge}")
                render_seasonality_heatmap(mdf, chart_engine, height=360)
        with col_m4:
            with st.container(border=True):
                _panel_header("Month-over-Month Growth", f"Momentum · {engine_badge}")
                render_mom_growth_chart(mdf, chart_engine, height=360)

        with st.container(border=True):
            _panel_header("Monthly Breakdown Table", f"{len(mdf)} Months")
            if not mdf.empty:
                st.dataframe(
                    mdf.style.format({"revenue": "${:,.2f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                _empty_notice("No monthly records", "Requires valid `order_date` and `sales` data.")

    elif selected_page == "Product Analysis":
        rev_df = top_products.get("top_by_revenue", pd.DataFrame())
        qty_df = top_products.get("top_by_quantity", pd.DataFrame())

        prod_cards: List[Tuple[str, str, str, str]] = []
        if not rev_df.empty and {"product_name", "revenue"}.issubset(rev_df.columns):
            top_r = rev_df.iloc[0]
            prod_cards.append(
                (
                    "🏆 Top Revenue Product",
                    _shorten(top_r["product_name"], 30),
                    f"${float(top_r['revenue']):,.2f} total sales",
                    "spotlight-navy",
                )
            )
        if not qty_df.empty and {"product_name", "quantity_sold"}.issubset(qty_df.columns):
            top_q = qty_df.iloc[0]
            prod_cards.append(
                (
                    "📦 Highest Volume Product",
                    _shorten(top_q["product_name"], 30),
                    f"{float(top_q['quantity_sold']):,.0f} units sold",
                    "",
                )
            )
        if "product_name" in filtered_df.columns:
            unique_prods = int(filtered_df["product_name"].nunique(dropna=True))
            prod_cards.append(
                (
                    "🧩 Active Product Catalog",
                    f"{unique_prods:,} Products",
                    "Unique products in filtered view",
                    "spotlight-emerald",
                )
            )
        _render_spotlight_strip(prod_cards)

        col_p1, col_p2 = st.columns(2, gap="medium")
        with col_p1:
            with st.container(border=True):
                _panel_header("Top 10 Products by Revenue", f"Revenue · {engine_badge}")
                render_top_products_chart(
                    rev_df,
                    metric_col="revenue",
                    metric_label="Sales Revenue",
                    title="Top 10 Products by Revenue",
                    color=NAVY_DARK,
                    chart_engine=chart_engine,
                    height=410,
                )
        with col_p2:
            with st.container(border=True):
                _panel_header("Top 10 Products by Quantity Sold", f"Volume · {engine_badge}")
                render_top_products_chart(
                    qty_df,
                    metric_col="quantity_sold",
                    metric_label="Quantity Sold",
                    title="Top 10 Products by Quantity Sold",
                    color=PURPLE_ACCENT,
                    chart_engine=chart_engine,
                    height=410,
                )

        with st.container(border=True):
            _panel_header("Product Profitability Matrix", f"Top 25 Bubble · {engine_badge}")
            render_product_profit_matrix(filtered_df, chart_engine, height=400)

        with st.container(border=True):
            _panel_header("Product Catalog Intelligence", "Ranked Views")
            ptab1, ptab2, ptab3 = st.tabs(["Top 10 by Revenue", "Most Profitable", "Loss-Making Products"])
            with ptab1:
                if not rev_df.empty:
                    fmt_map = {c: "${:,.2f}" for c in ("revenue",) if c in rev_df.columns}
                    if "quantity_sold" in rev_df.columns:
                        fmt_map["quantity_sold"] = "{:,.0f}"
                    st.dataframe(rev_df.style.format(fmt_map), use_container_width=True, hide_index=True)
                else:
                    _empty_notice("No product table available", "Requires `product_name` and `sales` columns.")
            with ptab2:
                if {"product_name", "sales", "profit"}.issubset(filtered_df.columns):
                    prof_top = (
                        filtered_df.groupby("product_name", as_index=False)
                        .agg(revenue=("sales", "sum"), profit=("profit", "sum"))
                        .sort_values("profit", ascending=False)
                        .head(10)
                    )
                    st.dataframe(
                        prof_top.style.format({"revenue": "${:,.2f}", "profit": "${:,.2f}"}),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    _empty_notice("Profitability ranking unavailable", "Requires `product_name`, `sales`, and `profit`.")
            with ptab3:
                if {"product_name", "sales", "profit"}.issubset(filtered_df.columns):
                    loss_top = (
                        filtered_df.groupby("product_name", as_index=False)
                        .agg(revenue=("sales", "sum"), profit=("profit", "sum"))
                    )
                    loss_top = loss_top[loss_top["profit"] < 0].sort_values("profit", ascending=True).head(10)
                    if not loss_top.empty:
                        st.dataframe(
                            loss_top.style.format({"revenue": "${:,.2f}", "profit": "${:,.2f}"}),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.success("No loss-making products in the current filter selection.")
                else:
                    _empty_notice("Loss analysis unavailable", "Requires `product_name`, `sales`, and `profit`.")

    elif selected_page == "City Analysis":
        city_cards: List[Tuple[str, str, str, str]] = []
        if not city_df.empty and {"city", "revenue"}.issubset(city_df.columns):
            top_c = city_df.iloc[0]
            city_cards.append(
                (
                    "🏙️ Top Revenue City",
                    str(top_c["city"]),
                    f"${float(top_c['revenue']):,.2f} generated",
                    "spotlight-navy",
                )
            )
            total_rev = results["key_metrics"].get("total_revenue")
            top10_sum = float(city_df["revenue"].sum())
            if total_rev and total_rev > 0:
                share_pct = (top10_sum / float(total_rev)) * 100
                city_cards.append(
                    (
                        "🎯 Top 10 Cities Share",
                        f"{share_pct:.1f}%",
                        f"${top10_sum:,.2f} of total sales",
                        "",
                    )
                )
        if "city" in filtered_df.columns:
            unique_cities = int(filtered_df["city"].nunique(dropna=True))
            city_cards.append(
                (
                    "🌍 Geographic Reach",
                    f"{unique_cities:,} Cities",
                    "Distinct cities in active filters",
                    "spotlight-emerald",
                )
            )
        _render_spotlight_strip(city_cards)

        col_c1, col_c2 = st.columns([1.25, 1], gap="medium")
        with col_c1:
            with st.container(border=True):
                _panel_header("Sales by City", f"Top 10 · {engine_badge}")
                render_city_sales_chart(city_df, chart_engine, height=420)
        with col_c2:
            with st.container(border=True):
                _panel_header("Top 10 Cities Share", f"Treemap · {engine_badge}")
                render_city_share_chart(city_df, chart_engine, height=420)

        col_c3, col_c4 = st.columns([1.35, 1], gap="medium")
        with col_c3:
            with st.container(border=True):
                _panel_header("State-Level Performance", f"Top 10 States · {engine_badge}")
                render_state_sales_chart(filtered_df, chart_engine, height=380)
        with col_c4:
            with st.container(border=True):
                _panel_header("Top 5 Cities Leaderboard", "Visual Ranking")
                _render_visual_leaderboard(city_df, name_col="city", val_col="revenue", top_n=5)

        with st.container(border=True):
            _panel_header("City Revenue Table", "Top 10 Ranking")
            if not city_df.empty:
                st.dataframe(
                    city_df.style.format({"revenue": "${:,.2f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                _empty_notice("No city records", "Requires `city` and `sales` columns.")

    elif selected_page == "Category & Region":
        seg_cards: List[Tuple[str, str, str, str]] = []
        if not category_df.empty and {"category", "revenue"}.issubset(category_df.columns):
            lead_cat = category_df.iloc[0]
            seg_cards.append(
                (
                    "🏷️ Leading Category",
                    str(lead_cat["category"]),
                    f"${float(lead_cat['revenue']):,.2f} revenue",
                    "spotlight-navy",
                )
            )
        if not region_df.empty and {"region", "revenue"}.issubset(region_df.columns):
            lead_reg = region_df.iloc[0]
            seg_cards.append(
                (
                    "🗺️ Leading Region",
                    str(lead_reg["region"]),
                    f"${float(lead_reg['revenue']):,.2f} revenue",
                    "",
                )
            )
        if not region_df.empty and {"region", "profit_margin_pct"}.issubset(region_df.columns):
            valid_margin = region_df.dropna(subset=["profit_margin_pct"])
            if not valid_margin.empty:
                best_m = valid_margin.sort_values("profit_margin_pct", ascending=False).iloc[0]
                seg_cards.append(
                    (
                        "💎 Highest Margin Region",
                        str(best_m["region"]),
                        f"{float(best_m['profit_margin_pct']):.2f}% profit margin",
                        "spotlight-emerald",
                    )
                )
        _render_spotlight_strip(seg_cards)

        col_cr1, col_cr2 = st.columns(2, gap="medium")
        with col_cr1:
            with st.container(border=True):
                _panel_header("Category Performance", f"Bar Chart · {engine_badge}")
                render_category_chart(category_df, chart_engine, height=370)
        with col_cr2:
            with st.container(border=True):
                _panel_header("Regional Sales Comparison", f"Sales & Profit · {engine_badge}")
                render_regional_comparison_chart(region_df, chart_engine, height=370)

        col_cr3, col_cr4 = st.columns([1.25, 1], gap="medium")
        with col_cr3:
            with st.container(border=True):
                _panel_header("Sub-Category Profitability", f"Profit vs. Loss · {engine_badge}")
                render_subcategory_profit_chart(filtered_df, chart_engine, height=430)
        with col_cr4:
            with st.container(border=True):
                _panel_header("Category × Region Matrix", f"Heatmap · {engine_badge}")
                render_category_region_heatmap(filtered_df, chart_engine, height=430)

        col_cr5, col_cr6 = st.columns([1, 1.35], gap="medium")
        with col_cr5:
            with st.container(border=True):
                _panel_header("Regional Market Share", f"Donut · {engine_badge}")
                render_region_share_donut(region_df, chart_engine, height=370)
        with col_cr6:
            with st.container(border=True):
                _panel_header("Profit vs. Sales by Segment", f"Scatter · {engine_badge}")
                render_profit_vs_sales_chart(filtered_df, chart_engine, height=370)

        col_t1, col_t2 = st.columns(2, gap="medium")
        with col_t1:
            with st.container(border=True):
                _panel_header("Category Summary Table", "Revenue & Quantity")
                if not category_df.empty:
                    fmt_map = {}
                    if "revenue" in category_df.columns:
                        fmt_map["revenue"] = "${:,.2f}"
                    if "quantity_sold" in category_df.columns:
                        fmt_map["quantity_sold"] = "{:,.0f}"
                    st.dataframe(category_df.style.format(fmt_map), use_container_width=True, hide_index=True)
                else:
                    _empty_notice("No category table", "Requires `category` and `sales` columns.")
        with col_t2:
            with st.container(border=True):
                _panel_header("Regional Summary Table", "Revenue, Profit & Margin")
                if not region_df.empty:
                    fmt_map = {}
                    if "revenue" in region_df.columns:
                        fmt_map["revenue"] = "${:,.2f}"
                    if "profit" in region_df.columns:
                        fmt_map["profit"] = "${:,.2f}"
                    if "profit_margin_pct" in region_df.columns:
                        fmt_map["profit_margin_pct"] = "{:.2f}%"
                    st.dataframe(region_df.style.format(fmt_map), use_container_width=True, hide_index=True)
                else:
                    _empty_notice("No regional table", "Requires `region` and `sales` columns.")

    elif selected_page == "Data Explorer":
        audit_cards = [
            (
                "📥 Raw Records",
                f"{cleaning_summary.get('initial_shape', (0, 0))[0]:,}",
                f"{cleaning_summary.get('initial_shape', (0, 0))[1]} original columns",
                "spotlight-navy",
            ),
            (
                "✨ Cleaned Records",
                f"{cleaning_summary.get('final_shape', (0, 0))[0]:,}",
                "Validated & standardized",
                "spotlight-emerald",
            ),
            (
                "🧹 Duplicates Removed",
                f"{cleaning_summary.get('duplicates_removed', 0):,}",
                "Exact duplicate rows dropped",
                "spotlight-amber",
            ),
            (
                "🔎 Active View",
                f"{len(filtered_df):,}",
                "Matching current filters",
                "",
            ),
        ]
        _render_spotlight_strip(audit_cards)

        with st.container(border=True):
            _panel_header("Numeric Column Distribution Profiler", f"Quick Stats · {engine_badge}")
            render_numeric_distribution_profiler(filtered_df, chart_engine)

        with st.container(border=True):
            _panel_header("Search & Filter Cleaned Dataset", "Interactive Explorer")

            s_col1, s_col2, s_col3 = st.columns([2, 1.2, 1.2], gap="medium")
            with s_col1:
                search_query = st.text_input(
                    "Search Records",
                    value="",
                    placeholder="Search by product, customer, city, state, order ID...",
                ).strip()

            with s_col2:
                has_profit_col = "profit" in filtered_df.columns
                profit_filter = st.selectbox(
                    "Profitability Filter",
                    options=["All Records", "Profitable Only (Profit > 0)", "Loss-Making Only (Profit < 0)"],
                    disabled=not has_profit_col,
                )

            with s_col3:
                sort_col = st.selectbox(
                    "Sort By Column",
                    options=list(filtered_df.columns),
                    index=list(filtered_df.columns).index("sales") if "sales" in filtered_df.columns else 0,
                )
                sort_asc = st.checkbox("Ascending order", value=False)

            explorer_df = filtered_df.copy()

            if search_query:
                text_cols = [
                    c for c in explorer_df.columns
                    if pd.api.types.is_string_dtype(explorer_df[c]) or pd.api.types.is_object_dtype(explorer_df[c])
                ]
                if text_cols:
                    match_mask = pd.Series(False, index=explorer_df.index)
                    for col in text_cols:
                        match_mask = match_mask | explorer_df[col].astype(str).str.contains(
                            search_query, case=False, na=False, regex=False
                        )
                    explorer_df = explorer_df[match_mask]

            if has_profit_col and profit_filter != "All Records":
                profit_vals = pd.to_numeric(explorer_df["profit"], errors="coerce")
                if profit_filter == "Profitable Only (Profit > 0)":
                    explorer_df = explorer_df[profit_vals > 0]
                elif profit_filter == "Loss-Making Only (Profit < 0)":
                    explorer_df = explorer_df[profit_vals < 0]

            if sort_col in explorer_df.columns:
                explorer_df = explorer_df.sort_values(by=sort_col, ascending=sort_asc, na_position="last")

            all_columns = list(explorer_df.columns)
            selected_columns = st.multiselect(
                "Visible Columns",
                options=all_columns,
                default=all_columns,
            )

            display_df = explorer_df[selected_columns] if selected_columns else explorer_df
            st.caption(f"Showing **{len(display_df):,}** matching record(s) across **{len(display_df.columns)}** column(s).")
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        with st.container(border=True):
            _panel_header("Downloads & Business Report", "Exports")
            report_text = build_downloadable_report_text(results, cleaning_summary, source_desc)

            d_col1, d_col2, d_col3 = st.columns(3, gap="medium")
            with d_col1:
                st.download_button(
                    label="Download Full Cleaned CSV",
                    data=full_df.to_csv(index=False).encode("utf-8"),
                    file_name="cleaned_sales_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with d_col2:
                st.download_button(
                    label="Download Filtered/Searched CSV",
                    data=display_df.to_csv(index=False).encode("utf-8"),
                    file_name="filtered_sales_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with d_col3:
                st.download_button(
                    label="Download Analysis Report (TXT)",
                    data=report_text.encode("utf-8"),
                    file_name="sales_analysis_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

            with st.expander("Preview Generated Analysis Report"):
                st.code(report_text, language="text")


def main() -> None:
    """Entry point for the Sales Analytics Dashboard."""
    configure_page()
    inject_custom_css()

    data_bundle = get_pipeline_data()

    if data_bundle["status"] != "connected":
        render_sidebar(data_bundle)
        render_header(data_bundle, filtered_rows=0)
        st.error(data_bundle["error"])
        st.info(
            "Place your sales CSV dataset inside `Sales-Data-Analysis/data/raw/` "
            "(for example, `Sample - Superstore.csv`) and refresh this page."
        )
        return

    full_df: pd.DataFrame = data_bundle["df"]
    cleaning_summary: Dict[str, Any] = data_bundle["cleaning_summary"]

    selected_page, chart_engine = render_sidebar(data_bundle)

    # Keep header at top while showing live filtered record count
    header_placeholder = st.empty()
    filtered_df = render_filter_bar(full_df)
    with header_placeholder.container():
        render_header(data_bundle, filtered_rows=len(filtered_df))

    if filtered_df.empty:
        render_kpi_cards({})
        st.warning(
            "No records match the currently selected Date Range, Category, and Region filters. "
            "Adjust your filter selections above to view results."
        )
        return

    # Run existing src.sales_analysis functions on the filtered dataset
    key_metrics = calculate_key_metrics(filtered_df)
    monthly_sales = analyze_monthly_sales(filtered_df)
    top_products = analyze_top_products(filtered_df)
    city_sales = analyze_city_sales(filtered_df)
    category_sales = analyze_category_sales(filtered_df)
    region_sales = analyze_region_sales(filtered_df)

    analysis_results: Dict[str, Any] = {
        "key_metrics": key_metrics,
        "monthly_sales": monthly_sales,
        "top_products": top_products,
        "city_sales": city_sales,
        "category_sales": category_sales,
        "region_sales": region_sales,
    }
    analysis_results["business_insights"] = generate_business_insights(filtered_df, analysis_results)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    render_kpi_cards(key_metrics)
    render_page_content(
        selected_page,
        chart_engine,
        full_df,
        filtered_df,
        analysis_results,
        cleaning_summary,
        data_bundle["source_desc"],
    )


if __name__ == "__main__":
    main()
