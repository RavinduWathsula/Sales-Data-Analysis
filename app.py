"""Sales Analytics Dashboard — Live Streamlit Application.

Connects the navy-and-purple light-themed Streamlit UI to the existing
modular Python pipeline (`src.data_loader`, `src.data_cleaning`, and
`src.sales_analysis`) with interactive Date Range, Category, and Region
filters and live Plotly visualizations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_cleaning import clean_dataset
from src.data_loader import load_multiple_csv, load_single_csv, normalize_column_names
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
            /* Page background and typography */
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

            /* Sidebar styling */
            section[data-testid="stSidebar"] {{
                background-color: {NAVY_DARK};
                border-right: 1px solid rgba(255, 255, 255, 0.08);
            }}

            section[data-testid="stSidebar"] * {{
                color: #F8FAFC;
            }}

            section[data-testid="stSidebar"] .stRadio label {{
                padding: 0.45rem 0.65rem;
                border-radius: 10px;
                transition: background-color 0.15s ease;
            }}

            section[data-testid="stSidebar"] .stRadio label:hover {{
                background-color: rgba(124, 58, 237, 0.22);
            }}

            /* Header card */
            .dashboard-header {{
                background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY_MID} 62%, {PURPLE_ACCENT} 100%);
                padding: 1.6rem 2rem;
                border-radius: 16px;
                color: #FFFFFF;
                margin-bottom: 1.4rem;
                box-shadow: 0 8px 24px rgba(15, 41, 74, 0.12);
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

            /* Filter container */
            .filter-bar-title {{
                font-size: 0.82rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {NAVY_MID};
                margin-bottom: 0.45rem;
            }}

            /* KPI Cards */
            .kpi-card {{
                background-color: {CARD_BG};
                border: 1px solid {BORDER_COLOR};
                border-top: 4px solid {PURPLE_ACCENT};
                border-radius: 14px;
                padding: 1.2rem 1.35rem;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
                height: 100%;
            }}

            .kpi-card-navy {{
                border-top-color: {NAVY_DARK};
            }}

            .kpi-label {{
                font-size: 0.82rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: {TEXT_MUTED};
                margin-bottom: 0.45rem;
            }}

            .kpi-value {{
                font-size: 1.85rem;
                font-weight: 700;
                color: {NAVY_DARK};
                line-height: 1.2;
                margin-bottom: 0.35rem;
            }}

            .kpi-caption {{
                font-size: 0.8rem;
                color: {TEXT_MUTED};
            }}

            /* Panel cards */
            .panel-card {{
                background-color: {CARD_BG};
                border: 1px solid {BORDER_COLOR};
                border-radius: 14px;
                padding: 1.35rem 1.5rem;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
                margin-bottom: 1.15rem;
            }}

            .panel-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.75rem;
                padding-bottom: 0.6rem;
                border-bottom: 1px solid {BORDER_COLOR};
            }}

            .panel-title {{
                font-size: 1.05rem;
                font-weight: 700;
                color: {NAVY_DARK};
                margin: 0;
            }}

            .panel-badge {{
                font-size: 0.75rem;
                font-weight: 600;
                color: {PURPLE_ACCENT};
                background-color: {PURPLE_LIGHT};
                padding: 0.22rem 0.65rem;
                border-radius: 999px;
            }}

            .insight-item {{
                padding: 0.65rem 0.9rem;
                border-left: 3px solid {PURPLE_ACCENT};
                background-color: #F8FAFC;
                border-radius: 0 8px 8px 0;
                margin-bottom: 0.55rem;
                font-size: 0.92rem;
                color: {TEXT_PRIMARY};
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
def load_and_clean_sales_data(file_signatures: Tuple[Tuple[str, float, int], ...]) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """Load CSV data from data/raw/ and clean it using existing src/ modules.

    ``file_signatures`` is used as a cache key so Streamlit automatically
    reloads whenever CSV files in ``data/raw/`` change.
    """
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


def render_sidebar(data_bundle: Dict[str, Any], filtered_rows: Optional[int] = None) -> str:
    """Render sidebar branding, 6-section navigation, and live dataset status."""
    with st.sidebar:
        st.markdown("### 📊 Sales Analytics")
        st.caption("Codomax Digital Solutions · Week 2 AI & ML Internship")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=list(NAV_SECTIONS),
            index=0,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Dataset Status**")
        status = data_bundle["status"]
        if status == "connected":
            total_rows = len(data_bundle["df"])
            st.caption(f"🟢 Connected: {data_bundle['source_desc']}")
            st.caption(f"Total Records: {total_rows:,}")
            if filtered_rows is not None and filtered_rows != total_rows:
                st.caption(f"Filtered Records: {filtered_rows:,}")
        elif status == "missing":
            st.caption("🟡 No CSV files found in `data/raw/`")
        else:
            st.caption("🔴 Dataset load error")

        st.divider()
        st.caption("Powered by `src.data_loader`, `src.data_cleaning` & `src.sales_analysis`")

    return selected_page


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

    has_date = "order_date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["order_date"]) and df["order_date"].notna().any()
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
                    filtered_df = filtered_df[filtered_df["category"].astype(str).isin(selected_categories)]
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
                    filtered_df = filtered_df[filtered_df["region"].astype(str).isin(selected_regions)]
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

    kpis = [
        (
            "Total Sales",
            f"{total_sales:,.2f}" if total_sales is not None else "N/A",
            "Gross sales revenue" if total_sales is not None else "`sales` column unavailable",
            "kpi-card-navy",
        ),
        (
            "Total Profit",
            f"{total_profit:,.2f}" if total_profit is not None else "N/A",
            profit_caption,
            "",
        ),
        (
            "Total Orders",
            f"{total_orders:,}" if total_orders is not None else "N/A",
            orders_caption if total_orders is not None else "`order_id` column unavailable",
            "kpi-card-navy",
        ),
        (
            "Total Quantity",
            f"{total_quantity:,.0f}" if total_quantity is not None else "N/A",
            "Total units sold" if total_quantity is not None else "`quantity` column unavailable",
            "",
        ),
    ]

    cols = st.columns(4, gap="medium")
    for col, (label, value, caption, variant_class) in zip(cols, kpis):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card {variant_class}">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-caption">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _panel_header(title: str, badge: str) -> None:
    """Render a consistent panel header inside a bordered Streamlit container."""
    st.markdown(
        f"""
        <div class="panel-header">
            <h3 class="panel-title">{title}</h3>
            <span class="panel-badge">{badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _empty_notice(title: str, description: str) -> None:
    """Render an inline empty-state box when a column or subset is unavailable."""
    st.markdown(
        f"""
        <div class="empty-state-box">
            <div class="empty-state-title">{title}</div>
            <p class="empty-state-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _apply_plotly_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent light-mode navy/purple styling to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=20, b=16),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT_PRIMARY, size=12),
        hoverlabel=dict(bgcolor=NAVY_DARK, font_color="#FFFFFF", font_size=12),
        xaxis=dict(gridcolor="#EEF2F6", linecolor=BORDER_COLOR),
        yaxis=dict(gridcolor="#EEF2F6", linecolor=BORDER_COLOR),
    )
    return fig


def _plot_monthly_line(monthly_info: Dict[str, Any], height: int = 360) -> None:
    monthly_df = monthly_info.get("monthly_sales", pd.DataFrame())
    if monthly_df.empty:
        _empty_notice("Monthly sales unavailable", "Requires valid `order_date` and `sales` columns.")
        return

    fig = px.line(
        monthly_df,
        x="year_month",
        y="revenue",
        markers=True,
        labels={"year_month": "Month", "revenue": "Revenue"},
    )
    fig.update_traces(
        line=dict(color=NAVY_DARK, width=2.8),
        marker=dict(color=PURPLE_ACCENT, size=7, line=dict(color="#FFFFFF", width=1.5)),
        hovertemplate="<b>%{x}</b><br>Revenue: %{y:,.2f}<extra></extra>",
    )
    fig.update_yaxes(tickformat=",.0f")
    st.plotly_chart(_apply_plotly_theme(fig, height=height), use_container_width=True)


def _plot_category_bar(category_df: pd.DataFrame, height: int = 360) -> None:
    if category_df.empty or "revenue" not in category_df.columns:
        _empty_notice("Category breakdown unavailable", "Requires `category` and `sales` columns.")
        return

    fig = px.bar(
        category_df,
        x="category",
        y="revenue",
        color="category",
        color_discrete_sequence=CHART_PALETTE,
        text_auto=",.0f",
        labels={"category": "Category", "revenue": "Revenue"},
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Revenue: %{y:,.2f}<extra></extra>",
    )
    fig.update_layout(showlegend=False)
    fig.update_yaxes(tickformat=",.0f")
    st.plotly_chart(_apply_plotly_theme(fig, height=height), use_container_width=True)


def _plot_top_products_barh(top_df: pd.DataFrame, metric_col: str, metric_label: str, color: str, height: int = 400) -> None:
    if top_df.empty or metric_col not in top_df.columns:
        _empty_notice(
            f"Top products by {metric_label.lower()} unavailable",
            f"Requires `product_name` and `{metric_col}` data.",
        )
        return

    plot_df = top_df.copy().iloc[::-1]
    plot_df["short_name"] = plot_df["product_name"].astype(str).apply(
        lambda s: s if len(s) <= 38 else s[:35].rstrip() + "..."
    )

    fmt = ",.2f" if metric_col == "revenue" else ",.0f"
    fig = px.bar(
        plot_df,
        x=metric_col,
        y="short_name",
        orientation="h",
        custom_data=["product_name"],
        labels={metric_col: metric_label, "short_name": ""},
    )
    fig.update_traces(
        marker_color=color,
        hovertemplate=f"<b>%{{customdata[0]}}</b><br>{metric_label}: %{{x:{fmt}}}<extra></extra>",
    )
    fig.update_xaxes(tickformat=",.0f")
    st.plotly_chart(_apply_plotly_theme(fig, height=height), use_container_width=True)


def _plot_city_barh(city_df: pd.DataFrame, height: int = 420) -> None:
    if city_df.empty or "revenue" not in city_df.columns:
        _empty_notice("City sales unavailable", "Requires `city` and `sales` columns.")
        return

    plot_df = city_df.copy().iloc[::-1]
    fig = px.bar(
        plot_df,
        x="revenue",
        y="city",
        orientation="h",
        labels={"revenue": "Revenue", "city": ""},
    )
    fig.update_traces(
        marker_color=PURPLE_ACCENT,
        hovertemplate="<b>%{y}</b><br>Revenue: %{x:,.2f}<extra></extra>",
    )
    fig.update_xaxes(tickformat=",.0f")
    st.plotly_chart(_apply_plotly_theme(fig, height=height), use_container_width=True)


def _plot_region_donut(region_df: pd.DataFrame, height: int = 380) -> None:
    if region_df.empty or "revenue" not in region_df.columns:
        _empty_notice("Regional distribution unavailable", "Requires `region` and `sales` columns.")
        return

    pos_df = region_df[region_df["revenue"] > 0]
    if pos_df.empty:
        _empty_notice("No positive regional revenue", "Regional pie chart requires positive revenue values.")
        return

    fig = px.pie(
        pos_df,
        names="region",
        values="revenue",
        hole=0.45,
        color_discrete_sequence=CHART_PALETTE,
    )
    fig.update_traces(
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Revenue: %{value:,.2f} (%{percent})<extra></extra>",
    )
    st.plotly_chart(_apply_plotly_theme(fig, height=height), use_container_width=True)


def render_page_content(
    selected_page: str,
    filtered_df: pd.DataFrame,
    results: Dict[str, Any],
    cleaning_summary: Dict[str, Any],
) -> None:
    """Render live interactive analytics for the selected sidebar section."""
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    monthly_info = results["monthly_sales"]
    top_products = results["top_products"]
    city_df = results["city_sales"]
    category_df = results["category_sales"]
    region_df = results["region_sales"]
    insights = results["business_insights"]

    if selected_page == "Dashboard Overview":
        col_left, col_right = st.columns([1.6, 1], gap="medium")
        with col_left:
            with st.container(border=True):
                _panel_header("Monthly Revenue Trend", "Time Series")
                _plot_monthly_line(monthly_info, height=340)
        with col_right:
            with st.container(border=True):
                _panel_header("Category Revenue Mix", "Breakdown")
                _plot_category_bar(category_df, height=340)

        col_b1, col_b2 = st.columns([1.2, 1], gap="medium")
        with col_b1:
            with st.container(border=True):
                _panel_header("Top 10 Products by Revenue", "Top Performers")
                _plot_top_products_barh(
                    top_products.get("top_by_revenue", pd.DataFrame()),
                    metric_col="revenue",
                    metric_label="Revenue",
                    color=NAVY_DARK,
                    height=370,
                )
        with col_b2:
            with st.container(border=True):
                _panel_header("Key Business Insights", "Automated Summary")
                if insights:
                    for item in insights:
                        st.markdown(f'<div class="insight-item">{item}</div>', unsafe_allow_html=True)
                else:
                    _empty_notice("No insights available", "Adjust your filters to include matching records.")

    elif selected_page == "Monthly Sales":
        highest = monthly_info.get("highest_revenue_month")
        lowest = monthly_info.get("lowest_revenue_month")
        if highest or lowest:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                if highest:
                    st.info(f"**Peak Revenue Month:** `{highest['year_month']}` — **{highest['revenue']:,.2f}**")
            with c2:
                if lowest:
                    st.info(f"**Lowest Revenue Month:** `{lowest['year_month']}` — **{lowest['revenue']:,.2f}**")

        with st.container(border=True):
            _panel_header("Monthly Sales Revenue Trend", "Chronological")
            _plot_monthly_line(monthly_info, height=400)

        with st.container(border=True):
            _panel_header("Monthly Breakdown Table", "Summary Table")
            mdf = monthly_info.get("monthly_sales", pd.DataFrame())
            if not mdf.empty:
                st.dataframe(
                    mdf.style.format({"revenue": "{:,.2f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                _empty_notice("No monthly records", "Requires valid `order_date` and `sales` data.")

    elif selected_page == "Product Analysis":
        col_p1, col_p2 = st.columns(2, gap="medium")
        with col_p1:
            with st.container(border=True):
                _panel_header("Top 10 Products by Revenue", "Revenue")
                _plot_top_products_barh(
                    top_products.get("top_by_revenue", pd.DataFrame()),
                    metric_col="revenue",
                    metric_label="Revenue",
                    color=NAVY_DARK,
                    height=420,
                )
        with col_p2:
            with st.container(border=True):
                _panel_header("Top 10 Products by Quantity Sold", "Volume")
                _plot_top_products_barh(
                    top_products.get("top_by_quantity", pd.DataFrame()),
                    metric_col="quantity_sold",
                    metric_label="Quantity Sold",
                    color=PURPLE_ACCENT,
                    height=420,
                )

        with st.container(border=True):
            _panel_header("Top Products Detailed Table", "By Revenue")
            rev_df = top_products.get("top_by_revenue", pd.DataFrame())
            if not rev_df.empty:
                fmt_map = {c: "{:,.2f}" for c in ("revenue",) if c in rev_df.columns}
                if "quantity_sold" in rev_df.columns:
                    fmt_map["quantity_sold"] = "{:,.0f}"
                st.dataframe(rev_df.style.format(fmt_map), use_container_width=True, hide_index=True)
            else:
                _empty_notice("No product table available", "Requires `product_name` and `sales` columns.")

    elif selected_page == "City Analysis":
        with st.container(border=True):
            _panel_header("Top 10 Cities by Revenue", "Geographic Ranking")
            _plot_city_barh(city_df, height=430)

        with st.container(border=True):
            _panel_header("City Revenue Table", "Top 10")
            if not city_df.empty:
                st.dataframe(
                    city_df.style.format({"revenue": "{:,.2f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                _empty_notice("No city records", "Requires `city` and `sales` columns.")

    elif selected_page == "Category & Region":
        col_cr1, col_cr2 = st.columns(2, gap="medium")
        with col_cr1:
            with st.container(border=True):
                _panel_header("Category Revenue Comparison", "Category Performance")
                _plot_category_bar(category_df, height=380)
        with col_cr2:
            with st.container(border=True):
                _panel_header("Regional Sales Distribution", "Regional Share")
                _plot_region_donut(region_df, height=380)

        col_t1, col_t2 = st.columns(2, gap="medium")
        with col_t1:
            with st.container(border=True):
                _panel_header("Category Summary Table", "Revenue & Quantity")
                if not category_df.empty:
                    fmt_map = {}
                    if "revenue" in category_df.columns:
                        fmt_map["revenue"] = "{:,.2f}"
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
                        fmt_map["revenue"] = "{:,.2f}"
                    if "profit" in region_df.columns:
                        fmt_map["profit"] = "{:,.2f}"
                    if "profit_margin_pct" in region_df.columns:
                        fmt_map["profit_margin_pct"] = "{:.2f}%"
                    st.dataframe(region_df.style.format(fmt_map), use_container_width=True, hide_index=True)
                else:
                    _empty_notice("No regional table", "Requires `region` and `sales` columns.")

    elif selected_page == "Data Explorer":
        with st.container(border=True):
            _panel_header("Data Cleaning Summary", "Pipeline Audit")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Raw Rows", f"{cleaning_summary.get('initial_shape', (0, 0))[0]:,}")
            c2.metric("Cleaned Rows", f"{cleaning_summary.get('final_shape', (0, 0))[0]:,}")
            c3.metric("Duplicates Removed", f"{cleaning_summary.get('duplicates_removed', 0):,}")
            c4.metric("Filtered Rows Shown", f"{len(filtered_df):,}")

        with st.container(border=True):
            _panel_header("Filtered Sales Dataset", f"{len(filtered_df):,} Records")
            st.dataframe(filtered_df, use_container_width=True, hide_index=True)
            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Filtered Dataset (CSV)",
                data=csv_bytes,
                file_name="filtered_sales_data.csv",
                mime="text/csv",
            )


def main() -> None:
    """Entry point for the connected Sales Analytics Dashboard."""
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

    selected_page = render_sidebar(data_bundle)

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
    render_page_content(selected_page, filtered_df, analysis_results, cleaning_summary)


if __name__ == "__main__":
    main()
