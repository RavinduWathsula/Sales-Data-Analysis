"""Visualization module for Sales Data Analysis Using Python.

Generates five publication-quality Matplotlib charts from calculated sales
analysis results and saves them as PNG files inside ``outputs/charts/``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib

# Use a non-interactive backend so chart generation works in headless/CLI runs.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

DEFAULT_CHARTS_DIR = Path("outputs") / "charts"

# Cohesive professional color palette
PRIMARY_COLOR = "#1F4E79"
SECONDARY_COLOR = "#2E86AB"
ACCENT_COLORS = ["#1F4E79", "#2E86AB", "#48A9A6", "#E4A853", "#D16666", "#6C5B7B"]


def _thousands_formatter(value: float, _pos: int) -> str:
    """Format numeric axis ticks with thousands separators."""
    return f"{value:,.0f}"


def _truncate_label(label: Any, max_length: int = 38) -> str:
    """Shorten overly long text labels to prevent axis clipping and overlap."""
    text = str(label).strip()
    if len(text) <= max_length:
        return text
    return f"{text[: max_length - 3].rstrip()}..."


def _prepare_output_path(output_dir: Union[str, Path], filename: str) -> Path:
    """Create the output directory if needed and return the full PNG path."""
    charts_path = Path(output_dir)
    charts_path.mkdir(parents=True, exist_ok=True)
    return charts_path / filename


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> Optional[str]:
    """Return the first matching column name (case-insensitive) from candidates."""
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean, consistent styling to a Matplotlib Axes object."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.45, color="#B0B0B0")
    ax.set_axisbelow(True)


def plot_monthly_sales(
    monthly_data: Union[pd.DataFrame, Dict[str, Any]],
    output_dir: Union[str, Path] = DEFAULT_CHARTS_DIR,
) -> Optional[Path]:
    """Create and save a line chart showing the monthly sales revenue trend.

    Accepts either the ``monthly_sales`` DataFrame directly or the dictionary
    returned by ``analyze_monthly_sales()``.

    Args:
        monthly_data: Monthly sales DataFrame or analysis result dictionary.
        output_dir: Directory where the PNG chart will be saved.

    Returns:
        Path to the saved PNG file, or ``None`` if no valid data is available.
    """
    if isinstance(monthly_data, dict):
        df = monthly_data.get("monthly_sales", pd.DataFrame())
    else:
        df = monthly_data

    if not isinstance(df, pd.DataFrame) or df.empty:
        logger.warning("Skipping monthly sales chart: input data is empty.")
        return None

    month_col = _find_column(df, ("year_month", "month", "order_month", "date"))
    revenue_col = _find_column(df, ("revenue", "sales", "total_sales"))

    if month_col is None or revenue_col is None:
        logger.warning(
            "Skipping monthly sales chart: required columns not found in %s.",
            list(df.columns),
        )
        return None

    plot_df = df[[month_col, revenue_col]].dropna().copy()
    plot_df[revenue_col] = pd.to_numeric(plot_df[revenue_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[revenue_col])

    if plot_df.empty:
        logger.warning("Skipping monthly sales chart: no valid numeric revenue rows.")
        return None

    labels = plot_df[month_col].astype(str).tolist()
    values = plot_df[revenue_col].to_numpy(dtype=float)
    x_positions = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(12, 6))
    try:
        ax.plot(
            x_positions,
            values,
            color=PRIMARY_COLOR,
            linewidth=2.4,
            marker="o",
            markersize=6,
            markerfacecolor="#FFFFFF",
            markeredgewidth=2,
            label="Monthly Revenue",
        )

        # Highlight peak month if there are multiple months
        if len(values) > 1:
            peak_idx = int(values.argmax())
            ax.scatter(
                [x_positions[peak_idx]],
                [values[peak_idx]],
                color="#D16666",
                s=75,
                zorder=5,
                label=f"Peak Month ({labels[peak_idx]}: {values[peak_idx]:,.0f})",
            )

        # Add revenue labels on points when readable (avoid crowding long series)
        if len(values) <= 15:
            y_span = float(values.max() - values.min()) if len(values) > 1 else float(values[0])
            y_offset = y_span * 0.04 if y_span > 0 else 1.0
            for x_pos, val in zip(x_positions, values):
                ax.annotate(
                    f"{val:,.0f}",
                    xy=(x_pos, val),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#222222",
                )
            ax.set_ylim(top=float(values.max()) + y_offset * 3.2)

        # Thin x-axis tick labels if there are many months to prevent overlap
        step = max(1, len(labels) // 12)
        visible_ticks = x_positions[::step]
        visible_labels = labels[::step]
        if visible_ticks[-1] != x_positions[-1]:
            visible_ticks.append(x_positions[-1])
            visible_labels.append(labels[-1])

        ax.set_xticks(visible_ticks)
        ax.set_xticklabels(visible_labels, rotation=45, ha="right", fontsize=9.5)
        ax.yaxis.set_major_formatter(FuncFormatter(_thousands_formatter))

        ax.set_title("Monthly Sales Revenue Trend", fontsize=14, fontweight="bold", pad=14)
        ax.set_xlabel("Month", fontsize=11, labelpad=8)
        ax.set_ylabel("Revenue", fontsize=11, labelpad=8)
        ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9.5)
        _style_axes(ax, grid_axis="y")

        fig.tight_layout()
        output_path = _prepare_output_path(output_dir, "monthly_sales_trend.png")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Saved monthly sales chart to '%s'.", output_path.resolve())
        return output_path
    finally:
        plt.close(fig)


def plot_top_products(
    product_data: Union[pd.DataFrame, Dict[str, Any]],
    output_dir: Union[str, Path] = DEFAULT_CHARTS_DIR,
) -> Optional[Path]:
    """Create and save a horizontal bar chart of the top 10 products by revenue.

    Accepts either a DataFrame directly or the dictionary returned by
    ``analyze_top_products()`` (extracting ``top_by_revenue``).

    Args:
        product_data: Top products DataFrame or analysis result dictionary.
        output_dir: Directory where the PNG chart will be saved.

    Returns:
        Path to the saved PNG file, or ``None`` if no valid data is available.
    """
    if isinstance(product_data, dict):
        df = product_data.get("top_by_revenue", pd.DataFrame())
    else:
        df = product_data

    if not isinstance(df, pd.DataFrame) or df.empty:
        logger.warning("Skipping top products chart: input data is empty.")
        return None

    product_col = _find_column(df, ("product_name", "product"))
    revenue_col = _find_column(df, ("revenue", "sales", "total_sales"))

    if product_col is None or revenue_col is None:
        logger.warning(
            "Skipping top products chart: required columns not found in %s.",
            list(df.columns),
        )
        return None

    plot_df = df[[product_col, revenue_col]].dropna().copy()
    plot_df[revenue_col] = pd.to_numeric(plot_df[revenue_col], errors="coerce")
    plot_df = (
        plot_df.dropna(subset=[revenue_col])
        .sort_values(revenue_col, ascending=False)
        .head(10)
        .iloc[::-1]  # Reverse so the highest revenue product appears at the top
    )

    if plot_df.empty:
        logger.warning("Skipping top products chart: no valid numeric revenue rows.")
        return None

    labels = [_truncate_label(name, max_length=40) for name in plot_df[product_col]]
    values = plot_df[revenue_col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12, 7))
    try:
        bars = ax.barh(labels, values, color=SECONDARY_COLOR, edgecolor="none", height=0.68)

        max_val = float(values.max()) if len(values) > 0 else 0.0
        pad = max_val * 0.015 if max_val > 0 else 1.0
        for bar, val in zip(bars, values):
            ax.text(
                val + pad,
                bar.get_y() + bar.get_height() / 2,
                f"{val:,.2f}",
                va="center",
                ha="left",
                fontsize=9,
                color="#222222",
            )

        if max_val > 0:
            ax.set_xlim(right=max_val * 1.18)

        ax.xaxis.set_major_formatter(FuncFormatter(_thousands_formatter))
        ax.set_title("Top 10 Products by Revenue", fontsize=14, fontweight="bold", pad=14)
        ax.set_xlabel("Revenue", fontsize=11, labelpad=8)
        ax.set_ylabel("Product Name", fontsize=11, labelpad=8)
        ax.tick_params(axis="y", labelsize=9.5)
        _style_axes(ax, grid_axis="x")

        fig.tight_layout()
        output_path = _prepare_output_path(output_dir, "top_products_revenue.png")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Saved top products chart to '%s'.", output_path.resolve())
        return output_path
    finally:
        plt.close(fig)


def plot_city_sales(
    city_data: pd.DataFrame,
    output_dir: Union[str, Path] = DEFAULT_CHARTS_DIR,
) -> Optional[Path]:
    """Create and save a horizontal bar chart of the top 10 cities by revenue.

    Args:
        city_data: DataFrame containing city names and revenue.
        output_dir: Directory where the PNG chart will be saved.

    Returns:
        Path to the saved PNG file, or ``None`` if no valid data is available.
    """
    if not isinstance(city_data, pd.DataFrame) or city_data.empty:
        logger.warning("Skipping city sales chart: input data is empty.")
        return None

    city_col = _find_column(city_data, ("city",))
    revenue_col = _find_column(city_data, ("revenue", "sales", "total_sales"))

    if city_col is None or revenue_col is None:
        logger.warning(
            "Skipping city sales chart: required columns not found in %s.",
            list(city_data.columns),
        )
        return None

    plot_df = city_data[[city_col, revenue_col]].dropna().copy()
    plot_df[revenue_col] = pd.to_numeric(plot_df[revenue_col], errors="coerce")
    plot_df = (
        plot_df.dropna(subset=[revenue_col])
        .sort_values(revenue_col, ascending=False)
        .head(10)
        .iloc[::-1]
    )

    if plot_df.empty:
        logger.warning("Skipping city sales chart: no valid numeric revenue rows.")
        return None

    labels = [_truncate_label(name, max_length=32) for name in plot_df[city_col]]
    values = plot_df[revenue_col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    try:
        bars = ax.barh(labels, values, color="#48A9A6", edgecolor="none", height=0.68)

        max_val = float(values.max()) if len(values) > 0 else 0.0
        pad = max_val * 0.015 if max_val > 0 else 1.0
        for bar, val in zip(bars, values):
            ax.text(
                val + pad,
                bar.get_y() + bar.get_height() / 2,
                f"{val:,.2f}",
                va="center",
                ha="left",
                fontsize=9,
                color="#222222",
            )

        if max_val > 0:
            ax.set_xlim(right=max_val * 1.18)

        ax.xaxis.set_major_formatter(FuncFormatter(_thousands_formatter))
        ax.set_title("Top 10 Cities by Revenue", fontsize=14, fontweight="bold", pad=14)
        ax.set_xlabel("Revenue", fontsize=11, labelpad=8)
        ax.set_ylabel("City", fontsize=11, labelpad=8)
        ax.tick_params(axis="y", labelsize=9.5)
        _style_axes(ax, grid_axis="x")

        fig.tight_layout()
        output_path = _prepare_output_path(output_dir, "top_cities_revenue.png")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Saved city sales chart to '%s'.", output_path.resolve())
        return output_path
    finally:
        plt.close(fig)


def plot_category_sales(
    category_data: pd.DataFrame,
    output_dir: Union[str, Path] = DEFAULT_CHARTS_DIR,
) -> Optional[Path]:
    """Create and save a vertical bar chart comparing revenue across categories.

    Args:
        category_data: DataFrame containing category names and revenue.
        output_dir: Directory where the PNG chart will be saved.

    Returns:
        Path to the saved PNG file, or ``None`` if no valid data is available.
    """
    if not isinstance(category_data, pd.DataFrame) or category_data.empty:
        logger.warning("Skipping category sales chart: input data is empty.")
        return None

    category_col = _find_column(category_data, ("category", "product_category"))
    revenue_col = _find_column(category_data, ("revenue", "sales", "total_sales"))

    if category_col is None or revenue_col is None:
        logger.warning(
            "Skipping category sales chart: required columns not found in %s.",
            list(category_data.columns),
        )
        return None

    plot_df = category_data[[category_col, revenue_col]].dropna().copy()
    plot_df[revenue_col] = pd.to_numeric(plot_df[revenue_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[revenue_col]).sort_values(revenue_col, ascending=False)

    if plot_df.empty:
        logger.warning("Skipping category sales chart: no valid numeric revenue rows.")
        return None

    labels = [str(cat) for cat in plot_df[category_col]]
    values = plot_df[revenue_col].to_numpy(dtype=float)
    bar_colors = [ACCENT_COLORS[i % len(ACCENT_COLORS)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        bars = ax.bar(labels, values, color=bar_colors, width=0.58)

        max_val = float(values.max()) if len(values) > 0 else 0.0
        for bar, val in zip(bars, values):
            ax.annotate(
                f"{val:,.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="medium",
                color="#222222",
            )

        if max_val > 0:
            ax.set_ylim(top=max_val * 1.14)

        rotation = 25 if len(labels) > 4 else 0
        ha = "right" if rotation > 0 else "center"
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=rotation, ha=ha, fontsize=10)
        ax.yaxis.set_major_formatter(FuncFormatter(_thousands_formatter))

        ax.set_title("Revenue Comparison by Category", fontsize=14, fontweight="bold", pad=14)
        ax.set_xlabel("Category", fontsize=11, labelpad=8)
        ax.set_ylabel("Revenue", fontsize=11, labelpad=8)
        _style_axes(ax, grid_axis="y")

        fig.tight_layout()
        output_path = _prepare_output_path(output_dir, "category_sales_revenue.png")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Saved category sales chart to '%s'.", output_path.resolve())
        return output_path
    finally:
        plt.close(fig)


def plot_region_sales(
    region_data: pd.DataFrame,
    output_dir: Union[str, Path] = DEFAULT_CHARTS_DIR,
) -> Optional[Path]:
    """Create and save a pie chart illustrating regional sales distribution.

    Uses a clean side legend with formatted revenue figures to prevent label
    overlap on slices.

    Args:
        region_data: DataFrame containing region names and revenue.
        output_dir: Directory where the PNG chart will be saved.

    Returns:
        Path to the saved PNG file, or ``None`` if no valid data is available.
    """
    if not isinstance(region_data, pd.DataFrame) or region_data.empty:
        logger.warning("Skipping region sales chart: input data is empty.")
        return None

    region_col = _find_column(region_data, ("region",))
    revenue_col = _find_column(region_data, ("revenue", "sales", "total_sales"))

    if region_col is None or revenue_col is None:
        logger.warning(
            "Skipping region sales chart: required columns not found in %s.",
            list(region_data.columns),
        )
        return None

    plot_df = region_data[[region_col, revenue_col]].dropna().copy()
    plot_df[revenue_col] = pd.to_numeric(plot_df[revenue_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[revenue_col])

    # Pie charts require strictly positive values
    plot_df = plot_df[plot_df[revenue_col] > 0].sort_values(revenue_col, ascending=False)

    if plot_df.empty:
        logger.warning("Skipping region sales chart: no positive revenue values available.")
        return None

    labels = [str(reg) for reg in plot_df[region_col]]
    values = plot_df[revenue_col].to_numpy(dtype=float)
    colors = [ACCENT_COLORS[i % len(ACCENT_COLORS)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    try:
        wedges, _, autotexts = ax.pie(
            values,
            colors=colors,
            autopct="%1.1f%%",
            startangle=140,
            pctdistance=0.72,
            wedgeprops={"edgecolor": "white", "linewidth": 1.8},
        )

        for autotext in autotexts:
            autotext.set_color("white")
            autotext.set_fontsize(10)
            autotext.set_fontweight("bold")

        legend_labels = [f"{reg} ({val:,.2f})" for reg, val in zip(labels, values)]
        ax.legend(
            wedges,
            legend_labels,
            title="Region (Revenue)",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=True,
            facecolor="white",
            edgecolor="#DDDDDD",
            fontsize=9.5,
            title_fontsize=10.5,
        )

        ax.set_title("Regional Sales Distribution", fontsize=14, fontweight="bold", pad=14)
        ax.axis("equal")

        fig.tight_layout()
        output_path = _prepare_output_path(output_dir, "region_sales_distribution.png")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Saved region sales chart to '%s'.", output_path.resolve())
        return output_path
    finally:
        plt.close(fig)


def generate_all_charts(
    analysis_results: Dict[str, Any],
    output_dir: Union[str, Path] = DEFAULT_CHARTS_DIR,
) -> List[Path]:
    """Generate all five sales charts from an analysis results dictionary.

    Args:
        analysis_results: Dictionary containing outputs from ``sales_analysis``.
        output_dir: Directory where PNG charts will be saved.

    Returns:
        List of Paths for all charts successfully created.
    """
    if not isinstance(analysis_results, dict):
        raise TypeError(
            f"Expected 'analysis_results' to be a dict, got {type(analysis_results).__name__}."
        )

    saved_paths: List[Path] = []
    chart_jobs = (
        (plot_monthly_sales, analysis_results.get("monthly_sales")),
        (plot_top_products, analysis_results.get("top_products")),
        (plot_city_sales, analysis_results.get("city_sales")),
        (plot_category_sales, analysis_results.get("category_sales")),
        (plot_region_sales, analysis_results.get("region_sales")),
    )

    for plot_fn, data in chart_jobs:
        if data is None:
            continue
        chart_path = plot_fn(data, output_dir=output_dir)
        if chart_path is not None:
            saved_paths.append(chart_path)

    logger.info("Generated %d chart(s) in '%s'.", len(saved_paths), Path(output_dir).resolve())
    return saved_paths
