"""Report generator module for Sales Data Analysis Using Python.

Formats calculated sales metrics, analytical tables, cleaning summaries,
and business insights into a clean, professional plain-text report saved
to ``outputs/reports/sales_analysis_report.txt``.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

DEFAULT_REPORT_PATH = Path("outputs") / "reports" / "sales_analysis_report.txt"
SECTION_WIDTH = 80


def _format_currency(value: Any) -> str:
    """Format a numeric monetary value with thousands separators and 2 decimals."""
    if value is None or pd.isna(value):
        return "Not available"
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return "Not available"


def _format_integer(value: Any) -> str:
    """Format a numeric count value with thousands separators."""
    if value is None or pd.isna(value):
        return "Not available"
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return "Not available"


def _format_percentage(value: Any) -> str:
    """Format a percentage value to 2 decimal places."""
    if value is None or pd.isna(value):
        return "Not available"
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return "Not available"


def _format_section_header(title: str) -> List[str]:
    """Build a consistent underlined section header."""
    return [
        "",
        title.upper(),
        "-" * SECTION_WIDTH,
    ]


def _format_dataframe_table(df: Optional[pd.DataFrame], max_rows: Optional[int] = None) -> List[str]:
    """Render a pandas DataFrame as a neatly aligned plain-text table."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return ["Data not available."]

    display_df = df.head(max_rows).copy() if max_rows is not None else df.copy()

    # Format numeric columns for readable alignment without mutating caller data
    for col in display_df.columns:
        col_lower = str(col).lower()
        if pd.api.types.is_numeric_dtype(display_df[col]):
            if any(token in col_lower for token in ("revenue", "sales", "profit", "value")):
                if "margin" in col_lower or "pct" in col_lower:
                    display_df[col] = display_df[col].apply(_format_percentage)
                else:
                    display_df[col] = display_df[col].apply(_format_currency)
            elif any(token in col_lower for token in ("quantity", "qty", "orders", "count")):
                display_df[col] = display_df[col].apply(_format_integer)

    return display_df.to_string(index=False).splitlines()


def _extract_monthly_components(
    monthly_sales_data: Optional[Union[pd.DataFrame, Dict[str, Any]]],
) -> tuple[pd.DataFrame, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Extract monthly DataFrame and highest/lowest month dicts safely."""
    if isinstance(monthly_sales_data, dict):
        monthly_df = monthly_sales_data.get("monthly_sales", pd.DataFrame())
        highest = monthly_sales_data.get("highest_revenue_month")
        lowest = monthly_sales_data.get("lowest_revenue_month")
        return (
            monthly_df if isinstance(monthly_df, pd.DataFrame) else pd.DataFrame(),
            highest if isinstance(highest, dict) else None,
            lowest if isinstance(lowest, dict) else None,
        )

    if isinstance(monthly_sales_data, pd.DataFrame):
        return monthly_sales_data, None, None

    return pd.DataFrame(), None, None


def _extract_product_components(
    product_analysis: Optional[Union[pd.DataFrame, Dict[str, Any]]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract top-by-revenue and top-by-quantity DataFrames safely."""
    if isinstance(product_analysis, dict):
        top_rev = product_analysis.get("top_by_revenue", pd.DataFrame())
        top_qty = product_analysis.get("top_by_quantity", pd.DataFrame())
        return (
            top_rev if isinstance(top_rev, pd.DataFrame) else pd.DataFrame(),
            top_qty if isinstance(top_qty, pd.DataFrame) else pd.DataFrame(),
        )

    if isinstance(product_analysis, pd.DataFrame):
        return product_analysis, pd.DataFrame()

    return pd.DataFrame(), pd.DataFrame()


def _build_conclusion(
    key_metrics: Dict[str, Any],
    highest_month: Optional[Dict[str, Any]],
    category_analysis: Optional[pd.DataFrame],
    region_analysis: Optional[pd.DataFrame],
    city_analysis: Optional[pd.DataFrame],
) -> List[str]:
    """Build a concise, strictly data-backed final conclusion."""
    sentences: List[str] = []

    total_revenue = key_metrics.get("total_revenue")
    total_profit = key_metrics.get("total_profit")
    total_orders = key_metrics.get("total_orders")

    if total_revenue is not None:
        overview = f"The analyzed dataset recorded total revenue of {_format_currency(total_revenue)}"
        if total_orders is not None:
            overview += f" across {_format_integer(total_orders)} unique orders"
        if total_profit is not None:
            overview += f", yielding total profit of {_format_currency(total_profit)}"
        overview += "."
        sentences.append(overview)

    if isinstance(highest_month, dict) and highest_month.get("year_month"):
        sentences.append(
            f"Sales peaked in {highest_month['year_month']} "
            f"({_format_currency(highest_month.get('revenue'))}), highlighting a key period "
            "for seasonal planning and inventory preparation."
        )

    if isinstance(category_analysis, pd.DataFrame) and not category_analysis.empty and "category" in category_analysis.columns:
        top_cat = category_analysis.iloc[0]
        if "revenue" in category_analysis.columns:
            sentences.append(
                f"'{top_cat['category']}' led category performance with "
                f"{_format_currency(top_cat['revenue'])} in revenue."
            )

    if isinstance(region_analysis, pd.DataFrame) and not region_analysis.empty and "region" in region_analysis.columns:
        top_reg = region_analysis.iloc[0]
        if "revenue" in region_analysis.columns:
            sentences.append(
                f"Geographically, the '{top_reg['region']}' region contributed the highest revenue "
                f"({_format_currency(top_reg['revenue'])})."
            )
    elif isinstance(city_analysis, pd.DataFrame) and not city_analysis.empty and "city" in city_analysis.columns:
        top_city = city_analysis.iloc[0]
        if "revenue" in city_analysis.columns:
            sentences.append(
                f"Geographically, {top_city['city']} led city-level revenue "
                f"({_format_currency(top_city['revenue'])})."
            )

    if not sentences:
        return [
            "Insufficient calculated metrics were available to draw quantitative conclusions. "
            "Verify that the input dataset contains valid sales columns and re-run the pipeline."
        ]

    sentences.append(
        "Focusing promotional budgets, inventory allocation, and margin reviews around these "
        "top-performing segments provides a clear, data-driven path for sustained growth."
    )
    return sentences


def generate_sales_report(
    key_metrics: Optional[Dict[str, Any]],
    monthly_sales_data: Optional[Union[pd.DataFrame, Dict[str, Any]]],
    product_analysis: Optional[Union[pd.DataFrame, Dict[str, Any]]],
    city_analysis: Optional[pd.DataFrame],
    category_analysis: Optional[pd.DataFrame],
    region_analysis: Optional[pd.DataFrame],
    business_insights: Optional[Sequence[str]],
    cleaning_summary: Optional[Dict[str, Any]],
    output_path: Union[str, Path] = DEFAULT_REPORT_PATH,
    dataset_info: Optional[Dict[str, Any]] = None,
) -> Path:
    """Generate a comprehensive plain-text sales analysis report and save it to disk.

    Automatically creates parent directories and gracefully handles any missing
    or unavailable metrics without fabricating results.

    Args:
        key_metrics: Dictionary from ``calculate_key_metrics()``.
        monthly_sales_data: Output from ``analyze_monthly_sales()`` (dict or DataFrame).
        product_analysis: Output from ``analyze_top_products()`` (dict or DataFrame).
        city_analysis: DataFrame from ``analyze_city_sales()``.
        category_analysis: DataFrame from ``analyze_category_sales()``.
        region_analysis: DataFrame from ``analyze_region_sales()``.
        business_insights: Sequence of insight strings from ``generate_business_insights()``.
        cleaning_summary: Dictionary from ``clean_dataset()``.
        output_path: Destination ``.txt`` file path. Defaults to
            ``outputs/reports/sales_analysis_report.txt``.
        dataset_info: Optional dictionary of additional dataset metadata
            (e.g., ``source``, ``date_range``).

    Returns:
        Resolved ``Path`` to the generated report file.

    Raises:
        ValueError: If ``output_path`` is empty.
        OSError: If writing the report to disk fails.
    """
    if not output_path or not str(output_path).strip():
        raise ValueError("output_path must be a non-empty file path.")

    metrics = key_metrics if isinstance(key_metrics, dict) else {}
    cleaning = cleaning_summary if isinstance(cleaning_summary, dict) else {}
    info = dataset_info if isinstance(dataset_info, dict) else {}
    insights = list(business_insights) if business_insights else []

    monthly_df, highest_month, lowest_month = _extract_monthly_components(monthly_sales_data)
    top_products_rev, top_products_qty = _extract_product_components(product_analysis)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: List[str] = []

    # 1. Project Title & 2. Report Generation Date
    lines.extend(
        [
            "=" * SECTION_WIDTH,
            "SALES DATA ANALYSIS USING PYTHON".center(SECTION_WIDTH),
            "EXECUTIVE SALES ANALYSIS REPORT".center(SECTION_WIDTH),
            "=" * SECTION_WIDTH,
            f"Report Generation Date : {generated_at}",
            f"Prepared For           : Codomax Digital Solutions (Week 2 AI & ML Internship)",
            "=" * SECTION_WIDTH,
        ]
    )

    # 3. Dataset Information
    lines.extend(_format_section_header("1. Dataset Information"))
    initial_shape = cleaning.get("initial_shape")
    final_shape = cleaning.get("final_shape")

    if info.get("source"):
        lines.append(f"Data Source            : {info['source']}")
    if isinstance(initial_shape, tuple) and len(initial_shape) == 2:
        lines.append(
            f"Raw Dataset Dimensions : {initial_shape[0]:,} rows x {initial_shape[1]} columns"
        )
    else:
        lines.append("Raw Dataset Dimensions : Not available")

    if isinstance(final_shape, tuple) and len(final_shape) == 2:
        lines.append(
            f"Cleaned Dimensions     : {final_shape[0]:,} rows x {final_shape[1]} columns"
        )
    else:
        lines.append("Cleaned Dimensions     : Not available")

    if info.get("date_range"):
        lines.append(f"Date Range             : {info['date_range']}")
    elif not monthly_df.empty and "year_month" in monthly_df.columns:
        lines.append(
            f"Reporting Period       : {monthly_df['year_month'].iloc[0]} to "
            f"{monthly_df['year_month'].iloc[-1]}"
        )

    # 4. Data Cleaning Summary
    lines.extend(_format_section_header("2. Data Cleaning Summary"))
    if cleaning:
        lines.append(
            f"Exact Duplicates Removed : {_format_integer(cleaning.get('duplicates_removed'))}"
        )
        lines.append(
            f"Total Rows Removed       : {_format_integer(cleaning.get('rows_removed_total'))}"
        )
        lines.append(
            f"Missing Values (Before)  : {_format_integer(cleaning.get('total_missing_before'))}"
        )
        lines.append(
            f"Missing Values (After)   : {_format_integer(cleaning.get('total_missing_after'))}"
        )

        date_cols = cleaning.get("date_columns_cleaned") or []
        num_cols = cleaning.get("numeric_columns_cleaned") or []
        lines.append(
            f"Date Columns Cleaned     : {', '.join(date_cols) if date_cols else 'None detected'}"
        )
        lines.append(
            f"Numeric Columns Cleaned  : {', '.join(num_cols) if num_cols else 'None detected'}"
        )

        decisions = cleaning.get("cleaning_decisions") or []
        if decisions:
            lines.append("")
            lines.append("Documented Cleaning Decisions:")
            for idx, decision in enumerate(decisions, start=1):
                lines.append(f"  {idx}. {decision}")
    else:
        lines.append("Data cleaning summary not available.")

    # 5-9. Key Performance Metrics
    lines.extend(_format_section_header("3. Key Performance Metrics"))
    lines.append(f"Total Revenue          : {_format_currency(metrics.get('total_revenue'))}")
    lines.append(f"Total Orders           : {_format_integer(metrics.get('total_orders'))}")
    lines.append(f"Total Quantity Sold    : {_format_integer(metrics.get('total_quantity'))}")
    lines.append(f"Average Order Value    : {_format_currency(metrics.get('average_order_value'))}")
    lines.append(f"Total Profit           : {_format_currency(metrics.get('total_profit'))}")

    # 10. Monthly Sales Summary
    lines.extend(_format_section_header("4. Monthly Sales Summary"))
    if highest_month:
        lines.append(
            f"Highest Revenue Month  : {highest_month.get('year_month', 'N/A')} "
            f"({_format_currency(highest_month.get('revenue'))})"
        )
    if lowest_month:
        lines.append(
            f"Lowest Revenue Month   : {lowest_month.get('year_month', 'N/A')} "
            f"({_format_currency(lowest_month.get('revenue'))})"
        )
    if highest_month or lowest_month:
        lines.append("")
    lines.extend(_format_dataframe_table(monthly_df))

    # 11. Top 10 Products
    lines.extend(_format_section_header("5. Top 10 Products"))
    lines.append("Top 10 Products by Revenue:")
    lines.extend(_format_dataframe_table(top_products_rev, max_rows=10))
    if not top_products_qty.empty:
        lines.append("")
        lines.append("Top 10 Products by Quantity Sold:")
        lines.extend(_format_dataframe_table(top_products_qty, max_rows=10))

    # 12. Top 10 Cities
    lines.extend(_format_section_header("6. Top 10 Cities by Revenue"))
    lines.extend(_format_dataframe_table(city_analysis, max_rows=10))

    # 13. Category Performance
    lines.extend(_format_section_header("7. Category Performance"))
    lines.extend(_format_dataframe_table(category_analysis))

    # 14. Region Performance
    lines.extend(_format_section_header("8. Region Performance"))
    lines.extend(_format_dataframe_table(region_analysis))

    # 15. Business Insights
    lines.extend(_format_section_header("9. Business Insights"))
    if insights:
        for idx, insight in enumerate(insights, start=1):
            lines.append(f"{idx}. {insight}")
    else:
        lines.append("No business insights available.")

    # 16. Final Conclusion
    lines.extend(_format_section_header("10. Final Conclusion"))
    conclusion_lines = _build_conclusion(
        key_metrics=metrics,
        highest_month=highest_month,
        category_analysis=category_analysis,
        region_analysis=region_analysis,
        city_analysis=city_analysis,
    )
    lines.extend(conclusion_lines)
    lines.extend(["", "=" * SECTION_WIDTH, "END OF REPORT".center(SECTION_WIDTH), "=" * SECTION_WIDTH])

    report_path = Path(output_path)
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Sales analysis report saved successfully to '%s'.", report_path.resolve())
        return report_path.resolve()
    except OSError as exc:
        logger.error("Failed to write sales report to '%s': %s", report_path.resolve(), exc)
        raise
