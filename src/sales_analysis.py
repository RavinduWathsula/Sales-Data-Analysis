"""Sales analysis module for Sales Data Analysis Using Python.

Computes key business metrics, monthly trends, product performance,
city/category/regional breakdowns, and data-backed business insights
using Pandas and NumPy.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _canonical_key(column_name: str) -> str:
    """Convert a column name into a canonical lowercase underscore key."""
    return "_".join(str(column_name).strip().lower().replace("-", " ").split())


def _find_column(df: pd.DataFrame, target_keys: tuple[str, ...]) -> Optional[str]:
    """Return the first column in ``df`` matching any canonical key in ``target_keys``."""
    canonical_map = {_canonical_key(col): col for col in df.columns}
    for key in target_keys:
        if key in canonical_map:
            return canonical_map[key]
    return None


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Ensure the provided input is a pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")


def _safe_divide(numerator: float, denominator: float) -> Optional[float]:
    """Safely divide two numbers using NumPy, returning None on zero or invalid divisor."""
    if denominator is None or np.isnan(denominator) or denominator == 0:
        return None
    result = float(np.divide(numerator, denominator))
    return None if np.isnan(result) or np.isinf(result) else result


def calculate_key_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate core sales KPIs when the required columns exist.

    Calculated metrics (included only when their source columns are present):
    - ``total_revenue`` (from Sales)
    - ``total_orders`` (unique count from Order ID)
    - ``total_quantity`` (from Quantity)
    - ``average_order_value`` (Total Revenue / Total Orders, guarding against zero)
    - ``total_profit`` (from Profit)

    Args:
        df: Cleaned sales pandas DataFrame.

    Returns:
        Dictionary of calculated KPI values. Empty if the DataFrame is empty
        or none of the required columns exist.
    """
    _validate_dataframe(df)

    if df.empty:
        logger.warning("Cannot calculate key metrics: DataFrame is empty.")
        return {}

    metrics: Dict[str, Any] = {}

    sales_col = _find_column(df, ("sales", "revenue", "total_sales"))
    order_id_col = _find_column(df, ("order_id",))
    quantity_col = _find_column(df, ("quantity", "qty"))
    profit_col = _find_column(df, ("profit", "net_profit"))

    if sales_col is not None:
        sales_values = pd.to_numeric(df[sales_col], errors="coerce").dropna().to_numpy(dtype=float)
        if sales_values.size > 0:
            metrics["total_revenue"] = float(np.sum(sales_values))

    if order_id_col is not None:
        unique_orders = int(df[order_id_col].dropna().nunique())
        metrics["total_orders"] = unique_orders

    if quantity_col is not None:
        qty_values = pd.to_numeric(df[quantity_col], errors="coerce").dropna().to_numpy(dtype=float)
        if qty_values.size > 0:
            metrics["total_quantity"] = float(np.sum(qty_values))

    if "total_revenue" in metrics and "total_orders" in metrics:
        aov = _safe_divide(metrics["total_revenue"], float(metrics["total_orders"]))
        if aov is not None:
            metrics["average_order_value"] = aov
        else:
            logger.warning("Average Order Value skipped because total_orders is 0.")

    if profit_col is not None:
        profit_values = pd.to_numeric(df[profit_col], errors="coerce").dropna().to_numpy(dtype=float)
        if profit_values.size > 0:
            metrics["total_profit"] = float(np.sum(profit_values))

    logger.info("Calculated key metrics: %s", list(metrics.keys()))
    return metrics


def analyze_monthly_sales(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze monthly revenue trends sorted chronologically.

    Extracts year and month from ``Order Date``, groups revenue by month,
    sorts chronologically, and identifies the highest and lowest revenue months.

    Args:
        df: Cleaned sales pandas DataFrame.

    Returns:
        Dictionary with keys:
        - ``monthly_sales``: DataFrame with ``year``, ``month``, ``year_month``, and ``revenue``.
        - ``highest_revenue_month``: Dict with highest month details, or ``None``.
        - ``lowest_revenue_month``: Dict with lowest month details, or ``None``.
    """
    _validate_dataframe(df)

    empty_result: Dict[str, Any] = {
        "monthly_sales": pd.DataFrame(columns=["year", "month", "year_month", "revenue"]),
        "highest_revenue_month": None,
        "lowest_revenue_month": None,
    }

    if df.empty:
        logger.warning("Cannot analyze monthly sales: DataFrame is empty.")
        return empty_result

    date_col = _find_column(df, ("order_date",))
    sales_col = _find_column(df, ("sales", "revenue", "total_sales"))

    if date_col is None or sales_col is None:
        logger.warning(
            "Skipping monthly sales analysis: required columns Order Date (%s) or Sales (%s) missing.",
            date_col,
            sales_col,
        )
        return empty_result

    working_df = df[[date_col, sales_col]].copy()
    working_df[date_col] = pd.to_datetime(working_df[date_col], errors="coerce")
    working_df[sales_col] = pd.to_numeric(working_df[sales_col], errors="coerce")
    working_df = working_df.dropna(subset=[date_col, sales_col])

    if working_df.empty:
        logger.warning("No valid Order Date and Sales pairs available for monthly analysis.")
        return empty_result

    working_df["year"] = working_df[date_col].dt.year
    working_df["month"] = working_df[date_col].dt.month
    working_df["year_month"] = working_df[date_col].dt.strftime("%Y-%m")

    monthly_df = (
        working_df.groupby(["year", "month", "year_month"], as_index=False)[sales_col]
        .sum()
        .rename(columns={sales_col: "revenue"})
        .sort_values(["year", "month"], ascending=[True, True])
        .reset_index(drop=True)
    )

    if monthly_df.empty:
        return empty_result

    highest_row = monthly_df.loc[monthly_df["revenue"].idxmax()]
    lowest_row = monthly_df.loc[monthly_df["revenue"].idxmin()]

    highest_month = {
        "year_month": str(highest_row["year_month"]),
        "year": int(highest_row["year"]),
        "month": int(highest_row["month"]),
        "revenue": float(highest_row["revenue"]),
    }
    lowest_month = {
        "year_month": str(lowest_row["year_month"]),
        "year": int(lowest_row["year"]),
        "month": int(lowest_row["month"]),
        "revenue": float(lowest_row["revenue"]),
    }

    logger.info(
        "Monthly sales analysis complete: %d month(s) analyzed (highest=%s, lowest=%s).",
        len(monthly_df),
        highest_month["year_month"],
        lowest_month["year_month"],
    )
    return {
        "monthly_sales": monthly_df,
        "highest_revenue_month": highest_month,
        "lowest_revenue_month": lowest_month,
    }


def analyze_top_products(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Identify the top 10 products by revenue and by quantity sold.

    Args:
        df: Cleaned sales pandas DataFrame.

    Returns:
        Dictionary with keys:
        - ``top_by_revenue``: DataFrame of top 10 products sorted by revenue.
        - ``top_by_quantity``: DataFrame of top 10 products sorted by quantity sold.
    """
    _validate_dataframe(df)

    empty_result = {
        "top_by_revenue": pd.DataFrame(),
        "top_by_quantity": pd.DataFrame(),
    }

    if df.empty:
        logger.warning("Cannot analyze top products: DataFrame is empty.")
        return empty_result

    product_col = _find_column(df, ("product_name", "product"))
    sales_col = _find_column(df, ("sales", "revenue", "total_sales"))
    quantity_col = _find_column(df, ("quantity", "qty"))

    if product_col is None or (sales_col is None and quantity_col is None):
        logger.warning(
            "Skipping top product analysis: Product Name or metric columns missing."
        )
        return empty_result

    cols_to_use = [product_col]
    if sales_col is not None:
        cols_to_use.append(sales_col)
    if quantity_col is not None:
        cols_to_use.append(quantity_col)

    working_df = df[cols_to_use].copy()
    working_df = working_df.dropna(subset=[product_col])

    agg_spec: Dict[str, tuple[str, str]] = {}
    if sales_col is not None:
        working_df[sales_col] = pd.to_numeric(working_df[sales_col], errors="coerce")
        agg_spec["revenue"] = (sales_col, "sum")
    if quantity_col is not None:
        working_df[quantity_col] = pd.to_numeric(working_df[quantity_col], errors="coerce")
        agg_spec["quantity_sold"] = (quantity_col, "sum")

    if working_df.empty:
        return empty_result

    grouped = (
        working_df.groupby(product_col, as_index=False)
        .agg(**agg_spec)
        .rename(columns={product_col: "product_name"})
    )

    top_by_revenue = (
        grouped.sort_values("revenue", ascending=False).head(10).reset_index(drop=True)
        if "revenue" in grouped.columns
        else pd.DataFrame()
    )
    top_by_quantity = (
        grouped.sort_values("quantity_sold", ascending=False).head(10).reset_index(drop=True)
        if "quantity_sold" in grouped.columns
        else pd.DataFrame()
    )

    logger.info(
        "Top products analysis complete (by_revenue=%d, by_quantity=%d).",
        len(top_by_revenue),
        len(top_by_quantity),
    )
    return {
        "top_by_revenue": top_by_revenue,
        "top_by_quantity": top_by_quantity,
    }


def analyze_city_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate revenue by city and return the top 10 cities.

    Args:
        df: Cleaned sales pandas DataFrame.

    Returns:
        DataFrame with columns ``city`` and ``revenue`` for the top 10 cities.
    """
    _validate_dataframe(df)

    if df.empty:
        logger.warning("Cannot analyze city sales: DataFrame is empty.")
        return pd.DataFrame(columns=["city", "revenue"])

    city_col = _find_column(df, ("city",))
    sales_col = _find_column(df, ("sales", "revenue", "total_sales"))

    if city_col is None or sales_col is None:
        logger.warning("Skipping city sales analysis: City or Sales column missing.")
        return pd.DataFrame(columns=["city", "revenue"])

    working_df = df[[city_col, sales_col]].copy()
    working_df[sales_col] = pd.to_numeric(working_df[sales_col], errors="coerce")
    working_df = working_df.dropna(subset=[city_col, sales_col])

    if working_df.empty:
        return pd.DataFrame(columns=["city", "revenue"])

    top_cities = (
        working_df.groupby(city_col, as_index=False)[sales_col]
        .sum()
        .rename(columns={city_col: "city", sales_col: "revenue"})
        .sort_values("revenue", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    logger.info("City sales analysis complete: returned top %d city/cities.", len(top_cities))
    return top_cities


def analyze_category_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate revenue and quantity sold by product category, sorted by revenue.

    Args:
        df: Cleaned sales pandas DataFrame.

    Returns:
        DataFrame grouped by ``category`` with ``revenue`` and/or ``quantity_sold``
        sorted descending by revenue (or quantity if revenue is unavailable).
    """
    _validate_dataframe(df)

    if df.empty:
        logger.warning("Cannot analyze category sales: DataFrame is empty.")
        return pd.DataFrame(columns=["category", "revenue", "quantity_sold"])

    category_col = _find_column(df, ("category", "product_category"))
    sales_col = _find_column(df, ("sales", "revenue", "total_sales"))
    quantity_col = _find_column(df, ("quantity", "qty"))

    if category_col is None or (sales_col is None and quantity_col is None):
        logger.warning("Skipping category sales analysis: Category or metric columns missing.")
        return pd.DataFrame(columns=["category", "revenue", "quantity_sold"])

    cols_to_use = [category_col]
    agg_spec: Dict[str, tuple[str, str]] = {}

    working_df = df[[c for c in (category_col, sales_col, quantity_col) if c is not None]].copy()
    working_df = working_df.dropna(subset=[category_col])

    if sales_col is not None:
        working_df[sales_col] = pd.to_numeric(working_df[sales_col], errors="coerce")
        agg_spec["revenue"] = (sales_col, "sum")
    if quantity_col is not None:
        working_df[quantity_col] = pd.to_numeric(working_df[quantity_col], errors="coerce")
        agg_spec["quantity_sold"] = (quantity_col, "sum")

    if working_df.empty:
        return pd.DataFrame(columns=["category", "revenue", "quantity_sold"])

    category_df = (
        working_df.groupby(category_col, as_index=False)
        .agg(**agg_spec)
        .rename(columns={category_col: "category"})
    )

    sort_col = "revenue" if "revenue" in category_df.columns else "quantity_sold"
    category_df = category_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    logger.info("Category sales analysis complete: %d category/categories analyzed.", len(category_df))
    return category_df


def analyze_region_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate regional revenue and profit (plus profit margin when both exist).

    Args:
        df: Cleaned sales pandas DataFrame.

    Returns:
        DataFrame grouped by ``region`` with ``revenue``, ``profit``, and
        ``profit_margin_pct`` (when both revenue and profit are available).
    """
    _validate_dataframe(df)

    if df.empty:
        logger.warning("Cannot analyze region sales: DataFrame is empty.")
        return pd.DataFrame(columns=["region", "revenue", "profit"])

    region_col = _find_column(df, ("region",))
    sales_col = _find_column(df, ("sales", "revenue", "total_sales"))
    profit_col = _find_column(df, ("profit", "net_profit"))

    if region_col is None or (sales_col is None and profit_col is None):
        logger.warning("Skipping region sales analysis: Region or metric columns missing.")
        return pd.DataFrame(columns=["region", "revenue", "profit"])

    working_df = df[[c for c in (region_col, sales_col, profit_col) if c is not None]].copy()
    working_df = working_df.dropna(subset=[region_col])

    agg_spec: Dict[str, tuple[str, str]] = {}
    if sales_col is not None:
        working_df[sales_col] = pd.to_numeric(working_df[sales_col], errors="coerce")
        agg_spec["revenue"] = (sales_col, "sum")
    if profit_col is not None:
        working_df[profit_col] = pd.to_numeric(working_df[profit_col], errors="coerce")
        agg_spec["profit"] = (profit_col, "sum")

    if working_df.empty:
        return pd.DataFrame(columns=["region", "revenue", "profit"])

    region_df = (
        working_df.groupby(region_col, as_index=False)
        .agg(**agg_spec)
        .rename(columns={region_col: "region"})
    )

    if "revenue" in region_df.columns and "profit" in region_df.columns:
        # Guard against division by zero with np.where
        region_df["profit_margin_pct"] = np.where(
            region_df["revenue"] != 0,
            np.round((region_df["profit"] / region_df["revenue"]) * 100, 2),
            np.nan,
        )

    sort_col = "revenue" if "revenue" in region_df.columns else "profit"
    region_df = region_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    logger.info("Region sales analysis complete: %d region(s) analyzed.", len(region_df))
    return region_df


def generate_business_insights(
    df: pd.DataFrame,
    results: Dict[str, Any],
) -> List[str]:
    """Generate concise, data-backed business insights from analysis results.

    Never invents metrics: only produces statements supported by actual
    calculated results in ``results``.

    Expected optional keys in ``results``:
    - ``key_metrics`` (from ``calculate_key_metrics``)
    - ``monthly_sales`` (from ``analyze_monthly_sales``)
    - ``top_products`` (from ``analyze_top_products``)
    - ``city_sales`` (from ``analyze_city_sales``)
    - ``category_sales`` (from ``analyze_category_sales``)
    - ``region_sales`` (from ``analyze_region_sales``)

    Args:
        df: Cleaned sales pandas DataFrame.
        results: Dictionary of structured outputs from the analysis functions.

    Returns:
        List of human-readable business insight strings.
    """
    _validate_dataframe(df)

    if not isinstance(results, dict):
        raise TypeError(f"Expected 'results' to be a dict, got {type(results).__name__}.")

    if df.empty:
        return ["No business insights could be generated because the dataset is empty."]

    insights: List[str] = []

    # 1. Total Revenue & Profit Information
    key_metrics = results.get("key_metrics", {})
    if isinstance(key_metrics, dict):
        total_revenue = key_metrics.get("total_revenue")
        total_profit = key_metrics.get("total_profit")
        total_orders = key_metrics.get("total_orders")
        aov = key_metrics.get("average_order_value")

        if total_revenue is not None:
            revenue_msg = f"Total revenue reached {total_revenue:,.2f}"
            if total_orders is not None and aov is not None:
                revenue_msg += (
                    f" across {total_orders:,} unique orders "
                    f"(average order value: {aov:,.2f})."
                )
            else:
                revenue_msg += "."
            insights.append(revenue_msg)

        if total_profit is not None:
            if total_revenue is not None:
                margin = _safe_divide(total_profit * 100.0, total_revenue)
                if margin is not None:
                    insights.append(
                        f"Total profit was {total_profit:,.2f}, representing an overall "
                        f"profit margin of {margin:.2f}%."
                    )
                else:
                    insights.append(f"Total profit was {total_profit:,.2f}.")
            else:
                insights.append(f"Total profit was {total_profit:,.2f}.")

    # 2. Highest Revenue Month
    monthly_info = results.get("monthly_sales", {})
    if isinstance(monthly_info, dict):
        highest_month = monthly_info.get("highest_revenue_month")
        lowest_month = monthly_info.get("lowest_revenue_month")
        if isinstance(highest_month, dict):
            msg = (
                f"The highest revenue month was {highest_month['year_month']} "
                f"with {highest_month['revenue']:,.2f} in sales"
            )
            if isinstance(lowest_month, dict) and lowest_month["year_month"] != highest_month["year_month"]:
                msg += (
                    f", while the lowest was {lowest_month['year_month']} "
                    f"({lowest_month['revenue']:,.2f})."
                )
            else:
                msg += "."
            insights.append(msg)

    # 3. Highest Revenue City
    city_df = results.get("city_sales")
    if isinstance(city_df, pd.DataFrame) and not city_df.empty and {"city", "revenue"}.issubset(city_df.columns):
        top_city = city_df.iloc[0]
        insights.append(
            f"The highest revenue city was {top_city['city']} "
            f"generating {float(top_city['revenue']):,.2f}."
        )

    # 4. Best-Selling Product
    top_products = results.get("top_products", {})
    if isinstance(top_products, dict):
        top_rev_df = top_products.get("top_by_revenue")
        top_qty_df = top_products.get("top_by_quantity")

        if isinstance(top_rev_df, pd.DataFrame) and not top_rev_df.empty and {"product_name", "revenue"}.issubset(top_rev_df.columns):
            best_rev_prod = top_rev_df.iloc[0]
            insights.append(
                f"The top revenue-generating product was '{best_rev_prod['product_name']}' "
                f"with {float(best_rev_prod['revenue']):,.2f} in sales."
            )

        if isinstance(top_qty_df, pd.DataFrame) and not top_qty_df.empty and {"product_name", "quantity_sold"}.issubset(top_qty_df.columns):
            best_qty_prod = top_qty_df.iloc[0]
            insights.append(
                f"The best-selling product by volume was '{best_qty_prod['product_name']}' "
                f"with {float(best_qty_prod['quantity_sold']):,.0f} units sold."
            )

    # 5. Best-Performing Category
    category_df = results.get("category_sales")
    if isinstance(category_df, pd.DataFrame) and not category_df.empty and "category" in category_df.columns:
        top_cat = category_df.iloc[0]
        if "revenue" in category_df.columns and "quantity_sold" in category_df.columns:
            insights.append(
                f"The best-performing category was '{top_cat['category']}' "
                f"with {float(top_cat['revenue']):,.2f} in revenue "
                f"and {float(top_cat['quantity_sold']):,.0f} units sold."
            )
        elif "revenue" in category_df.columns:
            insights.append(
                f"The best-performing category was '{top_cat['category']}' "
                f"with {float(top_cat['revenue']):,.2f} in revenue."
            )

    # 6. Regional Profit & Revenue Highlight (if available)
    region_df = results.get("region_sales")
    if isinstance(region_df, pd.DataFrame) and not region_df.empty and "region" in region_df.columns:
        top_region = region_df.iloc[0]
        if "revenue" in region_df.columns and "profit" in region_df.columns:
            insights.append(
                f"The leading region was '{top_region['region']}' with "
                f"{float(top_region['revenue']):,.2f} in revenue and "
                f"{float(top_region['profit']):,.2f} in profit."
            )
        elif "revenue" in region_df.columns:
            insights.append(
                f"The leading region was '{top_region['region']}' with "
                f"{float(top_region['revenue']):,.2f} in revenue."
            )

    if not insights:
        insights.append("No business insights could be derived from the available analysis results.")

    logger.info("Generated %d business insight(s).", len(insights))
    return insights
