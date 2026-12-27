"""Main entry point for Sales Data Analysis Using Python.

Coordinates the complete end-to-end pipeline: loading raw CSV data,
inspecting and cleaning the dataset, running sales analytics, generating
Matplotlib charts, and exporting a structured business report.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.data_cleaning import (
    clean_dataset,
    clean_date_columns,
    clean_numeric_columns,
    handle_missing_values,
    identify_missing_values,
    remove_duplicates,
    save_cleaned_data,
)
from src.data_loader import (
    inspect_dataset,
    load_multiple_csv,
    load_single_csv,
    normalize_column_names,
)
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
from src.visualization import (
    generate_all_charts,
    plot_category_sales,
    plot_city_sales,
    plot_monthly_sales,
    plot_region_sales,
    plot_top_products,
)

# Configure application-wide logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Project paths resolved relative to this file so `python main.py` works from any CWD
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
CLEANED_OUTPUT_DIR = BASE_DIR / "outputs" / "cleaned"
CHARTS_OUTPUT_DIR = BASE_DIR / "outputs" / "charts"
REPORTS_OUTPUT_DIR = BASE_DIR / "outputs" / "reports"

CLEANED_DATA_PATH = CLEANED_OUTPUT_DIR / "cleaned_sales_data.csv"
REPORT_OUTPUT_PATH = REPORTS_OUTPUT_DIR / "sales_analysis_report.txt"

BANNER_WIDTH = 74


def ensure_directories() -> None:
    """Create required data and output directories automatically if missing."""
    for directory in (
        RAW_DATA_DIR,
        CLEANED_OUTPUT_DIR,
        CHARTS_OUTPUT_DIR,
        REPORTS_OUTPUT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def display_welcome_screen() -> None:
    """Display a professional welcome banner in the terminal."""
    print("=" * BANNER_WIDTH)
    print("SALES DATA ANALYSIS USING PYTHON".center(BANNER_WIDTH))
    print("Codomax Digital Solutions | Week 2 AI & ML Internship".center(BANNER_WIDTH))
    print("=" * BANNER_WIDTH)
    print(f"Raw Data Folder : {RAW_DATA_DIR}")
    print(f"Cleaned Output  : {CLEANED_DATA_PATH}")
    print(f"Charts Folder   : {CHARTS_OUTPUT_DIR}")
    print(f"Report Output   : {REPORT_OUTPUT_PATH}")
    print("=" * BANNER_WIDTH)


def load_raw_sales_data(raw_dir: Path) -> Tuple[pd.DataFrame, str]:
    """Load one or multiple CSV files from the raw data directory.

    Args:
        raw_dir: Directory containing raw CSV sales files.

    Returns:
        Tuple of ``(raw_df, source_description)``.

    Raises:
        FileNotFoundError: If the raw directory does not exist or has no CSV files.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_dir}. "
            "Please create it and place at least one CSV file inside."
        )

    csv_files = sorted(
        file for file in raw_dir.iterdir() if file.is_file() and file.suffix.lower() == ".csv"
    )

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{raw_dir}'. "
            "Please place your sales CSV file(s) inside 'data/raw/' and run 'python main.py' again."
        )

    if len(csv_files) == 1:
        selected_file = csv_files[0]
        print(f"\n[Step 2] Loading single CSV file: {selected_file.name}")
        df = load_single_csv(selected_file)
        return df, selected_file.name

    print(f"\n[Step 2] Loading and combining {len(csv_files)} CSV files from {raw_dir.name}/...")
    df = load_multiple_csv(raw_dir)
    source_desc = f"{len(csv_files)} CSV files ({', '.join(f.name for f in csv_files)})"
    return df, source_desc


def display_cleaning_summary(cleaning_summary: Dict[str, Any]) -> None:
    """Print a readable summary of the data cleaning stage."""
    print("\n" + "=" * BANNER_WIDTH)
    print("DATA CLEANING SUMMARY")
    print("=" * BANNER_WIDTH)
    print(f"Initial Shape            : {cleaning_summary.get('initial_shape')}")
    print(f"Final Shape              : {cleaning_summary.get('final_shape')}")
    print(f"Exact Duplicates Removed : {cleaning_summary.get('duplicates_removed', 0):,}")
    print(f"Total Rows Removed       : {cleaning_summary.get('rows_removed_total', 0):,}")
    print(f"Missing Values (Before)  : {cleaning_summary.get('total_missing_before', 0):,}")
    print(f"Missing Values (After)   : {cleaning_summary.get('total_missing_after', 0):,}")

    date_cols = cleaning_summary.get("date_columns_cleaned") or []
    num_cols = cleaning_summary.get("numeric_columns_cleaned") or []
    print(f"Date Columns Cleaned     : {', '.join(date_cols) if date_cols else 'None'}")
    print(f"Numeric Columns Cleaned  : {', '.join(num_cols) if num_cols else 'None'}")
    print("=" * BANNER_WIDTH)


def run_analysis_suite(cleaned_df: pd.DataFrame) -> Dict[str, Any]:
    """Run all sales analysis functions and return structured results."""
    print("\n[Steps 7-13] Running sales analysis calculations...")

    key_metrics = calculate_key_metrics(cleaned_df)
    monthly_sales = analyze_monthly_sales(cleaned_df)
    top_products = analyze_top_products(cleaned_df)
    city_sales = analyze_city_sales(cleaned_df)
    category_sales = analyze_category_sales(cleaned_df)
    region_sales = analyze_region_sales(cleaned_df)

    results: Dict[str, Any] = {
        "key_metrics": key_metrics,
        "monthly_sales": monthly_sales,
        "top_products": top_products,
        "city_sales": city_sales,
        "category_sales": category_sales,
        "region_sales": region_sales,
    }
    results["business_insights"] = generate_business_insights(cleaned_df, results)
    return results


def create_all_visualizations(
    analysis_results: Dict[str, Any],
    charts_dir: Path,
) -> List[Path]:
    """Generate the five Matplotlib charts and return the list of saved paths."""
    print("\n[Step 14] Generating Matplotlib visualizations...")

    chart_paths: List[Path] = []
    chart_calls = (
        ("Monthly Sales Trend", plot_monthly_sales, analysis_results.get("monthly_sales")),
        ("Top 10 Products", plot_top_products, analysis_results.get("top_products")),
        ("Top 10 Cities", plot_city_sales, analysis_results.get("city_sales")),
        ("Category Sales", plot_category_sales, analysis_results.get("category_sales")),
        ("Regional Distribution", plot_region_sales, analysis_results.get("region_sales")),
    )

    for chart_label, plot_fn, data in chart_calls:
        saved: Optional[Path] = plot_fn(data, output_dir=charts_dir) if data is not None else None
        if saved is not None:
            chart_paths.append(saved)
            print(f"  - Saved {chart_label}: {saved.name}")
        else:
            print(f"  - Skipped {chart_label} (required data unavailable)")

    return chart_paths


def display_completion_summary(
    cleaned_path: Path,
    chart_paths: List[Path],
    report_path: Path,
    analysis_results: Dict[str, Any],
) -> None:
    """Display the final completion summary and top business insights."""
    metrics = analysis_results.get("key_metrics", {})
    insights = analysis_results.get("business_insights", [])

    print("\n" + "=" * BANNER_WIDTH)
    print("PIPELINE COMPLETED SUCCESSFULLY".center(BANNER_WIDTH))
    print("=" * BANNER_WIDTH)

    print("\nKey Metrics Highlights:")
    if "total_revenue" in metrics:
        print(f"  - Total Revenue       : {metrics['total_revenue']:,.2f}")
    if "total_orders" in metrics:
        print(f"  - Total Orders        : {metrics['total_orders']:,}")
    if "total_quantity" in metrics:
        print(f"  - Total Quantity      : {metrics['total_quantity']:,.0f}")
    if "average_order_value" in metrics:
        print(f"  - Average Order Value : {metrics['average_order_value']:,.2f}")
    if "total_profit" in metrics:
        print(f"  - Total Profit        : {metrics['total_profit']:,.2f}")
    if not metrics:
        print("  - No standard KPI metrics were available in the dataset.")

    if insights:
        print("\nBusiness Insights:")
        for idx, insight in enumerate(insights, start=1):
            print(f"  {idx}. {insight}")

    print("\nGenerated Artifacts:")
    print(f"  - Cleaned Dataset : {cleaned_path}")
    print(f"  - Charts Created  : {len(chart_paths)} file(s) in {CHARTS_OUTPUT_DIR}")
    for chart in chart_paths:
        print(f"      * {chart.name}")
    print(f"  - Business Report : {report_path}")
    print("=" * BANNER_WIDTH)


def run_pipeline() -> int:
    """Execute the full Sales Data Analysis pipeline.

    Returns:
        Exit status code (0 for success, 1 for handled errors).
    """
    try:
        # 1. Display welcome screen and ensure directories exist
        ensure_directories()
        display_welcome_screen()

        # 2. Load CSV data from data/raw/
        raw_df, source_desc = load_raw_sales_data(RAW_DATA_DIR)

        # 3. Inspect original dataset
        print("\n[Step 3] Inspecting original dataset...")
        inspect_dataset(raw_df)

        # Normalize column names and clean dataset (Steps 4-5)
        print("\n[Step 4] Normalizing column names and cleaning dataset...")
        normalized_df = normalize_column_names(raw_df)
        cleaned_df, cleaning_summary = clean_dataset(normalized_df)
        display_cleaning_summary(cleaning_summary)

        # 6. Save cleaned dataset
        print("\n[Step 6] Saving cleaned dataset...")
        saved_cleaned_path = save_cleaned_data(cleaned_df, CLEANED_DATA_PATH)
        print(f"Cleaned dataset saved to: {saved_cleaned_path}")

        # 7-13. Run full analysis suite and generate insights
        analysis_results = run_analysis_suite(cleaned_df)

        # 14. Generate five Matplotlib charts
        chart_paths = create_all_visualizations(analysis_results, CHARTS_OUTPUT_DIR)

        # 15. Generate business analysis report
        print("\n[Step 15] Generating business analysis report...")
        saved_report_path = generate_sales_report(
            key_metrics=analysis_results["key_metrics"],
            monthly_sales_data=analysis_results["monthly_sales"],
            product_analysis=analysis_results["top_products"],
            city_analysis=analysis_results["city_sales"],
            category_analysis=analysis_results["category_sales"],
            region_analysis=analysis_results["region_sales"],
            business_insights=analysis_results["business_insights"],
            cleaning_summary=cleaning_summary,
            output_path=REPORT_OUTPUT_PATH,
            dataset_info={"source": source_desc},
        )
        print(f"Report saved to: {saved_report_path}")

        # 16. Display completion summary
        display_completion_summary(
            cleaned_path=saved_cleaned_path,
            chart_paths=chart_paths,
            report_path=saved_report_path,
            analysis_results=analysis_results,
        )
        return 0

    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}")
        logger.error("Pipeline stopped due to missing file: %s", exc)
        return 1
    except ValueError as exc:
        print(f"\n[ERROR] Data validation error: {exc}")
        logger.error("Pipeline stopped due to value error: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"\n[ERROR] An unexpected error occurred: {exc}")
        logger.exception("Unhandled exception during pipeline execution.")
        return 1


def main() -> None:
    """CLI entry point."""
    sys.exit(run_pipeline())


if __name__ == "__main__":
    main()
