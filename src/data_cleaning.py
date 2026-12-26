"""Data cleaning module for Sales Data Analysis Using Python.

Provides modular, non-destructive cleaning functions using Pandas and NumPy
to inspect missing values, remove exact duplicates, standardize date and
numeric columns, handle missing values with documented domain-aware rules,
and export cleaned CSV outputs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

# Canonical target column keys matched case-insensitively against both
# original headers (e.g., "Order Date") and normalized headers (e.g., "order_date").
TARGET_DATE_KEYS: tuple[str, ...] = ("order_date", "ship_date")
TARGET_NUMERIC_KEYS: tuple[str, ...] = ("sales", "profit", "quantity", "discount")


def _canonical_key(column_name: str) -> str:
    """Normalize a column name to a canonical lowercase underscore key for matching."""
    return "_".join(str(column_name).strip().lower().replace("-", " ").split())


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Ensure the provided object is a pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")


def identify_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Identify missing values and calculate missing percentages per column.

    Displays a formatted summary table and returns the summary as a DataFrame.

    Args:
        df: Input pandas DataFrame.

    Returns:
        A DataFrame indexed by column name with columns:
        ``missing_count``, ``missing_percentage``, and ``dtype``.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    _validate_dataframe(df)

    total_rows = len(df)
    missing_counts = df.isna().sum()

    if total_rows > 0:
        missing_pct = np.round((missing_counts / total_rows) * 100, 2)
    else:
        missing_pct = pd.Series(np.zeros(len(df.columns)), index=df.columns)

    summary_df = pd.DataFrame(
        {
            "missing_count": missing_counts.astype(int),
            "missing_percentage": missing_pct,
            "dtype": df.dtypes.astype(str),
        }
    )

    columns_with_missing = summary_df[summary_df["missing_count"] > 0]

    print("=" * 65)
    print("MISSING VALUES SUMMARY")
    print("=" * 65)
    if columns_with_missing.empty:
        print("No missing values detected in the dataset.")
    else:
        print(columns_with_missing.sort_values("missing_count", ascending=False))
    print("=" * 65)

    logger.info(
        "Missing value check complete: %d column(s) contain missing values out of %d.",
        len(columns_with_missing),
        len(df.columns),
    )
    return summary_df


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Identify and remove exact duplicate records without mutating input data.

    Args:
        df: Input pandas DataFrame.

    Returns:
        A tuple of ``(cleaned_df, removed_count)`` where ``cleaned_df`` has
        exact duplicates removed and ``removed_count`` is the number of
        duplicate rows dropped.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    _validate_dataframe(df)

    duplicate_mask = df.duplicated(keep="first")
    removed_count = int(duplicate_mask.sum())

    cleaned_df = df.drop_duplicates(keep="first").reset_index(drop=True)

    logger.info(
        "Duplicate removal complete: %d exact duplicate record(s) removed (rows: %d -> %d).",
        removed_count,
        len(df),
        len(cleaned_df),
    )
    return cleaned_df, removed_count


def clean_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Detect and convert Order Date and Ship Date columns to datetime.

    Matches both original names (e.g., ``Order Date``, ``Ship Date``) and
    normalized names (e.g., ``order_date``, ``ship_date``). Invalid date
    strings are safely coerced to ``NaT`` rather than raising errors.

    Args:
        df: Input pandas DataFrame.

    Returns:
        A copy of the DataFrame with detected date columns parsed to datetime.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    _validate_dataframe(df)

    cleaned_df = df.copy()
    matched_cols: List[str] = [
        col for col in cleaned_df.columns if _canonical_key(col) in TARGET_DATE_KEYS
    ]

    if not matched_cols:
        logger.info("No Order Date or Ship Date columns found to convert.")
        return cleaned_df

    for col in matched_cols:
        before_na = int(cleaned_df[col].isna().sum())
        cleaned_df[col] = pd.to_datetime(cleaned_df[col], errors="coerce")
        after_na = int(cleaned_df[col].isna().sum())
        invalid_count = max(0, after_na - before_na)

        if invalid_count > 0:
            logger.warning(
                "Column '%s': %d invalid date value(s) coerced to NaT.",
                col,
                invalid_count,
            )
        else:
            logger.info("Column '%s' converted to datetime with no invalid values.", col)

    return cleaned_df


def clean_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Sales, Profit, Quantity, and Discount columns to numeric types.

    Safely cleans common formatting artifacts (whitespace, commas, currency
    symbols), coerces unparseable values to ``NaN``, and replaces infinite
    values with ``NaN``.

    Args:
        df: Input pandas DataFrame.

    Returns:
        A copy of the DataFrame with target numeric columns safely converted.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    _validate_dataframe(df)

    cleaned_df = df.copy()
    matched_cols: List[str] = [
        col for col in cleaned_df.columns if _canonical_key(col) in TARGET_NUMERIC_KEYS
    ]

    if not matched_cols:
        logger.info("No target numeric columns (Sales, Profit, Quantity, Discount) found.")
        return cleaned_df

    for col in matched_cols:
        series = cleaned_df[col]
        before_na = int(series.isna().sum())

        # Strip common formatting characters if values are stored as strings
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            series = (
                series.astype("string")
                .str.strip()
                .str.replace(r"[$,%\s]", "", regex=True)
            )

        numeric_series = pd.to_numeric(series, errors="coerce")
        numeric_series = numeric_series.replace([np.inf, -np.inf], np.nan)

        after_na = int(numeric_series.isna().sum())
        invalid_count = max(0, after_na - before_na)

        cleaned_df[col] = numeric_series

        if invalid_count > 0:
            logger.warning(
                "Column '%s': %d invalid numeric value(s) coerced to NaN.",
                col,
                invalid_count,
            )
        else:
            logger.info("Column '%s' converted to numeric cleanly.", col)

    return cleaned_df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values based on column meaning while preserving valid rows.

    Documented Cleaning Decisions:
    1. Completely empty rows (all columns missing) are dropped because they
       contain no analytical information.
    2. Financial and quantitative metrics (``Sales``, ``Profit``, ``Quantity``,
       ``Discount``) are NOT filled with arbitrary constants (such as 0 or mean)
       to avoid distorting revenue, margin, or volume calculations.
    3. Date columns (``Order Date``, ``Ship Date``, etc.) are left as ``NaT``
       when missing rather than fabricating timestamps.
    4. Categorical / descriptive text columns (e.g., ``Category``, ``Region``,
       ``Segment``, ``Customer Name``, ``Postal Code``) have missing entries
       filled with ``"Unknown"`` so valid sales records are preserved during
       grouping and aggregation.

    Args:
        df: Input pandas DataFrame.

    Returns:
        A copy of the DataFrame with domain-appropriate missing value handling.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    _validate_dataframe(df)

    cleaned_df = df.copy()

    # Decision 1: Drop only rows that are 100% empty.
    rows_before = len(cleaned_df)
    cleaned_df = cleaned_df.dropna(how="all").reset_index(drop=True)
    empty_rows_dropped = rows_before - len(cleaned_df)
    if empty_rows_dropped > 0:
        logger.info("Dropped %d completely empty row(s).", empty_rows_dropped)

    # Trim whitespace in string columns and convert blank strings to NaN first
    for col in cleaned_df.columns:
        if pd.api.types.is_object_dtype(cleaned_df[col]) or pd.api.types.is_string_dtype(
            cleaned_df[col]
        ):
            cleaned_df[col] = (
                cleaned_df[col]
                .astype("string")
                .str.strip()
                .replace("", pd.NA)
            )

    protected_keys = set(TARGET_NUMERIC_KEYS) | set(TARGET_DATE_KEYS)

    for col in cleaned_df.columns:
        missing_count = int(cleaned_df[col].isna().sum())
        if missing_count == 0:
            continue

        col_key = _canonical_key(col)

        # Decision 2 & 3: Preserve NaN/NaT for financial metrics and dates.
        if col_key in protected_keys or pd.api.types.is_datetime64_any_dtype(cleaned_df[col]):
            logger.info(
                "Preserved %d missing value(s) in '%s' (no arbitrary imputation).",
                missing_count,
                col,
            )
            continue

        # Preserve numeric columns not explicitly categorized as text identifiers
        if pd.api.types.is_numeric_dtype(cleaned_df[col]):
            if "postal" in col_key or "zip" in col_key:
                # Postal codes are identifiers, not continuous measurements
                cleaned_df[col] = cleaned_df[col].astype("string").fillna("Unknown")
                logger.info(
                    "Filled %d missing value(s) in identifier column '%s' with 'Unknown'.",
                    missing_count,
                    col,
                )
            else:
                logger.info(
                    "Preserved %d missing value(s) in numeric column '%s'.",
                    missing_count,
                    col,
                )
            continue

        # Decision 4: Fill missing categorical/text descriptors with 'Unknown'.
        cleaned_df[col] = cleaned_df[col].fillna("Unknown")
        logger.info(
            "Filled %d missing value(s) in categorical column '%s' with 'Unknown'.",
            missing_count,
            col,
        )

    return cleaned_df


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute the full data cleaning pipeline on a sales DataFrame.

    Runs missing-value inspection, duplicate removal, date parsing, numeric
    conversion, and domain-aware missing-value handling without modifying the
    original DataFrame.

    Args:
        df: Raw or loaded pandas DataFrame.

    Returns:
        A tuple of ``(cleaned_df, cleaning_summary)`` where ``cleaning_summary``
        records shapes, duplicates removed, columns cleaned, missing counts
        before/after, and documented cleaning decisions.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    _validate_dataframe(df)

    initial_shape = df.shape
    missing_before_df = identify_missing_values(df)

    working_df, duplicates_removed = remove_duplicates(df)
    working_df = clean_date_columns(working_df)
    working_df = clean_numeric_columns(working_df)
    working_df = handle_missing_values(working_df)

    missing_after_df = identify_missing_values(working_df)

    date_cols_detected = [
        col for col in working_df.columns if _canonical_key(col) in TARGET_DATE_KEYS
    ]
    numeric_cols_detected = [
        col for col in working_df.columns if _canonical_key(col) in TARGET_NUMERIC_KEYS
    ]

    cleaning_summary: Dict[str, Any] = {
        "initial_shape": initial_shape,
        "final_shape": working_df.shape,
        "rows_removed_total": int(initial_shape[0] - working_df.shape[0]),
        "duplicates_removed": duplicates_removed,
        "date_columns_cleaned": date_cols_detected,
        "numeric_columns_cleaned": numeric_cols_detected,
        "total_missing_before": int(missing_before_df["missing_count"].sum()),
        "total_missing_after": int(missing_after_df["missing_count"].sum()),
        "cleaning_decisions": [
            "Removed exact duplicate rows while keeping the first occurrence.",
            "Converted available Order Date and Ship Date columns to datetime; invalid dates coerced to NaT.",
            "Converted available Sales, Profit, Quantity, and Discount columns to numeric; invalid entries coerced to NaN.",
            "Dropped only completely empty rows to avoid losing valid records.",
            "Preserved missing values in Sales, Profit, Quantity, Discount, and date columns without arbitrary imputation.",
            "Filled missing categorical/text descriptor fields with 'Unknown' to retain valid records in grouped analysis.",
        ],
    }

    logger.info(
        "Dataset cleaning pipeline finished: %s -> %s (duplicates removed: %d).",
        initial_shape,
        working_df.shape,
        duplicates_removed,
    )
    return working_df, cleaning_summary


def save_cleaned_data(df: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """Save the cleaned DataFrame to a CSV file, creating parent folders if needed.

    Args:
        df: Cleaned pandas DataFrame to export.
        output_path: Destination CSV file path.

    Returns:
        Resolved ``Path`` of the saved CSV file.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If ``output_path`` is empty or does not have a ``.csv`` suffix.
        OSError: If writing the file fails.
    """
    _validate_dataframe(df)

    if not output_path or not str(output_path).strip():
        raise ValueError("Output path must be a non-empty file path.")

    path = Path(output_path)
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a '.csv' output path, got '{path.name}'.")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")
        logger.info("Cleaned dataset saved successfully to '%s' (shape=%s).", path.resolve(), df.shape)
        return path.resolve()
    except OSError as exc:
        logger.error("Failed to save cleaned dataset to '%s': %s", path.resolve(), exc)
        raise
