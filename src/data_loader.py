"""Data loader module for Sales Data Analysis Using Python.

Provides utilities to load single or multiple CSV files, inspect
DataFrames, and normalize column names without modifying raw source files.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import List, Union

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

FALLBACK_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin1")


def load_single_csv(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load a single CSV file into a pandas DataFrame.

    Checks whether the file exists, handles encoding fallback attempts,
    and provides clear error messages for common I/O and parsing issues.

    Args:
        file_path: Path to the CSV file to load.

    Returns:
        A pandas DataFrame containing the loaded CSV data.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is not a CSV file, is a directory, or is empty.
        UnicodeDecodeError: If the file cannot be decoded with supported encodings.
        ParserError: If pandas fails to parse the CSV structure.
    """
    path = Path(file_path)

    if not path.exists():
        message = f"CSV file not found: {path.resolve()}"
        logger.error(message)
        raise FileNotFoundError(message)

    if not path.is_file():
        message = f"Expected a file path, but got a directory: {path.resolve()}"
        logger.error(message)
        raise ValueError(message)

    if path.suffix.lower() != ".csv":
        message = f"Unsupported file type '{path.suffix}'. Expected a '.csv' file: {path.name}"
        logger.error(message)
        raise ValueError(message)

    if os.path.getsize(path) == 0:
        message = f"CSV file is empty (0 bytes): {path.resolve()}"
        logger.error(message)
        raise ValueError(message)

    last_decode_error: UnicodeDecodeError | None = None

    for encoding in FALLBACK_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=encoding)
            if df.empty:
                logger.warning("Loaded CSV file '%s' has 0 rows.", path.name)
            else:
                logger.info(
                    "Successfully loaded '%s' using encoding '%s' (shape=%s).",
                    path.name,
                    encoding,
                    df.shape,
                )
            return df
        except UnicodeDecodeError as exc:
            last_decode_error = exc
            logger.warning(
                "Encoding '%s' failed for '%s': %s. Trying next encoding...",
                encoding,
                path.name,
                exc,
            )
        except EmptyDataError as exc:
            message = f"No columns or data found in CSV file: {path.resolve()}"
            logger.error(message)
            raise ValueError(message) from exc
        except ParserError as exc:
            message = f"Failed to parse CSV file '{path.resolve()}': {exc}"
            logger.error(message)
            raise ParserError(message) from exc
        except PermissionError as exc:
            message = f"Permission denied while reading '{path.resolve()}': {exc}"
            logger.error(message)
            raise PermissionError(message) from exc
        except OSError as exc:
            message = f"OS error while reading '{path.resolve()}': {exc}"
            logger.error(message)
            raise OSError(message) from exc

    message = (
        f"Unable to decode '{path.resolve()}' with any of the attempted "
        f"encodings: {', '.join(FALLBACK_ENCODINGS)}."
    )
    logger.error(message)
    if last_decode_error is not None:
        raise UnicodeDecodeError(
            last_decode_error.encoding,
            last_decode_error.object,
            last_decode_error.start,
            last_decode_error.end,
            message,
        ) from last_decode_error
    raise ValueError(message)


def load_multiple_csv(folder_path: Union[str, Path]) -> pd.DataFrame:
    """Find, load, and combine all CSV files inside a folder.

    Adds a ``source_file`` column indicating the originating filename for each
    record when not already present, and combines all loaded DataFrames using
    ``pd.concat()``.

    Args:
        folder_path: Path to the directory containing CSV files.

    Returns:
        A single combined pandas DataFrame.

    Raises:
        FileNotFoundError: If the folder does not exist.
        NotADirectoryError: If the provided path is not a directory.
        ValueError: If the folder is empty or contains no valid CSV files.
    """
    folder = Path(folder_path)

    if not folder.exists():
        message = f"Folder not found: {folder.resolve()}"
        logger.error(message)
        raise FileNotFoundError(message)

    if not folder.is_dir():
        message = f"Path is not a directory: {folder.resolve()}"
        logger.error(message)
        raise NotADirectoryError(message)

    if not any(os.scandir(folder)):
        message = f"Folder is empty: {folder.resolve()}"
        logger.error(message)
        raise ValueError(message)

    csv_files = sorted(
        file for file in folder.iterdir() if file.is_file() and file.suffix.lower() == ".csv"
    )

    if not csv_files:
        message = f"No CSV files found in folder: {folder.resolve()}"
        logger.error(message)
        raise ValueError(message)

    dataframes: List[pd.DataFrame] = []
    failed_files: List[str] = []

    for csv_file in csv_files:
        try:
            df = load_single_csv(csv_file)
            df = df.copy()
            if "source_file" not in df.columns:
                df["source_file"] = csv_file.name
            dataframes.append(df)
        except Exception as exc:  # noqa: BLE001
            failed_files.append(csv_file.name)
            logger.error("Skipping '%s' due to error: %s", csv_file.name, exc)

    if not dataframes:
        message = (
            f"None of the CSV files in '{folder.resolve()}' could be loaded. "
            f"Failed files: {', '.join(failed_files)}"
        )
        logger.error(message)
        raise ValueError(message)

    combined_df = pd.concat(dataframes, ignore_index=True)
    logger.info(
        "Combined %d CSV file(s) from '%s' into a single DataFrame (shape=%s).",
        len(dataframes),
        folder.resolve(),
        combined_df.shape,
    )

    if failed_files:
        logger.warning("Skipped %d file(s): %s", len(failed_files), ", ".join(failed_files))

    return combined_df


def inspect_dataset(df: pd.DataFrame) -> None:
    """Display key structural and statistical diagnostics for a DataFrame.

    Displays:
    - First five rows
    - Dataset shape
    - Column names
    - Data types
    - Missing value counts
    - Duplicate record count
    - Statistical summary

    Args:
        df: pandas DataFrame to inspect.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    separator = "=" * 70
    duplicate_count = int(df.duplicated().sum())

    print(separator)
    print("DATASET INSPECTION REPORT")
    print(separator)

    print("\n1. First Five Rows:")
    print(df.head())

    print("\n2. Dataset Shape:")
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")

    print("\n3. Column Names:")
    print(list(df.columns))

    print("\n4. Data Types:")
    print(df.dtypes)

    print("\n5. Missing Value Counts:")
    print(df.isna().sum())

    print("\n6. Duplicate Record Count:")
    print(f"Duplicate rows: {duplicate_count:,}")

    print("\n7. Statistical Summary:")
    if df.empty:
        print("DataFrame is empty; statistical summary is unavailable.")
    else:
        print(df.describe(include="all"))

    print(separator)
    logger.info("Completed dataset inspection (shape=%s, duplicates=%d).", df.shape, duplicate_count)


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize DataFrame column names while preserving readability.

    Removes leading/trailing and extra internal spaces, converts names to
    lowercase snake_case, removes redundant underscores, and ensures all
    resulting column names remain unique. Does not modify the input DataFrame
    in place.

    Args:
        df: Input pandas DataFrame.

    Returns:
        A copy of the DataFrame with normalized column names.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    normalized_df = df.copy()
    new_columns: List[str] = []
    seen: dict[str, int] = {}

    for original_col in normalized_df.columns:
        col_text = str(original_col).strip()
        # Collapse whitespace and replace non-alphanumeric separators with underscores
        col_text = re.sub(r"\s+", "_", col_text)
        col_text = re.sub(r"[^0-9a-zA-Z_]+", "_", col_text)
        col_text = re.sub(r"_+", "_", col_text).strip("_").lower()

        if not col_text:
            col_text = "unnamed_column"

        if col_text in seen:
            seen[col_text] += 1
            col_text = f"{col_text}_{seen[col_text]}"
        else:
            seen[col_text] = 0

        new_columns.append(col_text)

    normalized_df.columns = new_columns
    logger.info("Normalized column names: %s", new_columns)
    return normalized_df
