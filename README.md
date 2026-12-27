# Sales Data Analysis Using Python

A modular Python data analysis application built for the **Week 2 AI & ML Internship** at **Codomax Digital Solutions**. The project automates loading raw sales CSV datasets, cleaning and validating records, computing business KPIs and grouped analytics, generating five Matplotlib charts, and exporting a structured plain-text business report.

---

## 1. Project Overview

**Sales Data Analysis Using Python** is a command-line analytics pipeline designed with clean separation of concerns. Each stage of the workflow—data ingestion, cleaning, statistical analysis, visualization, and reporting—lives in its own dedicated module under `src/`, orchestrated by `main.py`. Raw datasets in `data/raw/` are never modified; all cleaned datasets, PNG charts, and text reports are written automatically to `outputs/`.

---

## 2. Project Objectives

- Build a clean, modular Python architecture without relying on web frameworks or external databases.
- Load single or multiple raw CSV sales datasets with encoding fallback and validation.
- Perform non-destructive, well-documented data cleaning using Pandas and NumPy.
- Calculate core business metrics and multi-dimensional sales breakdowns (monthly, product, city, category, and region).
- Produce publication-ready Matplotlib charts saved as high-resolution PNG files.
- Generate a readable, data-backed executive sales report in plain text.

---

## 3. Technologies Used

- **Python 3** — Core language, `pathlib`, `os`, `logging`, `datetime`
- **Pandas** — CSV ingestion, data cleaning, `groupby()` aggregations, tabular formatting
- **NumPy** — Safe numerical operations, division-by-zero guards, statistical calculations
- **Matplotlib** — Line, bar, horizontal bar, and pie visualizations exported as PNG

---

## 4. Features

- **Flexible CSV Loading**: Supports both a single CSV file and combining multiple CSV files from `data/raw/` with automatic `source_file` tracking and encoding fallbacks (`utf-8`, `utf-8-sig`, `cp1252`, `latin1`).
- **Automated Dataset Inspection**: Displays sample rows, dataset shape, column names, data types, missing value counts, duplicate counts, and descriptive statistics.
- **Non-Destructive Cleaning Pipeline**: Standardizes column names, removes exact duplicates, parses date and numeric fields safely, and preserves financial metrics without arbitrary imputation.
- **Modular Sales Analytics**: Computes KPIs, chronological monthly trends, top 10 products (by revenue and quantity), top 10 cities, category performance, regional revenue/profit, and automated business insights.
- **Five Professional Charts**: Saves crisp 300 DPI PNG visualizations with thousands separators, clean legends, and anti-overlap label formatting.
- **Structured Business Report**: Exports a formatted 16-part summary report to `outputs/reports/sales_analysis_report.txt`.

---

## 5. Dataset Information

Place one or more raw `.csv` sales files inside `data/raw/`. The pipeline automatically matches both standard Title Case headers (e.g., `Order Date`, `Product Name`) and normalized `snake_case` headers (e.g., `order_date`, `product_name`).

### Supported Columns

| Column | Purpose |
| :--- | :--- |
| `Order ID` | Unique order count and Average Order Value (AOV) |
| `Order Date` | Chronological monthly sales trend and peak/low month detection |
| `Ship Date` | Parsed and validated during date cleaning |
| `Product Name` | Top 10 products by revenue and quantity sold |
| `Category` | Category-level revenue and quantity comparison |
| `City` | Top 10 cities by revenue |
| `Region` | Regional revenue, profit, profit margin, and pie distribution |
| `Sales` | Total revenue and all revenue-based aggregations |
| `Profit` | Total profit and regional profitability |
| `Quantity` | Total units sold and product/category volume |
| `Discount` | Safely cleaned and validated as numeric |

> **Note:** Metrics and charts are computed strictly from columns present in the input dataset. If a column is unavailable, that metric or chart is skipped gracefully rather than fabricated.

---

## 6. Project Structure

```text
Sales-Data-Analysis/
│
├── data/
│   └── raw/                             # Place raw input CSV file(s) here
│
├── outputs/
│   ├── cleaned/                         # Cleaned CSV output
│   ├── charts/                          # Generated Matplotlib PNG charts
│   └── reports/                         # Generated plain-text business report
│
├── src/
│   ├── __init__.py                      # Package initializer
│   ├── data_loader.py                   # CSV loading, inspection, column normalization
│   ├── data_cleaning.py                 # Missing values, duplicates, date/numeric cleaning
│   ├── sales_analysis.py                # KPIs, grouped breakdowns, business insights
│   ├── visualization.py                 # Five Matplotlib chart generators
│   └── report_generator.py              # Structured plain-text report builder
│
├── main.py                              # End-to-end application entry point
├── requirements.txt                     # Python package dependencies
├── README.md                            # Project documentation
└── .gitignore                           # Git ignore rules
```

---

## 7. Installation Guide

### Prerequisites

- Python 3.9 or higher
- `pip` package manager

### Setup Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/RavinduWathsula/Sales-Data-Analysis.git
   cd Sales-Data-Analysis
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. Execution Instructions

1. Add one or more raw sales `.csv` files into `data/raw/`.
2. Run the application from the project root directory:
   ```bash
   python main.py
   ```
3. The application will automatically create all required output directories, display dataset inspection and cleaning summaries in the terminal, and save all outputs under `outputs/`.

---

## 9. Data Cleaning Process

Implemented in `src/data_cleaning.py` using Pandas and NumPy:

1. **Missing Value Audit (`identify_missing_values`)**: Computes missing counts and percentages per column before and after cleaning.
2. **Duplicate Removal (`remove_duplicates`)**: Detects and removes exact duplicate rows while recording the exact count removed.
3. **Date Standardization (`clean_date_columns`)**: Converts `Order Date` and `Ship Date` (when present) to `datetime`, coercing invalid values safely to `NaT`.
4. **Numeric Conversion (`clean_numeric_columns`)**: Cleans formatting characters (`$`, `,`, `%`) and converts `Sales`, `Profit`, `Quantity`, and `Discount` to numeric types, replacing infinite/unparseable values with `NaN`.
5. **Domain-Aware Missing Value Handling (`handle_missing_values`)**:
   - Drops only completely empty rows (`how="all"`).
   - Preserves missing values in `Sales`, `Profit`, `Quantity`, `Discount`, and date columns without arbitrary imputation.
   - Fills missing categorical/descriptive text fields (and postal code identifiers) with `"Unknown"` so valid sales records are retained during grouped analysis.
6. **Non-Destructive Export (`save_cleaned_data`)**: Writes the cleaned dataset to `outputs/cleaned/cleaned_sales_data.csv` without modifying raw source files.

---

## 10. Sales Analysis Methodology

Implemented in `src/sales_analysis.py` using Pandas `groupby()` and NumPy:

- **Key Metrics (`calculate_key_metrics`)**: Calculates Total Revenue, Total Orders (unique `Order ID`), Total Quantity, Average Order Value (with division-by-zero protection), and Total Profit when corresponding columns exist.
- **Monthly Sales Trend (`analyze_monthly_sales`)**: Extracts `year` and `month` from `Order Date`, aggregates revenue chronologically, and identifies the highest and lowest revenue months.
- **Top Products (`analyze_top_products`)**: Aggregates by `Product Name` to identify the top 10 products by revenue and top 10 by quantity sold.
- **City Performance (`analyze_city_sales`)**: Aggregates by `City` and returns the top 10 cities by revenue.
- **Category Performance (`analyze_category_sales`)**: Aggregates revenue and quantity by `Category`, sorted descending by revenue.
- **Regional Performance (`analyze_region_sales`)**: Aggregates revenue and profit by `Region`, computing safe profit margins with `np.where`.

---

## 11. Data Visualization

Implemented in `src/visualization.py` using Matplotlib. Running `python main.py` on a dataset generates the following five charts in `outputs/charts/` (displayed below via relative paths once generated):

### 1. Monthly Sales Trend (Line Chart)
![Monthly Sales Trend](outputs/charts/monthly_sales_trend.png)

### 2. Top 10 Products by Revenue (Horizontal Bar Chart)
![Top 10 Products by Revenue](outputs/charts/top_products_revenue.png)

### 3. Top 10 Cities by Revenue (Horizontal Bar Chart)
![Top 10 Cities by Revenue](outputs/charts/top_cities_revenue.png)

### 4. Category Revenue Comparison (Bar Chart)
![Category Revenue Comparison](outputs/charts/category_sales_revenue.png)

### 5. Regional Sales Distribution (Pie Chart)
![Regional Sales Distribution](outputs/charts/region_sales_distribution.png)

---

## 12. Generated Outputs

After executing `python main.py` with valid CSV data in `data/raw/`, the pipeline produces:

| Output Type | Path | Description |
| :--- | :--- | :--- |
| Cleaned Dataset | `outputs/cleaned/cleaned_sales_data.csv` | Deduplicated, standardized sales dataset |
| Monthly Chart | `outputs/charts/monthly_sales_trend.png` | Chronological monthly revenue trend |
| Product Chart | `outputs/charts/top_products_revenue.png` | Top 10 products by revenue |
| City Chart | `outputs/charts/top_cities_revenue.png` | Top 10 cities by revenue |
| Category Chart | `outputs/charts/category_sales_revenue.png` | Revenue comparison across categories |
| Region Chart | `outputs/charts/region_sales_distribution.png` | Regional sales share distribution |
| Text Report | `outputs/reports/sales_analysis_report.txt` | Full 16-section business analysis report |

---

## 13. Business Insights

Business insights are generated dynamically by `generate_business_insights()` strictly from calculated dataset results—no figures are hardcoded. Once you run `python main.py` on your dataset, the terminal summary and `outputs/reports/sales_analysis_report.txt` will report:

- Total revenue, order count, and average order value
- Total profit and overall profit margin (when `Profit` is present)
- Highest and lowest revenue months
- Highest revenue city
- Top revenue-generating product and highest-volume product
- Best-performing category and leading region

---

## 14. Testing

The following verification checks have been run on the codebase:

- **Syntax Verification**: Verified all modules (`main.py`, `src/__init__.py`, `src/data_loader.py`, `src/data_cleaning.py`, `src/sales_analysis.py`, `src/visualization.py`, `src/report_generator.py`) compile cleanly with:
  ```bash
  python -m py_compile main.py src/__init__.py src/data_loader.py src/data_cleaning.py src/sales_analysis.py src/visualization.py src/report_generator.py
  ```
- **Missing-Data Handling Check**: Executed `python main.py` with an empty `data/raw/` directory and confirmed that all imports succeed, directories are ensured, the welcome banner renders, and a clear error message is displayed without an unhandled traceback.
- **End-to-End Dataset Run**: Pending placement of a raw sales CSV dataset inside `data/raw/`. Once added, run `python main.py` and verify the generated files in `outputs/cleaned/`, `outputs/charts/`, and `outputs/reports/`.

---

## 15. Author Information

- **Author:** Ravindu Wathsula
- **Program:** AI & ML Internship — Week 2
- **Organization:** Codomax Digital Solutions
- **Repository:** [github.com/RavinduWathsula/Sales-Data-Analysis](https://github.com/RavinduWathsula/Sales-Data-Analysis)
