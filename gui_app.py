"""Desktop GUI for Sales Data Analysis Using Python.

Built with Python's standard Tkinter library (no web frontend).
Reuses the modular pipeline from `src/` to load CSV data, clean it,
compute KPIs and insights, generate five Matplotlib charts, and view
the generated charts and business report directly inside a desktop window.
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any, Dict, List, Optional

from PIL import Image, ImageTk

from src.data_cleaning import clean_dataset, save_cleaned_data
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
from src.visualization import (
    plot_category_sales,
    plot_city_sales,
    plot_monthly_sales,
    plot_region_sales,
    plot_top_products,
)

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUTS_DIR = BASE_DIR / "outputs"
CLEANED_DATA_PATH = OUTPUTS_DIR / "cleaned" / "cleaned_sales_data.csv"
CHARTS_OUTPUT_DIR = OUTPUTS_DIR / "charts"
REPORT_OUTPUT_PATH = OUTPUTS_DIR / "reports" / "sales_analysis_report.txt"

# Color theme
BG_COLOR = "#F4F6F9"
CARD_BG = "#FFFFFF"
HEADER_BG = "#1F4E79"
ACCENT_BG = "#2E86AB"
TEXT_PRIMARY = "#1E293B"
TEXT_MUTED = "#64748B"


class SalesAnalysisGUI(tk.Tk):
    """Main Tkinter desktop application window for Sales Data Analysis."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Sales Data Analysis Using Python — Desktop UI")
        self.geometry("1120x760")
        self.minsize(940, 640)
        self.configure(bg=BG_COLOR)

        self.selected_source: Path = RAW_DATA_DIR
        self.chart_map: Dict[str, Path] = {}
        self._current_photo: Optional[ImageTk.PhotoImage] = None
        self._is_running: bool = False

        self._configure_styles()
        self._build_layout()
        self._load_existing_outputs_if_present()

    def _configure_styles(self) -> None:
        """Configure ttk widget styles for a clean desktop appearance."""
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=BG_COLOR)
        style.configure("Card.TFrame", background=CARD_BG, relief="solid", borderwidth=1)
        style.configure(
            "Primary.TButton",
            background=HEADER_BG,
            foreground="white",
            font=("Segoe UI", 10, "bold"),
            padding=(14, 7),
        )
        style.map("Primary.TButton", background=[("active", ACCENT_BG), ("disabled", "#94A3B8")])
        style.configure("Secondary.TButton", font=("Segoe UI", 9), padding=(10, 6))
        style.configure("TNotebook", background=BG_COLOR, borderwidth=0)
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(14, 7))

    def _build_layout(self) -> None:
        """Construct the header, controls, KPI cards, and tabbed content area."""
        # Header Banner
        header = tk.Frame(self, bg=HEADER_BG, height=72)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(
            header,
            text="Sales Data Analysis Using Python",
            bg=HEADER_BG,
            fg="white",
            font=("Segoe UI", 17, "bold"),
        ).pack(anchor="w", padx=20, pady=(12, 0))

        tk.Label(
            header,
            text="Codomax Digital Solutions  |  Week 2 AI & ML Internship",
            bg=HEADER_BG,
            fg="#CBD5E1",
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=20, pady=(2, 8))

        # Control Bar
        controls = tk.Frame(self, bg=CARD_BG, bd=1, relief="solid")
        controls.pack(fill=tk.X, padx=16, pady=(12, 8))

        tk.Label(
            controls,
            text="Data Source:",
            bg=CARD_BG,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=(12, 6), pady=10)

        self.source_var = tk.StringVar(value=str(self.selected_source))
        source_entry = tk.Entry(
            controls,
            textvariable=self.source_var,
            state="readonly",
            font=("Segoe UI", 9),
            readonlybackground="#F8FAFC",
            fg=TEXT_PRIMARY,
            relief="flat",
        )
        source_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4, pady=10)

        ttk.Button(
            controls,
            text="Browse CSV...",
            style="Secondary.TButton",
            command=self._browse_csv,
        ).pack(side=tk.LEFT, padx=4, pady=8)

        ttk.Button(
            controls,
            text="Use data/raw/",
            style="Secondary.TButton",
            command=self._reset_to_raw_folder,
        ).pack(side=tk.LEFT, padx=4, pady=8)

        self.run_button = ttk.Button(
            controls,
            text="Run Analysis",
            style="Primary.TButton",
            command=self._start_analysis_thread,
        )
        self.run_button.pack(side=tk.LEFT, padx=(8, 4), pady=8)

        ttk.Button(
            controls,
            text="Open Outputs",
            style="Secondary.TButton",
            command=self._open_outputs_folder,
        ).pack(side=tk.LEFT, padx=(4, 12), pady=8)

        # KPI Cards Row
        kpi_frame = tk.Frame(self, bg=BG_COLOR)
        kpi_frame.pack(fill=tk.X, padx=16, pady=(4, 8))

        self.kpi_vars: Dict[str, tk.StringVar] = {}
        kpi_specs = [
            ("total_revenue", "Total Revenue"),
            ("total_orders", "Total Orders"),
            ("total_quantity", "Total Quantity"),
            ("average_order_value", "Avg. Order Value"),
            ("total_profit", "Total Profit"),
        ]
        for idx, (key, label) in enumerate(kpi_specs):
            card = tk.Frame(kpi_frame, bg=CARD_BG, bd=1, relief="solid", padx=12, pady=10)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            kpi_frame.columnconfigure(idx, weight=1)

            tk.Label(
                card,
                text=label,
                bg=CARD_BG,
                fg=TEXT_MUTED,
                font=("Segoe UI", 9, "bold"),
            ).pack(anchor="w")

            val_var = tk.StringVar(value="—")
            self.kpi_vars[key] = val_var
            tk.Label(
                card,
                textvariable=val_var,
                bg=CARD_BG,
                fg=HEADER_BG,
                font=("Segoe UI", 15, "bold"),
            ).pack(anchor="w", pady=(4, 0))

        # Tabbed Main Content
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=16, pady=(4, 8))

        # Tab 1: Overview & Insights
        overview_tab = tk.Frame(self.notebook, bg=CARD_BG)
        self.notebook.add(overview_tab, text="  Overview & Insights  ")
        self.overview_text = scrolledtext.ScrolledText(
            overview_tab,
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg=CARD_BG,
            fg=TEXT_PRIMARY,
            relief="flat",
            padx=14,
            pady=12,
        )
        self.overview_text.pack(fill=tk.BOTH, expand=True)
        self.overview_text.configure(state=tk.DISABLED)

        # Tab 2: Charts Viewer
        charts_tab = tk.Frame(self.notebook, bg=CARD_BG)
        self.notebook.add(charts_tab, text="  Charts Viewer  ")

        chart_bar = tk.Frame(charts_tab, bg="#F8FAFC", pady=8, padx=12)
        chart_bar.pack(fill=tk.X)

        tk.Label(
            chart_bar,
            text="Select Chart:",
            bg="#F8FAFC",
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.chart_selector = ttk.Combobox(chart_bar, state="readonly", width=36, font=("Segoe UI", 10))
        self.chart_selector.pack(side=tk.LEFT)
        self.chart_selector.bind("<<ComboboxSelected>>", lambda _e: self._display_selected_chart())

        self.chart_display_label = tk.Label(
            charts_tab,
            text="Run analysis to generate and preview charts.",
            bg=CARD_BG,
            fg=TEXT_MUTED,
            font=("Segoe UI", 11),
        )
        self.chart_display_label.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        self.chart_display_label.bind("<Configure>", lambda _e: self._display_selected_chart())

        # Tab 3: Full Report
        report_tab = tk.Frame(self.notebook, bg=CARD_BG)
        self.notebook.add(report_tab, text="  Full Report  ")
        self.report_text = scrolledtext.ScrolledText(
            report_tab,
            wrap=tk.NONE,
            font=("Consolas", 9.5),
            bg=CARD_BG,
            fg=TEXT_PRIMARY,
            relief="flat",
            padx=14,
            pady=12,
        )
        self.report_text.pack(fill=tk.BOTH, expand=True)
        self.report_text.configure(state=tk.DISABLED)

        # Bottom Status Bar
        status_bar = tk.Frame(self, bg="#E2E8F0", height=30)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

        self.status_var = tk.StringVar(value="Ready. Click 'Run Analysis' to process your dataset.")
        tk.Label(
            status_bar,
            textvariable=self.status_var,
            bg="#E2E8F0",
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=14, pady=4)

        self.progress = ttk.Progressbar(status_bar, mode="indeterminate", length=180)
        self.progress.pack(side=tk.RIGHT, padx=14, pady=4)

    def _browse_csv(self) -> None:
        """Open a file dialog to choose a specific CSV file."""
        initial_dir = str(RAW_DATA_DIR if RAW_DATA_DIR.exists() else BASE_DIR)
        file_path = filedialog.askopenfilename(
            title="Select Sales CSV Dataset",
            initialdir=initial_dir,
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if file_path:
            self.selected_source = Path(file_path)
            self.source_var.set(str(self.selected_source))
            self.status_var.set(f"Selected file: {self.selected_source.name}")

    def _reset_to_raw_folder(self) -> None:
        """Reset data source to the default data/raw/ folder."""
        self.selected_source = RAW_DATA_DIR
        self.source_var.set(str(self.selected_source))
        self.status_var.set("Using default data/raw/ folder.")

    def _open_outputs_folder(self) -> None:
        """Open the outputs directory in the OS file explorer."""
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(OUTPUTS_DIR))
        except AttributeError:
            messagebox.showinfo("Outputs Folder", f"Outputs are saved in:\n{OUTPUTS_DIR}")
        except OSError as exc:
            messagebox.showerror("Error", f"Could not open folder:\n{exc}")

    def _set_text_widget(self, widget: scrolledtext.ScrolledText, content: str) -> None:
        """Replace content inside a read-only ScrolledText widget."""
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, content)
        widget.configure(state=tk.DISABLED)

    def _load_existing_outputs_if_present(self) -> None:
        """Pre-load already generated charts/report if present from a prior run."""
        if REPORT_OUTPUT_PATH.exists():
            report_content = REPORT_OUTPUT_PATH.read_text(encoding="utf-8")
            self._set_text_widget(self.report_text, report_content)

        chart_files = [
            ("Monthly Sales Trend", CHARTS_OUTPUT_DIR / "monthly_sales_trend.png"),
            ("Top 10 Products by Revenue", CHARTS_OUTPUT_DIR / "top_products_revenue.png"),
            ("Top 10 Cities by Revenue", CHARTS_OUTPUT_DIR / "top_cities_revenue.png"),
            ("Category Revenue Comparison", CHARTS_OUTPUT_DIR / "category_sales_revenue.png"),
            ("Regional Sales Distribution", CHARTS_OUTPUT_DIR / "region_sales_distribution.png"),
        ]
        available = {name: path for name, path in chart_files if path.exists()}
        if available:
            self.chart_map = available
            names = list(available.keys())
            self.chart_selector["values"] = names
            self.chart_selector.set(names[0])
            self.after(150, self._display_selected_chart)

    def _start_analysis_thread(self) -> None:
        """Run the full sales analysis pipeline in a background worker thread."""
        if self._is_running:
            return

        self._is_running = True
        self.run_button.configure(state=tk.DISABLED)
        self.progress.start(10)
        self.status_var.set("Running sales analysis pipeline...")

        worker = threading.Thread(target=self._run_pipeline_worker, daemon=True)
        worker.start()

    def _run_pipeline_worker(self) -> None:
        """Execute loading, cleaning, analysis, charts, and report generation."""
        try:
            for folder in (
                RAW_DATA_DIR,
                CLEANED_DATA_PATH.parent,
                CHARTS_OUTPUT_DIR,
                REPORT_OUTPUT_PATH.parent,
            ):
                folder.mkdir(parents=True, exist_ok=True)

            source = self.selected_source
            if source.is_file():
                raw_df = load_single_csv(source)
                source_desc = source.name
            else:
                csv_files = sorted(
                    f for f in source.iterdir() if f.is_file() and f.suffix.lower() == ".csv"
                )
                if not csv_files:
                    raise FileNotFoundError(
                        f"No CSV files found in '{source}'. Place a CSV file in data/raw/ or click 'Browse CSV...'."
                    )
                if len(csv_files) == 1:
                    raw_df = load_single_csv(csv_files[0])
                    source_desc = csv_files[0].name
                else:
                    raw_df = load_multiple_csv(source)
                    source_desc = f"{len(csv_files)} CSV files"

            normalized_df = normalize_column_names(raw_df)
            cleaned_df, cleaning_summary = clean_dataset(normalized_df)
            cleaned_path = save_cleaned_data(cleaned_df, CLEANED_DATA_PATH)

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
            insights = generate_business_insights(cleaned_df, results)

            chart_jobs = [
                ("Monthly Sales Trend", plot_monthly_sales(monthly_sales, CHARTS_OUTPUT_DIR)),
                ("Top 10 Products by Revenue", plot_top_products(top_products, CHARTS_OUTPUT_DIR)),
                ("Top 10 Cities by Revenue", plot_city_sales(city_sales, CHARTS_OUTPUT_DIR)),
                ("Category Revenue Comparison", plot_category_sales(category_sales, CHARTS_OUTPUT_DIR)),
                ("Regional Sales Distribution", plot_region_sales(region_sales, CHARTS_OUTPUT_DIR)),
            ]
            charts_generated = {label: path for label, path in chart_jobs if path is not None}

            report_path = generate_sales_report(
                key_metrics=key_metrics,
                monthly_sales_data=monthly_sales,
                product_analysis=top_products,
                city_analysis=city_sales,
                category_analysis=category_sales,
                region_analysis=region_sales,
                business_insights=insights,
                cleaning_summary=cleaning_summary,
                output_path=REPORT_OUTPUT_PATH,
                dataset_info={"source": source_desc},
            )
            report_content = report_path.read_text(encoding="utf-8")

            payload = {
                "source_desc": source_desc,
                "cleaning_summary": cleaning_summary,
                "key_metrics": key_metrics,
                "insights": insights,
                "charts": charts_generated,
                "cleaned_path": cleaned_path,
                "report_path": report_path,
                "report_content": report_content,
            }
            self.after(0, lambda: self._on_analysis_success(payload))
        except Exception as exc:  # noqa: BLE001
            error_msg = str(exc)
            self.after(0, lambda: self._on_analysis_error(error_msg))

    def _on_analysis_success(self, payload: Dict[str, Any]) -> None:
        """Update KPI cards, insights, charts, and report tabs on completion."""
        self._is_running = False
        self.progress.stop()
        self.run_button.configure(state=tk.NORMAL)

        metrics = payload["key_metrics"]
        self.kpi_vars["total_revenue"].set(
            f"{metrics['total_revenue']:,.2f}" if "total_revenue" in metrics else "N/A"
        )
        self.kpi_vars["total_orders"].set(
            f"{metrics['total_orders']:,}" if "total_orders" in metrics else "N/A"
        )
        self.kpi_vars["total_quantity"].set(
            f"{metrics['total_quantity']:,.0f}" if "total_quantity" in metrics else "N/A"
        )
        self.kpi_vars["average_order_value"].set(
            f"{metrics['average_order_value']:,.2f}" if "average_order_value" in metrics else "N/A"
        )
        self.kpi_vars["total_profit"].set(
            f"{metrics['total_profit']:,.2f}" if "total_profit" in metrics else "N/A"
        )

        # Build Overview & Insights text
        cs = payload["cleaning_summary"]
        lines: List[str] = [
            f"DATA SOURCE: {payload['source_desc']}",
            "=" * 72,
            "",
            "DATA CLEANING SUMMARY",
            "-" * 72,
            f"  Initial Shape            : {cs.get('initial_shape')}",
            f"  Final Shape              : {cs.get('final_shape')}",
            f"  Exact Duplicates Removed : {cs.get('duplicates_removed', 0):,}",
            f"  Missing Values (Before)  : {cs.get('total_missing_before', 0):,}",
            f"  Missing Values (After)   : {cs.get('total_missing_after', 0):,}",
            "",
            "BUSINESS INSIGHTS",
            "-" * 72,
        ]
        for idx, insight in enumerate(payload["insights"], start=1):
            lines.append(f"  {idx}. {insight}")

        lines.extend(
            [
                "",
                "SAVED OUTPUTS",
                "-" * 72,
                f"  Cleaned CSV : {payload['cleaned_path']}",
                f"  Report      : {payload['report_path']}",
                f"  Charts      : {len(payload['charts'])} PNG file(s) in {CHARTS_OUTPUT_DIR}",
            ]
        )
        self._set_text_widget(self.overview_text, "\n".join(lines))
        self._set_text_widget(self.report_text, payload["report_content"])

        self.chart_map = payload["charts"]
        chart_names = list(self.chart_map.keys())
        self.chart_selector["values"] = chart_names
        if chart_names:
            self.chart_selector.set(chart_names[0])
            self._display_selected_chart()
        else:
            self.chart_display_label.configure(image="", text="No charts could be generated for this dataset.")

        self.status_var.set(
            f"Analysis completed successfully ({len(chart_names)} charts + report generated)."
        )

    def _on_analysis_error(self, error_msg: str) -> None:
        """Handle pipeline errors gracefully in the GUI."""
        self._is_running = False
        self.progress.stop()
        self.run_button.configure(state=tk.NORMAL)
        self.status_var.set("Analysis failed. See error message.")
        messagebox.showerror("Analysis Error", error_msg)

    def _display_selected_chart(self) -> None:
        """Render the currently selected PNG chart scaled to fit the preview pane."""
        selected = self.chart_selector.get()
        if not selected or selected not in self.chart_map:
            return

        chart_path = self.chart_map[selected]
        if not chart_path.exists():
            return

        avail_w = max(self.chart_display_label.winfo_width() - 24, 600)
        avail_h = max(self.chart_display_label.winfo_height() - 24, 380)

        with Image.open(chart_path) as img:
            img_copy = img.copy()
            img_copy.thumbnail((avail_w, avail_h), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img_copy)

        self._current_photo = photo
        self.chart_display_label.configure(image=photo, text="")


def main() -> None:
    """Launch the Sales Data Analysis desktop GUI."""
    app = SalesAnalysisGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
