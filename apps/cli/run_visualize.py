"""
apps/cli/run_visualize.py
-------------------------
[Apps > CLI: Lệnh sinh trực quan hóa]
Tự động làm sạch dữ liệu và sinh:
1. Bản đồ Vệ tinh tương tác chuẩn phong cách Windy.com
2. Toàn bộ các biểu đồ thống kê EDA khoa học (300 DPI)
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.preprocessing.cleaner import WildfireDataCleaner
from src.presentation.webgis_windy.windy_satellite_map import WindySatelliteMapBuilder
from src.presentation.static_eda.static_plots import StaticPlotGenerator


def main():
    parser = argparse.ArgumentParser(description="Sinh toàn bộ trực quan hóa và Bản đồ Vệ tinh Windy")
    parser.add_argument("--max-points", type=int, default=15000, help="Số điểm nhiệt tối đa trên map")
    parser.add_argument("--charts-only", action="store_true", help="Chỉ xuất biểu đồ tĩnh")
    parser.add_argument("--map-only", action="store_true", help="Chỉ xuất bản đồ Windy")

    args = parser.parse_args()

    processed_path = PROJECT_ROOT / "storage" / "processed" / "vietnam_wildfire_cleaned_all.csv"
    if processed_path.exists():
        import pandas as pd
        print(f"[*] Fast-loading preprocessed dataset from {processed_path.name}...")
        df = pd.read_csv(processed_path)
    else:
        print("[*] Loading and standardizing wildfire datasets...")
        cleaner = WildfireDataCleaner()
        df = cleaner.load_and_standardize_all(attach_province_names=True)
        if df.empty:
            print("[!] No data found. Run `python -m src.data_ingestion.download_firms` first!")
            sys.exit(1)
        cleaner.save_processed(df)

    print(f"[*] Total valid records: {len(df):,} fire points.")

    # 1. Sinh bản đồ Windy
    if not args.charts_only:
        print(f"\n[*] Generating Windy-style interactive satellite map ({min(len(df), args.max_points):,} points)...")
        builder = WindySatelliteMapBuilder(df)
        map_path = builder.generate_html_app(max_points=args.max_points)
        print(f"[OK] Windy Satellite Map ready: {map_path}")

    # 2. Sinh biểu đồ tĩnh
    if not args.map_only:
        print(f"\n[*] Generating publication-ready scientific EDA charts (300 DPI)...")
        plotter = StaticPlotGenerator(df)
        charts = plotter.generate_all()
        for k, p in charts.items():
            print(f"  - {k.upper()}: {p}")

    print("\n" + "=" * 75)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("To view in browser, run:")
    print("    python apps/web/view_app.py")
    print("=" * 75)


if __name__ == "__main__":
    main()
