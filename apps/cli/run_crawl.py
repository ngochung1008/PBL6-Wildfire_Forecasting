"""
apps/cli/run_crawl.py
---------------------
[Apps > CLI: Lệnh tải dữ liệu]
Lệnh tải dữ liệu điểm nhiệt cháy rừng đa năm từ NASA FIRMS.
Ví dụ:
    python apps/cli/run_crawl.py --years 2018,2019,2020,2021,2022,2023,2024,2025
    python apps/cli/run_crawl.py --all-years
"""

import sys
import argparse
from pathlib import Path

# Đưa thư mục gốc dự án vào PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.firms.firms_crawler import FIRMSMultiYearCrawler
from src.core.config.settings import SUPPORTED_YEARS, SUPPORTED_SENSORS


def main():
    parser = argparse.ArgumentParser(description="Tải dữ liệu vệ tinh NASA FIRMS đa năm cho Việt Nam")
    parser.add_argument("--years", type=str, default="2018,2019,2020,2021,2022,2023,2024,2025", help="Danh sách năm")
    parser.add_argument("--all-years", action="store_true", help="Tải toàn bộ 14 năm từ 2012 đến 2025")
    parser.add_argument("--sensors", type=str, default="viirs-snpp,modis", help="Cảm biến vệ tinh")
    parser.add_argument("--country", type=str, default="Vietnam", help="Quốc gia")
    parser.add_argument("--force", action="store_true", help="Tải lại bỏ qua checkpoint")

    args = parser.parse_args()
    target_years = SUPPORTED_YEARS if args.all_years else [int(y.strip()) for y in args.years.split(",") if y.strip().isdigit()]
    target_sensors = [s.strip() for s in args.sensors.split(",") if s.strip()]

    print(f"[*] Initializing Multi-Year FIRMS Crawler for {args.country}...")
    crawler = FIRMSMultiYearCrawler(country=args.country)
    downloaded = crawler.crawl_all(years=target_years, sensors=target_sensors, force=args.force)

    print(f"\n[OK] Crawl finished successfully! Total files: {len(downloaded)}")


if __name__ == "__main__":
    main()
