"""
src/ingestion/schedulers/scheduled_updater.py
--------------------------------------------
[Cụm Ingestion > Schedulers: Đồng bộ định kỳ]
Module cập nhật định kỳ hoặc chạy daemon ngầm theo chu kỳ giờ/ngày.
"""

import sys
import time
import argparse
from datetime import datetime, timedelta
from pathlib import Path

from src.ingestion.firms.firms_crawler import FIRMSMultiYearCrawler
from src.core.config.settings import SUPPORTED_SENSORS


def run_cycle(years=None, sensors=None, force=False, country="Vietnam"):
    current_year = datetime.utcnow().year
    years = years or [current_year - 1, current_year]
    sensors = sensors or SUPPORTED_SENSORS

    print(f"\n[{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}] Starting wildfire data sync cycle...")
    crawler = FIRMSMultiYearCrawler(country=country)
    downloaded = crawler.crawl_all(years=years, sensors=sensors, force=force)
    print(f"[+] Cycle completed. Files processed: {len(downloaded)}")
    return downloaded


def run_daemon(interval_hours=24.0, years=None, sensors=None, country="Vietnam"):
    interval_sec = interval_hours * 3600
    print(f"[*] Starting wildfire sync daemon ({interval_hours} hours interval).")
    print(f"[*] Press Ctrl+C to terminate.")

    cycle = 0
    while True:
        cycle += 1
        print(f"\n>>> CYCLE #{cycle} <<<")
        try:
            run_cycle(years=years, sensors=sensors, country=country)
        except Exception as e:
            print(f"[!] Error in cycle #{cycle}: {e}")

        next_time = datetime.utcnow() + timedelta(seconds=interval_sec)
        print(f"[*] Sleeping until {next_time.strftime('%Y-%m-%d %H:%M:%S UTC')}...")
        try:
            time.sleep(interval_sec)
        except KeyboardInterrupt:
            print("\n[*] Daemon stopped by user.")
            break


def main():
    parser = argparse.ArgumentParser(description="Wildfire data cyclic sync")
    parser.add_argument("--interval-hours", type=float, default=24.0, help="Interval hours")
    parser.add_argument("--years", type=str, default="", help="Years list")
    parser.add_argument("--sensors", type=str, default="viirs-snpp,modis", help="Sensors")
    parser.add_argument("--country", type=str, default="Vietnam", help="Country")
    parser.add_argument("--daemon", action="store_true", help="Run as background daemon")
    parser.add_argument("--force", action="store_true", help="Force re-download")

    args = parser.parse_args()
    parsed_years = [int(y.strip()) for y in args.years.split(",") if y.strip().isdigit()] if args.years else None
    parsed_sensors = [s.strip() for s in args.sensors.split(",") if s.strip()]

    if args.daemon:
        run_daemon(interval_hours=args.interval_hours, years=parsed_years, sensors=parsed_sensors, country=args.country)
    else:
        run_cycle(years=parsed_years, sensors=parsed_sensors, force=args.force, country=args.country)


if __name__ == "__main__":
    main()
