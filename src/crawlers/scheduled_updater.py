"""
scheduled_updater.py
--------------------
Automated cyclic / periodic updater script for wildfire active fire hotspot data.
Can run as a standalone recurring worker, a scheduled cron task, or a system daemon.

Features:
- Incremental checking: compares checkpoint timestamps and existing records.
- Configurable cycle interval (e.g. every 24 hours or every 6 hours).
- Automatic recovery and error isolation.
- Detailed sync logging.
"""

import sys
import os
import time
import argparse
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.crawlers.firms_crawler import FIRMSCrawler, CrawlerCheckpoint
from src.core.config.settings import RAW_DATA_DIR, CHECKPOINTS_DIR, SUPPORTED_SENSORS


def run_update_cycle(years=None, sensors=None, force_reload=False, country="Vietnam"):
    """Execute a single update cycle."""
    current_year = datetime.utcnow().year
    years = years or [current_year - 1, current_year]
    sensors = sensors or SUPPORTED_SENSORS

    timestamp_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n[{timestamp_str}] === Starting Wildfire Data Sync Cycle ===")
    print(f"Target Country: {country} | Years: {years} | Sensors: {sensors}")

    checkpoint_file = CHECKPOINTS_DIR / f"crawler_checkpoint_{country.lower()}.json"
    crawler = FIRMSCrawler(
        output_dir=RAW_DATA_DIR / "firms",
        checkpoint_path=checkpoint_file,
        country=country,
    )

    downloaded = crawler.crawl_range(years=years, sensors=sensors, force_reload=force_reload)

    print(f"[{timestamp_str}] Cycle Completed. Processed {len(downloaded)} files.")
    return downloaded


def run_continuous_scheduler(interval_hours=24.0, years=None, sensors=None, country="Vietnam"):
    """Run an infinite loop with specified interval between crawls."""
    interval_seconds = interval_hours * 3600
    print(f"[*] Starting Periodic Wildfire Sync Daemon")
    print(f"[*] Cycle interval: {interval_hours} hours ({interval_seconds:.0f} seconds)")
    print(f"[*] Press Ctrl+C to terminate.")

    cycle_count = 0
    while True:
        cycle_count += 1
        print(f"\n==================== CYCLE #{cycle_count} ====================")
        try:
            run_update_cycle(years=years, sensors=sensors, country=country)
        except Exception as e:
            print(f"[!] Exception during cycle #{cycle_count}: {e}")

        next_run = datetime.utcnow() + timedelta(seconds=interval_seconds)
        print(f"[*] Cycle #{cycle_count} finished. Sleeping until {next_run.strftime('%Y-%m-%d %H:%M:%S UTC')}...")

        try:
            time.sleep(interval_seconds)
        except KeyboardInterrupt:
            print("\n[*] Scheduler stopped by user.")
            break


def main():
    parser = argparse.ArgumentParser(description="Cyclic / Scheduled Wildfire Hotspots Data Crawler")
    parser.add_argument("--interval-hours", type=float, default=24.0, help="Interval between sync cycles in hours")
    parser.add_argument("--years", type=str, default="2023,2024,2025", help="Comma-separated list of years to track")
    parser.add_argument("--sensors", type=str, default="viirs-snpp,modis", help="Comma-separated sensors")
    parser.add_argument("--country", type=str, default="Vietnam", help="Country name for FIRMS archive")
    parser.add_argument("--daemon", action="store_true", help="Run indefinitely as a background cyclic daemon")
    parser.add_argument("--force", action="store_true", help="Force re-download even if already in checkpoint")

    args = parser.parse_args()

    parsed_years = [int(y.strip()) for y in args.years.split(",") if y.strip().isdigit()]
    parsed_sensors = [s.strip() for s in args.sensors.split(",") if s.strip()]

    if args.daemon:
        run_continuous_scheduler(
            interval_hours=args.interval_hours,
            years=parsed_years,
            sensors=parsed_sensors,
            country=args.country,
        )
    else:
        # Run single sync pass
        run_update_cycle(
            years=parsed_years,
            sensors=parsed_sensors,
            force_reload=args.force,
            country=args.country,
        )


if __name__ == "__main__":
    main()
