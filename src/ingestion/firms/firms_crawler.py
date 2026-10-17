"""
src/ingestion/firms/firms_crawler.py
-----------------------------------
[Cụm Ingestion > Firms: Thu thập dữ liệu vệ tinh NASA]
Tải dữ liệu điểm nhiệt cháy rừng đa năm (2012 -> 2025) cho VIIRS & MODIS.
"""

import os
import time
import shutil
from pathlib import Path
from typing import List, Optional
import urllib.request
import urllib.error
import pandas as pd

from src.core.config.settings import (
    RAW_DATA_DIR,
    CHECKPOINTS_DIR,
    FIRMS_COUNTRY_URL_TEMPLATES,
    SUPPORTED_SENSORS,
    SUPPORTED_YEARS,
)
from src.core.utils.checkpoint_manager import CheckpointManager


class FIRMSMultiYearCrawler:
    """Crawler thu thập dữ liệu NASA FIRMS đa năm cho Việt Nam và các khu vực."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        checkpoint_path: Optional[Path] = None,
        country: str = "Vietnam",
        max_retries: int = 3,
        retry_delay: float = 2.0,
        timeout: int = 40,
    ):
        self.output_dir = output_dir or (RAW_DATA_DIR / "firms")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.country = country
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.checkpoint = CheckpointManager(checkpoint_path or (CHECKPOINTS_DIR / f"crawler_checkpoint_{country.lower()}.json"))

    def _task_key(self, sensor: str, year: int) -> str:
        return f"{self.country.lower()}_{sensor}_{year}"

    def get_url(self, sensor: str, year: int) -> str:
        template = FIRMS_COUNTRY_URL_TEMPLATES.get(sensor)
        if not template:
            raise ValueError(f"Cảm biến không hợp lệ '{sensor}'. Chỉ hỗ trợ: {SUPPORTED_SENSORS}")
        return template.format(year=year, country=self.country)

    def download_single_archive(self, sensor: str, year: int, force: bool = False) -> Optional[Path]:
        task_key = self._task_key(sensor, year)
        dest_filename = f"{sensor}_{year}_{self.country.lower()}.csv"
        dest_path = self.output_dir / dest_filename

        if not force and self.checkpoint.is_completed(task_key):
            print(f"[OK] Checkpoint: Already downloaded {dest_filename} ({task_key}). Skipping.")
            return dest_path

        url = self.get_url(sensor, year)
        print(f"[*] Crawling [{sensor.upper()} - Year {year}] from:\n    {url}")

        self.checkpoint.mark_started(task_key, {
            "sensor": sensor,
            "year": year,
            "country": self.country,
            "url": url,
        })

        temp_path = dest_path.with_suffix(".tmp")
        success = False

        for attempt in range(1, self.max_retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PBL6-WildfireCrawler/2.0"}
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if resp.status != 200:
                        raise urllib.error.HTTPError(url, resp.status, f"HTTP Error {resp.status}", resp.headers, None)

                    with open(temp_path, "wb") as f_out:
                        shutil.copyfileobj(resp, f_out)

                if not temp_path.exists() or temp_path.stat().st_size == 0:
                    raise ValueError("File downloaded is empty (0 bytes).")

                df_test = pd.read_csv(temp_path, nrows=5)
                if "latitude" not in df_test.columns or "longitude" not in df_test.columns:
                    raise ValueError(f"Invalid CSV structure. Columns: {df_test.columns.tolist()}")

                if dest_path.exists():
                    dest_path.unlink()
                shutil.move(temp_path, dest_path)

                total_records = sum(1 for _ in open(dest_path, "r", encoding="utf-8", errors="ignore")) - 1
                bytes_size = dest_path.stat().st_size

                self.checkpoint.mark_completed(
                    task_key=task_key,
                    filepath=str(dest_path),
                    records=total_records,
                    bytes_size=bytes_size,
                )

                print(f"[OK] Successfully downloaded {dest_filename}: {total_records:,} fire points ({bytes_size / (1024*1024):.2f} MB)")
                success = True
                break

            except urllib.error.HTTPError as e:
                if e.code == 404:
                    print(f"[-] 404 Not Found for {task_key}. Stopping retries.")
                    self.checkpoint.mark_failed(task_key, f"404 Not Found: {url}")
                    if temp_path.exists():
                        temp_path.unlink()
                    return None
                print(f"[!] HTTP Error {e.code} (Attempt {attempt}/{self.max_retries}): {e}")
            except Exception as e:
                print(f"[!] Download error {task_key} (Attempt {attempt}/{self.max_retries}): {e}")

            if attempt < self.max_retries:
                wait_time = self.retry_delay * (2 ** (attempt - 1))
                time.sleep(wait_time)

        if temp_path.exists():
            temp_path.unlink()

        if not success:
            self.checkpoint.mark_failed(task_key, f"Exceeded {self.max_retries} attempts.")
            return None

        return dest_path

    def crawl_all(
        self,
        years: Optional[List[int]] = None,
        sensors: Optional[List[str]] = None,
        force: bool = False
    ) -> List[Path]:
        years = years or SUPPORTED_YEARS
        sensors = sensors or SUPPORTED_SENSORS
        downloaded = []

        print("=" * 75)
        print(f"STARTING MULTI-YEAR FIRMS CRAWL FOR {self.country.upper()}")
        print(f"Years count: {len(years)} years: {years}")
        print(f"Sensors: {sensors}")
        print("=" * 75)

        for year in sorted(years):
            for sensor in sensors:
                p = self.download_single_archive(sensor, year, force=force)
                if p:
                    downloaded.append(p)

        summary = self.checkpoint.get_summary()
        print("-" * 75)
        print(f"[+] Summary: {summary.get('total_completed', 0)} completed tasks | "
              f"Total fire points: {summary.get('total_records', 0):,} | "
              f"Size: {summary.get('total_bytes', 0) / (1024*1024):.2f} MB")
        print(f"[+] Checkpoint: {self.checkpoint.path}")
        print("=" * 75)

        return downloaded
