"""
firms_crawler.py
----------------
Production-grade crawler for NASA FIRMS (Fire Information for Resource Management System) data.
Features:
- Checkpointing & state management (resume interrupted downloads).
- Support for VIIRS (375m) and MODIS (1km) sensors.
- Handles both bulk country archives and real-time updates.
- Robust retry logic with exponential backoff and timeout handling.
- Integrated schema standardization and validation.
"""

import os
import sys
import json
import time
import shutil
import hashlib
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import urllib.request
import urllib.error
import pandas as pd

from src.core.config.settings import (
    RAW_DATA_DIR,
    CHECKPOINTS_DIR,
    FIRMS_COUNTRY_URL_TEMPLATES,
    DEFAULT_CHECKPOINT_FILE,
    SUPPORTED_SENSORS,
    VIETNAM_BBOX,
)


class CrawlerCheckpoint:
    """Manages persistent checkpoint state for crawlers."""

    def __init__(self, checkpoint_path: Optional[Path] = None):
        self.path = checkpoint_path or DEFAULT_CHECKPOINT_FILE
        self.state: Dict[str, Any] = {
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "tasks": {},
            "summary": {
                "total_completed": 0,
                "total_records": 0,
                "total_bytes": 0,
            }
        }
        self.load()

    def load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self.state = json.load(f)
            except Exception as e:
                print(f"[!] Warning: Failed to load checkpoint ({e}). Starting fresh.")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state["updated_at"] = datetime.utcnow().isoformat()
        # Atomic write via temp file
        temp_file = self.path.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
        shutil.move(temp_file, self.path)

    def is_completed(self, task_key: str) -> bool:
        task = self.state.get("tasks", {}).get(task_key)
        if task and task.get("status") == "completed":
            # Check if physical file exists
            file_path = task.get("filepath")
            if file_path and os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                return True
        return False

    def mark_started(self, task_key: str, metadata: dict):
        if "tasks" not in self.state:
            self.state["tasks"] = {}
        self.state["tasks"][task_key] = {
            **metadata,
            "status": "in_progress",
            "started_at": datetime.utcnow().isoformat(),
        }
        self.save()

    def mark_completed(self, task_key: str, filepath: str, records: int, bytes_size: int, metadata: dict = None):
        metadata = metadata or {}
        self.state["tasks"][task_key] = {
            **self.state["tasks"].get(task_key, {}),
            **metadata,
            "status": "completed",
            "filepath": str(filepath),
            "records": records,
            "bytes_size": bytes_size,
            "completed_at": datetime.utcnow().isoformat(),
        }
        # Update summary
        completed_tasks = [t for t in self.state["tasks"].values() if t.get("status") == "completed"]
        self.state["summary"]["total_completed"] = len(completed_tasks)
        self.state["summary"]["total_records"] = sum(t.get("records", 0) for t in completed_tasks)
        self.state["summary"]["total_bytes"] = sum(t.get("bytes_size", 0) for t in completed_tasks)
        self.save()

    def mark_failed(self, task_key: str, error: str):
        if task_key in self.state["tasks"]:
            self.state["tasks"][task_key]["status"] = "failed"
            self.state["tasks"][task_key]["error"] = str(error)
            self.state["tasks"][task_key]["failed_at"] = datetime.utcnow().isoformat()
            self.save()


class FIRMSCrawler:
    """
    Crawler for NASA FIRMS Wildfire Hotspots (VIIRS & MODIS).
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        checkpoint_path: Optional[Path] = None,
        country: str = "Vietnam",
        max_retries: int = 3,
        retry_delay: float = 3.0,
        timeout: int = 45,
    ):
        self.output_dir = output_dir or (RAW_DATA_DIR / "firms")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.country = country
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.checkpoint = CrawlerCheckpoint(checkpoint_path)

    def _generate_task_key(self, sensor: str, year: int) -> str:
        return f"{self.country.lower()}_{sensor}_{year}"

    def get_download_url(self, sensor: str, year: int) -> str:
        template = FIRMS_COUNTRY_URL_TEMPLATES.get(sensor)
        if not template:
            raise ValueError(f"Unsupported sensor '{sensor}'. Choose from {SUPPORTED_SENSORS}")
        return template.format(year=year, country=self.country)

    def download_year_archive(
        self,
        sensor: str,
        year: int,
        force_reload: bool = False
    ) -> Optional[Path]:
        """
        Download single year archive for given sensor with checkpoint verification.
        """
        task_key = self._generate_task_key(sensor, year)
        dest_filename = f"{sensor}_{year}_{self.country.lower()}.csv"
        dest_path = self.output_dir / dest_filename

        # 1. Check if already completed in checkpoint and file is intact
        if not force_reload and self.checkpoint.is_completed(task_key):
            print(f"[OK] Checkpoint Hit: {task_key} already downloaded and verified. Skipping.")
            return dest_path

        url = self.get_download_url(sensor, year)
        print(f"[*] Crawling [{sensor.upper()} - {year}] for {self.country} from:\n    {url}")

        self.checkpoint.mark_started(task_key, {
            "sensor": sensor,
            "year": year,
            "country": self.country,
            "url": url,
        })

        temp_path = dest_path.with_suffix(".download.tmp")
        download_success = False

        for attempt in range(1, self.max_retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PBL6-WildfireCrawler/1.0"}
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    if response.status != 200:
                        raise urllib.error.HTTPError(url, response.status, f"HTTP Error {response.status}", response.headers, None)

                    with open(temp_path, "wb") as out_file:
                        shutil.copyfileobj(response, out_file)

                # Verify file is not empty and valid CSV
                if not temp_path.exists() or temp_path.stat().st_size == 0:
                    raise ValueError("Downloaded file is empty.")

                # Read preview to verify valid CSV header
                df_test = pd.read_csv(temp_path, nrows=5)
                if "latitude" not in df_test.columns or "longitude" not in df_test.columns:
                    raise ValueError(f"Invalid FIRMS CSV structure. Columns: {df_test.columns.tolist()}")

                # Atomic move to target path
                if dest_path.exists():
                    dest_path.unlink()
                shutil.move(temp_path, dest_path)

                # Count rows
                total_records = sum(1 for _ in open(dest_path, "r", encoding="utf-8", errors="ignore")) - 1
                bytes_size = dest_path.stat().st_size

                # Mark checkpoint as completed
                self.checkpoint.mark_completed(
                    task_key=task_key,
                    filepath=str(dest_path),
                    records=total_records,
                    bytes_size=bytes_size,
                    metadata={"download_timestamp": datetime.utcnow().isoformat()}
                )

                print(f"[OK] Successfully downloaded: {dest_filename} ({total_records:,} fire points, {bytes_size / (1024*1024):.2f} MB)")
                download_success = True
                break

            except urllib.error.HTTPError as e:
                print(f"[!] HTTP Error {e.code} for {url} (Attempt {attempt}/{self.max_retries}): {e.reason}")
                if e.code == 404:
                    print(f"[-] Data for {year} on {sensor} not found (404). Stopping retries.")
                    self.checkpoint.mark_failed(task_key, f"404 Not Found: {url}")
                    if temp_path.exists():
                        temp_path.unlink()
                    return None
            except Exception as e:
                print(f"[!] Error downloading {url} (Attempt {attempt}/{self.max_retries}): {e}")

            if attempt < self.max_retries:
                backoff = self.retry_delay * (2 ** (attempt - 1))
                print(f"    Waiting {backoff:.1f}s before retry...")
                time.sleep(backoff)

        if temp_path.exists():
            temp_path.unlink()

        if not download_success:
            self.checkpoint.mark_failed(task_key, f"Exceeded {self.max_retries} attempts.")
            return None

        return dest_path

    def crawl_range(
        self,
        years: List[int],
        sensors: Optional[List[str]] = None,
        force_reload: bool = False
    ) -> List[Path]:
        """
        Crawl multiple years across specified sensors.
        """
        sensors = sensors or SUPPORTED_SENSORS
        downloaded_paths = []

        print("=" * 70)
        print(f"Starting FIRMS Crawl for {self.country} | Sensors: {sensors} | Years: {years}")
        print("=" * 70)

        for year in sorted(years):
            for sensor in sensors:
                p = self.download_year_archive(sensor, year, force_reload=force_reload)
                if p:
                    downloaded_paths.append(p)

        print("-" * 70)
        summary = self.checkpoint.state["summary"]
        print(f"[+] Crawl Finished. Completed Tasks: {summary['total_completed']} | Total Fire Records: {summary['total_records']:,} | Size: {summary['total_bytes'] / (1024*1024):.2f} MB")
        print(f"[+] Checkpoint saved at: {self.checkpoint.path}")
        print("=" * 70)
        return downloaded_paths

    def load_combined_dataset(
        self,
        years: Optional[List[int]] = None,
        sensors: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Load and unify all downloaded fire hotspot CSV files into a single cleaned DataFrame.
        """
        dfs = []
        files = list(self.output_dir.glob("*.csv"))

        for f in files:
            # Parse sensor and year from filename: {sensor}_{year}_{country}.csv
            parts = f.stem.split("_")
            if len(parts) >= 3:
                sensor, year_str = parts[0], parts[1]
                if years and int(year_str) not in years:
                    continue
                if sensors and sensor not in sensors:
                    continue

                try:
                    df = pd.read_csv(f)
                    df["sensor"] = sensor
                    df["archive_year"] = int(year_str)
                    dfs.append(df)
                except Exception as e:
                    print(f"[!] Error reading {f}: {e}")

        if not dfs:
            print("[!] No matching CSV files found to combine.")
            return pd.DataFrame()

        combined = pd.concat(dfs, ignore_index=True)

        # Standardize column names
        # VIIRS has bright_ti4, bright_ti5, frp
        # MODIS has brightness, bright_t31, frp
        if "bright_ti4" in combined.columns and "brightness" in combined.columns:
            combined["brightness_temp"] = combined["bright_ti4"].fillna(combined["brightness"])
        elif "bright_ti4" in combined.columns:
            combined["brightness_temp"] = combined["bright_ti4"]
        elif "brightness" in combined.columns:
            combined["brightness_temp"] = combined["brightness"]
        else:
            combined["brightness_temp"] = None

        # Standardize confidence
        # VIIRS: 'l' (low), 'n' (nominal), 'h' (high)
        # MODIS: 0-100 (percentage)
        combined["confidence_raw"] = combined["confidence"].astype(str)

        # Standardize datetime
        combined["acq_date"] = pd.to_datetime(combined["acq_date"])
        combined["month"] = combined["acq_date"].dt.month
        combined["year"] = combined["acq_date"].dt.year
        combined["day_of_year"] = combined["acq_date"].dt.dayofyear

        print(f"[+] Unified Dataset: {len(combined):,} rows loaded across {len(dfs)} files.")
        return combined
