"""
src/analytics/preprocessing/cleaner.py
--------------------------------------
[Cụm Analytics > Preprocessing: Chuẩn hóa dữ liệu]
Đọc, làm sạch, chuẩn hóa toạ độ, lọc bounding box và gán tên Tỉnh/Thành.
"""

from pathlib import Path
from typing import List, Optional
import pandas as pd
import numpy as np

from src.core.config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.core.utils.geo_spatial import filter_by_vietnam_bounds, attach_provinces


class WildfireDataCleaner:
    """Làm sạch, lọc toạ độ và chuẩn hóa schema dữ liệu điểm nhiệt vệ tinh."""

    def __init__(self, raw_dir: Optional[Path] = None, processed_dir: Optional[Path] = None):
        self.raw_dir = raw_dir or (RAW_DATA_DIR / "firms")
        self.processed_dir = processed_dir or PROCESSED_DATA_DIR
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_and_standardize_all(
        self,
        years: Optional[List[int]] = None,
        sensors: Optional[List[str]] = None,
        attach_province_names: bool = True
    ) -> pd.DataFrame:
        files = list(self.raw_dir.glob("*.csv"))
        if not files:
            print(f"[!] No CSV files found in {self.raw_dir}")
            return pd.DataFrame()

        dfs = []
        for f in files:
            parts = f.stem.split("_")
            if len(parts) >= 3:
                sensor = parts[0]
                try:
                    year = int(parts[1])
                except ValueError:
                    continue

                if years and year not in years:
                    continue
                if sensors and sensor not in sensors:
                    continue

                try:
                    df_chunk = pd.read_csv(f)
                    df_chunk["sensor"] = sensor
                    df_chunk["archive_year"] = year
                    dfs.append(df_chunk)
                except Exception as e:
                    print(f"[!] Error reading file {f.name}: {e}")

        if not dfs:
            print("[!] No matching data found.")
            return pd.DataFrame()

        combined = pd.concat(dfs, ignore_index=True)

        # Chuẩn hóa toạ độ
        combined["latitude"] = pd.to_numeric(combined["latitude"], errors="coerce")
        combined["longitude"] = pd.to_numeric(combined["longitude"], errors="coerce")
        combined = combined.dropna(subset=["latitude", "longitude"])
        combined = filter_by_vietnam_bounds(combined)

        # Chuẩn hóa Nhiệt độ sáng
        if "bright_ti4" in combined.columns and "brightness" in combined.columns:
            combined["brightness_temp"] = combined["bright_ti4"].fillna(combined["brightness"])
        elif "bright_ti4" in combined.columns:
            combined["brightness_temp"] = combined["bright_ti4"]
        elif "brightness" in combined.columns:
            combined["brightness_temp"] = combined["brightness"]
        else:
            combined["brightness_temp"] = 300.0

        # Chuẩn hóa FRP
        if "frp" in combined.columns:
            combined["frp"] = pd.to_numeric(combined["frp"], errors="coerce").fillna(0.0)
            combined["frp"] = combined["frp"].clip(lower=0.0)
        else:
            combined["frp"] = 0.0

        # Chuẩn hóa Thời gian
        combined["acq_date"] = pd.to_datetime(combined["acq_date"], errors="coerce")
        combined = combined.dropna(subset=["acq_date"])
        combined["year"] = combined["acq_date"].dt.year
        combined["month"] = combined["acq_date"].dt.month
        combined["day"] = combined["acq_date"].dt.day
        combined["day_of_year"] = combined["acq_date"].dt.dayofyear

        # Ban ngày (D) / Ban đêm (N)
        if "daynight" in combined.columns:
            combined["daynight"] = combined["daynight"].fillna("D").str.upper()
        else:
            combined["daynight"] = "D"

        # Gán Tỉnh/Thành
        if attach_province_names:
            combined = attach_provinces(combined)

        combined = combined.sort_values(by=["acq_date", "acq_time"]).reset_index(drop=True)

        print(f"[OK] Standardized dataset: {len(combined):,} records "
              f"(From year {combined['year'].min()} to {combined['year'].max()}).")

        return combined

    def save_processed(self, df: pd.DataFrame, filename: str = "vietnam_wildfire_cleaned_all.csv") -> Path:
        dest = self.processed_dir / filename
        df.to_csv(dest, index=False, encoding="utf-8")
        print(f"[OK] Saved processed dataset at: {dest}")
        return dest
