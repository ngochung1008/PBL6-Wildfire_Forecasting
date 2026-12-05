"""
src/data_ingestion/download_firms.py
------------------------------------
[Data Ingestion: Module thu thập dữ liệu điểm cháy vệ tinh NASA FIRMS]

Module chuẩn hóa thuộc Clean Architecture để tải, xác thực và tiền xử lý
dữ liệu điểm nhiệt Active Fire từ NASA FIRMS (Fire Information for Resource Management System).
Hỗ trợ cảm biến VIIRS (375m) bao gồm Suomi-NPP (VNP14IMGTDL) và NOAA-20 (VJ114IMGTDL),
với 2 cơ chế:
1. Historical Country Archive Download (HTTP/CSV) cho chuỗi thời gian dài (>= 2018).
2. Near-Real-Time (NRT) Area API với MAP_KEY cho các cập nhật thời gian thực mới nhất.

Bounding Box Việt Nam chuẩn:
    - Latitude:  [8.18, 23.39] N
    - Longitude: [102.14, 109.46] E
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Thiết lập logging chuẩn MLOps
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("FIRMSDownloader")

# Hằng số địa lý chuẩn Việt Nam (Đất liền & Vùng ven biển trọng điểm cháy)
VIETNAM_BBOX = {
    "min_lat": 8.18,
    "max_lat": 23.39,
    "min_lon": 102.14,
    "max_lon": 109.46,
}

# URL Templates cho kho lưu trữ cấp quốc gia của NASA FIRMS
FIRMS_ARCHIVE_URL_TEMPLATES: Dict[str, str] = {
    "viirs-snpp": "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/{year}/viirs-snpp_{year}_{country}.csv",
    "viirs-noaa20": "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-noaa20/{year}/viirs-noaa20_{year}_{country}.csv",
    "modis": "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{year}/modis_{year}_{country}.csv",
}

# Endpoint cho FIRMS NRT Area API
FIRMS_AREA_API_TEMPLATE: str = (
    "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{source}/{bbox}/{day_range}/{date_str}"
)

# Danh sách cột chuẩn của VIIRS Active Fire 375m
VIIRS_STANDARD_COLUMNS = [
    "latitude",
    "longitude",
    "bright_ti4",
    "scan",
    "track",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence",
    "version",
    "bright_ti5",
    "frp",
    "daynight",
]


class FIRMSDownloader:
    """Bộ tải dữ liệu NASA FIRMS phục vụ bài toán dự báo cháy rừng tại Việt Nam."""

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        country: str = "Vietnam",
        bbox: Optional[Dict[str, float]] = None,
        map_key: Optional[str] = None,
        timeout: Tuple[int, int] = (15, 120),
        max_retries: int = 5,
    ):
        """
        Khởi tạo FIRMSDownloader.

        Args:
            output_dir: Thư mục lưu file dữ liệu tải về. Mặc định: 'data/raw/firms'.
            country: Tên quốc gia theo chuẩn NASA FIRMS URL ('Vietnam').
            bbox: Dictionary chứa tọa độ min/max lat/lon. Mặc định dùng VIETNAM_BBOX.
            map_key: Khóa NASA FIRMS MAP_KEY (tùy chọn, lấy từ env FIRMS_MAP_KEY nếu None).
            timeout: Tuple (connect_timeout, read_timeout) tính bằng giây.
            max_retries: Số lần thử lại tối đa khi gặp lỗi mạng/HTTP 429/5xx.
        """
        if output_dir is None:
            # Ưu tiên thư mục chuẩn data/raw/firms, nếu không fallback storage/raw/firms
            candidate_dir = Path("data/raw/firms")
            self.output_dir = candidate_dir if candidate_dir.parent.parent.exists() else Path("storage/raw/firms")
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.country = country
        self.bbox = bbox or VIETNAM_BBOX
        self.map_key = map_key or os.getenv("FIRMS_MAP_KEY", "")
        self.timeout = timeout
        self.session = self._create_resilient_session(max_retries)

    @staticmethod
    def _create_resilient_session(retries: int) -> requests.Session:
        """Tạo HTTP Session có retry tự động và exponential backoff."""
        session = requests.Session()
        retry_strategy = Retry(
            total=retries,
            backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "HEAD"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=20)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({
            "User-Agent": "WildfireForecasting-Vietnam-Downloader/2.0 (Academic & Environmental Research)",
            "Accept": "text/csv,application/json",
        })
        return session

    def download_country_archive(
        self,
        year: int,
        sensor: str = "viirs-snpp",
        force_reload: bool = False,
    ) -> Optional[Path]:
        """
        Tải file CSV điểm nhiệt cả năm từ kho NASA FIRMS Country Archive.

        Args:
            year: Năm cần tải (ví dụ: 2018, 2023, 2024).
            sensor: Loại cảm biến viễn thám ('viirs-snpp', 'viirs-noaa20', 'modis').
            force_reload: Nếu True sẽ tải lại dù file đã tồn tại và hợp lệ.

        Returns:
            Path tới file đã tải và làm sạch, hoặc None nếu thất bại.
        """
        sensor = sensor.lower()
        if sensor not in FIRMS_ARCHIVE_URL_TEMPLATES:
            raise ValueError(f"Sensor '{sensor}' không được hỗ trợ. Chọn: {list(FIRMS_ARCHIVE_URL_TEMPLATES.keys())}")

        dest_filename = f"{sensor}_{year}_{self.country.lower()}.csv"
        dest_path = self.output_dir / dest_filename

        # Check if local archive already exists and is non-empty
        if dest_path.exists() and dest_path.stat().st_size > 1024 and not force_reload:
            logger.info(f"Archive file already exists and valid (skipping): {dest_path.name} ({dest_path.stat().st_size / 1024:.1f} KB)")
            return dest_path

        url = FIRMS_ARCHIVE_URL_TEMPLATES[sensor].format(year=year, country=self.country)
        logger.info(f"Downloading {sensor.upper()} archive for year {year} from NASA FIRMS: {url}")

        temp_path = dest_path.with_suffix(".csv.tmp")
        try:
            with self.session.get(url, stream=True, timeout=self.timeout) as resp:
                if resp.status_code == 404:
                    logger.warning(f"Data not found for {sensor} in year {year} (HTTP 404).")
                    return None

                resp.raise_for_status()

                # Streaming chunks
                total_bytes = 0
                with open(temp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 64):
                        if chunk:
                            f.write(chunk)
                            total_bytes += len(chunk)

            # Integrity check
            if total_bytes < 100:
                logger.error(f"Downloaded file too small ({total_bytes} bytes), potentially corrupt.")
                if temp_path.exists():
                    temp_path.unlink()
                return None

            # Atomic rename
            if temp_path.exists():
                temp_path.replace(dest_path)

            logger.info(f"Successfully downloaded: {dest_path.name} ({total_bytes / (1024 * 1024):.2f} MB)")
            return dest_path

        except Exception as exc:
            logger.error(f"Error downloading {url}: {exc}")
            if temp_path.exists():
                temp_path.unlink()
            return None

    def download_nrt_area(
        self,
        source: str = "VIIRS_SNPP_NRT",
        day_range: int = 10,
        target_date: Optional[Union[str, date]] = None,
        output_name: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Tải dữ liệu điểm nhiệt thời gian thực (NRT) qua NASA FIRMS Area API.
        Yêu cầu có MAP_KEY hợp lệ từ NASA (https://firms.modaps.eosdis.nasa.gov/api/map_key).

        Args:
            source: Nguồn NRT ('VIIRS_SNPP_NRT', 'VIIRS_NOAA20_NRT', 'VIIRS_NOAA21_NRT', 'MODIS_NRT').
            day_range: Số ngày lùi lại (1 đến 10 ngày).
            target_date: Ngày neo (YYYY-MM-DD), mặc định là ngày hôm nay UTC.
            output_name: Tên file đích tùy chọn.

        Returns:
            Path tới file CSV NRT được lưu.
        """
        if not self.map_key:
            logger.warning(
                "Chưa cấu hình FIRMS_MAP_KEY. Bạn có thể lấy MAP_KEY miễn phí tại: "
                "https://firms.modaps.eosdis.nasa.gov/api/map_key/ "
                "và đặt biến môi trường FIRMS_MAP_KEY."
            )
            return None

        day_range = min(max(1, day_range), 10)
        date_str = str(target_date or date.today())
        bbox_str = f"{self.bbox['min_lon']},{self.bbox['min_lat']},{self.bbox['max_lon']},{self.bbox['max_lat']}"

        url = FIRMS_AREA_API_TEMPLATE.format(
            map_key=self.map_key,
            source=source,
            bbox=bbox_str,
            day_range=day_range,
            date_str=date_str,
        )

        filename = output_name or f"nrt_{source.lower()}_{date_str}_{day_range}days.csv"
        dest_path = self.output_dir / filename

        logger.info(f"Đang gọi FIRMS NRT Area API: nguồn={source}, ngày={date_str}, số ngày={day_range}")
        try:
            resp = self.session.get(url, timeout=self.timeout)
            resp.raise_for_status()

            # Kiểm tra nội dung có phải CSV hợp lệ hay thông báo lỗi từ NASA
            text = resp.text.strip()
            if text.startswith("Invalid") or "Error" in text[:50]:
                logger.error(f"NASA FIRMS API trả về lỗi: {text[:200]}")
                return None

            dest_path.write_text(text, encoding="utf-8")
            logger.info(f"Lưu thành công NRT data: {dest_path.name} ({len(text.splitlines())} dòng)")
            return dest_path

        except Exception as exc:
            logger.error(f"Lỗi khi gọi FIRMS Area API: {exc}")
            return None

    def load_and_validate_dataframe(
        self,
        file_path: Union[str, Path],
        filter_bbox: bool = True,
        min_confidence: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Đọc và thẩm định chất lượng dữ liệu điểm nhiệt theo chuẩn nghiên cứu khoa học.

        Args:
            file_path: Đường dẫn file CSV.
            filter_bbox: Nếu True, lọc nghiêm ngặt các điểm nằm trong Bounding Box Việt Nam.
            min_confidence: Lọc theo độ tin cậy ('n'/'nominal', 'h'/'high'). None = giữ tất cả.

        Returns:
            pd.DataFrame đã được chuẩn hóa kiểu dữ liệu và tọa độ.
        """
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {p}")

        df = pd.read_csv(p)
        if df.empty:
            logger.warning(f"File rỗng: {p.name}")
            return df

        # Chuẩn hóa tên cột viết thường
        df.columns = [c.strip().lower() for c in df.columns]

        # Kiểm tra cột tọa độ bắt buộc
        if "latitude" not in df.columns or "longitude" not in df.columns:
            raise KeyError(f"File {p.name} thiếu cột 'latitude' hoặc 'longitude'. Có: {list(df.columns)}")

        # Ép kiểu dữ liệu tọa độ
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df = df.dropna(subset=["latitude", "longitude"])

        # Filter bounding box
        if filter_bbox:
            init_len = len(df)
            mask = (
                (df["latitude"] >= self.bbox["min_lat"])
                & (df["latitude"] <= self.bbox["max_lat"])
                & (df["longitude"] >= self.bbox["min_lon"])
                & (df["longitude"] <= self.bbox["max_lon"])
            )
            df = df[mask].copy()
            logger.info(f"Filtered BBOX {self.bbox['min_lat']}->{self.bbox['max_lat']}N, {self.bbox['min_lon']}->{self.bbox['max_lon']}E: {init_len:,} -> {len(df):,} fire points.")

        # Filter industrial/static fire points if 'type' column exists (0: presumed vegetation, 1: active volcano)
        if "type" in df.columns:
            before_type_filter = len(df)
            df = df[df["type"].isin([0, 1])].copy()
            logger.info(f"Filtered static/offshore points (type in [0, 1]): {before_type_filter:,} -> {len(df):,} points.")

        # Parse date
        if "acq_date" in df.columns:
            df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")

        # Confidence filter
        if min_confidence and "confidence" in df.columns:
            conf_series = df["confidence"].astype(str).str.lower().str.strip()
            if min_confidence.lower() in ("nominal", "n"):
                df = df[conf_series.isin(["n", "nominal", "h", "high"])].copy()
            elif min_confidence.lower() in ("high", "h"):
                df = df[conf_series.isin(["h", "high"])].copy()

        return df

    def download_range(
        self,
        start_year: int = 2018,
        end_year: Optional[int] = None,
        sensors: Optional[List[str]] = None,
        force_reload: bool = False,
    ) -> List[Path]:
        """
        Download multiple years and sensors sequentially (standardized >= 2018).

        Args:
            start_year: Beginning year (default: 2018).
            end_year: End year (default: current year).
            sensors: List of sensors ('viirs-snpp', 'viirs-noaa20').
            force_reload: Force re-download even if archive exists.

        Returns:
            List of downloaded file Paths.
        """
        end_year = end_year or date.today().year
        sensors = sensors or ["viirs-snpp", "viirs-noaa20"]
        years = list(range(start_year, end_year + 1))

        logger.info("=" * 70)
        logger.info(f"STARTING NASA FIRMS INGESTION FROM {start_year} TO {end_year}")
        logger.info(f"Region: {self.country} | BBOX: {self.bbox}")
        logger.info(f"Sensors: {sensors} | Output directory: {self.output_dir}")
        logger.info("=" * 70)

        results: List[Path] = []
        for year in years:
            for s in sensors:
                p = self.download_country_archive(year=year, sensor=s, force_reload=force_reload)
                if p:
                    results.append(p)
                time.sleep(0.5)

        logger.info("=" * 70)
        logger.info(f"FIRMS DOWNLOAD COMPLETED: {len(results)} archives ready.")
        logger.info("=" * 70)
        return results


def download_firms_vietnam(
    start_year: int = 2018,
    end_year: Optional[int] = None,
    output_dir: Optional[Union[str, Path]] = None,
    sensors: Optional[List[str]] = None,
) -> List[Path]:
    """Hàm tiện ích cấp cao để tải nhanh dữ liệu điểm cháy VIIRS cho Việt Nam."""
    downloader = FIRMSDownloader(output_dir=output_dir)
    return downloader.download_range(start_year=start_year, end_year=end_year, sensors=sensors)


# =====================================================================
# CLI Entrypoint
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="NASA FIRMS VIIRS 375m Downloader for Vietnam Wildfire Forecasting System"
    )
    parser.add_argument("--start-year", type=int, default=2018, help="Start year for data ingestion (>= 2018)")
    parser.add_argument("--end-year", type=int, default=datetime.utcnow().year, help="End year for data ingestion")
    parser.add_argument(
        "--sensors",
        type=str,
        default="viirs-snpp,viirs-noaa20",
        help="Comma-separated sensor list: viirs-snpp, viirs-noaa20, modis",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="storage/raw/firms",
        help="Target storage folder for active fire CSV archives",
    )
    parser.add_argument("--force", action="store_true", help="Force re-download even if local archive exists")
    parser.add_argument("--nrt", action="store_true", help="Fetch Near-Real-Time active fires via Area API")
    parser.add_argument("--nrt-days", type=int, default=7, help="Number of preceding days to fetch (1-10 days)")

    args = parser.parse_args()
    sensors_list = [s.strip().lower() for s in args.sensors.split(",") if s.strip()]

    downloader = FIRMSDownloader(output_dir=args.output_dir)

    if args.nrt:
        logger.info("Executing Mode: NRT Area API Download...")
        downloader.download_nrt_area(day_range=args.nrt_days)
    else:
        logger.info(f"Executing Mode: Historical Archive Download from {args.start_year} to {args.end_year}...")
        downloader.download_range(
            start_year=args.start_year,
            end_year=args.end_year,
            sensors=sensors_list,
            force_reload=args.force,
        )


if __name__ == "__main__":
    main()
