"""ml_pipeline/01_ingestion/crawl_era5_vn.py
------------------------------------------
Script tải dữ liệu tái phân tích khí tượng ERA5-Land (0.1° ~ 9km) khu vực Việt Nam
giai đoạn 2000–2026 qua Copernicus CDS API (`cdsapi`).

Hướng dẫn cấu hình API Key Copernicus CDS trước khi chạy:
1. Đăng ký tài khoản miễn phí tại: https://cds.climate.copernicus.eu/
2. Lấy Personal Access Token tại trang Profile.
3. Tạo file `~/.cdsapirc` (Windows: `C:\\Users\\<User>\\.cdsapirc`) với nội dung:
       url: https://cds.climate.copernicus.eu/api
       key: <YOUR_PERSONAL_ACCESS_TOKEN>
4. Cài đặt `pip install cdsapi` và chạy:
       python -m ml_pipeline.01_ingestion.crawl_era5_vn
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ml_pipeline.core.config.settings import DATA_DIR

ERA5_OUT_DIR = DATA_DIR / "04_weather_risk_forecasting" / "raw" / "era5_land_2000_2026"
VN_AREA = [24.0, 102.0, 8.0, 110.0]  # [North, West, South, East]
ERA5_VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation",
    "surface_solar_radiation_downwards",
]


def crawl_era5_year(client, year: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"era5_land_vn_{year}.nc"
    if target.is_file() and target.stat().st_size > 1024:
        print(f"[SKIP] {target.name} đã tồn tại.")
        return target

    print(f"[DOWNLOAD] ERA5-Land Vietnam năm {year} -> {target.name}")
    client.retrieve(
        "reanalysis-era5-land",
        {
            "variable": ERA5_VARIABLES,
            "year": str(year),
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": ["06:00", "09:00"],
            "area": VN_AREA,
            "data_format": "netcdf",
        },
        str(target),
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl ERA5-Land Vietnam (2000-2026)")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2026)
    args = parser.parse_args()

    cdsapirc = Path.home() / ".cdsapirc"
    if not cdsapirc.is_file():
        print(f"[INFO] Chưa tìm thấy {cdsapirc}. Hãy tạo file ~/.cdsapirc với url & key của Copernicus CDS.")
        return

    import cdsapi

    client = cdsapi.Client()
    for yr in range(args.start_year, args.end_year + 1):
        crawl_era5_year(client, yr, ERA5_OUT_DIR)


if __name__ == "__main__":
    main()
