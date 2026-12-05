"""ml_pipeline/02_features/era5_grid_loader.py
--------------------------------------------
Giải nén & đọc chuẩn dữ liệu ERA5-Land (`2000–2026`, dạng gói nén ZIP chứa NetCDF)
bằng `xarray` + `h5netcdf`, đồng thời xây dựng lưới không gian chuẩn `0.1° x 0.1°`
phủ Việt Nam + vùng đệm biên giới 20km.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Iterator

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Point

from ml_pipeline.core.config.settings import DATA_DIR, VIETNAM_FOREST_ECOREGIONS

ERA5_DIR = DATA_DIR / "04_weather_risk_forecasting" / "raw" / "era5_land_2000_2026"
GADM_ZIP_PATH = DATA_DIR / "04_weather_risk_forecasting" / "raw" / "admin" / "gadm41_VNM_1.json.zip"


def build_vietnam_01_grid(
    lats_1d: np.ndarray,
    lons_1d: np.ndarray,
    border_buffer_deg: float = 0.18,  # ~20km
) -> pd.DataFrame:
    """Tạo lưới `0.1° x 0.1°` gắn cờ `is_vietnam_mainland`, `in_border_buffer_20km`, `ecoregion`."""
    gadm = gpd.read_file(f"zip://{GADM_ZIP_PATH}")
    vn_union = gadm.geometry.unary_union
    vn_buffered = vn_union.buffer(border_buffer_deg)

    lon_grid, lat_grid = np.meshgrid(lons_1d, lats_1d)
    flat_lats = np.round(lat_grid.ravel(), 2)
    flat_lons = np.round(lon_grid.ravel(), 2)

    pts = gpd.GeoSeries([Point(lo, la) for la, lo in zip(flat_lats, flat_lons)], crs="EPSG:4326")
    in_mainland = pts.within(vn_union).to_numpy()
    in_buffer = pts.within(vn_buffered).to_numpy()

    df = pd.DataFrame({"lat": flat_lats, "lon": flat_lons})
    df["is_vietnam_mainland"] = in_mainland
    df["in_vn_or_20km_buffer"] = in_buffer
    df = df[df["in_vn_or_20km_buffer"]].reset_index(drop=True)

    eco = np.full(len(df), "other", dtype=object)
    for key, info in VIETNAM_FOREST_ECOREGIONS.items():
        lo0, la0, lo1, la1 = info["bbox"]
        m = (df["lat"] >= la0) & (df["lat"] <= la1) & (df["lon"] >= lo0) & (df["lon"] <= lo1)
        eco[m] = key
    df["ecoregion"] = eco
    df["grid_id_01"] = [
        f"VN_010_{int(round(la * 100)):04d}_{int(round(lo * 100)):05d}"
        for la, lo in zip(df["lat"], df["lon"])
    ]
    return df


def iter_era5_yearly_datasets(start_year: int = 2000, end_year: int = 2026) -> Iterator[tuple[int, xr.Dataset]]:
    """Mở từng file `era5_land_vn_YYYY.nc` (tự động giải nén ZIP nếu cần) và đóng an toàn sau yield."""
    for yr in range(start_year, end_year + 1):
        nc_path = ERA5_DIR / f"era5_land_vn_{yr}.nc"
        if not nc_path.is_file():
            continue
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"era5_{yr}_"))
        ds = None
        try:
            if zipfile.is_zipfile(nc_path):
                with zipfile.ZipFile(nc_path, "r") as zf:
                    zf.extractall(tmp_dir)
                nc_files = sorted(tmp_dir.glob("*.nc"))
            elif nc_path.open("rb").read(2) == b"PK":
                subprocess.run(["tar", "-xf", str(nc_path), "-C", str(tmp_dir)], capture_output=True)
                nc_files = sorted(tmp_dir.glob("*.nc"))
            else:
                nc_files = [nc_path]
            ds = xr.open_mfdataset(nc_files, engine="h5netcdf")
            yield yr, ds
        finally:
            if ds is not None:
                ds.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)
