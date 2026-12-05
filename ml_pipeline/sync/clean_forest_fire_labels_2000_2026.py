"""ml_pipeline/sync/clean_forest_fire_labels_2000_2026.py
--------------------------------------------------------
Pipeline Lọc sạch & Hợp nhất Nhãn Cháy Rừng Việt Nam giai đoạn 2000–2026 (~10.89 triệu điểm thô):
1. Bước lọc 1 (Chất lượng cảm biến): Loại bỏ `confidence == 'l'` (VIIRS) và `confidence < 30` (MODIS).
2. Bước lọc 2 (Nhiễu công nghiệp & Đô thị/Nông nghiệp): Loại bỏ các điểm thuộc `confirmed_negative_sources`
   trong `configs/regions_vn.yaml` và lớp phủ đất nông nghiệp/đô thị (Class 40, 50) trên `ESA WorldCover 10m`.
3. Bước lọc 3 (Xác thực biến động rừng 2000–2026): Kết hợp `ESA WorldCover 10m` (Class 10, 95) và
   `Hansen GFC 2024` (`treecover2000`, `lossyear`, `gain`) để đảm bảo điểm cháy năm `Y` thực sự nằm trên rừng tại năm `Y`.
4. Bước lọc 4 (Hợp nhất đa nguồn không khuyết ngày):
   - 2000–2011: MODIS (`MODIS_ARCHIVE`)
   - 2012–2026: VIIRS 375m (`VIIRS_375M`) + tự động dùng MODIS lấp đầy ngày khuyết (`MODIS_GAP_FILL`).
5. Xuất file sạch `data/03_thermal_fire_detection/processed/clean_forest_fires_vn_2000_2026.parquet`
   và báo cáo thống kê JSON `clean_forest_fires_summary.json`.

Chạy độc lập:
    python -m ml_pipeline.sync.clean_forest_fire_labels_2000_2026
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import yaml

from ml_pipeline.core.config.settings import DATA_DIR, PROJECT_ROOT, VIETNAM_FOREST_ECOREGIONS

MODIS_RAW_PATH = DATA_DIR / "03_thermal_fire_detection" / "raw" / "modis_2000_2026" / "modis_vnm_2000_2026.parquet"
VIIRS_RAW_PATH = DATA_DIR / "03_thermal_fire_detection" / "raw" / "viirs_2012_2026" / "viirs_vnm_2012_2026.parquet"
WORLDCOVER_DIR = DATA_DIR / "01_forest_segmentation" / "raw" / "worldcover_10m"
HANSEN_DIR = DATA_DIR / "01_forest_segmentation" / "raw" / "hansen_gfc_2000_2025"
OUT_DIR = DATA_DIR / "03_thermal_fire_detection" / "processed"
OUT_PARQUET = OUT_DIR / "clean_forest_fires_vn_2000_2026.parquet"
OUT_SUMMARY = OUT_DIR / "clean_forest_fires_summary.json"
REGIONS_YAML = PROJECT_ROOT / "configs" / "regions_vn.yaml"


def filter_sensor_confidence(df: pd.DataFrame, sensor: str) -> pd.DataFrame:
    """Bước 1: Lọc bỏ điểm cháy độ tin cậy thấp (`confidence == 'l'` hoặc `< 30`)."""
    conf = df["confidence"].astype(str).str.strip().str.lower()
    if sensor == "VIIRS":
        mask = conf != "l"
    else:
        num_conf = pd.to_numeric(conf, errors="coerce")
        mask = (num_conf >= 30.0) | conf.isin(["n", "h", "nominal", "high"])
    return df[mask].copy()


def flag_industrial_noise(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Bước 2a: Vectorized Haversine kiểm tra nguồn nhiệt công nghiệp từ `configs/regions_vn.yaml`."""
    cfg = yaml.safe_load(REGIONS_YAML.read_text(encoding="utf-8"))
    sources = cfg.get("confirmed_negative_sources", [])
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    is_noise = np.zeros(len(lats), dtype=bool)
    for src in sources:
        s_lat = np.radians(float(src["lat"]))
        s_lon = np.radians(float(src["lon"]))
        dlat = lat_r - s_lat
        dlon = lon_r - s_lon
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r) * np.cos(s_lat) * np.sin(dlon / 2.0) ** 2
        dist_km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        is_noise |= dist_km <= float(src.get("radius_km", 5.0))
    return is_noise


def sample_worldcover_classes(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Bước 2b: Lấy mẫu nhanh lớp phủ ESA WorldCover 10m theo từng tile 3x3 độ."""
    wc_vals = np.zeros(len(lats), dtype=np.uint8)
    tile_lat = (np.floor(lats / 3.0) * 3).astype(int)
    tile_lon = (np.floor(lons / 3.0) * 3).astype(int)
    unique_tiles = set(zip(tile_lat.tolist(), tile_lon.tolist()))

    for t_lat, t_lon in unique_tiles:
        tif_path = WORLDCOVER_DIR / f"ESA_WorldCover_10m_2021_v200_N{t_lat:02d}E{t_lon:03d}_Map.tif"
        if not tif_path.is_file():
            continue
        idx = np.where((tile_lat == t_lat) & (tile_lon == t_lon))[0]
        if len(idx) == 0:
            continue
        with rasterio.open(tif_path) as ds:
            arr = ds.read(1)
            inv = ~ds.transform
            cols_f, rows_f = inv * (lons[idx], lats[idx])
            rows = np.clip(np.floor(rows_f).astype(np.int64), 0, ds.height - 1)
            cols = np.clip(np.floor(cols_f).astype(np.int64), 0, ds.width - 1)
            wc_vals[idx] = arr[rows, cols]
    return wc_vals


def sample_hansen_layers(lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bước 3: Lấy mẫu nhanh Hansen GFC 2024 (`treecover2000`, `lossyear`, `gain`) theo tile 10x10 độ."""
    n = len(lats)
    tc2000 = np.zeros(n, dtype=np.uint8)
    lossyear = np.zeros(n, dtype=np.uint8)
    gain = np.zeros(n, dtype=np.uint8)

    # Tile Hansen 10N_100E (0..10N), 20N_100E (10..20N), 30N_100E (20..30N)
    tile_tags = np.where(lats < 10.0, "10N_100E", np.where(lats < 20.0, "20N_100E", "30N_100E"))
    for tag in ("10N_100E", "20N_100E", "30N_100E"):
        idx = np.where(tile_tags == tag)[0]
        if len(idx) == 0:
            continue
        for layer_name, out_arr in (("treecover2000", tc2000), ("lossyear", lossyear), ("gain", gain)):
            tif_path = HANSEN_DIR / f"Hansen_GFC-2024-v1.12_{layer_name}_{tag}.tif"
            if not tif_path.is_file():
                continue
            with rasterio.open(tif_path) as ds:
                arr = ds.read(1)
                inv = ~ds.transform
                cols_f, rows_f = inv * (lons[idx], lats[idx])
                rows = np.clip(np.floor(rows_f).astype(np.int64), 0, ds.height - 1)
                cols = np.clip(np.floor(cols_f).astype(np.int64), 0, ds.width - 1)
                out_arr[idx] = arr[rows, cols]
    return tc2000, lossyear, gain


def assign_ecoregion(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Gán 5 vùng sinh thái rừng Việt Nam cho từng điểm cháy."""
    regions = np.full(len(lats), "other", dtype=object)
    for key, info in VIETNAM_FOREST_ECOREGIONS.items():
        lon_min, lat_min, lon_max, lat_max = info["bbox"]
        m = (lats >= lat_min) & (lats <= lat_max) & (lons >= lon_min) & (lons <= lon_max)
        regions[m] = key
    return regions


def run_clean_pipeline() -> dict[str, Any]:
    """Thực thi trọn vẹn 4 bước lọc sạch & hợp nhất nhãn cháy rừng 2000–2026."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keep_cols = ["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence", "daynight"]

    modis_raw = pd.read_parquet(MODIS_RAW_PATH, columns=keep_cols)
    viirs_raw = pd.read_parquet(VIIRS_RAW_PATH, columns=keep_cols)
    n_modis_raw, n_viirs_raw = len(modis_raw), len(viirs_raw)
    total_raw = n_modis_raw + n_viirs_raw

    # Bước 1: Lọc độ tin cậy cảm biến
    modis_c = filter_sensor_confidence(modis_raw, "MODIS")
    viirs_c = filter_sensor_confidence(viirs_raw, "VIIRS")
    removed_low_conf = total_raw - (len(modis_c) + len(viirs_c))

    # Bước 4 (ưu tiên hợp nhất nguồn theo giai đoạn để tránh trùng lặp MODIS/VIIRS 2012-2026)
    modis_c["year"] = pd.to_datetime(modis_c["acq_date"]).dt.year
    viirs_c["year"] = pd.to_datetime(viirs_c["acq_date"]).dt.year

    modis_pre2012 = modis_c[modis_c["year"] <= 2011].copy()
    modis_pre2012["sensor_source"] = "MODIS_ARCHIVE"

    viirs_main = viirs_c[viirs_c["year"] >= 2012].copy()
    viirs_main["sensor_source"] = "VIIRS_375M"
    viirs_dates = set(viirs_main["acq_date"].astype(str).unique())

    modis_gap = modis_c[(modis_c["year"] >= 2012) & (~modis_c["acq_date"].astype(str).isin(viirs_dates))].copy()
    modis_gap["sensor_source"] = "MODIS_GAP_FILL"

    merged = pd.concat([modis_pre2012, viirs_main, modis_gap], ignore_index=True)
    merged = merged.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"]).reset_index(drop=True)
    n_after_merge = len(merged)

    lats = merged["latitude"].to_numpy(dtype=np.float64)
    lons = merged["longitude"].to_numpy(dtype=np.float64)

    # Bước 2: Lọc nhiễu công nghiệp & lớp đất nông nghiệp/đô thị (WorldCover 40, 50)
    noise_mask = flag_industrial_noise(lats, lons)
    wc_class = sample_worldcover_classes(lats, lons)
    urban_crop_mask = np.isin(wc_class, [40, 50])

    # Bước 3: Xác thực biến động rừng theo từng năm 2000–2026 (WorldCover + Hansen GFC)
    tc2000, lossyear, gain = sample_hansen_layers(lats, lons)
    years = merged["year"].to_numpy(dtype=np.int32)
    wc_forest = np.isin(wc_class, [10, 95])
    hansen_base_forest = (tc2000 >= 30) | (gain == 1)
    not_lost_before_fire = (lossyear == 0) | ((2000 + lossyear.astype(np.int32)) >= years)
    is_forest_at_year = (wc_forest | hansen_base_forest) & not_lost_before_fire

    keep_mask = (~noise_mask) & (~urban_crop_mask) & is_forest_at_year
    clean_df = merged[keep_mask].copy()
    clean_df["wc_class"] = wc_class[keep_mask]
    clean_df["treecover2000"] = tc2000[keep_mask]
    clean_df["lossyear"] = lossyear[keep_mask]
    clean_df["ecoregion"] = assign_ecoregion(
        clean_df["latitude"].to_numpy(),
        clean_df["longitude"].to_numpy(),
    )
    clean_df["grid_id"] = [
        f"VN_025_{int(round((round((la - 0.125) / 0.25) * 0.25 + 0.125) * 100)):04d}_"
        f"{int(round((round((lo - 0.125) / 0.25) * 0.25 + 0.125) * 100)):05d}"
        for la, lo in zip(clean_df["latitude"], clean_df["longitude"])
    ]
    clean_df.to_parquet(OUT_PARQUET, index=False)

    summary = {
        "raw_counts": {"modis": n_modis_raw, "viirs": n_viirs_raw, "total_raw": total_raw},
        "filtering_funnel": {
            "removed_low_confidence": int(removed_low_conf),
            "after_sensor_merge_and_dedup": int(n_after_merge),
            "removed_industrial_noise": int(noise_mask.sum()),
            "removed_urban_cropland_wc": int((~noise_mask & urban_crop_mask).sum()),
            "removed_non_forest_or_prior_loss": int((~noise_mask & ~urban_crop_mask & ~is_forest_at_year).sum()),
            "final_clean_forest_fires": int(len(clean_df)),
        },
        "by_sensor_source": clean_df["sensor_source"].value_counts().to_dict(),
        "by_ecoregion": clean_df["ecoregion"].value_counts().to_dict(),
        "by_year": {str(k): int(v) for k, v in clean_df["year"].value_counts().sort_index().items()},
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_clean_pipeline()
    print(json.dumps(res, ensure_ascii=False, indent=2))
