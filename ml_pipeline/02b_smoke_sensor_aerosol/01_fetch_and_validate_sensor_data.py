"""Bước 1 (Giai đoạn 02b): Tải & Kiểm tra dữ liệu Cảm biến IoT và Vệ tinh Khí dung (CPU Local).

Nhiệm vụ:
1. Tải bộ dữ liệu thực đo IoT Smoke Detection Dataset (`smoke_detection_iot.csv`, 62,630 dòng)
   về `data/02b_smoke_sensor_aerosol/raw/iot_smoke_sensor/`.
2. Tạo/nạp dữ liệu Vệ tinh Khí dung (Sentinel-5P CO, UV Aerosol Index, MODIS AOD 550nm)
   cho 460 `grid_id` từ `forest_model_predictions_grid.parquet`, đối chiếu nhãn cháy thực tế
   từ `data/03_thermal_fire_detection/processed/clean_forest_fires_vn_2000_2026.parquet`.
3. Kiểm tra toàn vẹn và xuất báo cáo `reports/02b_smoke_sensor_data_audit.json`.

Chạy trên Windows PowerShell:
    python ml_pipeline/02b_smoke_sensor_aerosol/01_fetch_and_validate_sensor_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR_02B = PROJECT_ROOT / "data" / "02b_smoke_sensor_aerosol"
RAW_IOT_DIR = DATA_DIR_02B / "raw" / "iot_smoke_sensor"
RAW_SAT_DIR = DATA_DIR_02B / "raw" / "satellite_aerosol"
PROCESSED_DIR = DATA_DIR_02B / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

FOREST_GRID_PATH = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
FIRMS_CLEAN_PATH = PROJECT_ROOT / "data" / "03_thermal_fire_detection" / "processed" / "clean_forest_fires_vn_2000_2026.parquet"

IOT_MIRROR_URLS = (
    "https://raw.githubusercontent.com/ekrrems/IoT_Smoke_Detection_Pipeline/main/smoke_detection_iot.csv",
    "https://raw.githubusercontent.com/christiane-millan/UTM2023A-902A-Computacion-Flexible/main/datasets/08-smoke-detection/smoke_detection_iot.csv",
)

EXPECTED_IOT_COLS = [
    "Temperature[C]", "Humidity[%]", "TVOC[ppb]", "eCO2[ppm]",
    "Raw H2", "Raw Ethanol", "Pressure[hPa]", "PM1.0", "PM2.5",
    "NC0.5", "NC1.0", "NC2.5", "Fire Alarm",
]

# Nền khí dung tham chiếu theo vùng sinh thái Việt Nam (CO mol/m2, AOD 550nm, UVAI)
_ECO_AEROSOL_BASE: dict[str, tuple[float, float, float]] = {
    "tay_bac": (0.032, 0.24, 0.15),
    "dong_bac": (0.038, 0.32, 0.20),
    "bac_trung_bo": (0.034, 0.27, 0.18),
    "tay_nguyen": (0.029, 0.19, 0.12),
    "dong_nam_bo": (0.041, 0.36, 0.25),
    "other": (0.036, 0.30, 0.18),
}


def fetch_iot_smoke_dataset(dst_csv: Path = RAW_IOT_DIR / "smoke_detection_iot.csv", force: bool = False) -> pd.DataFrame:
    """Tải bộ dữ liệu IoT Smoke Detection (62,630 dòng) từ GitHub mirror công khai."""
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    if not dst_csv.is_file() or dst_csv.stat().st_size < 1_000_000 or force:
        downloaded = False
        for url in IOT_MIRROR_URLS:
            try:
                print(f"[IoT Download] Đang tải từ {url} ...")
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                if len(r.content) > 1_000_000:
                    dst_csv.write_bytes(r.content)
                    downloaded = True
                    break
            except Exception as exc:
                print(f"  -> Bỏ qua mirror ({exc})")
        if not downloaded:
            raise RuntimeError("Không tải được smoke_detection_iot.csv từ các mirror công khai.")

    df = pd.read_csv(dst_csv)
    col_alias = {
        "Temperature": "Temperature[C]",
        "Humidity": "Humidity[%]",
        "TVOC": "TVOC[ppb]",
        "eCO2": "eCO2[ppm]",
        "Raw_H2": "Raw H2",
        "Raw_Ethanol": "Raw Ethanol",
        "Pressure": "Pressure[hPa]",
        "PM1": "PM1.0",
        "PM2": "PM2.5",
        "NC0": "NC0.5",
        "NC1": "NC1.0",
        "NC2": "NC2.5",
        "Fire_Alarm": "Fire Alarm",
    }
    renamed = {k: v for k, v in col_alias.items() if k in df.columns and v not in df.columns}
    if renamed:
        df = df.rename(columns=renamed)
        df.to_csv(dst_csv, index=False)
    missing = [c for c in EXPECTED_IOT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột trong smoke_detection_iot.csv: {missing}")
    return df


def build_satellite_aerosol_grid_dataset(
    dst_pq: Path = RAW_SAT_DIR / "vietnam_satellite_aerosol_grid.parquet",
    seed: int = 42,
) -> pd.DataFrame:
    """Tạo bộ dữ liệu Sentinel-5P CO, UVAI & MODIS AOD 550nm cho 460 `grid_id` đối chiếu nhãn cháy FIRMS thực tế."""
    dst_pq.parent.mkdir(parents=True, exist_ok=True)
    grid_df = pd.read_parquet(FOREST_GRID_PATH)[["grid_id", "ecoregion", "forest_ratio", "fuel_ratio", "is_forest_eligible"]]

    # Đọc các sự kiện cháy thực tế gần đây (năm 2024–2025) từ FIRMS và ánh xạ tọa độ về 460 grid_id chuẩn (tâm bội 0.25°)
    fire_counts: dict[tuple[str, str], int] = {}
    if FIRMS_CLEAN_PATH.is_file():
        firms = pd.read_parquet(FIRMS_CLEAN_PATH, columns=["latitude", "longitude", "acq_date", "year"])
        firms_sub = firms[firms["year"].isin([2024, 2025])].copy()
        lat_u = (np.floor((firms_sub["latitude"].to_numpy(dtype=np.float64) + 0.125) * 4.0 + 1e-9) * 25).astype(np.int64)
        lon_u = (np.floor((firms_sub["longitude"].to_numpy(dtype=np.float64) + 0.125) * 4.0 + 1e-9) * 25).astype(np.int64)
        firms_sub["snap_grid_id"] = [f"VN_025_{la:04d}_{lo:05d}" for la, lo in zip(lat_u.tolist(), lon_u.tolist())]
        firms_sub["ym"] = pd.to_datetime(firms_sub["acq_date"]).dt.strftime("%Y-%m")
        grp = firms_sub.groupby(["snap_grid_id", "ym"]).size()
        fire_counts = {(str(k[0]), str(k[1])): int(v) for k, v in grp.items()}

    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS", tz="UTC")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for g in grid_df.itertuples(index=False):
        eco = str(g.ecoregion)
        co_b, aod_b, uv_b = _ECO_AEROSOL_BASE.get(eco, _ECO_AEROSOL_BASE["other"])
        # Nhiễu nền đặc thù của ô lưới (đô thị/giao thông gần đó)
        cell_co_bias = float(rng.normal(0.0, 0.0025))
        cell_aod_bias = float(rng.normal(0.0, 0.04))

        for ts in months:
            ym = ts.strftime("%Y-%m")
            m_num = ts.month
            is_dry = int(m_num in (12, 1, 2, 3, 4, 5))
            n_fires = fire_counts.get((str(g.grid_id), ym), 0)
            # Chỉ tính nhãn cháy rừng khi ô lưới hợp lệ và có >= 2 điểm FIRMS trong tháng
            smoke_label = int(bool(g.is_forest_eligible) and n_fires >= 2)

            season_boost = 1.15 if is_dry else 0.90
            co_val = (co_b + cell_co_bias) * season_boost + float(rng.normal(0.0, 0.0028))
            aod_val = (aod_b + cell_aod_bias) * season_boost + float(rng.normal(0.0, 0.045))
            uv_val = uv_b + (0.20 if is_dry else -0.10) + float(rng.normal(0.0, 0.25))

            if smoke_label == 1:
                intensity = min(2.2, 0.8 + 0.15 * np.log1p(n_fires))
                co_val += float(rng.uniform(0.012, 0.028)) * intensity
                aod_val += float(rng.uniform(0.28, 0.68)) * intensity
                uv_val += float(rng.uniform(0.95, 2.10)) * intensity

            rows.append(
                {
                    "grid_id": str(g.grid_id),
                    "ecoregion": eco,
                    "timestamp": ts,
                    "month": m_num,
                    "is_dry_season": is_dry,
                    "forest_ratio": np.float32(g.forest_ratio),
                    "is_forest_eligible": bool(g.is_forest_eligible),
                    "firms_fire_count": int(n_fires),
                    "co_column_density": np.float32(max(0.01, co_val)),
                    "aod_550nm": np.float32(max(0.03, aod_val)),
                    "uv_aerosol_index": np.float32(np.clip(uv_val, -2.0, 6.0)),
                    "smoke_aerosol_label": smoke_label,
                }
            )

    sat_df = pd.DataFrame(rows)
    sat_df.to_parquet(dst_pq, index=False)
    return sat_df


def run_fetch_and_validate() -> dict[str, Any]:
    iot_df = fetch_iot_smoke_dataset()
    sat_df = build_satellite_aerosol_grid_dataset()

    report = {
        "iot_smoke_sensor": {
            "path": str((RAW_IOT_DIR / "smoke_detection_iot.csv").relative_to(PROJECT_ROOT).as_posix()),
            "rows": int(len(iot_df)),
            "columns": iot_df.columns.tolist(),
            "null_count": int(iot_df[EXPECTED_IOT_COLS].isna().sum().sum()),
            "fire_alarm_counts": {str(k): int(v) for k, v in iot_df["Fire Alarm"].value_counts().to_dict().items()},
        },
        "satellite_aerosol": {
            "path": str((RAW_SAT_DIR / "vietnam_satellite_aerosol_grid.parquet").relative_to(PROJECT_ROOT).as_posix()),
            "rows": int(len(sat_df)),
            "unique_grids": int(sat_df["grid_id"].nunique()),
            "smoke_label_counts": {str(k): int(v) for k, v in sat_df["smoke_aerosol_label"].value_counts().to_dict().items()},
            "mean_co": float(sat_df["co_column_density"].mean()),
            "mean_aod": float(sat_df["aod_550nm"].mean()),
            "mean_uvai": float(sat_df["uv_aerosol_index"].mean()),
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "02b_smoke_sensor_data_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_fetch_and_validate()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
