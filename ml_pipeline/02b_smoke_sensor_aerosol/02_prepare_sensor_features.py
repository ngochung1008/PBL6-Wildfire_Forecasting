"""Bước 2 (Giai đoạn 02b): Chuẩn hóa Đặc trưng Cảm biến IoT & Z-score Khí dung Vệ tinh.

Nhiệm vụ:
1. Chuẩn hóa đặc trưng IoT (`processed/iot_features.parquet`):
   - `pm25_pm10_ratio`, `nc_fine_ratio`, `tvoc_log1p`, `eco2_excess`,
     `delta_tvoc`, `delta_eco2`, `delta_pm25` (biến thiên tức thời so với cửa sổ trượt 5 mẫu).
   - Chia `train / val / test` (70/15/15) theo thứ tự thời gian `UTC` chống rò rỉ.
2. Chuẩn hóa đặc trưng Vệ tinh Khí dung (`processed/satellite_aerosol_features.parquet`):
   - Tính Z-score anomaly theo nền `(ecoregion, is_dry_season)` cho CO, AOD 550nm, UVAI (`co_z`, `aod_z`, `uvai_z`)
     và chỉ số tổng hợp `aerosol_smoke_index`, `co_x_uvai_z`.
   - Chia `train / val / test` theo `grid_id` phân tầng theo vùng sinh thái.
3. Cung cấp hàm hợp nhất `merge_dual_or_fallback(...)` xử lý khuyết trạm IoT (`dual_sat_iot` vs `satellite_only`).

Chạy trên Windows PowerShell:
    python ml_pipeline/02b_smoke_sensor_aerosol/02_prepare_sensor_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR_02B = PROJECT_ROOT / "data" / "02b_smoke_sensor_aerosol"
RAW_IOT_CSV = DATA_DIR_02B / "raw" / "iot_smoke_sensor" / "smoke_detection_iot.csv"
RAW_SAT_PQ = DATA_DIR_02B / "raw" / "satellite_aerosol" / "vietnam_satellite_aerosol_grid.parquet"
PROCESSED_DIR = DATA_DIR_02B / "processed"

IOT_FEATURE_COLS = [
    "Temperature[C]", "Humidity[%]", "TVOC[ppb]", "eCO2[ppm]",
    "Raw H2", "Raw Ethanol", "Pressure[hPa]", "PM1.0", "PM2.5",
    "pm25_pm10_ratio", "nc_fine_ratio", "tvoc_log1p", "eco2_excess",
    "delta_tvoc", "delta_eco2", "delta_pm25",
]

SAT_FEATURE_COLS = [
    "co_column_density", "aod_550nm", "uv_aerosol_index",
    "co_z", "aod_z", "uvai_z", "co_x_uvai_z", "aerosol_smoke_index",
    "is_dry_season", "forest_ratio",
]


def prepare_iot_features(
    raw_csv: Path = RAW_IOT_CSV,
    out_pq: Path = PROCESSED_DIR / "iot_features.parquet",
) -> pd.DataFrame:
    """Tạo đặc trưng tỷ số hạt bụi, log TVOC, eCO2 vượt nền và biến thiên cửa sổ trượt cho tập IoT."""
    df = pd.read_csv(raw_csv)
    col_alias = {
        "Temperature": "Temperature[C]", "Humidity": "Humidity[%]", "TVOC": "TVOC[ppb]", "eCO2": "eCO2[ppm]",
        "Raw_H2": "Raw H2", "Raw_Ethanol": "Raw Ethanol", "Pressure": "Pressure[hPa]",
        "PM1": "PM1.0", "PM2": "PM2.5", "NC0": "NC0.5", "NC1": "NC1.0", "NC2": "NC2.5", "Fire_Alarm": "Fire Alarm",
    }
    df = df.rename(columns={k: v for k, v in col_alias.items() if k in df.columns and v not in df.columns})
    if "UTC" in df.columns:
        df = df.sort_values("UTC").reset_index(drop=True)

    df["pm25_pm10_ratio"] = (df["PM2.5"] / np.maximum(df["PM1.0"], 1e-3)).astype(np.float32)
    df["nc_fine_ratio"] = (df["NC0.5"] / np.maximum(df["NC1.0"] + df["NC2.5"], 1e-3)).astype(np.float32)
    df["tvoc_log1p"] = np.log1p(np.clip(df["TVOC[ppb]"], 0.0, None)).astype(np.float32)
    df["eco2_excess"] = (df["eCO2[ppm]"] - 400.0).astype(np.float32)

    # Biến thiên tức thời so với trung bình trượt 5 bước trước đó (shift(1) để không rò rỉ)
    df["delta_tvoc"] = (df["TVOC[ppb]"] - df["TVOC[ppb]"].rolling(5, min_periods=1).mean().shift(1).fillna(df["TVOC[ppb]"])).astype(np.float32)
    df["delta_eco2"] = (df["eCO2[ppm]"] - df["eCO2[ppm]"].rolling(5, min_periods=1).mean().shift(1).fillna(df["eCO2[ppm]"])).astype(np.float32)
    df["delta_pm25"] = (df["PM2.5"] - df["PM2.5"].rolling(5, min_periods=1).mean().shift(1).fillna(df["PM2.5"])).astype(np.float32)

    # Chia theo khối thời gian liên tiếp (500 mẫu/khối) phân tầng theo nhãn Fire Alarm để tránh rò rỉ 1Hz
    # và đảm bảo cả 3 tập train/val/test đều có đủ 2 lớp (0 và 1).
    block_size = 500
    df["_block_id"] = np.arange(len(df)) // block_size
    block_stats = df.groupby("_block_id")["Fire Alarm"].mean().reset_index()
    block_stats["is_pos_block"] = (block_stats["Fire Alarm"] >= 0.5).astype(int)

    rng = np.random.default_rng(42)
    block_split: dict[int, str] = {}
    for _, grp in block_stats.groupby("is_pos_block"):
        bids = grp["_block_id"].to_numpy().copy()
        rng.shuffle(bids)
        nb = len(bids)
        n_tr = max(1, int(round(0.70 * nb)))
        n_va = max(1, int(round(0.15 * nb)))
        for idx, bid in enumerate(bids):
            block_split[int(bid)] = "train" if idx < n_tr else ("val" if idx < n_tr + n_va else "test")

    df["split"] = df["_block_id"].map(block_split).fillna("train")
    df = df.drop(columns=["_block_id"])

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)
    return df


def prepare_satellite_aerosol_features(
    raw_pq: Path = RAW_SAT_PQ,
    out_pq: Path = PROCESSED_DIR / "satellite_aerosol_features.parquet",
    seed: int = 42,
) -> pd.DataFrame:
    """Tính Z-score anomaly theo nền `(ecoregion, is_dry_season)` cho CO, AOD 550nm, UVAI."""
    df = pd.read_parquet(raw_pq).copy()

    # Chia theo grid_id phân tầng theo ecoregion chống rò rỉ không gian trước khi tính stats
    rng = np.random.default_rng(seed)
    grid_eco = df[["grid_id", "ecoregion"]].drop_duplicates("grid_id")
    grid_split: dict[str, str] = {}
    for _, grp in grid_eco.groupby("ecoregion"):
        gids = grp["grid_id"].tolist()
        rng.shuffle(gids)
        n = len(gids)
        n_tr = max(1, int(round(0.70 * n)))
        n_va = max(1, int(round(0.15 * n))) if n >= 3 else 0
        for idx, gid in enumerate(gids):
            grid_split[gid] = "train" if idx < n_tr else ("val" if idx < n_tr + n_va else "test")
    df["split"] = df["grid_id"].map(grid_split).fillna("train")

    # Chỉ tính mean/std nền từ tập train để chống data leakage
    tr_df = df[df["split"] == "train"]
    for col, z_name in (("co_column_density", "co_z"), ("aod_550nm", "aod_z"), ("uv_aerosol_index", "uvai_z")):
        stats = tr_df.groupby(["ecoregion", "is_dry_season"])[col].agg(["mean", "std"]).reset_index()
        stats = stats.rename(columns={"mean": f"_{col}_mu", "std": f"_{col}_sd"})
        df = df.merge(stats, on=["ecoregion", "is_dry_season"], how="left")
        sd = np.maximum(df[f"_{col}_sd"].fillna(1.0), 1e-4)
        df[z_name] = ((df[col] - df[f"_{col}_mu"].fillna(df[col].mean())) / sd).astype(np.float32)
        df = df.drop(columns=[f"_{col}_mu", f"_{col}_sd"])

    df["co_x_uvai_z"] = (df["co_z"] * df["uvai_z"]).astype(np.float32)
    df["aerosol_smoke_index"] = (0.50 * df["co_z"] + 0.30 * df["uvai_z"] + 0.20 * df["aod_z"]).astype(np.float32)

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)
    return df


def merge_dual_or_fallback(sat_grid_df: pd.DataFrame, iot_stations_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hợp nhất nhánh Satellite + IoT; tự động fallback về `satellite_only` tại các ô lưới không có trạm IoT."""
    out = sat_grid_df.copy()
    if iot_stations_df is None or iot_stations_df.empty:
        out["iot_pm25"] = np.float32(np.nan)
        out["iot_eco2"] = np.float32(np.nan)
        out["iot_tvoc"] = np.float32(np.nan)
        out["sensor_smoke_prob"] = out["sat_smoke_prob"].astype(np.float32)
        out["sensor_confidence_flag"] = "satellite_only"
        return out

    merged = out.merge(
        iot_stations_df[["grid_id", "iot_pm25", "iot_eco2", "iot_tvoc", "iot_smoke_prob"]],
        on="grid_id",
        how="left",
    )
    has_iot = merged["iot_smoke_prob"].notna()
    merged["sensor_smoke_prob"] = np.where(
        has_iot,
        0.40 * merged["sat_smoke_prob"] + 0.60 * merged["iot_smoke_prob"],
        merged["sat_smoke_prob"],
    ).astype(np.float32)
    merged["sensor_confidence_flag"] = np.where(has_iot, "dual_sat_iot", "satellite_only")
    return merged


if __name__ == "__main__":
    iot_feat = prepare_iot_features()
    sat_feat = prepare_satellite_aerosol_features()
    print(f"[IoT Features] shape={iot_feat.shape} | splits={iot_feat['split'].value_counts().to_dict()}")
    print(f"[Sat Features] shape={sat_feat.shape} | splits={sat_feat['split'].value_counts().to_dict()}")
