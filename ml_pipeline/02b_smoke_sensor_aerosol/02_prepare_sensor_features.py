"""Bước 2 (Giai đoạn 02b — 100% Dữ liệu Thật): Chuẩn hóa Đặc trưng Khí dung CAMS Copernicus
trên Lưới 0.10° theo Từng Ngày (Chống Rò Rỉ Tương Lai & Tách biệt Hoàn toàn IoT Edge).

Nhiệm vụ:
1. Chuẩn hóa đặc trưng Khí dung CAMS hằng ngày (`processed/cams_aerosol_features_010.parquet`):
   - Đọc `processed/cams_aerosol_daily_010.parquet` (PM2.5, PM10, CO, AOD thật từ Open-Meteo CAMS).
   - Tính trung bình trượt nhân quả 7 ngày (`pm2_5_roll7_mean`, `aod_roll7_mean`, `co_roll7_mean`)
     và Z-score bất thường (`pm25_z`, `co_z`, `aod_z`, `pm25_pm10_ratio`, `cams_smoke_index`)
     sử dụng mean/std học CHỈ trên giai đoạn Train (`date <= 2024-06-30`) — ZERO future leakage.
   - Chia tập thời gian nghiêm ngặt: Train (`<= 2024-06-30`), Val (`2024-07-01..2025-06-30`),
     Test OOT (`>= 2025-07-01`).
2. Giữ `prepare_iot_features(...)` như một tiện ích độc lập riêng cho Edge Sensor IoT
   (`POST /api/v1/iot/ingest`), KHÔNG trộn vào tập huấn luyện toàn quốc.

Run:
    python ml_pipeline/02b_smoke_sensor_aerosol/02_prepare_sensor_features.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR_02B = PROJECT_ROOT / "data" / "02b_smoke_sensor_aerosol"
RAW_IOT_CSV = DATA_DIR_02B / "raw" / "iot_smoke_sensor" / "smoke_detection_iot.csv"
PROCESSED_DIR = DATA_DIR_02B / "processed"
FOREST_GRID_010_PATH = (
    PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid_010.parquet"
)
CAMS_DAILY_010_PATH = PROCESSED_DIR / "cams_aerosol_daily_010.parquet"
OUT_CAMS_FEATURES_010 = PROCESSED_DIR / "cams_aerosol_features_010.parquet"
OUT_CAMS_STATS_JSON = PROCESSED_DIR / "cams_aerosol_train_stats_010.json"

IOT_FEATURE_COLS = [
    "Temperature[C]", "Humidity[%]", "TVOC[ppb]", "eCO2[ppm]",
    "Raw H2", "Raw Ethanol", "Pressure[hPa]", "PM1.0", "PM2.5",
    "pm25_pm10_ratio", "nc_fine_ratio", "tvoc_log1p", "eco2_excess",
    "delta_tvoc", "delta_eco2", "delta_pm25",
]

CAMS_FEATURE_COLS = [
    "pm2_5_mean",
    "pm2_5_max",
    "pm10_mean",
    "pm10_max",
    "co_ugm3_mean",
    "co_ugm3_max",
    "aod_mean",
    "aod_max",
    "pm25_pm10_ratio",
    "pm2_5_roll7_mean",
    "co_ugm3_roll7_mean",
    "aod_roll7_mean",
    "pm2_5_anom_7d",
    "co_anom_7d",
    "aod_anom_7d",
    "pm25_z",
    "co_z",
    "aod_z",
    "cams_smoke_index",
    "is_dry_season",
]


def prepare_iot_features(
    raw_csv: Path = RAW_IOT_CSV,
    out_pq: Path = PROCESSED_DIR / "iot_features.parquet",
) -> pd.DataFrame:
    """Standalone Edge IoT feature prep (strictly isolated from national CAMS/satellite training)."""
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

    df["delta_tvoc"] = (
        df["TVOC[ppb]"] - df["TVOC[ppb]"].rolling(5, min_periods=1).mean().shift(1).fillna(df["TVOC[ppb]"])
    ).astype(np.float32)
    df["delta_eco2"] = (
        df["eCO2[ppm]"] - df["eCO2[ppm]"].rolling(5, min_periods=1).mean().shift(1).fillna(df["eCO2[ppm]"])
    ).astype(np.float32)
    df["delta_pm25"] = (
        df["PM2.5"] - df["PM2.5"].rolling(5, min_periods=1).mean().shift(1).fillna(df["PM2.5"])
    ).astype(np.float32)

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


def prepare_cams_aerosol_features_010(
    cams_pq: Path = CAMS_DAILY_010_PATH,
    out_pq: Path = OUT_CAMS_FEATURES_010,
) -> pd.DataFrame:
    """Compute strictly causal daily CAMS aerosol anomalies on the 0.10° Vietnam grid (zero future leakage)."""
    df = pd.read_parquet(cams_pq).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

    # Attach ecoregion from 0.10° grid
    fg = pd.read_parquet(FOREST_GRID_010_PATH, columns=["grid_id", "ecoregion"])
    df = df.merge(fg, on="grid_id", how="left")
    df["ecoregion"] = df["ecoregion"].fillna("other").astype(str)

    df["month"] = df["date"].dt.month.astype(np.int8)
    df["is_dry_season"] = df["month"].isin([12, 1, 2, 3, 4, 5]).astype(np.int8)
    df["split"] = np.where(
        df["date"] <= pd.Timestamp("2024-06-30"),
        "train",
        np.where(df["date"] <= pd.Timestamp("2025-06-30"), "val", "test"),
    )

    # Fine-particle dominance ratio (smoke plumes are enriched in fine PM2.5 relative to coarse dust PM10)
    df["pm25_pm10_ratio"] = np.clip(
        df["pm2_5_mean"].to_numpy(dtype=np.float32) / np.maximum(df["pm10_mean"].to_numpy(dtype=np.float32), 1.0),
        0.0,
        1.0,
    ).astype(np.float32)

    # Strictly causal rolling 7-day baseline (shift(1) so day t is compared strictly against t-7..t-1!)
    g = df.groupby("grid_id", sort=False)
    for src_col, roll_col, anom_col in [
        ("pm2_5_mean", "pm2_5_roll7_mean", "pm2_5_anom_7d"),
        ("co_ugm3_mean", "co_ugm3_roll7_mean", "co_anom_7d"),
        ("aod_mean", "aod_roll7_mean", "aod_anom_7d"),
    ]:
        roll_prev = g[src_col].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
        roll_prev = roll_prev.fillna(df[src_col]).astype(np.float32)
        df[roll_col] = roll_prev
        df[anom_col] = (df[src_col].astype(np.float32) - roll_prev).astype(np.float32)

    # Strictly Train-only (date <= 2024-06-30) Z-score statistics per (ecoregion, is_dry_season)
    train_df = df.loc[df["split"] == "train"]
    stats = (
        train_df.groupby(["ecoregion", "is_dry_season"], as_index=False)
        .agg(
            pm25_mu=("pm2_5_mean", "mean"),
            pm25_sd=("pm2_5_mean", "std"),
            co_mu=("co_ugm3_mean", "mean"),
            co_sd=("co_ugm3_mean", "std"),
            aod_mu=("aod_mean", "mean"),
            aod_sd=("aod_mean", "std"),
        )
    )
    for sd_col in ("pm25_sd", "co_sd", "aod_sd"):
        stats[sd_col] = stats[sd_col].fillna(1.0).clip(lower=1e-4)

    df = df.merge(stats, on=["ecoregion", "is_dry_season"], how="left")
    df["pm25_z"] = ((df["pm2_5_mean"] - df["pm25_mu"]) / df["pm25_sd"]).clip(-5.0, 15.0).astype(np.float32)
    df["co_z"] = ((df["co_ugm3_mean"] - df["co_mu"]) / df["co_sd"]).clip(-5.0, 15.0).astype(np.float32)
    df["aod_z"] = ((df["aod_mean"] - df["aod_mu"]) / df["aod_sd"]).clip(-5.0, 15.0).astype(np.float32)
    df["cams_smoke_index"] = (
        0.40 * df["pm25_z"] + 0.35 * df["co_z"] + 0.25 * df["aod_z"]
    ).astype(np.float32)

    df = df.drop(columns=["pm25_mu", "pm25_sd", "co_mu", "co_sd", "aod_mu", "aod_sd"])
    df = df.sort_values(["date", "grid_id"]).reset_index(drop=True)

    assert int(df.isna().sum().sum()) == 0, "Null values found in cams_aerosol_features_010!"

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)
    OUT_CAMS_STATS_JSON.write_text(
        json.dumps(
            {
                "train_cutoff": "2024-06-30",
                "rows": int(len(df)),
                "unique_grids": int(df["grid_id"].nunique()),
                "null_count": int(df.isna().sum().sum()),
                "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().to_dict().items()},
                "ecoregion_season_stats": stats.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[CAMS Features 0.10°] Saved {len(df):,} rows x {len(df.columns)} cols -> {out_pq} (nulls=0)")
    return df


if __name__ == "__main__":
    cams_df = prepare_cams_aerosol_features_010()
    print(f"[02b CAMS 0.10°] rows={len(cams_df):,}, splits={cams_df['split'].value_counts().to_dict()}")
