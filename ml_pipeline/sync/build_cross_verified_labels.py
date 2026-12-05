"""Làm sạch nhãn huấn luyện Model 4 theo quy tắc giao cắt 3 điều kiện (Cross-Verified Labels).

Nhãn dương chuẩn `y = 1` chỉ được giữ lại khi thỏa đồng thời:
1. Có điểm dị nhiệt VIIRS / MODIS hợp lệ (đã loại bỏ nguồn nhiệt công nghiệp / giàn khoan
   trong `CONFIRMED_NEGATIVE_SOURCES` ở mức điểm ảnh trước khi gộp về ô lưới).
2. Nằm trong Forest Mask >= 20% (`forest_mask_ratio >= 0.20` từ Model 1 hoặc ESA WorldCover).
3. Có xác nhận luồng khói/CO (từ Model 2) HOẶC điều kiện nhiên liệu khô hạn (`ffmc >= 78.0`).

Bảo toàn nghiêm ngặt `NaN` tại những ngày/ô có `n_satellites < 2` (tuyệt đối không gán 0 giả).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_pipeline.core.config.settings import (
    CROSS_VERIFIED_LABELS_PATH,
    DATA_INTERIM_DIR,
    DATASET_PATH,
    FOREST_SEG_DATA_DIR,
    SYNCED_DATA_DIR,
)
from ml_pipeline.core.constants import CONFIRMED_NEGATIVE_SOURCES
from ml_pipeline.sync.temporal_aligner import aggregate_10m_to_daily, load_grid_metadata
from ml_pipeline.models.forest_seg.crawl_sentinel2_worldcover import bootstrap_worldcover_grid_summary

MIN_FOREST_MASK_RATIO = 0.20
DRY_FUEL_FFMC_THRESHOLD = 78.0
SMOKE_CONFIRM_PROB_THRESHOLD = 0.50


def _haversine_km_matrix(
    lats: np.ndarray,
    lons: np.ndarray,
    ref_lats: np.ndarray,
    ref_lons: np.ndarray,
) -> np.ndarray:
    """Tính ma trận khoảng cách Haversine (km) giữa N điểm ảnh và K nguồn nhiễu cố định."""
    r_earth = 6371.0
    lat1 = np.radians(lats)[:, None]
    lon1 = np.radians(lons)[:, None]
    lat2 = np.radians(ref_lats)[None, :]
    lon2 = np.radians(ref_lons)[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def flag_confirmed_negative_pixels(pixels_df: pd.DataFrame) -> pd.DataFrame:
    """Đánh dấu các điểm dị nhiệt nằm trong bán kính nguồn nhiệt công nghiệp/giàn khoan đã biết."""
    if pixels_df.empty:
        out = pixels_df.copy()
        out["is_negative_source"] = pd.Series(dtype=bool)
        out["negative_source_id"] = pd.Series(dtype=object)
        return out

    out = pixels_df.copy()
    lats = pd.to_numeric(out["lat"], errors="coerce").to_numpy(dtype=np.float64)
    lons = pd.to_numeric(out["lon"], errors="coerce").to_numpy(dtype=np.float64)

    ref_lats = np.array([s["lat"] for s in CONFIRMED_NEGATIVE_SOURCES], dtype=np.float64)
    ref_lons = np.array([s["lon"] for s in CONFIRMED_NEGATIVE_SOURCES], dtype=np.float64)
    ref_radii = np.array([s["radius_km"] for s in CONFIRMED_NEGATIVE_SOURCES], dtype=np.float64)
    ref_ids = [s["id"] for s in CONFIRMED_NEGATIVE_SOURCES]

    dist_km = _haversine_km_matrix(lats, lons, ref_lats, ref_lons)
    within = dist_km <= ref_radii[None, :]
    is_neg = within.any(axis=1)

    matched_ids = np.full(len(out), "", dtype=object)
    if is_neg.any():
        first_idx = within[is_neg].argmax(axis=1)
        matched_ids[is_neg] = [ref_ids[i] for i in first_idx]

    out["is_negative_source"] = is_neg
    out["negative_source_id"] = matched_ids
    return out


def aggregate_clean_thermal_pixels(
    modis_pixels_df: pd.DataFrame,
    viirs_pixels_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Lọc nguồn nhiệt công nghiệp mức pixel và gộp theo `(grid_id, target_date)`."""
    frames: list[pd.DataFrame] = []
    if modis_pixels_df is not None and not modis_pixels_df.empty:
        m = modis_pixels_df.copy()
        if "in_vietnam" in m.columns:
            m = m[m["in_vietnam"].fillna(True)].copy()
        m["target_date"] = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d")
        m["frp_val"] = pd.to_numeric(m.get("frp_mw", 0.0), errors="coerce").fillna(0.0)
        frames.append(m[["grid_id", "target_date", "lat", "lon", "frp_val"]])

    if viirs_pixels_df is not None and not viirs_pixels_df.empty:
        v = viirs_pixels_df.copy()
        dcol = "target_date" if "target_date" in v.columns else ("acq_date" if "acq_date" in v.columns else "date")
        v["target_date"] = pd.to_datetime(v[dcol]).dt.strftime("%Y-%m-%d")
        fcol = "frp" if "frp" in v.columns else ("viirs_frp_mw" if "viirs_frp_mw" in v.columns else "frp_mw")
        v["frp_val"] = pd.to_numeric(v.get(fcol, 0.0), errors="coerce").fillna(0.0)
        lat_col = "latitude" if "latitude" in v.columns else "lat"
        lon_col = "longitude" if "longitude" in v.columns else "lon"
        if lat_col != "lat":
            v["lat"] = v[lat_col]
        if lon_col != "lon":
            v["lon"] = v[lon_col]
        frames.append(v[["grid_id", "target_date", "lat", "lon", "frp_val"]])

    if not frames:
        return pd.DataFrame(
            columns=["grid_id", "target_date", "raw_pixel_count", "clean_pixel_count", "neg_source_pixel_count", "clean_frp_max"]
        )

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["grid_id", "lat", "lon"])
    flagged = flag_confirmed_negative_pixels(combined)
    flagged["is_clean_px"] = ~flagged["is_negative_source"]
    flagged["clean_frp"] = np.where(flagged["is_clean_px"], flagged["frp_val"], 0.0)

    agg = flagged.groupby(["grid_id", "target_date"], as_index=False).agg(
        raw_pixel_count=("is_clean_px", "size"),
        clean_pixel_count=("is_clean_px", "sum"),
        neg_source_pixel_count=("is_negative_source", "sum"),
        clean_frp_max=("clean_frp", "max"),
    )
    return agg


def apply_three_condition_verification(
    dataset_df: pd.DataFrame,
    forest_mask_df: pd.DataFrame,
    thermal_agg_df: pd.DataFrame | None = None,
    smoke_daily_df: pd.DataFrame | None = None,
    min_forest_ratio: float = MIN_FOREST_MASK_RATIO,
    ffmc_threshold: float = DRY_FUEL_FFMC_THRESHOLD,
    smoke_prob_threshold: float = SMOKE_CONFIRM_PROB_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Áp dụng bộ lọc giao cắt 3 điều kiện trên từng dòng `(grid_id, issue_date)`."""
    df = dataset_df.copy()
    df["issue_date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["target_date"] = (pd.to_datetime(df["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    df["label_raw"] = pd.to_numeric(df["label"], errors="coerce").astype(np.float32)

    # 1. Nối Forest Mask Ratio (Model 1 ưu tiên; chuẩn [0, 1])
    fm = forest_mask_df[["grid_id", "forest_mask_ratio", "model_version"]].drop_duplicates("grid_id")
    df = df.merge(fm, on="grid_id", how="left")
    # Fallback an toàn nếu ô chưa có trong file mask thì dùng tree_cover_mean / 100
    fallback_ratio = pd.to_numeric(df.get("tree_cover_mean", 0.0), errors="coerce").fillna(0.0) / 100.0
    df["forest_mask_ratio"] = df["forest_mask_ratio"].fillna(fallback_ratio).clip(0.0, 1.0).astype(np.float32)
    df["forest_mask_source"] = df["model_version"].fillna("dataset_tree_cover_fallback")
    cond_forest = df["forest_mask_ratio"] >= float(min_forest_ratio)

    # 2. Nối điểm dị nhiệt mức pixel đã lọc nguồn công nghiệp trên target_date = issue_date + 1d
    if thermal_agg_df is not None and not thermal_agg_df.empty:
        df = df.merge(thermal_agg_df, on=["grid_id", "target_date"], how="left")
        df["raw_pixel_count"] = df["raw_pixel_count"].fillna(0).astype(np.int32)
        df["clean_pixel_count"] = df["clean_pixel_count"].fillna(0).astype(np.int32)
        df["neg_source_pixel_count"] = df["neg_source_pixel_count"].fillna(0).astype(np.int32)
        df["clean_frp_max"] = df["clean_frp_max"].fillna(0.0).astype(np.float32)
        # Chỉ coi là dị nhiệt hợp lệ khi có >= 1 pixel sạch sau khi loại bỏ công nghiệp;
        # Nếu label_raw == 1 nhưng không có bản ghi trong thermal_agg_df (ví dụ VIIRS bổ sung ngoài MODIS file) thì fallback n_pixels
        has_neg_only = (df["raw_pixel_count"] > 0) & (df["clean_pixel_count"] == 0)
        cond_thermal = (df["clean_pixel_count"] >= 1) | (
            (df["raw_pixel_count"] == 0) & (df["label_raw"] == 1.0)
        )
    else:
        df["raw_pixel_count"] = pd.to_numeric(df.get("n_pixels", 0), errors="coerce").fillna(0).astype(np.int32)
        df["clean_pixel_count"] = np.where(df["label_raw"] == 1.0, df["raw_pixel_count"].clip(lower=1), 0).astype(np.int32)
        df["neg_source_pixel_count"] = np.int32(0)
        df["clean_frp_max"] = pd.to_numeric(df.get("frp_max", 0.0), errors="coerce").fillna(0.0).astype(np.float32)
        has_neg_only = pd.Series(False, index=df.index)
        cond_thermal = df["label_raw"] == 1.0

    # 3. Nối xác nhận khói / CO (nếu có) và điều kiện khô hạn FFMC >= 78
    if smoke_daily_df is not None and not smoke_daily_df.empty:
        sm = smoke_daily_df.rename(columns={"issue_date": "target_date"})[["grid_id", "target_date", "smoke_prob"]].drop_duplicates(
            ["grid_id", "target_date"]
        )
        df = df.merge(sm, on=["grid_id", "target_date"], how="left")
        df["smoke_prob"] = pd.to_numeric(df["smoke_prob"], errors="coerce").fillna(0.0).astype(np.float32)
    else:
        df["smoke_prob"] = np.float32(0.0)

    ffmc_vals = pd.to_numeric(df["ffmc"], errors="coerce").fillna(0.0)
    cond_smoke = df["smoke_prob"] >= float(smoke_prob_threshold)
    cond_dry = ffmc_vals >= float(ffmc_threshold)
    cond_smoke_or_dry = cond_smoke | cond_dry

    # Tính nhãn sạch và phân tầng giải trình rõ ràng
    is_observed = df["label_raw"].notna()
    if "n_satellites" in df.columns:
        is_observed = is_observed & (pd.to_numeric(df["n_satellites"], errors="coerce").fillna(0) >= 2)

    is_candidate_pos = is_observed & (df["label_raw"] == 1.0)
    verified_pos = is_candidate_pos & cond_thermal & cond_forest & cond_smoke_or_dry

    label_clean = np.full(len(df), np.nan, dtype=np.float32)
    label_clean[is_observed] = 0.0
    label_clean[verified_pos] = 1.0
    df["label_clean"] = label_clean

    tier = np.full(len(df), "unobserved_nan", dtype=object)
    reason = np.full(len(df), "", dtype=object)

    tier[is_observed & (df["label_raw"] == 0.0)] = "negative_clean"
    rej_neg = is_candidate_pos & (~cond_thermal | has_neg_only)
    rej_forest = is_candidate_pos & cond_thermal & (~cond_forest)
    rej_wet = is_candidate_pos & cond_thermal & cond_forest & (~cond_smoke_or_dry)

    tier[rej_neg] = "rejected_negative_source"
    reason[rej_neg] = "confirmed_negative_industrial_offshore"
    tier[rej_forest] = "rejected_low_forest_mask"
    reason[rej_forest] = "forest_mask_below_20pct"
    tier[rej_wet] = "rejected_wet_fuel_no_smoke"
    reason[rej_wet] = "ffmc_below_78_and_no_smoke"

    t1 = verified_pos & cond_smoke
    t2 = verified_pos & (~cond_smoke) & cond_dry
    tier[t1] = "tier1_cross_verified_smoke_and_forest"
    tier[t2] = "tier2_cross_verified_ffmc_and_forest"

    df["label_verification_tier"] = tier
    df["rejection_reason"] = reason

    # Gắn thông tin vùng sinh thái
    grid_meta = load_grid_metadata()[["grid_id", "ecoregion"]]
    if "ecoregion" not in df.columns:
        df = df.merge(grid_meta, on="grid_id", how="left")

    raw_pos_n = int((df["label_raw"] == 1.0).sum())
    clean_pos_n = int((df["label_clean"] == 1.0).sum())
    nan_n = int(df["label_clean"].isna().sum())
    summary = {
        "total_rows": int(len(df)),
        "observed_rows": int(is_observed.sum()),
        "unobserved_nan_rows": nan_n,
        "raw_positive_count": raw_pos_n,
        "clean_positive_count": clean_pos_n,
        "removed_positive_count": raw_pos_n - clean_pos_n,
        "retention_rate_pct": round(100.0 * clean_pos_n / raw_pos_n, 2) if raw_pos_n else 0.0,
        "tier_counts": pd.Series(tier).value_counts().to_dict(),
        "ecoregion_clean_positives": (
            df[df["label_clean"] == 1.0].groupby("ecoregion").size().to_dict()
            if "ecoregion" in df.columns
            else {}
        ),
        "thresholds": {
            "min_forest_mask_ratio": float(min_forest_ratio),
            "ffmc_threshold": float(ffmc_threshold),
            "smoke_prob_threshold": float(smoke_prob_threshold),
        },
    }
    return df, summary


def build_and_save_cross_verified_labels(
    dataset_path: Path = DATASET_PATH,
    modis_pixels_path: Path = DATA_INTERIM_DIR / "modis_fire_pixels.parquet",
    static_cells_path: Path = DATA_INTERIM_DIR / "static_cells.parquet",
    forest_mask_path: Path = FOREST_SEG_DATA_DIR / "forest_mask_grid.parquet",
    smoke_10m_path: Path = SYNCED_DATA_DIR / "smoke_10m.parquet",
    output_path: Path = CROSS_VERIFIED_LABELS_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Chạy trọn quy trình làm sạch nhãn Model 4 trên dữ liệu thật và lưu Parquet."""
    ds = pd.read_parquet(dataset_path)

    if forest_mask_path.is_file():
        forest_mask_df = pd.read_parquet(forest_mask_path)
    else:
        forest_mask_df = bootstrap_worldcover_grid_summary(static_cells_path)
        forest_mask_path.parent.mkdir(parents=True, exist_ok=True)
        forest_mask_df.to_parquet(forest_mask_path, index=False)

    modis_df = pd.read_parquet(modis_pixels_path) if modis_pixels_path.is_file() else pd.DataFrame()
    thermal_agg = aggregate_clean_thermal_pixels(modis_df) if not modis_df.empty else None

    smoke_daily = None
    if smoke_10m_path.is_file():
        s10 = pd.read_parquet(smoke_10m_path)
        if not s10.empty:
            smoke_daily = aggregate_10m_to_daily(
                s10, value_cols=["smoke_prob"], agg_funcs={"smoke_prob": "max"}, use_causal_cutoff=False
            )

    cleaned_df, summary = apply_three_condition_verification(
        dataset_df=ds,
        forest_mask_df=forest_mask_df,
        thermal_agg_df=thermal_agg,
        smoke_daily_df=smoke_daily,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_parquet(output_path, index=False)
    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return cleaned_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Model 4 Cross-Verified Labels Builder")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output", type=Path, default=CROSS_VERIFIED_LABELS_PATH)
    args = parser.parse_args()

    _, summary = build_and_save_cross_verified_labels(dataset_path=args.dataset, output_path=args.output)
    print(f"[Model 4 Labels] Saved clean labels -> {args.output}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
