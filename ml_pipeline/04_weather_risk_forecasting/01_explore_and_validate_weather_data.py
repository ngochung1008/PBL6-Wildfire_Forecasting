"""Step 1: Explore and validate raw & processed data for 04_weather_risk_forecasting.

Audits all 6 subdirectories under data/04_weather_risk_forecasting/raw/:
  - era5_land_2000_2026
  - gfs_cells
  - modis_ndvi
  - climate
  - human
  - admin
and processed/vietnam_wildfire_features_2000_2026.parquet + summary JSON.

Uses streaming Arrow batches so the 23M+ row parquet is audited with low RAM.
Saves report to data/04_weather_risk_forecasting/processed/04_weather_data_audit.json.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_STAGE_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting"
RAW_DIR = DATA_STAGE_DIR / "raw"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"
FOREST_GRID_PATH = (
    PROJECT_ROOT
    / "data"
    / "01_forest_segmentation"
    / "processed"
    / "forest_model_predictions_grid.parquet"
)
AUDIT_JSON_PATH = PROCESSED_DIR / "04_weather_data_audit.json"

RAW_SUBDIRS = [
    "era5_land_2000_2026",
    "gfs_cells",
    "modis_ndvi",
    "climate",
    "human",
    "admin",
]


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), 6)


def _format_grid_id(lat: np.ndarray, lon: np.ndarray) -> list[str]:
    lat_int = np.round(lat * 100).astype(int)
    lon_int = np.round(lon * 100).astype(int)
    return [f"VN_025_{la:04d}_{lo:05d}" for la, lo in zip(lat_int, lon_int)]


def _inspect_small_tabular(file_path: Path) -> dict[str, Any]:
    ext = file_path.suffix.lower()
    info: dict[str, Any] = {
        "file": file_path.name,
        "size_mb": round(file_path.stat().st_size / (1024 * 1024), 4),
    }
    if ext == ".parquet":
        pf = pq.ParquetFile(file_path)
        info["rows"] = int(pf.metadata.num_rows)
        info["columns"] = [f.name for f in pf.schema_arrow]
        if info["rows"] > 0 and info["rows"] <= 1_000_000:
            df = pd.read_parquet(file_path)
        else:
            return info
    elif ext == ".csv":
        df = pd.read_csv(file_path, low_memory=False)
        info["rows"] = int(len(df))
        info["columns"] = list(df.columns)
    else:
        return info

    date_col = next((c for c in df.columns if "date" in c.lower() or c.lower() == "time"), None)
    if date_col and len(df) > 0:
        s = df[date_col].dropna().astype(str)
        if len(s) > 0:
            info["date_range"] = [str(s.min()), str(s.max())]

    lat_col = next((c for c in df.columns if c.lower() in {"latitude", "lat"}), None)
    lon_col = next((c for c in df.columns if c.lower() in {"longitude", "lon"}), None)
    if lat_col and lon_col and len(df) > 0:
        info["lat_bounds"] = [_safe_float(df[lat_col].min()), _safe_float(df[lat_col].max())]
        info["lon_bounds"] = [_safe_float(df[lon_col].min()), _safe_float(df[lon_col].max())]

    null_ratios = {
        c: round(float(df[c].isna().mean()), 6)
        for c in df.columns
        if df[c].isna().any()
    }
    info["null_ratios_nonzero"] = null_ratios
    return info


def audit_raw_subdir(subdir_name: str) -> dict[str, Any]:
    subdir = RAW_DIR / subdir_name
    if not subdir.exists():
        return {"exists": False, "status": "MISSING", "file_count": 0, "total_size_mb": 0.0}

    all_files = sorted([p for p in subdir.rglob("*") if p.is_file()], key=lambda p: p.name)
    if not all_files:
        return {"exists": True, "status": "EMPTY", "file_count": 0, "total_size_mb": 0.0}

    ext_counts = Counter(p.suffix.lower() or "<no_ext>" for p in all_files)
    total_bytes = sum(p.stat().st_size for p in all_files)

    result: dict[str, Any] = {
        "exists": True,
        "status": "OK",
        "file_count": len(all_files),
        "extensions": dict(ext_counts),
        "total_size_mb": round(total_bytes / (1024 * 1024), 4),
        "sample_files": [str(p.relative_to(subdir)).replace("\\", "/") for p in all_files[:8]],
    }

    # Inspect tabular files (.csv / .parquet)
    tabular_files = [p for p in all_files if p.suffix.lower() in {".csv", ".parquet"}]
    if tabular_files:
        summaries = [_inspect_small_tabular(p) for p in tabular_files[:10]]
        result["tabular_file_count"] = len(tabular_files)
        if len(tabular_files) <= 10:
            result["total_rows"] = sum(int(s.get("rows", 0)) for s in summaries)
        else:
            # Count exact rows for all parquets via metadata
            total_r = 0
            for p in tabular_files:
                if p.suffix.lower() == ".parquet":
                    total_r += int(pq.ParquetFile(p).metadata.num_rows)
            result["total_rows"] = total_r
        result["tabular_samples"] = summaries[:5]

    # Inspect .npz files (e.g. gfs_cells)
    npz_files = [p for p in all_files if p.suffix.lower() == ".npz"]
    if npz_files:
        sample_npz = npz_files[0]
        with np.load(sample_npz, allow_pickle=True) as z:
            result["npz_sample"] = {
                "file": sample_npz.name,
                "keys": list(z.files),
                "shapes": {k: list(z[k].shape) for k in z.files},
                "dtypes": {k: str(z[k].dtype) for k in z.files},
            }

    return result


def audit_processed_parquet(forest_grid_ids: set[str]) -> dict[str, Any]:
    pq_path = PROCESSED_DIR / "vietnam_wildfire_features_2000_2026.parquet"
    if not pq_path.exists():
        return {"exists": False, "status": "MISSING"}

    pf = pq.ParquetFile(pq_path)
    num_rows = int(pf.metadata.num_rows)
    schema = {field.name: str(field.type) for field in pf.schema_arrow}
    cols = list(schema.keys())

    # Stream in batches to compute exact nulls, date range, lat/lon bounds, and unique grid_ids
    null_counts = {c: 0 for c in cols}
    date_col = next((c for c in cols if c.lower() in {"date", "acq_date", "timestamp"}), None)
    lat_col = next((c for c in cols if c.lower() in {"latitude", "lat", "grid_lat"}), None)
    lon_col = next((c for c in cols if c.lower() in {"longitude", "lon", "grid_lon"}), None)
    grid_col = next((c for c in cols if c.lower() == "grid_id"), None)

    min_date, max_date = None, None
    lat_min, lat_max = float("inf"), float("-inf")
    lon_min, lon_max = float("inf"), float("-inf")
    unique_grids: set[str] = set()
    raw_match_rows = 0
    snapped_match_rows = 0
    snapped_unique_grids: set[str] = set()

    for batch in pf.iter_batches(batch_size=500_000):
        for i, c in enumerate(cols):
            null_counts[c] += int(batch.column(i).null_count)

        if date_col:
            d_ser = batch.column(cols.index(date_col)).to_pandas().dropna()
            if len(d_ser) > 0:
                b_min, b_max = str(d_ser.min()), str(d_ser.max())
                min_date = b_min if min_date is None else min(min_date, b_min)
                max_date = b_max if max_date is None else max(max_date, b_max)

        if grid_col:
            g_arr = batch.column(cols.index(grid_col)).to_pandas().astype(str)
            unique_grids.update(g_arr.unique())
            raw_match_rows += int(g_arr.isin(forest_grid_ids).sum())

        if lat_col and lon_col:
            lat_arr = batch.column(cols.index(lat_col)).to_numpy(zero_copy_only=False).astype(np.float64)
            lon_arr = batch.column(cols.index(lon_col)).to_numpy(zero_copy_only=False).astype(np.float64)
            valid = ~np.isnan(lat_arr) & ~np.isnan(lon_arr)
            if np.any(valid):
                lat_min = min(lat_min, float(np.min(lat_arr[valid])))
                lat_max = max(lat_max, float(np.max(lat_arr[valid])))
                lon_min = min(lon_min, float(np.min(lon_arr[valid])))
                lon_max = max(lon_max, float(np.max(lon_arr[valid])))
                # Check snapping to 0.25 deg
                s_lat = np.round(lat_arr[valid] / 0.25) * 0.25
                s_lon = np.round(lon_arr[valid] / 0.25) * 0.25
                s_ids = pd.Series(_format_grid_id(s_lat, s_lon))
                in_fg = s_ids.isin(forest_grid_ids)
                snapped_match_rows += int(in_fg.sum())
                snapped_unique_grids.update(s_ids[in_fg].unique())

    null_ratios = {c: round(null_counts[c] / num_rows, 6) for c in cols}
    high_null_cols = {c: r for c, r in null_ratios.items() if r > 0.05}

    # Domain field checks
    cols_lower = {c.lower(): c for c in cols}
    domain_checks = {
        "fwi_temperature": [c for c in cols if any(k in c.lower() for k in ("t2m", "temp"))],
        "fwi_humidity_or_dewpoint": [c for c in cols if any(k in c.lower() for k in ("d2m", "dew", "rh", "humid"))],
        "fwi_wind": [c for c in cols if any(k in c.lower() for k in ("u10", "v10", "wind"))],
        "fwi_precipitation": [c for c in cols if any(k in c.lower() for k in ("tp", "precip", "rain"))],
        "fwi_soil_moisture": [c for c in cols if any(k in c.lower() for k in ("soil", "swvl"))],
        "vegetation_ndvi_evi": [c for c in cols if any(k in c.lower() for k in ("ndvi", "evi"))],
        "climate_oni": [c for c in cols if "oni" in c.lower()],
        "human_factors": [c for c in cols if any(k in c.lower() for k in ("pop", "road", "dist"))],
        "fire_labels": [c for c in cols if any(k in c.lower() for k in ("fire", "target", "label", "ignition", "burn"))],
    }

    leakage_suspects = [
        c
        for c in cols
        if any(k in c.lower() for k in ("future", "next_", "lead_", "frp", "same_day_fire"))
    ]

    return {
        "exists": True,
        "status": "OK",
        "file": pq_path.name,
        "size_mb": round(pq_path.stat().st_size / (1024 * 1024), 4),
        "rows": num_rows,
        "num_row_groups": int(pf.metadata.num_row_groups),
        "column_count": len(cols),
        "schema": schema,
        "date_range": [min_date, max_date],
        "lat_bounds": [round(lat_min, 5), round(lat_max, 5)] if lat_min < float("inf") else None,
        "lon_bounds": [round(lon_min, 5), round(lon_max, 5)] if lon_min < float("inf") else None,
        "nonzero_null_ratios": {c: r for c, r in null_ratios.items() if r > 0},
        "high_null_cols_gt_5pct": high_null_cols,
        "grid_id_alignment": {
            "forest_grid_total_cells": len(forest_grid_ids),
            "raw_unique_grid_ids": len(unique_grids),
            "raw_unique_overlap": len(unique_grids & forest_grid_ids),
            "raw_row_match_pct": round(raw_match_rows / num_rows * 100.0, 4),
            "sample_raw_grid_ids": sorted(list(unique_grids))[:5],
            "snapped_025_unique_overlap": len(snapped_unique_grids),
            "snapped_025_row_match_pct": round(snapped_match_rows / num_rows * 100.0, 4),
        },
        "domain_field_checks": domain_checks,
        "leakage_suspects": leakage_suspects,
    }


def main() -> None:
    forest_grid_df = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"])
    forest_grid_ids = set(forest_grid_df["grid_id"].astype(str).unique())

    raw_audit = {name: audit_raw_subdir(name) for name in RAW_SUBDIRS}
    processed_audit = audit_processed_parquet(forest_grid_ids)

    summary_path = PROCESSED_DIR / "vietnam_wildfire_features_summary.json"
    summary_info = {"exists": summary_path.exists()}
    if summary_path.exists():
        summary_info["content"] = json.loads(summary_path.read_text(encoding="utf-8"))

    report = {
        "stage": "04_weather_risk_forecasting",
        "forest_grid_reference": {
            "total_grid_cells": len(forest_grid_ids),
            "sample_grid_ids": sorted(list(forest_grid_ids))[:5],
        },
        "raw_subdirectories": raw_audit,
        "processed_parquet": processed_audit,
        "processed_summary_json": summary_info,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== 04_WEATHER_RISK_FORECASTING DATA AUDIT ===")
    for name, info in raw_audit.items():
        print(
            f"raw/{name:20s} | status={info['status']:7s} | files={info['file_count']:5d} "
            f"| size={info['total_size_mb']:8.2f} MB | exts={info.get('extensions', {})}"
        )
    if processed_audit.get("exists"):
        ga = processed_audit["grid_id_alignment"]
        print(
            f"processed/parquet      | rows={processed_audit['rows']:,} | cols={processed_audit['column_count']} "
            f"| size={processed_audit['size_mb']:.2f} MB | dates={processed_audit['date_range']}"
        )
        print(
            f"grid_id_alignment      | raw_unique={ga['raw_unique_grid_ids']} | raw_overlap={ga['raw_unique_overlap']}/460 "
            f"| snapped_025_overlap={ga['snapped_025_unique_overlap']}/460 ({ga['snapped_025_row_match_pct']}%)"
        )
        print(f"leakage_suspects       | {processed_audit['leakage_suspects']}")
    print(f"Saved audit report to: {AUDIT_JSON_PATH}")


if __name__ == "__main__":
    main()
