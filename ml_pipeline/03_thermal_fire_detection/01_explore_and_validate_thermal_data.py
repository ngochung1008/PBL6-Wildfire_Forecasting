"""Step 1: Explore and validate raw & processed data for 03_thermal_fire_detection.

Audits all subdirectories under data/03_thermal_fire_detection/raw/ and
data/03_thermal_fire_detection/processed/, checks schema, date ranges,
Vietnam lat/lon bounds, null ratios, physical thermal fields, and grid_id
alignment with 01_forest_segmentation/processed/forest_model_predictions_grid.parquet.
Saves the full report to data/03_thermal_fire_detection/processed/03_thermal_data_audit.json.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_STAGE_DIR = PROJECT_ROOT / "data" / "03_thermal_fire_detection"
RAW_DIR = DATA_STAGE_DIR / "raw"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"
FOREST_GRID_PATH = (
    PROJECT_ROOT
    / "data"
    / "01_forest_segmentation"
    / "processed"
    / "forest_model_predictions_grid.parquet"
)
AUDIT_JSON_PATH = PROCESSED_DIR / "03_thermal_data_audit.json"

RAW_SUBDIRS = [
    "gfa",
    "ir_patches",
    "modis_2000_2026",
    "modis_fire",
    "viirs",
    "viirs_2012_2026",
]

CORE_PHYSICAL_FIELDS = {
    "brightness_or_ti4": ["brightness", "bright_ti4"],
    "bright_t31_or_ti5": ["bright_t31", "bright_ti5"],
    "frp": ["frp"],
    "confidence": ["confidence"],
    "daynight": ["daynight"],
    "acq_date": ["acq_date"],
    "acq_time": ["acq_time"],
}


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), 6)


def _format_grid_id(lat: np.ndarray, lon: np.ndarray) -> pd.Series:
    """Format snapped 0.25-deg coordinates into VN_025_LLLL_LLLLL grid_id."""
    lat_int = np.round(lat * 100).astype(int)
    lon_int = np.round(lon * 100).astype(int)
    return pd.Series(
        [f"VN_025_{la:04d}_{lo:05d}" for la, lo in zip(lat_int, lon_int)]
    )


def _inspect_tabular_file(file_path: Path) -> dict[str, Any]:
    """Inspect a single CSV or Parquet file for rows, schema, dates, bounds, and nulls."""
    ext = file_path.suffix.lower()
    info: dict[str, Any] = {
        "file": file_path.name,
        "size_mb": round(file_path.stat().st_size / (1024 * 1024), 4),
    }

    if ext == ".parquet":
        pf = pq.ParquetFile(file_path)
        num_rows = pf.metadata.num_rows
        schema_cols = [field.name for field in pf.schema_arrow]
        info["rows"] = int(num_rows)
        info["columns"] = schema_cols
        if num_rows == 0:
            return info

        # Read only relevant columns if file is large
        target_cols = [
            c
            for c in schema_cols
            if c.lower()
            in {
                "latitude",
                "longitude",
                "lat",
                "lon",
                "acq_date",
                "acq_time",
                "brightness",
                "bright_ti4",
                "bright_t31",
                "bright_ti5",
                "frp",
                "confidence",
                "daynight",
                "year",
            }
        ]
        df = pd.read_parquet(file_path, columns=target_cols or schema_cols)
    elif ext == ".csv":
        # Read in chunks to handle large FIRMS CSVs cleanly
        header = pd.read_csv(file_path, nrows=0)
        schema_cols = list(header.columns)
        info["columns"] = schema_cols
        target_cols = [
            c
            for c in schema_cols
            if c.lower()
            in {
                "latitude",
                "longitude",
                "lat",
                "lon",
                "acq_date",
                "acq_time",
                "brightness",
                "bright_ti4",
                "bright_t31",
                "bright_ti5",
                "frp",
                "confidence",
                "daynight",
                "year",
            }
        ]
        usecols = target_cols if target_cols else schema_cols
        df = pd.read_csv(file_path, usecols=usecols, low_memory=False)
        info["rows"] = int(len(df))
        if len(df) == 0:
            return info
    else:
        return info

    lat_col = next((c for c in df.columns if c.lower() in {"latitude", "lat"}), None)
    lon_col = next((c for c in df.columns if c.lower() in {"longitude", "lon"}), None)
    date_col = next((c for c in df.columns if c.lower() == "acq_date"), None)

    if lat_col and lon_col:
        lat_vals = pd.to_numeric(df[lat_col], errors="coerce")
        lon_vals = pd.to_numeric(df[lon_col], errors="coerce")
        info["lat_bounds"] = [_safe_float(lat_vals.min()), _safe_float(lat_vals.max())]
        info["lon_bounds"] = [_safe_float(lon_vals.min()), _safe_float(lon_vals.max())]

    if date_col:
        dates = df[date_col].dropna().astype(str)
        if len(dates) > 0:
            info["date_range"] = [str(dates.min()), str(dates.max())]

    null_ratios = {
        c: round(float(df[c].isna().mean()), 6)
        for c in df.columns
        if df[c].isna().any()
    }
    info["null_ratios_nonzero"] = null_ratios
    return info


def audit_raw_subdir(subdir_name: str) -> dict[str, Any]:
    """Audit one subdirectory inside data/03_thermal_fire_detection/raw/."""
    subdir = RAW_DIR / subdir_name
    if not subdir.exists():
        return {"exists": False, "status": "MISSING", "file_count": 0, "total_size_mb": 0.0}

    all_files = [p for p in subdir.rglob("*") if p.is_file()]
    if not all_files:
        return {"exists": True, "status": "EMPTY", "file_count": 0, "total_size_mb": 0.0}

    ext_counts = Counter(p.suffix.lower() or "<no_ext>" for p in all_files)
    total_bytes = sum(p.stat().st_size for p in all_files)

    tabular_files = sorted(
        [p for p in all_files if p.suffix.lower() in {".csv", ".parquet"}],
        key=lambda p: p.name,
    )

    file_summaries: list[dict[str, Any]] = []
    total_rows = 0
    all_dates_min: list[str] = []
    all_dates_max: list[str] = []
    lat_mins: list[float] = []
    lat_maxs: list[float] = []
    lon_mins: list[float] = []
    lon_maxs: list[float] = []
    union_columns: list[str] = []

    for tf in tabular_files:
        finfo = _inspect_tabular_file(tf)
        file_summaries.append(finfo)
        total_rows += int(finfo.get("rows", 0))
        for col in finfo.get("columns", []):
            if col not in union_columns:
                union_columns.append(col)
        if "date_range" in finfo:
            all_dates_min.append(finfo["date_range"][0])
            all_dates_max.append(finfo["date_range"][1])
        if "lat_bounds" in finfo and finfo["lat_bounds"][0] is not None:
            lat_mins.append(finfo["lat_bounds"][0])
            lat_maxs.append(finfo["lat_bounds"][1])
        if "lon_bounds" in finfo and finfo["lon_bounds"][0] is not None:
            lon_mins.append(finfo["lon_bounds"][0])
            lon_maxs.append(finfo["lon_bounds"][1])

    result: dict[str, Any] = {
        "exists": True,
        "status": "OK",
        "file_count": len(all_files),
        "extensions": dict(ext_counts),
        "total_size_mb": round(total_bytes / (1024 * 1024), 4),
    }

    if tabular_files:
        result["tabular_file_count"] = len(tabular_files)
        result["total_rows"] = total_rows
        result["columns"] = union_columns
        if all_dates_min:
            result["date_range"] = [min(all_dates_min), max(all_dates_max)]
        if lat_mins:
            result["lat_bounds"] = [min(lat_mins), max(lat_maxs)]
            result["lon_bounds"] = [min(lon_mins), max(lon_maxs)]
        # Keep per-file details compact if many files
        result["sample_files"] = (
            file_summaries
            if len(file_summaries) <= 10
            else file_summaries[:5] + file_summaries[-3:]
        )
    else:
        sample_names = [str(p.relative_to(subdir)) for p in sorted(all_files)[:10]]
        result["sample_files"] = sample_names

    return result


def audit_processed_parquet(forest_grid_ids: set[str]) -> dict[str, Any]:
    """Audit clean_forest_fires_vn_2000_2026.parquet thoroughly."""
    pq_path = PROCESSED_DIR / "clean_forest_fires_vn_2000_2026.parquet"
    if not pq_path.exists():
        return {"exists": False, "status": "MISSING"}

    pf = pq.ParquetFile(pq_path)
    num_rows = int(pf.metadata.num_rows)
    schema = {field.name: str(field.type) for field in pf.schema_arrow}
    cols_lower = {c.lower(): c for c in schema}

    present_physical = {}
    missing_physical = {}
    for logical_name, candidates in CORE_PHYSICAL_FIELDS.items():
        matched = [cols_lower[c.lower()] for c in candidates if c.lower() in cols_lower]
        if matched:
            present_physical[logical_name] = matched
        else:
            missing_physical[logical_name] = candidates

    df = pd.read_parquet(pq_path)

    null_counts = {c: int(df[c].isna().sum()) for c in df.columns}
    null_ratios = {c: round(float(df[c].isna().mean()), 6) for c in df.columns}

    lat_bounds = [_safe_float(df["latitude"].min()), _safe_float(df["latitude"].max())]
    lon_bounds = [_safe_float(df["longitude"].min()), _safe_float(df["longitude"].max())]
    date_range = [str(df["acq_date"].min()), str(df["acq_date"].max())]
    year_range = [int(df["year"].min()), int(df["year"].max())]

    # Grid ID alignment check
    raw_grid_series = df["grid_id"].astype(str)
    raw_unique_grids = set(raw_grid_series.unique())
    raw_match_mask = raw_grid_series.isin(forest_grid_ids)
    raw_row_match_pct = round(float(raw_match_mask.mean() * 100.0), 4)
    raw_unique_overlap = len(raw_unique_grids & forest_grid_ids)

    # Test snapping (round to nearest 0.25 vs floor to 0.25)
    lat_arr = df["latitude"].to_numpy(dtype=np.float64)
    lon_arr = df["longitude"].to_numpy(dtype=np.float64)

    round_lat = np.round(lat_arr / 0.25) * 0.25
    round_lon = np.round(lon_arr / 0.25) * 0.25
    round_ids = _format_grid_id(round_lat, round_lon)
    round_row_match_pct = round(float(round_ids.isin(forest_grid_ids).mean() * 100.0), 4)
    round_unique_overlap = len(set(round_ids.unique()) & forest_grid_ids)

    floor_lat = np.floor(lat_arr / 0.25) * 0.25
    floor_lon = np.floor(lon_arr / 0.25) * 0.25
    floor_ids = _format_grid_id(floor_lat, floor_lon)
    floor_row_match_pct = round(float(floor_ids.isin(forest_grid_ids).mean() * 100.0), 4)
    floor_unique_overlap = len(set(floor_ids.unique()) & forest_grid_ids)

    sensor_counts = {str(k): int(v) for k, v in df["sensor_source"].value_counts().items()}
    daynight_counts = {str(k): int(v) for k, v in df["daynight"].value_counts().items()}
    confidence_summary = {
        "dtype": str(df["confidence"].dtype),
        "min": _safe_float(pd.to_numeric(df["confidence"], errors="coerce").min()),
        "max": _safe_float(pd.to_numeric(df["confidence"], errors="coerce").max()),
        "mean": _safe_float(pd.to_numeric(df["confidence"], errors="coerce").mean()),
    }
    frp_summary = {
        "min": _safe_float(df["frp"].min()),
        "median": _safe_float(df["frp"].median()),
        "p95": _safe_float(df["frp"].quantile(0.95)),
        "max": _safe_float(df["frp"].max()),
    }

    return {
        "exists": True,
        "status": "OK",
        "file": pq_path.name,
        "size_mb": round(pq_path.stat().st_size / (1024 * 1024), 4),
        "rows": num_rows,
        "schema": schema,
        "null_counts": null_counts,
        "null_ratios": null_ratios,
        "date_range": date_range,
        "year_range": year_range,
        "lat_bounds": lat_bounds,
        "lon_bounds": lon_bounds,
        "present_physical_fields": present_physical,
        "missing_physical_fields": missing_physical,
        "sensor_source_counts": sensor_counts,
        "daynight_counts": daynight_counts,
        "confidence_summary": confidence_summary,
        "frp_summary": frp_summary,
        "grid_id_alignment": {
            "forest_grid_total_cells": len(forest_grid_ids),
            "raw_unique_grid_ids": len(raw_unique_grids),
            "raw_unique_overlap": raw_unique_overlap,
            "raw_row_match_pct": raw_row_match_pct,
            "sample_raw_grid_ids": sorted(list(raw_unique_grids))[:5],
            "snapped_round_025_row_match_pct": round_row_match_pct,
            "snapped_round_025_unique_overlap": round_unique_overlap,
            "snapped_floor_025_row_match_pct": floor_row_match_pct,
            "snapped_floor_025_unique_overlap": floor_unique_overlap,
        },
    }


def main() -> None:
    forest_grid_df = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"])
    forest_grid_ids = set(forest_grid_df["grid_id"].astype(str).unique())

    raw_audit = {name: audit_raw_subdir(name) for name in RAW_SUBDIRS}
    processed_parquet_audit = audit_processed_parquet(forest_grid_ids)

    summary_json_path = PROCESSED_DIR / "clean_forest_fires_summary.json"
    summary_json_info: dict[str, Any] = {"exists": summary_json_path.exists()}
    if summary_json_path.exists():
        with summary_json_path.open("r", encoding="utf-8") as f:
            summary_data = json.load(f)
        summary_json_info["size_kb"] = round(summary_json_path.stat().st_size / 1024, 2)
        summary_json_info["top_level_keys"] = list(summary_data.keys())
        summary_json_info["raw_counts"] = summary_data.get("raw_counts")
        summary_json_info["filtering_funnel"] = summary_data.get("filtering_funnel")

    audit_report = {
        "stage": "03_thermal_fire_detection",
        "forest_grid_reference": {
            "path": str(FOREST_GRID_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "total_grid_cells": len(forest_grid_ids),
            "sample_grid_ids": sorted(list(forest_grid_ids))[:5],
        },
        "raw_subdirectories": raw_audit,
        "processed_parquet": processed_parquet_audit,
        "processed_summary_json": summary_json_info,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)

    print("=== 03_THERMAL_FIRE_DETECTION DATA AUDIT ===")
    for name, info in raw_audit.items():
        rows = info.get("total_rows", "-")
        dates = info.get("date_range", "-")
        print(
            f"raw/{name:16s} | status={info['status']:7s} | files={info['file_count']:5d} "
            f"| size={info['total_size_mb']:8.2f} MB | rows={rows} | dates={dates}"
        )
    pq_info = processed_parquet_audit
    if pq_info.get("exists"):
        ga = pq_info["grid_id_alignment"]
        print(
            f"processed/parquet    | rows={pq_info['rows']:,} | size={pq_info['size_mb']:.2f} MB "
            f"| dates={pq_info['date_range']}"
        )
        print(
            f"missing_physical     | {list(pq_info['missing_physical_fields'].keys())}"
        )
        print(
            f"grid_id_alignment    | raw_match={ga['raw_row_match_pct']}% ({ga['raw_unique_overlap']}/460) "
            f"| round_025={ga['snapped_round_025_row_match_pct']}% ({ga['snapped_round_025_unique_overlap']}/460) "
            f"| floor_025={ga['snapped_floor_025_row_match_pct']}% ({ga['snapped_floor_025_unique_overlap']}/460)"
        )
    print(f"Saved audit report to: {AUDIT_JSON_PATH}")


if __name__ == "__main__":
    main()
