"""Step 1: Explore and validate 05_multimodal_fusion data, 5-branch grid alignment,
and ground-truth label sources for Meta-Learner training.

Outputs:
  - data/05_multimodal_fusion/processed/05_fusion_data_audit.json
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_DIR = PROJECT_ROOT / "data" / "05_multimodal_fusion"
PROCESSED_DIR = FUSION_DIR / "processed"
AUDIT_JSON_PATH = PROCESSED_DIR / "05_fusion_data_audit.json"

FUSION_SUBDIRS = ["synced", "events", "interim", "processed", "raw", "reports"]

BRANCH_PRED_PATHS = {
    "01_forest_segmentation": PROJECT_ROOT / "data/01_forest_segmentation/processed/forest_model_predictions_grid.parquet",
    "02b_smoke_sensor_aerosol": PROJECT_ROOT / "data/02b_smoke_sensor_aerosol/processed/smoke_sensor_grid_predictions.parquet",
    "03_thermal_fire_detection": PROJECT_ROOT / "data/03_thermal_fire_detection/processed/thermal_grid_predictions.parquet",
    "04_weather_risk_forecasting": PROJECT_ROOT / "data/04_weather_risk_forecasting/processed/weather_risk_grid_predictions.parquet",
}


def inspect_parquet_summary(pq_path: Path, canonical_grids: set[str] | None = None) -> dict[str, Any]:
    if not pq_path.exists():
        return {"exists": False, "status": "MISSING"}
    pf = pq.ParquetFile(pq_path)
    num_rows = int(pf.metadata.num_rows)
    schema = {f.name: str(f.type) for f in pf.schema_arrow}
    info: dict[str, Any] = {
        "exists": True,
        "status": "OK",
        "file": pq_path.name,
        "size_mb": round(pq_path.stat().st_size / (1024 * 1024), 4),
        "rows": num_rows,
        "schema": schema,
    }
    if num_rows <= 500_000:
        df = pd.read_parquet(pq_path)
        info["null_ratios_nonzero"] = {
            c: round(float(df[c].isna().mean()), 6)
            for c in df.columns
            if df[c].isna().any()
        }
        date_col = next((c for c in df.columns if any(k in c.lower() for k in ("date", "slot", "timestamp", "time"))), None)
        if date_col and len(df) > 0:
            s = df[date_col].dropna().astype(str)
            if len(s) > 0:
                info["time_range"] = [str(s.min()), str(s.max())]
        if "grid_id" in df.columns:
            gids = set(df["grid_id"].astype(str).unique())
            info["unique_grid_ids"] = len(gids)
            if canonical_grids is not None:
                info["canonical_460_overlap"] = len(gids & canonical_grids)
    return info


def audit_fusion_subdir(name: str, canonical_grids: set[str]) -> dict[str, Any]:
    subdir = FUSION_DIR / name
    if not subdir.exists():
        return {"exists": False, "status": "MISSING", "file_count": 0, "total_size_mb": 0.0}
    files = sorted([p for p in subdir.rglob("*") if p.is_file()], key=lambda p: p.name)
    if not files:
        return {"exists": True, "status": "EMPTY", "file_count": 0, "total_size_mb": 0.0}
    total_bytes = sum(p.stat().st_size for p in files)
    pq_details = [inspect_parquet_summary(p, canonical_grids) for p in files if p.suffix.lower() == ".parquet"]
    return {
        "exists": True,
        "status": "OK",
        "file_count": len(files),
        "total_size_mb": round(total_bytes / (1024 * 1024), 4),
        "files": [str(p.relative_to(subdir)).replace("\\", "/") for p in files[:20]],
        "parquet_details": pq_details,
    }


def main() -> None:
    forest_df = pd.read_parquet(BRANCH_PRED_PATHS["01_forest_segmentation"], columns=["grid_id"])
    canonical_grids = set(forest_df["grid_id"].astype(str).unique())

    subdir_audit = {name: audit_fusion_subdir(name, canonical_grids) for name in FUSION_SUBDIRS}

    # Check 5-branch prediction files
    branch_audit: dict[str, Any] = {}
    grid_sets: list[set[str]] = []
    for bname, bpath in BRANCH_PRED_PATHS.items():
        info = inspect_parquet_summary(bpath, canonical_grids)
        branch_audit[bname] = info
        if info.get("exists"):
            gset = set(pd.read_parquet(bpath, columns=["grid_id"])["grid_id"].astype(str).unique())
            grid_sets.append(gset)

    # Check 02a_smoke_detection processed dir
    p02a_dir = PROJECT_ROOT / "data/02a_smoke_detection/processed"
    p02a_files = [p.name for p in p02a_dir.iterdir()] if p02a_dir.exists() else []
    branch_audit["02a_smoke_detection"] = {
        "exists": p02a_dir.exists(),
        "status": "IMAGE_ROI_ONLY",
        "processed_files": p02a_files,
        "note": "02a is camera/image ROI inference (YOLO11s + ConvNeXt); no 460-grid tabular prediction parquet exists by design.",
    }

    common_460 = set.intersection(*grid_sets) if grid_sets else set()

    # Ground-truth & historical alignment sources
    gfa_zip = PROJECT_ROOT / "data/03_thermal_fire_detection/raw/gfa/SHP_ignitions.zip"
    gfa_info: dict[str, Any] = {"exists": gfa_zip.exists()}
    if gfa_zip.exists():
        with zipfile.ZipFile(gfa_zip) as z:
            gfa_info["size_mb"] = round(gfa_zip.stat().st_size / (1024 * 1024), 2)
            gfa_info["entries"] = [i.filename for i in z.infolist()[:12]]

    clean_fires = inspect_parquet_summary(
        PROJECT_ROOT / "data/03_thermal_fire_detection/processed/clean_forest_fires_vn_2000_2026.parquet"
    )
    weather_hist = inspect_parquet_summary(
        PROJECT_ROOT / "data/04_weather_risk_forecasting/processed/weather_forecast_grid_features.parquet"
    )
    thermal_hist = inspect_parquet_summary(
        PROJECT_ROOT / "data/03_thermal_fire_detection/processed/thermal_grid_features.parquet"
    )
    sat_hist = inspect_parquet_summary(
        PROJECT_ROOT / "data/02b_smoke_sensor_aerosol/processed/satellite_aerosol_features.parquet",
        canonical_grids,
    )

    report = {
        "stage": "05_multimodal_fusion",
        "fusion_subdirectories": subdir_audit,
        "five_branch_predictions": branch_audit,
        "common_canonical_grid_overlap": {
            "tabular_branches_checked": list(BRANCH_PRED_PATHS.keys()),
            "common_grid_count": len(common_460),
            "expected_grid_count": 460,
            "is_100_pct_aligned": len(common_460) == 460,
        },
        "ground_truth_and_historical_sources": {
            "gfa_shp_ignitions": gfa_info,
            "clean_forest_fires_2000_2026": clean_fires,
            "weather_forecast_grid_features": weather_hist,
            "thermal_grid_features": thermal_hist,
            "satellite_aerosol_features": sat_hist,
        },
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 05_MULTIMODAL_FUSION DATA AUDIT ===")
    for name, info in subdir_audit.items():
        print(f"05/{name:10s} | status={info['status']:7s} | files={info['file_count']:2d} | size={info['total_size_mb']:.4f} MB")
    if subdir_audit["synced"].get("parquet_details"):
        for pqd in subdir_audit["synced"]["parquet_details"]:
            print(f"  synced/{pqd['file']:18s} | rows={pqd['rows']} | grids={pqd.get('unique_grid_ids')} (460 overlap={pqd.get('canonical_460_overlap')}) | time={pqd.get('time_range')}")
    print(f"5-Branch 460-grid alignment (01, 02b, 03, 04): {len(common_460)}/460")
    print(f"Saved audit report -> {AUDIT_JSON_PATH}")


if __name__ == "__main__":
    main()
