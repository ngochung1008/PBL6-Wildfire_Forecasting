"""Bước 1 (Giai đoạn 01): Khám phá & Kiểm tra toàn vẹn dữ liệu Forest Segmentation.

Kiểm tra thực tế:
- 4 bộ dữ liệu thô (`raw/`): `deepglobe_landcover`, `EuroSAT_RGB`, `hansen_gfc_2000_2025`, `worldcover_10m`
- 2 file đã xử lý (`processed/`): `forest_mask_grid.parquet`, `sentinel2_worldcover_manifest.parquet`
- Cấu hình liên quan: `configs/regions_vn.yaml`, `configs/model_registry.yaml`, `vietnam_grid_025_forest.geojson`

Chạy trên Windows PowerShell:
    python ml_pipeline/01_forest_segmentation/01_explore_and_validate_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_STAGE_DIR = PROJECT_ROOT / "data" / "01_forest_segmentation"
RAW_DIR = DATA_STAGE_DIR / "raw"
PROCESSED_DIR = DATA_STAGE_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
GRID_GEOJSON_PATH = PROJECT_ROOT / "data" / "processed" / "vietnam_grid_025_forest.geojson"


def audit_deepglobe(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Kiểm tra cấu trúc và số lượng ảnh/mask trong `raw/deepglobe_landcover/`."""
    dg_dir = raw_dir / "deepglobe_landcover"
    if not dg_dir.is_dir():
        return {"exists": False, "path": str(dg_dir)}

    splits: dict[str, dict[str, int]] = {}
    for split in ("train", "valid", "test"):
        sp = dg_dir / split
        if sp.is_dir():
            files = [p.name for p in sp.iterdir() if p.is_file()]
            splits[split] = {
                "total": len(files),
                "sat_images": sum(1 for f in files if "_sat." in f),
                "mask_images": sum(1 for f in files if "_mask." in f),
            }

    class_dict_path = dg_dir / "class_dict.csv"
    classes = pd.read_csv(class_dict_path).to_dict(orient="records") if class_dict_path.is_file() else []
    meta_path = dg_dir / "metadata.csv"
    meta_rows = len(pd.read_csv(meta_path)) if meta_path.is_file() else 0

    return {
        "exists": True,
        "path": str(dg_dir),
        "splits": splits,
        "num_classes": len(classes),
        "classes": classes,
        "metadata_rows": meta_rows,
    }


def audit_eurosat(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Kiểm tra số lượng ảnh theo từng lớp trong `raw/EuroSAT_RGB/`."""
    es_dir = raw_dir / "EuroSAT_RGB"
    if not es_dir.is_dir():
        return {"exists": False, "path": str(es_dir)}

    class_counts: dict[str, int] = {}
    for sub in sorted(es_dir.iterdir()):
        if sub.is_dir():
            class_counts[sub.name] = sum(1 for p in sub.iterdir() if p.is_file())

    return {
        "exists": True,
        "path": str(es_dir),
        "num_classes": len(class_counts),
        "total_images": sum(class_counts.values()),
        "class_counts": class_counts,
    }


def audit_geotiff_dir(folder: Path, expected_exts: tuple[str, ...] = (".tif", ".tiff")) -> dict[str, Any]:
    """Kiểm tra thư mục chứa các file GeoTIFF (`hansen_gfc_2000_2025` hoặc `worldcover_10m`)."""
    if not folder.is_dir():
        return {"exists": False, "path": str(folder)}

    tifs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in expected_exts)
    total_mb = sum(p.stat().st_size for p in tifs) / (1024 * 1024)

    sample_meta: dict[str, Any] = {}
    if tifs:
        try:
            import rasterio

            with rasterio.open(tifs[0]) as ds:
                sample_meta = {
                    "sample_file": tifs[0].name,
                    "crs": str(ds.crs),
                    "shape": list(ds.shape),
                    "dtype": str(ds.dtypes[0]),
                    "bounds": [float(ds.bounds.left), float(ds.bounds.bottom), float(ds.bounds.right), float(ds.bounds.top)],
                }
        except Exception as exc:
            sample_meta = {"error": str(exc)}

    return {
        "exists": True,
        "path": str(folder),
        "num_files": len(tifs),
        "total_size_mb": round(total_mb, 2),
        "files": [p.name for p in tifs],
        "sample_metadata": sample_meta,
    }


def audit_processed_parquets(processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Kiểm tra schema, số dòng và tính tồn tại đường dẫn `patch_path` trong `processed/`."""
    out: dict[str, Any] = {}

    grid_pq = processed_dir / "forest_mask_grid.parquet"
    if grid_pq.is_file():
        df_g = pd.read_parquet(grid_pq)
        out["forest_mask_grid"] = {
            "exists": True,
            "rows": int(len(df_g)),
            "columns": df_g.columns.tolist(),
            "dtypes": {c: str(t) for c, t in df_g.dtypes.items()},
            "ecoregion_counts": df_g["ecoregion"].value_counts().to_dict() if "ecoregion" in df_g else {},
            "eligible_true": int(df_g["is_forest_eligible"].sum()) if "is_forest_eligible" in df_g else 0,
            "missing_shrub_grass": not ({"shrub_20_ratio", "grass_30_ratio"} <= set(df_g.columns)),
        }
    else:
        out["forest_mask_grid"] = {"exists": False}

    man_pq = processed_dir / "sentinel2_worldcover_manifest.parquet"
    if man_pq.is_file():
        df_m = pd.read_parquet(man_pq)
        paths = df_m["patch_path"].astype(str).tolist() if "patch_path" in df_m else []
        existing = 0
        for p in paths:
            pp = Path(p)
            if not pp.is_absolute():
                pp = PROJECT_ROOT / pp
            if pp.is_file():
                existing += 1
        out["sentinel2_worldcover_manifest"] = {
            "exists": True,
            "rows": int(len(df_m)),
            "columns": df_m.columns.tolist(),
            "ecoregion_counts": df_m["ecoregion"].value_counts().to_dict() if "ecoregion" in df_m else {},
            "local_patches_found": existing,
            "missing_local_patches": len(paths) - existing,
            "sample_patch_path": paths[0] if paths else "",
        }
    else:
        out["sentinel2_worldcover_manifest"] = {"exists": False}

    return out


def audit_configs() -> dict[str, Any]:
    """Đọc cấu hình vùng Việt Nam, model registry và lưới GeoJSON 460 ô."""
    regions_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "regions_vn.yaml").read_text(encoding="utf-8"))
    registry_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "model_registry.yaml").read_text(encoding="utf-8"))
    gj_count = 0
    if GRID_GEOJSON_PATH.is_file():
        gj = json.loads(GRID_GEOJSON_PATH.read_text(encoding="utf-8"))
        gj_count = len(gj.get("features", []))
    return {
        "regions_vn_ecoregions": list(regions_cfg.get("ecoregions", {}).keys()),
        "total_forest_cells_cfg": regions_cfg.get("grid", {}).get("total_forest_cells"),
        "geojson_features": gj_count,
        "forest_veto_threshold": registry_cfg.get("thresholds", {}).get("forest_veto"),
        "forest_seg_registry": registry_cfg.get("models", {}).get("forest_seg", {}),
    }


def run_full_audit(save_report: bool = True) -> dict[str, Any]:
    """Chạy kiểm toán toàn diện Giai đoạn 01 và lưu báo cáo JSON."""
    report = {
        "raw": {
            "deepglobe_landcover": audit_deepglobe(),
            "EuroSAT_RGB": audit_eurosat(),
            "hansen_gfc_2000_2025": audit_geotiff_dir(RAW_DIR / "hansen_gfc_2000_2025"),
            "worldcover_10m": audit_geotiff_dir(RAW_DIR / "worldcover_10m"),
        },
        "processed": audit_processed_parquets(),
        "configs": audit_configs(),
    }

    if save_report:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = REPORTS_DIR / "01_forest_segmentation_data_audit.json"
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def print_audit_summary(report: dict[str, Any]) -> None:
    """In tóm tắt kết quả kiểm tra ra console dễ đọc."""
    print("=" * 72)
    print("KIỂM TRA TOÀN VẸN DỮ LIỆU GIAI ĐOẠN 01 (01_forest_segmentation)")
    print("=" * 72)

    dg = report["raw"]["deepglobe_landcover"]
    if dg.get("exists"):
        print(f"[RAW] DeepGlobe Land Cover: {dg['splits']} | {dg['num_classes']} lớp | metadata={dg['metadata_rows']}")

    es = report["raw"]["EuroSAT_RGB"]
    if es.get("exists"):
        print(f"[RAW] EuroSAT_RGB: {es['total_images']:,} ảnh | {es['num_classes']} lớp")

    hg = report["raw"]["hansen_gfc_2000_2025"]
    if hg.get("exists"):
        print(f"[RAW] Hansen GFC 2000-2025: {hg['num_files']} GeoTIFF ({hg['total_size_mb']} MB)")

    wc = report["raw"]["worldcover_10m"]
    if wc.get("exists"):
        print(f"[RAW] ESA WorldCover 10m: {wc['num_files']} GeoTIFF ({wc['total_size_mb']} MB)")

    print("-" * 72)
    fg = report["processed"]["forest_mask_grid"]
    if fg.get("exists"):
        print(
            f"[PROC] forest_mask_grid.parquet: {fg['rows']} ô lưới | "
            f"eligible={fg['eligible_true']} | thiếu shrub/grass={fg['missing_shrub_grass']}"
        )

    man = report["processed"]["sentinel2_worldcover_manifest"]
    if man.get("exists"):
        print(
            f"[PROC] sentinel2_worldcover_manifest.parquet: {man['rows']} patches | "
            f"tồn tại cục bộ={man['local_patches_found']}/{man['rows']} | "
            f"sample path='{man['sample_patch_path']}'"
        )

    cfg = report["configs"]
    print("-" * 72)
    print(
        f"[CFG] Lưới GeoJSON={cfg['geojson_features']} ô | Vùng sinh thái={cfg['regions_vn_ecoregions']} | "
        f"forest_veto={cfg['forest_veto_threshold']}"
    )
    print(f"[OUT] Đã lưu báo cáo: {REPORTS_DIR / '01_forest_segmentation_data_audit.json'}")


if __name__ == "__main__":
    audit_report = run_full_audit(save_report=True)
    print_audit_summary(audit_report)
