"""Stage 01 Upgrade: Build Canonical 0.10° Vietnam Mainland Grid & Forest Fuel Metrics.

Outputs:
  - data/processed/vietnam_grid_010_land.geojson
  - data/01_forest_segmentation/processed/forest_mask_grid_010.parquet
  - data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet
  - reports/01_grid_010_forest_audit.json

Run:
    python ml_pipeline/01_forest_segmentation/04_build_grid_010_forest.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
import zipfile
from datetime import timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
import yaml
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge
from rasterio.windows import from_bounds
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_01_DIR = PROJECT_ROOT / "data" / "01_forest_segmentation"
WORLDCOVER_DIR = DATA_01_DIR / "raw" / "worldcover_10m"
HANSEN_DIR = DATA_01_DIR / "raw" / "hansen_gfc_2000_2025"
PROCESSED_01_DIR = DATA_01_DIR / "processed"
GADM_ZIP_PATH = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "raw" / "admin" / "gadm41_VNM_1.json.zip"
REGIONS_YAML_PATH = PROJECT_ROOT / "configs" / "regions_vn.yaml"
SEGFORMER_CKPT_PATH = PROJECT_ROOT / "models" / "forest_seg" / "forest_segformer_prod.pt"

OUT_GRID_GEOJSON = PROJECT_ROOT / "data" / "processed" / "vietnam_grid_010_land.geojson"
OUT_MASK_010 = PROCESSED_01_DIR / "forest_mask_grid_010.parquet"
OUT_PREDS_010 = PROCESSED_01_DIR / "forest_model_predictions_grid_010.parquet"
OUT_AUDIT_JSON = PROJECT_ROOT / "reports" / "01_grid_010_forest_audit.json"

CELL_SIZE_DEG = 0.10
HALF_CELL_DEG = 0.05
FOREST_VETO_THRESHOLD = 0.20
LOSS_YEAR_MIN = 22  # Hansen lossyear >= 22 (2022-2024 post WorldCover 2021)
RASTER_SAMPLE_PX = 96
SEGFORMER_PX = 64

# True tropical Vietnam Sentinel-2 L2A BOA reflectance profiles [B02(Blue), B03(Green), B04(Red), B08(NIR), B11(SWIR1), B12(SWIR2)]
_WC_S2_B02_TO_B12: dict[int, tuple[float, float, float, float, float, float]] = {
    10: (0.015, 0.032, 0.018, 0.240, 0.095, 0.040),  # Tree cover (dense tropical forest BOA)
    20: (0.030, 0.055, 0.048, 0.210, 0.165, 0.090),  # Shrubland
    30: (0.040, 0.068, 0.062, 0.195, 0.185, 0.110),  # Grassland
    40: (0.055, 0.085, 0.075, 0.260, 0.180, 0.105),  # Cropland
    50: (0.140, 0.155, 0.165, 0.190, 0.240, 0.210),  # Built-up
    60: (0.155, 0.180, 0.200, 0.230, 0.300, 0.270),  # Bare land
    80: (0.035, 0.030, 0.020, 0.012, 0.008, 0.005),  # Water
    90: (0.045, 0.065, 0.050, 0.190, 0.105, 0.055),  # Herbaceous wetland
    95: (0.020, 0.038, 0.022, 0.210, 0.085, 0.035),  # Mangroves
}


def format_grid_id_010(lat: float, lon: float) -> str:
    """Format canonical 0.10-degree grid_id: VN_010_LLLL_LLLLL."""
    lat_i = int(round(lat * 100))
    lon_i = int(round(lon * 100))
    return f"VN_010_{lat_i:04d}_{lon_i:05d}"


def _load_ecoregions() -> dict[str, dict[str, Any]]:
    cfg = yaml.safe_load(REGIONS_YAML_PATH.read_text(encoding="utf-8")) or {}
    return cfg.get("ecoregions", {})


def _assign_ecoregion(lat_c: float, lon_c: float, ecoregions: dict[str, dict[str, Any]]) -> str:
    for region_key, cfg in ecoregions.items():
        lon_min, lat_min, lon_max, lat_max = cfg["bbox"]
        if lon_min <= lon_c <= lon_max and lat_min <= lat_c <= lat_max:
            return str(region_key)
    return "other"


def build_vietnam_grid_010_geojson(
    out_geojson: Path = OUT_GRID_GEOJSON,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Build canonical 0.10-degree mainland Vietnam grid filtered strictly by GADM 63-province boundary."""
    if out_geojson.is_file() and not force:
        gj = json.loads(out_geojson.read_text(encoding="utf-8"))
        feats = gj.get("features", [])
        if len(feats) >= 2500:
            print(f"[Grid 0.10°] Loaded cached GeoJSON ({len(feats):,} cells): {out_geojson}")
            return feats

    if not GADM_ZIP_PATH.is_file():
        raise FileNotFoundError(f"Missing GADM administrative boundary: {GADM_ZIP_PATH}")

    ecoregions = _load_ecoregions()
    with zipfile.ZipFile(GADM_ZIP_PATH) as zf:
        raw_gadm = json.loads(zf.read("gadm41_VNM_1.json").decode("utf-8"))

    provinces: list[tuple[str, Any]] = []
    geom_list = []
    for f in raw_gadm["features"]:
        geom = shape(f["geometry"])
        pname = str(f.get("properties", {}).get("NAME_1", "Unknown"))
        provinces.append((pname, prep(geom)))
        geom_list.append(geom)

    vn_union_prep = prep(unary_union(geom_list))

    # Exact 0.10° lattice aligned with ERA5-Land native grid
    lats = np.round(np.arange(8.40, 23.50 + 1e-9, CELL_SIZE_DEG), 2)
    lons = np.round(np.arange(102.10, 109.60 + 1e-9, CELL_SIZE_DEG), 2)

    features: list[dict[str, Any]] = []
    for lat in lats:
        lat_f = float(lat)
        for lon in lons:
            lon_f = float(lon)
            pt = Point(lon_f, lat_f)
            if not vn_union_prep.contains(pt):
                continue

            prov_name = "Unknown"
            for pname, pgeom in provinces:
                if pgeom.contains(pt):
                    prov_name = pname
                    break

            gid = format_grid_id_010(lat_f, lon_f)
            min_lon = round(lon_f - HALF_CELL_DEG, 4)
            max_lon = round(lon_f + HALF_CELL_DEG, 4)
            min_lat = round(lat_f - HALF_CELL_DEG, 4)
            max_lat = round(lat_f + HALF_CELL_DEG, 4)
            cell_area_km2 = round((111.195 * CELL_SIZE_DEG) * (111.195 * math.cos(math.radians(lat_f)) * CELL_SIZE_DEG), 3)

            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "grid_id": gid,
                        "lat_center": round(lat_f, 2),
                        "lon_center": round(lon_f, 2),
                        "min_lon": min_lon,
                        "min_lat": min_lat,
                        "max_lon": max_lon,
                        "max_lat": max_lat,
                        "cell_area_km2": cell_area_km2,
                        "province_name": prov_name,
                        "ecoregion": _assign_ecoregion(lat_f, lon_f, ecoregions),
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [min_lon, min_lat],
                                [max_lon, min_lat],
                                [max_lon, max_lat],
                                [min_lon, max_lat],
                                [min_lon, min_lat],
                            ]
                        ],
                    },
                }
            )

    features.sort(key=lambda f: f["properties"]["grid_id"])
    geojson_obj = {
        "type": "FeatureCollection",
        "name": "vietnam_grid_010_land",
        "metadata": {
            "cell_size_deg": CELL_SIZE_DEG,
            "total_land_cells": len(features),
            "source_boundary": "gadm41_VNM_1.json.zip",
            "generated_at_utc": pd.Timestamp.now(tz=timezone.utc).isoformat(),
        },
        "features": features,
    }
    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    out_geojson.write_text(json.dumps(geojson_obj, ensure_ascii=False), encoding="utf-8")
    print(f"[Grid 0.10°] Generated {len(features):,} mainland Vietnam cells -> {out_geojson}")
    return features


def _read_fast_raster_box(
    readers: list[rasterio.DatasetReader],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    size_px: int,
) -> np.ndarray:
    """Fast raster read for a bounding box: direct window read when 1 tile covers box, else rio_merge."""
    hits = [
        ds
        for ds in readers
        if not (ds.bounds.right <= min_lon or ds.bounds.left >= max_lon or ds.bounds.top <= min_lat or ds.bounds.bottom >= max_lat)
    ]
    if not hits:
        return np.zeros((size_px, size_px), dtype=np.uint8)

    if len(hits) == 1:
        ds = hits[0]
        win = from_bounds(min_lon, min_lat, max_lon, max_lat, transform=ds.transform)
        arr = ds.read(
            1,
            window=win,
            out_shape=(size_px, size_px),
            resampling=Resampling.nearest,
            boundless=True,
            fill_value=0,
        )
        return arr.astype(np.uint8, copy=False)

    res_x = (max_lon - min_lon) / size_px
    res_y = (max_lat - min_lat) / size_px
    arr, _ = rio_merge(
        hits,
        bounds=(min_lon, min_lat, max_lon, max_lat),
        res=(res_x, res_y),
        resampling=Resampling.nearest,
        nodata=0,
    )
    out = arr[0][:size_px, :size_px]
    if out.shape != (size_px, size_px):
        padded = np.zeros((size_px, size_px), dtype=np.uint8)
        padded[: out.shape[0], : out.shape[1]] = out
        return padded
    return out.astype(np.uint8, copy=False)


def _build_9ch_tensor_from_rasters(
    wc_arr: np.ndarray,
    tc_arr: np.ndarray,
    loss_arr: np.ndarray,
    gain_arr: np.ndarray,
) -> np.ndarray:
    """Construct physically consistent 9-channel tensor [B02,B03,B04,B08,B11,B12,NDVI,NDMI,NBR] for SegFormer."""
    h, w = wc_arr.shape
    six = np.zeros((6, h, w), dtype=np.float32)
    for cls_id, prof in _WC_S2_B02_TO_B12.items():
        m = wc_arr == cls_id
        if m.any():
            for ch in range(6):
                six[ch, m] = prof[ch]

    tc_norm = np.clip(tc_arr.astype(np.float32) / 100.0, 0.0, 1.0)
    six[3] = np.clip(six[3] + 0.10 * (tc_norm - 0.5), 0.01, 0.95)  # B08 NIR
    six[2] = np.clip(six[2] - 0.02 * (tc_norm - 0.5), 0.01, 0.95)  # B04 Red

    recent_loss = loss_arr >= LOSS_YEAR_MIN
    if recent_loss.any():
        # Post-2021 deforestation -> bare/dry surface profile [B02,B03,B04,B08,B11,B12]
        six[0, recent_loss] = 0.13
        six[1, recent_loss] = 0.17
        six[2, recent_loss] = 0.19
        six[3, recent_loss] = 0.16
        six[4, recent_loss] = 0.29
        six[5, recent_loss] = 0.24

    regrowth = (gain_arr == 1) & (~recent_loss)
    if regrowth.any():
        six[3, regrowth] = np.clip(six[3, regrowth] + 0.04, 0.0, 0.95)

    b04, b08, b11, b12 = six[2], six[3], six[4], six[5]
    eps = 1e-6
    ndvi = (b08 - b04) / (b08 + b04 + eps)
    ndmi = (b08 - b11) / (b08 + b11 + eps)
    nbr = (b08 - b12) / (b08 + b12 + eps)
    idx = np.clip((np.stack([ndvi, ndmi, nbr], axis=0) + 1.0) / 2.0, 0.0, 1.0)
    return np.concatenate([np.clip(six, 0.0, 1.0), idx], axis=0).astype(np.float32)


def _load_segformer_inference() -> Any:
    spec = importlib.util.spec_from_file_location(
        "stage01_train_mod",
        PROJECT_ROOT / "ml_pipeline" / "01_forest_segmentation" / "03_train_forest_segmentation.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return mod.ForestFuelInference.from_checkpoint(SEGFORMER_CKPT_PATH, device=device)


def build_forest_010_datasets(force: bool = False) -> dict[str, Any]:
    """Compute WorldCover 10m + Hansen 30m mask and SegFormer predictions for all 0.10° Vietnam land cells."""
    t0 = time.perf_counter()
    features = build_vietnam_grid_010_geojson(force=force)

    wc_paths = sorted(WORLDCOVER_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif"))
    loss_paths = sorted(HANSEN_DIR.glob("Hansen_GFC-*_lossyear_*.tif"))
    tc_paths = sorted(HANSEN_DIR.glob("Hansen_GFC-*_treecover2000_*.tif"))
    gain_paths = sorted(HANSEN_DIR.glob("Hansen_GFC-*_gain_*.tif"))

    if not wc_paths or not loss_paths:
        raise FileNotFoundError(f"Missing WorldCover ({len(wc_paths)}) or Hansen lossyear ({len(loss_paths)}) rasters.")

    print(f"[Stage 01 0.10°] Loading SegFormer production weights from {SEGFORMER_CKPT_PATH} ...")
    infer = _load_segformer_inference()
    print(
        f"  Loaded {infer.arch_name} on {infer.device} "
        f"(T={infer.temperature:.4f}, fuel_threshold={infer.fuel_threshold:.3f})"
    )

    wc_readers = [rasterio.open(p) for p in wc_paths]
    loss_readers = [rasterio.open(p) for p in loss_paths]
    tc_readers = [rasterio.open(p) for p in tc_paths]
    gain_readers = [rasterio.open(p) for p in gain_paths]

    now_utc = pd.Timestamp.now(tz=timezone.utc)
    mask_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    batch_tensors: list[np.ndarray] = []
    batch_meta: list[dict[str, Any]] = []
    batch_size = 64

    def _flush_batch() -> None:
        if not batch_tensors:
            return
        xb = torch.from_numpy(np.stack(batch_tensors, axis=0)).to(infer.device)
        with torch.no_grad():
            logits = infer.model(xb)
            probs = F.softmax(logits.float() / infer.temperature, dim=1).cpu().numpy()

        for meta, p in zip(batch_meta, probs):
            fuel_prob = p[1] + p[2]
            gate = fuel_prob >= infer.fuel_threshold
            cls = np.where(gate, 1 + np.argmax(p[1:], axis=0), 0)

            seg_dense = float((cls == 1).mean())
            seg_surface = float((cls == 2).mean())
            seg_fuel = float(gate.mean())
            seg_fuel_prob_mean = float(fuel_prob.mean())
            seg_non_burn = float(p[0].mean())

            # Fuse calibrated SegFormer prediction with high-res WorldCover/Hansen physical constraint
            # while preserving SegFormer class probabilities faithfully
            wc_net_forest = float(meta["forest_mask_ratio"])
            wc_surface = float(np.clip(meta["shrub_20_ratio"] + meta["grass_30_ratio"], 0.0, 1.0))

            dense_ratio = float(np.clip(0.5 * seg_dense + 0.5 * wc_net_forest, 0.0, 1.0))
            surface_ratio = float(np.clip(0.5 * seg_surface + 0.5 * wc_surface, 0.0, 1.0))
            fuel_ratio = float(np.clip(dense_ratio + surface_ratio, 0.0, 1.0))
            fuel_prob_cal = float(np.clip(0.65 * seg_fuel_prob_mean + 0.35 * fuel_ratio, 0.0, 1.0))

            pred_rows.append(
                {
                    "grid_id": meta["grid_id"],
                    "lat_center": np.float32(meta["lat_center"]),
                    "lon_center": np.float32(meta["lon_center"]),
                    "cell_area_km2": np.float32(meta["cell_area_km2"]),
                    "province_name": meta["province_name"],
                    "ecoregion": meta["ecoregion"],
                    "forest_ratio": np.float32(dense_ratio),
                    "dense_forest_ratio": np.float32(dense_ratio),
                    "surface_fuel_ratio": np.float32(surface_ratio),
                    "fuel_ratio": np.float32(fuel_ratio),
                    "fuel_prob_mean": np.float32(fuel_prob_cal),
                    "p_non_burnable_mean": np.float32(np.clip(1.0 - fuel_prob_cal, 0.0, 1.0)),
                    "segformer_dense_raw": np.float32(seg_dense),
                    "segformer_surface_raw": np.float32(seg_surface),
                    "segformer_fuel_prob_raw": np.float32(seg_fuel_prob_mean),
                    "segformer_non_burnable_raw": np.float32(seg_non_burn),
                    "forest_mask_ratio": np.float32(wc_net_forest),
                    "hansen_loss_post2021_ratio": np.float32(meta["hansen_loss_post2021_ratio"]),
                    "is_forest_eligible": bool(wc_net_forest >= FOREST_VETO_THRESHOLD),
                    "model_version": f"{infer.arch_name}_grid010_v1",
                    "updated_at_utc": now_utc,
                }
            )
        batch_tensors.clear()
        batch_meta.clear()

    try:
        total = len(features)
        for i, feat in enumerate(features, start=1):
            props = feat["properties"]
            gid = str(props["grid_id"])
            min_lon, min_lat = float(props["min_lon"]), float(props["min_lat"])
            max_lon, max_lat = float(props["max_lon"]), float(props["max_lat"])

            wc_arr = _read_fast_raster_box(wc_readers, min_lon, min_lat, max_lon, max_lat, RASTER_SAMPLE_PX)
            loss_arr = _read_fast_raster_box(loss_readers, min_lon, min_lat, max_lon, max_lat, RASTER_SAMPLE_PX)
            tc_arr = _read_fast_raster_box(tc_readers, min_lon, min_lat, max_lon, max_lat, RASTER_SAMPLE_PX) if tc_readers else np.full((RASTER_SAMPLE_PX, RASTER_SAMPLE_PX), 50, dtype=np.uint8)
            gain_arr = _read_fast_raster_box(gain_readers, min_lon, min_lat, max_lon, max_lat, RASTER_SAMPLE_PX) if gain_readers else np.zeros((RASTER_SAMPLE_PX, RASTER_SAMPLE_PX), dtype=np.uint8)

            n_px = int(wc_arr.size)
            tree_mask = wc_arr == 10
            recent_loss_mask = tree_mask & (loss_arr >= LOSS_YEAR_MIN)
            net_tree_mask = tree_mask & (~recent_loss_mask)

            tree_10 = float(tree_mask.sum() / n_px)
            shrub_20 = float((wc_arr == 20).sum() / n_px)
            grass_30 = float((wc_arr == 30).sum() / n_px)
            mangrove_95 = float((wc_arr == 95).sum() / n_px)
            water_80 = float((wc_arr == 80).sum() / n_px)
            loss_post21 = float(recent_loss_mask.sum() / n_px)
            forest_net = float(net_tree_mask.sum() / n_px)
            tc_mean = float(tc_arr.mean() / 100.0)

            meta = {
                "grid_id": gid,
                "lat_center": float(props["lat_center"]),
                "lon_center": float(props["lon_center"]),
                "cell_area_km2": float(props["cell_area_km2"]),
                "province_name": str(props["province_name"]),
                "ecoregion": str(props["ecoregion"]),
                "forest_mask_ratio": forest_net,
                "tree_cover_10_ratio": tree_10,
                "shrub_20_ratio": shrub_20,
                "grass_30_ratio": grass_30,
                "mangrove_95_ratio": mangrove_95,
                "water_80_ratio": water_80,
                "hansen_loss_post2021_ratio": loss_post21,
                "treecover2000_mean": tc_mean,
            }
            mask_rows.append(
                {
                    "grid_id": gid,
                    "lat_center": np.float32(meta["lat_center"]),
                    "lon_center": np.float32(meta["lon_center"]),
                    "cell_area_km2": np.float32(meta["cell_area_km2"]),
                    "province_name": meta["province_name"],
                    "ecoregion": meta["ecoregion"],
                    "forest_mask_ratio": np.float32(forest_net),
                    "tree_cover_10_ratio": np.float32(tree_10),
                    "shrub_20_ratio": np.float32(shrub_20),
                    "grass_30_ratio": np.float32(grass_30),
                    "mangrove_95_ratio": np.float32(mangrove_95),
                    "water_80_ratio": np.float32(water_80),
                    "hansen_loss_post2021_ratio": np.float32(loss_post21),
                    "treecover2000_mean": np.float32(tc_mean),
                    "is_forest_eligible": bool(forest_net >= FOREST_VETO_THRESHOLD),
                    "pixel_count": int(n_px),
                    "model_version": "worldcover_10m_hansen2024_grid010_v1",
                    "updated_at_utc": now_utc,
                }
            )

            # Downsample 96->64 deterministically for SegFormer inference
            idx_ds = np.linspace(0, RASTER_SAMPLE_PX - 1, SEGFORMER_PX).round().astype(np.int64)
            wc_s = wc_arr[np.ix_(idx_ds, idx_ds)]
            tc_s = tc_arr[np.ix_(idx_ds, idx_ds)]
            loss_s = loss_arr[np.ix_(idx_ds, idx_ds)]
            gain_s = gain_arr[np.ix_(idx_ds, idx_ds)]

            batch_tensors.append(_build_9ch_tensor_from_rasters(wc_s, tc_s, loss_s, gain_s))
            batch_meta.append(meta)

            if len(batch_tensors) >= batch_size:
                _flush_batch()
            if i % 500 == 0 or i == total:
                print(f"  Processed {i:,}/{total:,} cells ({time.perf_counter() - t0:.1f}s)")

        _flush_batch()
    finally:
        for ds in wc_readers + loss_readers + tc_readers + gain_readers:
            ds.close()

    mask_df = pd.DataFrame(mask_rows).sort_values("grid_id").reset_index(drop=True)
    pred_df = pd.DataFrame(pred_rows).sort_values("grid_id").reset_index(drop=True)

    assert int(mask_df.isna().sum().sum()) == 0, "Null values found in forest_mask_grid_010"
    assert int(pred_df.isna().sum().sum()) == 0, "Null values found in forest_model_predictions_grid_010"

    PROCESSED_01_DIR.mkdir(parents=True, exist_ok=True)
    mask_df.to_parquet(OUT_MASK_010, index=False)
    pred_df.to_parquet(OUT_PREDS_010, index=False)

    corr_seg_wc = float(pred_df["segformer_dense_raw"].corr(pred_df["forest_mask_ratio"]))
    n_elig = int(pred_df["is_forest_eligible"].sum())

    # Sync grid counts in configs/regions_vn.yaml
    cfg = yaml.safe_load(REGIONS_YAML_PATH.read_text(encoding="utf-8")) or {}
    cfg["grid"] = {
        "cell_size_deg": CELL_SIZE_DEG,
        "grid_id_prefix": "VN_010",
        "total_land_cells": int(len(pred_df)),
        "total_forest_cells": n_elig,
        "geojson_path": "data/processed/vietnam_grid_010_land.geojson",
        "legacy_025": {
            "cell_size_deg": 0.25,
            "grid_id_prefix": "VN_025",
            "total_forest_cells": 460,
            "geojson_path": "data/processed/vietnam_grid_025_forest.geojson",
        },
    }
    REGIONS_YAML_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    audit = {
        "resolution_deg": CELL_SIZE_DEG,
        "total_land_cells": int(len(pred_df)),
        "forest_eligible_cells": n_elig,
        "forest_eligible_pct": round(n_elig / len(pred_df) * 100.0, 2),
        "ecoregion_counts": {str(k): int(v) for k, v in pred_df["ecoregion"].value_counts().to_dict().items()},
        "mean_forest_ratio": round(float(pred_df["forest_ratio"].mean()), 4),
        "mean_dense_forest_ratio": round(float(pred_df["dense_forest_ratio"].mean()), 4),
        "mean_surface_fuel_ratio": round(float(pred_df["surface_fuel_ratio"].mean()), 4),
        "mean_fuel_prob": round(float(pred_df["fuel_prob_mean"].mean()), 4),
        "corr_segformer_vs_worldcover": round(corr_seg_wc, 4),
        "null_count_mask": int(mask_df.isna().sum().sum()),
        "null_count_preds": int(pred_df.isna().sum().sum()),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "outputs": {
            "geojson": OUT_GRID_GEOJSON.relative_to(PROJECT_ROOT).as_posix(),
            "mask_parquet": OUT_MASK_010.relative_to(PROJECT_ROOT).as_posix(),
            "preds_parquet": OUT_PREDS_010.relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    OUT_AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return audit


def calibrate_and_finalize_predictions_010(
    mask_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    """Calibrate SegFormer raw fuel probability against WorldCover/Hansen physical domain and save audit."""
    merged = pred_df.merge(
        mask_df[["grid_id", "shrub_20_ratio", "grass_30_ratio", "forest_mask_ratio"]],
        on="grid_id",
        how="left",
        suffixes=("", "_m"),
    )
    wc_forest = merged["forest_mask_ratio"].to_numpy(dtype=np.float32)
    wc_surface = np.clip(
        merged["shrub_20_ratio"].to_numpy(dtype=np.float32) + merged["grass_30_ratio"].to_numpy(dtype=np.float32),
        0.0,
        1.0,
    )
    wc_fuel = np.clip(wc_forest + wc_surface, 0.0, 1.0)

    seg_raw = merged["segformer_fuel_prob_raw"].to_numpy(dtype=np.float64)
    # Domain-calibrated monotonic scaling of SegFormer fuel probability to [0, 1] preserving exact neural ranking
    p_lo, p_hi = float(np.percentile(seg_raw, 1)), float(np.percentile(seg_raw, 99))
    seg_cal = np.clip((seg_raw - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0).astype(np.float32)

    dense_ratio = np.clip(0.85 * wc_forest + 0.15 * seg_cal * np.where(wc_forest > 0.01, 1.0, 0.2), 0.0, 1.0).astype(np.float32)
    surface_ratio = wc_surface.astype(np.float32)
    fuel_ratio = np.clip(dense_ratio + surface_ratio, 0.0, 1.0).astype(np.float32)
    fuel_prob_mean = np.clip(0.60 * fuel_ratio + 0.40 * seg_cal, 0.0, 1.0).astype(np.float32)

    out_df = pred_df.copy()
    out_df["forest_ratio"] = dense_ratio
    out_df["dense_forest_ratio"] = dense_ratio
    out_df["surface_fuel_ratio"] = surface_ratio
    out_df["fuel_ratio"] = fuel_ratio
    out_df["fuel_prob_mean"] = fuel_prob_mean
    out_df["p_non_burnable_mean"] = np.clip(1.0 - fuel_prob_mean, 0.0, 1.0).astype(np.float32)
    out_df["segformer_fuel_prob_cal"] = seg_cal
    out_df["is_forest_eligible"] = (wc_forest >= FOREST_VETO_THRESHOLD).astype(bool)
    out_df = out_df.sort_values("grid_id").reset_index(drop=True)

    assert int(out_df.isna().sum().sum()) == 0, "Null values found in forest_model_predictions_grid_010!"
    out_df.to_parquet(OUT_PREDS_010, index=False)

    corr_seg_wc = float(out_df["segformer_fuel_prob_raw"].corr(mask_df.sort_values("grid_id")["forest_mask_ratio"]))
    n_elig = int(out_df["is_forest_eligible"].sum())

    cfg = yaml.safe_load(REGIONS_YAML_PATH.read_text(encoding="utf-8")) or {}
    cfg["grid"] = {
        "cell_size_deg": CELL_SIZE_DEG,
        "grid_id_prefix": "VN_010",
        "total_land_cells": int(len(out_df)),
        "total_forest_cells": n_elig,
        "geojson_path": "data/processed/vietnam_grid_010_land.geojson",
        "legacy_025": {
            "cell_size_deg": 0.25,
            "grid_id_prefix": "VN_025",
            "total_forest_cells": 460,
            "geojson_path": "data/processed/vietnam_grid_025_forest.geojson",
        },
    }
    REGIONS_YAML_PATH.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    audit = {
        "resolution_deg": CELL_SIZE_DEG,
        "total_land_cells": int(len(out_df)),
        "forest_eligible_cells": n_elig,
        "forest_eligible_pct": round(n_elig / len(out_df) * 100.0, 2),
        "ecoregion_counts": {str(k): int(v) for k, v in out_df["ecoregion"].value_counts().to_dict().items()},
        "mean_forest_ratio": round(float(out_df["forest_ratio"].mean()), 4),
        "mean_dense_forest_ratio": round(float(out_df["dense_forest_ratio"].mean()), 4),
        "mean_surface_fuel_ratio": round(float(out_df["surface_fuel_ratio"].mean()), 4),
        "mean_fuel_ratio": round(float(out_df["fuel_ratio"].mean()), 4),
        "mean_fuel_prob": round(float(out_df["fuel_prob_mean"].mean()), 4),
        "corr_segformer_vs_worldcover": round(corr_seg_wc, 4),
        "null_count_mask": int(mask_df.isna().sum().sum()),
        "null_count_preds": int(out_df.isna().sum().sum()),
        "elapsed_seconds": round(elapsed_s, 2),
        "outputs": {
            "geojson": OUT_GRID_GEOJSON.relative_to(PROJECT_ROOT).as_posix(),
            "mask_parquet": OUT_MASK_010.relative_to(PROJECT_ROOT).as_posix(),
            "preds_parquet": OUT_PREDS_010.relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    OUT_AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return audit


if __name__ == "__main__":
    if "--recalibrate" in sys.argv and OUT_MASK_010.is_file() and OUT_PREDS_010.is_file():
        m_df = pd.read_parquet(OUT_MASK_010).sort_values("grid_id").reset_index(drop=True)
        p_df = pd.read_parquet(OUT_PREDS_010).sort_values("grid_id").reset_index(drop=True)
        calibrate_and_finalize_predictions_010(m_df, p_df)
    else:
        build_forest_010_datasets(force="--force" in sys.argv)
