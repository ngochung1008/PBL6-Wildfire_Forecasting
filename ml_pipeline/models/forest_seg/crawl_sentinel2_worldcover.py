"""Crawler tải cặp ảnh Sentinel-2 (RGB + NIR + SWIR 10m) & nhãn ESA WorldCover (Tree Cover = 10)
cho 5 vùng sinh thái rừng Việt Nam (Model 1 — Semantic Segmentation).

Hỗ trợ 3 nhà cung cấp (tự động chọn hoặc chỉ định `--provider`):
1. ``earth_search_stac`` (mặc định không cần API key): Earth Search AWS STAC (`sentinel-2-l2a`)
   kết hợp kho COG công khai `ESA WorldCover 2021 v200` trên AWS S3.
2. ``copernicus``: Copernicus Data Space Ecosystem (CDSE STAC + OAuth2).
3. ``gee``: Google Earth Engine (`COPERNICUS/S2_SR_HARMONIZED` + `ESA/WorldCover/v200`).
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from ml_pipeline.core.config.settings import (
    FOREST_SEG_DATA_DIR,
    VIETNAM_FOREST_ECOREGIONS,
)
from ml_pipeline.core.schemas.multimodal_schema import validate_multimodal_df
from ml_pipeline.core.utils.checkpoint_manager import CheckpointManager
from ml_pipeline.sync.temporal_aligner import assign_vietnam_grid_id, load_grid_metadata

EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1/search"
CDSE_STAC_URL = "https://catalogue.dataspace.copernicus.eu/stac/search"
CDSE_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
)
ESA_WORLDCOVER_S3_TEMPLATE = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)

# Kênh Sentinel-2 L2A chuẩn Earth Search: RGB (B04, B03, B02) + NIR (B08) + SWIR (B11, B12)
S2_BAND_KEYS_STAC = ("red", "green", "blue", "nir", "swir16", "swir22")
S2_BAND_KEYS_GEE = ("B4", "B3", "B2", "B8", "B11", "B12")
WORLDCOVER_TREE_CLASS = 10
WORLDCOVER_MANGROVE_CLASS = 95
S2_SCL_CLOUD_MASK_VALUES = (0, 1, 3, 8, 9, 10)  # NoData, Sat, Shadow, Cloud Med/High, Cirrus


def worldcover_tile_name(lat: float, lon: float) -> str:
    """Tính tên tile 3°x3° chuẩn của ESA WorldCover v200 (ví dụ `N21E105`)."""
    lat_sw = int(np.floor(lat / 3.0) * 3)
    lon_sw = int(np.floor(lon / 3.0) * 3)
    ns = "N" if lat_sw >= 0 else "S"
    ew = "E" if lon_sw >= 0 else "W"
    return f"{ns}{abs(lat_sw):02d}{ew}{abs(lon_sw):03d}"


def worldcover_tile_url(lat: float, lon: float) -> str:
    """Trả về HTTPS URL trực tiếp tới GeoTIFF ESA WorldCover 10m v200."""
    return ESA_WORLDCOVER_S3_TEMPLATE.format(tile=worldcover_tile_name(lat, lon))


def build_region_sampling_points(
    ecoregions: list[str] | None = None,
    points_per_region: int = 3,
) -> list[dict[str, Any]]:
    """Tạo danh sách điểm lấy mẫu phân tầng trên 5 vùng sinh thái rừng Việt Nam."""
    selected = ecoregions or list(VIETNAM_FOREST_ECOREGIONS.keys())
    points: list[dict[str, Any]] = []
    grid_meta = load_grid_metadata()

    for reg in selected:
        if reg not in VIETNAM_FOREST_ECOREGIONS:
            raise ValueError(f"Unknown ecoregion '{reg}'. Valid: {list(VIETNAM_FOREST_ECOREGIONS)}")
        cfg = VIETNAM_FOREST_ECOREGIONS[reg]
        # Ưu tiên tọa độ mẫu tiêu biểu trước, sau đó lấy thêm tâm ô lưới thuộc vùng sinh thái
        base_pts = [(float(lat), float(lon)) for lat, lon in cfg["sample_points"]]
        reg_cells = grid_meta[grid_meta["ecoregion"] == reg]
        if len(reg_cells) > 0 and len(base_pts) < points_per_region:
            step = max(1, len(reg_cells) // max(1, points_per_region - len(base_pts)))
            extra = reg_cells.iloc[::step][["lat_center", "lon_center"]].values.tolist()
            base_pts.extend((float(r[0]), float(r[1])) for r in extra)

        for idx, (lat, lon) in enumerate(base_pts[:points_per_region]):
            gid_arr = assign_vietnam_grid_id([lat], [lon])
            gid = gid_arr[0] if gid_arr[0] is not None else f"REGION_{reg.upper()}"
            points.append(
                {
                    "ecoregion": reg,
                    "ecoregion_name": cfg["name"],
                    "sample_id": f"{reg}_{idx:02d}",
                    "lat": lat,
                    "lon": lon,
                    "grid_id": str(gid),
                    "worldcover_tile": worldcover_tile_name(lat, lon),
                    "worldcover_url": worldcover_tile_url(lat, lon),
                }
            )
    return points


def search_earth_search_stac(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    max_cloud: float = 15.0,
    limit: int = 5,
    timeout: int = 25,
) -> list[dict[str, Any]]:
    """Tìm cảnh Sentinel-2 L2A ít mây từ Earth Search AWS STAC (không cần xác thực)."""
    pad = 0.04  # ~4.4km bbox quanh điểm mẫu
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [lon - pad, lat - pad, lon + pad, lat + pad],
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lte": float(max_cloud)}},
        "limit": int(limit),
    }
    resp = requests.post(EARTH_SEARCH_STAC_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    features = resp.json().get("features", [])
    features.sort(key=lambda f: float(f.get("properties", {}).get("eo:cloud_cover", 100.0)))
    return features


def get_cdse_access_token() -> str | None:
    """Lấy Access Token OAuth2 từ Copernicus Data Space Ecosystem nếu có thông tin xác thực."""
    client_id = os.getenv("CDSE_CLIENT_ID")
    client_secret = os.getenv("CDSE_CLIENT_SECRET")
    username = os.getenv("CDSE_USERNAME")
    password = os.getenv("CDSE_PASSWORD")
    if client_id and client_secret:
        data = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
    elif username and password:
        data = {
            "grant_type": "password",
            "client_id": "cdse-public",
            "username": username,
            "password": password,
        }
    else:
        return None
    resp = requests.post(CDSE_TOKEN_URL, data=data, timeout=20)
    resp.raise_for_status()
    return str(resp.json()["access_token"])


def search_cdse_stac(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    limit: int = 5,
    timeout: int = 25,
) -> list[dict[str, Any]]:
    """Tìm cảnh Sentinel-2 L2A qua Copernicus Data Space STAC API."""
    pad = 0.04
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [lon - pad, lat - pad, lon + pad, lat + pad],
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": int(limit),
    }
    headers: dict[str, str] = {}
    token = get_cdse_access_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.post(CDSE_STAC_URL, json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json().get("features", [])


def extract_stac_worldcover_patch(
    feature: dict[str, Any],
    lat: float,
    lon: float,
    worldcover_source: str | Path,
    out_npz_path: Path,
    patch_size: int = 256,
    include_mangrove: bool = False,
) -> dict[str, Any]:
    """Cắt đồng bộ cặp COG Sentinel-2 6 kênh (10m) & ESA WorldCover (Tree Cover=10) theo UTM patch."""
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import Resampling as WarpResampling, reproject, transform as rio_transform
        from rasterio.windows import Window
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu thư viện `rasterio` để đọc COG Sentinel-2 / ESA WorldCover trực tuyến. "
            "Cài đặt bằng `pip install rasterio` hoặc chạy `--metadata-only` / trên Modal."
        ) from exc

    assets = feature.get("assets", {})
    missing_assets = [k for k in S2_BAND_KEYS_STAC if k not in assets]
    if missing_assets:
        raise KeyError(f"STAC item {feature.get('id')} thiếu band assets: {missing_assets}")

    # Kênh 10m làm lưới tham chiếu (Red = B04)
    red_href = assets["red"]["href"]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff"):
        with rasterio.open(red_href) as ref_ds:
            xs, ys = rio_transform("EPSG:4326", ref_ds.crs, [lon], [lat])
            row_c, col_c = ref_ds.index(xs[0], ys[0])
            half = patch_size // 2
            row_off = max(0, min(ref_ds.height - patch_size, row_c - half))
            col_off = max(0, min(ref_ds.width - patch_size, col_c - half))
            win = Window(col_off, row_off, patch_size, patch_size)
            dst_transform = ref_ds.window_transform(win)
            dst_crs = ref_ds.crs
            red_arr = ref_ds.read(1, window=win).astype(np.float32)

        bands_stack = [red_arr]
        ref_bounds = rasterio.windows.bounds(win, ref_ds.transform)
        for key in S2_BAND_KEYS_STAC[1:]:
            href = assets[key]["href"]
            with rasterio.open(href) as src_ds:
                src_win = src_ds.window(*ref_bounds)
                arr = src_ds.read(
                    1,
                    window=src_win,
                    out_shape=(patch_size, patch_size),
                    resampling=Resampling.bilinear,
                ).astype(np.float32)
                bands_stack.append(arr)

        # SCL cloud mask nếu có
        scl_arr = np.full((patch_size, patch_size), 4, dtype=np.uint8)  # 4 = vegetation default
        if "scl" in assets:
            with rasterio.open(assets["scl"]["href"]) as scl_ds:
                scl_win = scl_ds.window(*ref_bounds)
                scl_arr = scl_ds.read(
                    1,
                    window=scl_win,
                    out_shape=(patch_size, patch_size),
                    resampling=Resampling.nearest,
                ).astype(np.uint8)

        # Chiếu lại ESA WorldCover 10m vào đúng lưới UTM (patch_size, patch_size) của Sentinel-2
        wc_reproj = np.zeros((patch_size, patch_size), dtype=np.uint8)
        with rasterio.open(str(worldcover_source)) as wc_ds:
            reproject(
                source=rasterio.band(wc_ds, 1),
                destination=wc_reproj,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=WarpResampling.nearest,
            )

    image_6ch = np.stack(bands_stack, axis=0) / 10000.0
    image_6ch = np.clip(image_6ch, 0.0, 1.5).astype(np.float32)

    tree_mask = wc_reproj == WORLDCOVER_TREE_CLASS
    if include_mangrove:
        tree_mask = tree_mask | (wc_reproj == WORLDCOVER_MANGROVE_CLASS)
    mask = tree_mask.astype(np.uint8)

    cloud_or_nodata = np.isin(scl_arr, S2_SCL_CLOUD_MASK_VALUES) | (wc_reproj == 0)
    mask[cloud_or_nodata] = 255

    valid_px = mask != 255
    valid_count = int(valid_px.sum())
    tree_ratio = float((mask == 1).sum() / valid_count) if valid_count > 0 else 0.0
    cloud_ratio = float(np.isin(scl_arr, S2_SCL_CLOUD_MASK_VALUES).mean())

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        image=image_6ch,
        mask=mask,
        worldcover_raw=wc_reproj,
        scl=scl_arr,
        lat=np.float64(lat),
        lon=np.float64(lon),
        scene_id=str(feature.get("id", "")),
    )

    return {
        "patch_path": str(out_npz_path),
        "valid_pixels": valid_count,
        "tree_cover_ratio": round(tree_ratio, 4),
        "cloud_ratio": round(cloud_ratio, 4),
        "utm_crs": str(dst_crs),
    }


def crawl_via_gee(
    points: list[dict[str, Any]],
    start_date: str,
    end_date: str,
    out_dir: Path,
    patch_size: int = 256,
    max_cloud: float = 15.0,
    include_mangrove: bool = False,
) -> list[dict[str, Any]]:
    """Tải trực tiếp patch numpy Sentinel-2 + ESA WorldCover qua Google Earth Engine (`computePixels`)."""
    try:
        import ee
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu `earthengine-api`. Cài đặt `pip install earthengine-api` và chạy `earthengine authenticate`."
        ) from exc

    ee.Initialize()
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .select(list(S2_BAND_KEYS_GEE))
        .median()
    )
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    combined = s2.addBands(wc)

    rows: list[dict[str, Any]] = []
    half_deg_m = patch_size * 10.0 / 2.0  # 10m/pixel
    for pt in points:
        lat, lon = pt["lat"], pt["lon"]
        dlat = half_deg_m / 111320.0
        dlon = half_deg_m / (111320.0 * max(0.2, np.cos(np.radians(lat))))
        region = ee.Geometry.Rectangle([lon - dlon, lat - dlat, lon + dlon, lat + dlat])
        arr = ee.data.computePixels(
            {
                "expression": combined.clip(region),
                "fileFormat": "NUMPY_NDARRAY",
                "grid": {
                    "dimensions": {"width": patch_size, "height": patch_size},
                    "crsCode": "EPSG:4326",
                },
            }
        )
        img = np.stack([arr[b].astype(np.float32) / 10000.0 for b in S2_BAND_KEYS_GEE], axis=0)
        wc_raw = arr["Map"].astype(np.uint8)
        tree_mask = wc_raw == WORLDCOVER_TREE_CLASS
        if include_mangrove:
            tree_mask = tree_mask | (wc_raw == WORLDCOVER_MANGROVE_CLASS)
        mask = tree_mask.astype(np.uint8)
        mask[wc_raw == 0] = 255

        out_path = out_dir / "patches" / pt["ecoregion"] / f"{pt['sample_id']}_gee.npz"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, image=img, mask=mask, worldcover_raw=wc_raw, lat=lat, lon=lon)
        valid = int((mask != 255).sum())
        rows.append(
            {
                **pt,
                "provider": "gee",
                "scene_id": f"GEE_MEDIAN_{start_date}_{end_date}",
                "cloud_cover_pct": float(max_cloud),
                "datetime_utc": f"{end_date}T00:00:00Z",
                "patch_path": str(out_path),
                "tree_cover_ratio": round(float((mask == 1).sum() / valid), 4) if valid else 0.0,
                "status": "downloaded",
            }
        )
    return rows


def resolve_provider(requested: str) -> str:
    """Tự động chọn provider khả dụng nhất theo cấu hình hệ thống."""
    if requested != "auto":
        return requested
    # Nếu có token/auth GEE sẵn sàng thì ưu tiên khi user đã cấu hình
    ee_cred = Path.home() / ".config" / "earthengine" / "credentials"
    if ee_cred.is_file():
        return "gee"
    if os.getenv("CDSE_CLIENT_ID") or os.getenv("CDSE_USERNAME"):
        return "copernicus"
    return "earth_search_stac"


def bootstrap_worldcover_grid_summary(
    static_cells_path: Path,
    include_mangrove: bool = False,
) -> pd.DataFrame:
    """Tạo bảng baseline `forest_mask_grid` từ dữ liệu ESA WorldCover đã tổng hợp (chờ Model 1 refine)."""
    sc = pd.read_parquet(static_cells_path)
    grid_meta = load_grid_metadata()[["grid_id", "ecoregion"]]
    merged = sc.merge(grid_meta, on="grid_id", how="left")
    tree_10 = merged["tree_ratio"].astype(np.float32)
    mangrove_95 = merged["mangrove_ratio"].astype(np.float32)
    mask_ratio = np.clip(tree_10 + (mangrove_95 if include_mangrove else 0.0), 0.0, 1.0)
    out = pd.DataFrame(
        {
            "grid_id": merged["grid_id"],
            "ecoregion": merged["ecoregion"].fillna("other"),
            "forest_mask_ratio": mask_ratio.astype(np.float32),
            "tree_cover_10_ratio": tree_10,
            "mangrove_95_ratio": mangrove_95,
            "is_forest_eligible": mask_ratio >= 0.20,
            "pixel_count": merged["worldcover_pixels"].astype(np.int64),
            "model_version": "esa_worldcover_v200_baseline",
            "updated_at_utc": pd.Timestamp.now(tz=timezone.utc),
        }
    )
    return validate_multimodal_df(out, "forest_mask_grid", strict=True)


def run_crawl(
    provider: str = "auto",
    ecoregions: list[str] | None = None,
    start_date: str = "2024-11-01",
    end_date: str = "2025-04-30",
    points_per_region: int = 3,
    max_cloud: float = 15.0,
    patch_size: int = 256,
    include_mangrove: bool = False,
    metadata_only: bool = False,
    download_worldcover_tiles: bool = False,
    out_dir: Path = FOREST_SEG_DATA_DIR,
) -> pd.DataFrame:
    """Thực thi crawl cặp ảnh Sentinel-2 & nhãn ESA WorldCover theo checkpoint."""
    resolved = resolve_provider(provider)
    points = build_region_sampling_points(ecoregions=ecoregions, points_per_region=points_per_region)
    ckpt = CheckpointManager(out_dir / "crawl_checkpoint.json")

    if resolved == "gee" and not metadata_only:
        rows = crawl_via_gee(
            points=points,
            start_date=start_date,
            end_date=end_date,
            out_dir=out_dir,
            patch_size=patch_size,
            max_cloud=max_cloud,
            include_mangrove=include_mangrove,
        )
        manifest = pd.DataFrame(rows)
        manifest.to_parquet(out_dir / "sentinel2_worldcover_manifest.parquet", index=False)
        return manifest

    rows: list[dict[str, Any]] = []
    cached_tiles: dict[str, Path] = {}
    for pt in points:
        sample_id = pt["sample_id"]
        if resolved == "copernicus":
            features = search_cdse_stac(pt["lat"], pt["lon"], start_date, end_date, limit=5)
        else:
            features = search_earth_search_stac(
                pt["lat"], pt["lon"], start_date, end_date, max_cloud=max_cloud, limit=5
            )

        best = features[0] if features else None
        if best is None:
            rows.append({**pt, "provider": resolved, "scene_id": "", "status": "no_scene_found"})
            continue

        best_rows: list[dict[str, Any]] = []
        wc_tile = pt["worldcover_tile"]
        wc_source: str | Path = pt["worldcover_url"]

        if download_worldcover_tiles and wc_tile not in cached_tiles:
            tile_local = out_dir / "worldcover_tiles" / f"ESA_WorldCover_10m_2021_v200_{wc_tile}_Map.tif"
            tile_local.parent.mkdir(parents=True, exist_ok=True)
            if not tile_local.is_file():
                try:
                    with requests.get(pt["worldcover_url"], stream=True, timeout=90) as r:
                        r.raise_for_status()
                        with open(tile_local, "wb") as f:
                            for chunk in r.iter_content(chunk_size=1024 * 1024):
                                f.write(chunk)
                    cached_tiles[wc_tile] = tile_local
                except Exception:
                    pass
            else:
                cached_tiles[wc_tile] = tile_local
        if wc_tile in cached_tiles:
            wc_source = cached_tiles[wc_tile]

        if metadata_only:
            cand = features[0]
            props = cand.get("properties", {})
            best_rows.append(
                {
                    **pt,
                    "provider": resolved,
                    "scene_id": str(cand.get("id", "")),
                    "datetime_utc": str(props.get("datetime", "")),
                    "cloud_cover_pct": float(props.get("eo:cloud_cover", np.nan)),
                    "assets_available": ",".join(sorted(cand.get("assets", {}).keys())[:10]),
                    "patch_path": "",
                    "tree_cover_ratio": np.nan,
                    "status": "metadata_ready",
                }
            )
        else:
            for cand in features[:3]:
                scene_id = str(cand.get("id", ""))
                props = cand.get("properties", {})
                out_npz = out_dir / "patches" / pt["ecoregion"] / f"{sample_id}_{scene_id}.npz"
                if ckpt.is_completed(sample_id) and out_npz.is_file():
                    best_rows.append({**pt, "provider": resolved, "scene_id": scene_id, "patch_path": str(out_npz), "status": "cached"})
                    break
                try:
                    patch_info = extract_stac_worldcover_patch(
                        feature=cand,
                        lat=pt["lat"],
                        lon=pt["lon"],
                        worldcover_source=wc_source,
                        out_npz_path=out_npz,
                        patch_size=patch_size,
                        include_mangrove=include_mangrove,
                    )
                    if patch_info.get("valid_pixels", 0) < (patch_size * patch_size * 0.25):
                        continue
                    best_rows.append(
                        {
                            **pt,
                            "provider": resolved,
                            "scene_id": scene_id,
                            "datetime_utc": str(props.get("datetime", "")),
                            "cloud_cover_pct": float(props.get("eo:cloud_cover", np.nan)),
                            "assets_available": ",".join(sorted(cand.get("assets", {}).keys())[:10]),
                            **patch_info,
                            "status": "downloaded",
                        }
                    )
                    ckpt.mark_completed(
                        sample_id,
                        filepath=str(out_npz),
                        records=int(patch_info.get("valid_pixels", 0)),
                        bytes_size=int(out_npz.stat().st_size),
                        metadata={"scene_id": scene_id, "ecoregion": pt["ecoregion"]},
                    )
                    break
                except Exception:
                    continue

        if not best_rows:
            best_rows.append({**pt, "provider": resolved, "scene_id": "", "patch_path": "", "status": "extract_failed"})
        rows.extend(best_rows)

    manifest = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(out_dir / "sentinel2_worldcover_manifest.parquet", index=False)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model 1 Crawler: Sentinel-2 + ESA WorldCover (5 ecoregions)")
    parser.add_argument("--provider", choices=["auto", "earth_search_stac", "copernicus", "gee"], default="auto")
    parser.add_argument("--ecoregions", nargs="*", default=None)
    parser.add_argument("--start-date", default="2024-11-01")
    parser.add_argument("--end-date", default="2025-04-30")
    parser.add_argument("--points-per-region", type=int, default=3)
    parser.add_argument("--max-cloud", type=float, default=15.0)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--include-mangrove", action="store_true")
    parser.add_argument("--metadata-only", action="store_true", help="Chỉ truy vấn STAC & tạo manifest không cắt raster")
    parser.add_argument("--download-worldcover-tiles", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = run_crawl(
        provider=args.provider,
        ecoregions=args.ecoregions,
        start_date=args.start_date,
        end_date=args.end_date,
        points_per_region=args.points_per_region,
        max_cloud=args.max_cloud,
        patch_size=args.patch_size,
        include_mangrove=args.include_mangrove,
        metadata_only=args.metadata_only,
        download_worldcover_tiles=args.download_worldcover_tiles,
    )
    print(f"[Model 1 Crawl] Saved {len(df)} rows -> {FOREST_SEG_DATA_DIR / 'sentinel2_worldcover_manifest.parquet'}")
    print(df[["ecoregion", "sample_id", "grid_id", "worldcover_tile", "scene_id", "cloud_cover_pct", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
