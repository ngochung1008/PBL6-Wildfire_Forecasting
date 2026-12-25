"""Static ~1 km (0.01°) feature rasters for Vietnam + their 0.10° aggregates.

Grid: rows from 24.0°N southward, cols from 102.0°E eastward, 1600 x 800 pixels of 0.01°.
Sources (all real, public):
  * ESA WorldCover 10 m v200 (2021)  -> land-cover fractions per pixel
  * Hansen GFC v1.12                 -> tree cover 2000, forest loss 2001–2011 only (no future info for training)
  * Copernicus DEM GLO-90 (AWS open) -> elevation, slope (tiles cached in data/v4/raw/dem_glo90)
  * OpenStreetMap roads (Geofabrik)  -> distance to nearest road / track
  * WorldPop 2020 100 m              -> population per pixel, distance to settlements
Derived: distance to cropland, forest–cropland interface (where swidden / field fires escape into forest).

Outputs:
  data/v4/static/static_1km.npz                  (all rasters)
  data/v4/static/pixels_1km.parquet              (land pixels inside the 2,793 cells, with features)
  data/v4/static/static_010_from_1km.parquet     (per-cell aggregates used by the core model)
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from pathlib import Path

from vnfire.config import OSM_SHP_ZIP, V4_RAW, V4_STATIC, WORLDPOP_TIF
from vnfire.grid import cell_index_lookup, grid_id_010
from vnfire.ingest.rasters import block_class_fractions, block_mean_continuous, hansen_tiles, worldcover_tiles

N_ROWS, N_COLS, RES = 1600, 800, 0.01
TRANSFORM = from_origin(102.0, 24.0, RES, RES)
WC_CLASSES = {10: "wc_tree", 20: "wc_shrub", 30: "wc_grass", 40: "wc_crop", 50: "wc_built", 60: "wc_bare", 80: "wc_water", 90: "wc_wetland", 95: "wc_mangrove"}
DEM_URL = "https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif"


def _log(m: str) -> None:
    print(f"[static1km {time.strftime('%H:%M:%S')}] {m}", flush=True)


def pixel_centers() -> tuple[np.ndarray, np.ndarray]:
    lat = 24.0 - (np.arange(N_ROWS) + 0.5) * RES
    lon = 102.0 + (np.arange(N_COLS) + 0.5) * RES
    return np.meshgrid(lat, lon, indexing="ij")


DEM_CACHE = V4_RAW / "dem_glo90"


def _dem_tile(la: int, lo: int) -> Path | None:
    """Download one 1°x1° Copernicus GLO-90 tile to the cache. None = tile does not exist (sea, HTTP 404)."""
    import requests

    DEM_CACHE.mkdir(parents=True, exist_ok=True)
    out = DEM_CACHE / f"N{la:02d}_E{lo:03d}.tif"
    if out.is_file() and out.stat().st_size > 0:
        return out
    url = DEM_URL.format(ns="N", lat=la, ew="E", lon=lo)
    for attempt in range(6):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 404 or r.status_code == 403:  # S3 answers 403/404 for missing (ocean) tiles
                return None
            r.raise_for_status()
            out.with_suffix(".part").write_bytes(r.content)
            out.with_suffix(".part").replace(out)
            return out
        except Exception as exc:  # noqa: BLE001 - transient network error -> retry, never silently skip a land tile
            _log(f"DEM N{la} E{lo} attempt {attempt + 1}: {str(exc)[:80]}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"DEM tile N{la} E{lo} could not be downloaded")


def dem_rasters() -> tuple[np.ndarray, np.ndarray]:
    elev = np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)
    slope = np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)
    n_ok = 0
    for la in range(8, 24):
        for lo in range(102, 110):
            path = _dem_tile(la, lo)
            if path is None:
                continue
            with rasterio.open(path) as ds:
                z = ds.read(1).astype(np.float32)
            n_ok += 1
            h, w = z.shape  # 1200 x 1200 at 3 arc-seconds below 50° latitude
            ky, kx = h // 100, w // 100  # px per 0.01°
            dy = 110574.0 / h
            dx = 111320.0 * np.cos(np.radians(la + 0.5)) / w
            gy, gx = np.gradient(z, dy, dx)
            s = np.degrees(np.arctan(np.hypot(gx, gy)))
            zb = z[: 100 * ky, : 100 * kx].reshape(100, ky, 100, kx).mean(axis=(1, 3))
            sb = s[: 100 * ky, : 100 * kx].reshape(100, ky, 100, kx).mean(axis=(1, 3))
            r0 = int(round((24.0 - (la + 1)) / RES))
            c0 = int(round((lo - 102.0) / RES))
            elev[r0 : r0 + 100, c0 : c0 + 100] = zb
            slope[r0 : r0 + 100, c0 : c0 + 100] = sb
    _log(f"DEM tiles read: {n_ok}; elevation max {np.nanmax(elev):.0f} m, mean slope {np.nanmean(slope):.1f}°")
    return elev, slope


def worldpop_raster() -> np.ndarray:
    dst = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    with rasterio.open(WORLDPOP_TIF) as src:
        band = src.read(1).astype(np.float32)
        band[band < 0] = 0
        reproject(band, dst, src_transform=src.transform, src_crs=src.crs, dst_transform=TRANSFORM, dst_crs="EPSG:4326", resampling=Resampling.sum)
    return dst


def road_raster() -> np.ndarray:
    import pyogrio
    from rasterio.features import rasterize

    t0 = time.perf_counter()
    gdf = pyogrio.read_dataframe(f"zip://{OSM_SHP_ZIP}!gis_osm_roads_free_1.shp", columns=["fclass"])
    _log(f"OSM roads read: {len(gdf):,} segments ({time.perf_counter()-t0:.0f}s)")
    r = rasterize(((geom, 1) for geom in gdf.geometry.values if geom is not None), out_shape=(N_ROWS, N_COLS),
                  transform=TRANSFORM, fill=0, all_touched=True, dtype="uint8")
    return r


def dist_km(mask: np.ndarray) -> np.ndarray:
    lat, _ = pixel_centers()
    d = ndimage.distance_transform_edt(~mask, sampling=(RES * 110.574, RES * 111.32 * np.cos(np.radians(16.0))))
    return d.astype(np.float32)


def build(dem_only: bool = False) -> None:
    """dem_only: reuse the other rasters from static_1km.npz and recompute elevation/slope/ruggedness only."""
    V4_STATIC.mkdir(parents=True, exist_ok=True)
    if dem_only:
        R = dict(np.load(V4_STATIC / "static_1km.npz"))
        R["elevation"], R["slope"] = dem_rasters()
        _finish(R)
        return
    R: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    fr = block_class_fractions(worldcover_tiles(), list(WC_CLASSES), RES, n_rows=N_ROWS, n_cols=N_COLS)
    for c, name in WC_CLASSES.items():
        R[name] = fr[c]
    _log(f"WorldCover fractions ({time.perf_counter()-t0:.0f}s)")
    R["treecover2000"] = block_mean_continuous(hansen_tiles("treecover2000"), RES, n_rows=N_ROWS, n_cols=N_COLS)
    R["loss_2001_2011"] = block_mean_continuous(
        hansen_tiles("lossyear"), RES, n_rows=N_ROWS, n_cols=N_COLS, transform=lambda a: ((a >= 1) & (a <= 11)).astype(np.float32)
    )
    _log("Hansen done")
    R["elevation"], R["slope"] = dem_rasters()
    pop = worldpop_raster()
    R["pop_log"] = np.log1p(pop)
    roads = road_raster() > 0
    R["dist_road_km"] = dist_km(roads)
    R["road_px"] = roads.astype(np.float32)
    crop = R["wc_crop"] >= 0.3
    R["dist_crop_km"] = dist_km(crop)
    settle = (R["wc_built"] >= 0.15) | (pop >= 150)
    R["dist_settlement_km"] = dist_km(settle)
    veg = R["wc_tree"] + R["wc_shrub"] + R["wc_grass"]
    crop_nb = ndimage.uniform_filter(R["wc_crop"], size=3)
    R["forest_crop_edge"] = (R["wc_tree"] * crop_nb).astype(np.float32)
    R["veg_frac"] = veg.astype(np.float32)
    _finish(R)


def _finish(R: dict[str, np.ndarray]) -> None:
    z = np.nan_to_num(R["elevation"]).astype(np.float64)
    m1, m2 = ndimage.uniform_filter(z, size=3), ndimage.uniform_filter(z * z, size=3)
    R["ruggedness"] = np.sqrt(np.maximum(m2 - m1 * m1, 0.0)).astype(np.float32)
    np.savez_compressed(V4_STATIC / "static_1km.npz", **R)
    _log("rasters saved")

    # pixels inside the 0.10° cells
    lat, lon = pixel_centers()
    gid = grid_id_010(lat.ravel(), lon.ravel())
    lut = cell_index_lookup()
    cell = pd.Series(gid).map(lut).to_numpy()
    ok = ~pd.isna(cell)
    rr, cc = np.divmod(np.nonzero(ok)[0], N_COLS)
    px = pd.DataFrame({"pix_r": rr.astype(np.int32), "pix_c": cc.astype(np.int32), "lat": lat.ravel()[ok].astype(np.float32),
                       "lon": lon.ravel()[ok].astype(np.float32), "cell_idx": cell[ok].astype(np.int32)})
    for k, a in R.items():
        px[k] = np.nan_to_num(a[rr, cc]).astype(np.float32)
    px.to_parquet(V4_STATIC / "pixels_1km.parquet", index=False)
    _log(f"{len(px):,} land pixels in cells")

    agg = px.groupby("cell_idx").agg(
        wc_tree=("wc_tree", "mean"), wc_shrub=("wc_shrub", "mean"), wc_grass=("wc_grass", "mean"), wc_crop=("wc_crop", "mean"),
        wc_built=("wc_built", "mean"), treecover2000=("treecover2000", "mean"), loss_2001_2011=("loss_2001_2011", "mean"),
        elev_mean=("elevation", "mean"), elev_std=("elevation", "std"), slope_mean=("slope", "mean"),
        dist_road_mean=("dist_road_km", "mean"), dist_crop_mean=("dist_crop_km", "mean"),
        dist_settlement_mean=("dist_settlement_km", "mean"), forest_crop_edge=("forest_crop_edge", "mean"),
        pop_log_mean=("pop_log", "mean"),
    ).reset_index()
    from vnfire.grid import load_grid

    g = load_grid()[["grid_id", "cell_idx"]]
    agg = g.merge(agg, on="cell_idx", how="left").drop(columns=["cell_idx"])
    agg.columns = ["grid_id"] + [f"px_{c}" for c in agg.columns[1:]]
    agg.to_parquet(V4_STATIC / "static_010_from_1km.parquet", index=False)
    _log("0.10° aggregates saved")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dem-only", action="store_true")
    build(ap.parse_args().dem_only)
