"""
src/preprocessing/grid_mask_builder.py
--------------------------------------
[Preprocessing: Xay dung He luoi Chuan 0.25 deg & Tinh Ty le Che phu Rung]

Module xay dung he luoi khong gian chuan NOAA GFS 0.25 deg x 0.25 deg
bao trum lanh tho Viet Nam, tich hop lop ranh gioi dat lien geoBoundaries ADM0,
63 tinh thanh, va tinh toan ty le che phu rung (Tree Cover Fraction) tu
ESA WorldCover 2021 v200 cho tung o luoi.

Cac o co ty le rung (forest_ratio) < 0.15 (15%) se bi loai bo khoi bai toan.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, List, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import unary_union

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("GridMaskBuilder")

# Bounding Box chuan Viet Nam & Bien Dong
DEFAULT_BBOX = {
    "min_lat": 8.0,
    "max_lat": 23.5,
    "min_lon": 102.0,
    "max_lon": 110.0,
}

# Do phan giai luoi GFS chuan
GRID_RESOLUTION = 0.25
HALF_RES = GRID_RESOLUTION / 2.0  # 0.125 deg radius


class StandardGrid025Builder:
    """Xay dung luoi chuan 0.25 deg va tinh ty le phu rung WorldCover 2021 cho Viet Nam."""

    def __init__(
        self,
        boundary_path: Optional[Union[str, Path]] = None,
        provinces_path: Optional[Union[str, Path]] = None,
        worldcover_tif_path: Optional[Union[str, Path]] = None,
        worldcover_meta_path: Optional[Union[str, Path]] = None,
        bbox: Optional[Dict[str, float]] = None,
    ):
        """
        Khoi tao StandardGrid025Builder voi cac nguon du lieu dia khong gian.
        """
        self.bbox = bbox or DEFAULT_BBOX

        # Tim file ranh gioi geoBoundaries ADM0
        candidate_boundaries = [
            boundary_path,
            Path("dataset_preview_10days_2026-10-30/processed/boundary.json"),
            Path("storage/raw/spatial_gis/vietnam_provinces_63.geojson"),
            Path("storage/raw/spatial_gis/vietnam_provinces.geojson"),
        ]
        self.boundary_path = next((Path(p) for p in candidate_boundaries if p and Path(p).exists()), None)

        # Tim file 63 tinh thanh
        candidate_provinces = [
            provinces_path,
            Path("storage/raw/spatial_gis/vietnam_provinces_63.geojson"),
            Path("storage/raw/spatial_gis/vietnam_provinces.geojson"),
        ]
        self.provinces_path = next((Path(p) for p in candidate_provinces if p and Path(p).exists()), None)

        # Tim file raster WorldCover preview (2998 x 1464)
        candidate_wc_tifs = [
            worldcover_tif_path,
            Path("dataset_preview_10days_2026-10-30/processed/worldcover_preview.tif"),
            Path("storage/raw/worldcover/worldcover_preview.tif"),
        ]
        self.wc_tif_path = next((Path(p) for p in candidate_wc_tifs if p and Path(p).exists()), None)

        # Tim file metadata WorldCover
        candidate_wc_meta = [
            worldcover_meta_path,
            Path("dataset_preview_10days_2026-10-30/processed/worldcover.json"),
        ]
        self.wc_meta_path = next((Path(p) for p in candidate_wc_meta if p and Path(p).exists()), None)

        self.boundary_geom: Optional[Polygon] = None
        self.provinces_gdf: Optional[gpd.GeoDataFrame] = None
        self.wc_classes: Optional[np.ndarray] = None
        self.wc_bounds: Optional[Dict[str, float]] = None
        self.wc_res: float = 0.005

    def load_spatial_layers(self) -> None:
        """Nap cac lop ranh gioi dat lien va hanh chinh 63 tinh."""
        if not self.boundary_path:
            raise FileNotFoundError("Khong tim thay tap tin ranh gioi dat lien Viet Nam (boundary.json / geojson).")

        logger.info(f"Loading mainland boundary from: {self.boundary_path}")
        if self.boundary_path.suffix.lower() == ".json" and "boundary" in self.boundary_path.name.lower():
            b_data = json.loads(self.boundary_path.read_text(encoding="utf-8"))
            features = b_data.get("features", [])
            self.boundary_geom = unary_union([shape(f["geometry"]) for f in features])
        else:
            gdf = gpd.read_file(self.boundary_path)
            self.boundary_geom = unary_union(gdf.geometry)

        logger.info(f"Mainland geometry loaded. Spatial bounds: {self.boundary_geom.bounds}")

        if self.provinces_path and self.provinces_path.exists():
            logger.info(f"Loading 63 provinces from: {self.provinces_path}")
            self.provinces_gdf = gpd.read_file(self.provinces_path)
            if self.provinces_gdf.crs != "EPSG:4326":
                self.provinces_gdf = self.provinces_gdf.to_crs("EPSG:4326")
        else:
            logger.warning("Khong tim thay lop 63 tinh thanh, se bo trong truong province.")

    def load_worldcover_raster(self) -> None:
        """Nap raster WorldCover 2021 de tinh ty le cay rung."""
        if not self.wc_tif_path or not self.wc_tif_path.exists():
            logger.warning("Khong tim thay raster WorldCover 2021 v200. Se gan forest_ratio = 1.0 mac dinh.")
            return

        logger.info(f"Loading WorldCover preview raster from: {self.wc_tif_path}")
        im = Image.open(self.wc_tif_path)
        self.wc_classes = np.array(im, dtype=np.uint8)
        logger.info(f"WorldCover raster loaded: shape={self.wc_classes.shape}, dtype={self.wc_classes.dtype}")

        if self.wc_meta_path and self.wc_meta_path.exists():
            meta = json.loads(self.wc_meta_path.read_text(encoding="utf-8"))
            self.wc_res = float(meta.get("preview_resolution_degrees", 0.005))
            b = meta.get("bounds")
            if b and len(b) == 2:
                # b = [[south, west], [north, east]]
                self.wc_bounds = {
                    "south": float(b[0][0]),
                    "west": float(b[0][1]),
                    "north": float(b[1][0]),
                    "east": float(b[1][1]),
                }
        else:
            # Bounds mac dinh cua Viet Nam cho worldcover preview
            self.wc_bounds = {
                "south": 8.403574,
                "west": 102.143676,
                "north": 23.393574,
                "east": 109.463676,
            }
            self.wc_res = 0.005

        logger.info(f"WorldCover metadata: bounds={self.wc_bounds}, res={self.wc_res} deg")

    def _assign_province(self, pt: Point, cell_box: Polygon) -> str:
        """Xac dinh ten tinh/thanh phu hop nhat cho o luoi."""
        if self.provinces_gdf is None or self.provinces_gdf.empty:
            return "Viet Nam"

        # 1. Thu tim tinh chua toa do tam
        for _, row in self.provinces_gdf.iterrows():
            if row.geometry.contains(pt):
                return str(row.get("NAME_1") or row.get("VARNAME_1") or row.get("ten_tinh") or "Unknown")

        # 2. Neu tam nam tren bo bien hoac bien gioi, tim tinh co dien tich giao lon nhat
        best_prov = "Viet Nam"
        max_area = 0.0
        for _, row in self.provinces_gdf.iterrows():
            inter = cell_box.intersection(row.geometry)
            if not inter.is_empty and inter.area > max_area:
                max_area = inter.area
                best_prov = str(row.get("NAME_1") or row.get("VARNAME_1") or row.get("ten_tinh") or "Unknown")

        return best_prov

    def _compute_forest_ratios(self, min_lat: float, max_lat: float, min_lon: float, max_lon: float) -> Tuple[float, float]:
        """
        Tinh ty le che phu rung (Class 10 Tree cover + Class 95 Mangroves) trong o luoi.
        Tra ve: (forest_ratio_total, forest_ratio_land)
        """
        if self.wc_classes is None or self.wc_bounds is None:
            return 1.0, 1.0

        north = self.wc_bounds["north"]
        west = self.wc_bounds["west"]
        res = self.wc_res

        # Anh xa lat/lon sang chi so hang (row) va cot (col)
        # Row 0 o vi tri 'north', row tang dan khi di xuong phia Nam
        row_min = max(0, int((north - max_lat) / res))
        row_max = min(self.wc_classes.shape[0], int((north - min_lat) / res))
        col_min = max(0, int((min_lon - west) / res))
        col_max = min(self.wc_classes.shape[1], int((max_lon - west) / res))

        if row_max <= row_min or col_max <= col_min:
            return 0.0, 0.0

        sub = self.wc_classes[row_min:row_max, col_min:col_max]
        total_pixels = sub.size
        if total_pixels == 0:
            return 0.0, 0.0

        # Pixel dat lien (gia tri khac 0)
        land_pixels = int(np.count_nonzero(sub > 0))
        # Pixel cay rung (Class 10: Tree cover, Class 95: Mangroves)
        forest_pixels = int(np.count_nonzero((sub == 10) | (sub == 95)))

        ratio_total = round(forest_pixels / total_pixels, 4)
        ratio_land = round(forest_pixels / land_pixels, 4) if land_pixels > 0 else 0.0

        return ratio_total, ratio_land

    def build_grid(
        self,
        min_forest_ratio: float = 0.15,
        use_land_ratio: bool = False,
    ) -> gpd.GeoDataFrame:
        """
        Tao toan bo luoi 0.25 deg tren Viet Nam va loc theo nguong ty le rung.

        Args:
            min_forest_ratio: Nguong ty le cay rung toi thieu (mac dinh 0.15 = 15%).
            use_land_ratio: Neu True, tinh ty le cay rung tren dien tich dat lien thay vi toan o.

        Returns:
            GeoDataFrame chua cac o luoi chuan.
        """
        self.load_spatial_layers()
        self.load_worldcover_raster()

        # Dinh nghia cac moc toa do tam cach deu 0.25 deg
        lats = np.arange(self.bbox["min_lat"], self.bbox["max_lat"] + GRID_RESOLUTION, GRID_RESOLUTION)
        lons = np.arange(self.bbox["min_lon"], self.bbox["max_lon"] + GRID_RESOLUTION, GRID_RESOLUTION)

        logger.info(f"Generating candidate grid: {len(lats)} lat steps x {len(lons)} lon steps...")

        cells = []
        for lat_c in lats:
            lat_c = round(float(lat_c), 3)
            min_lat = round(lat_c - HALF_RES, 4)
            max_lat = round(lat_c + HALF_RES, 4)

            for lon_c in lons:
                lon_c = round(float(lon_c), 3)
                min_lon = round(lon_c - HALF_RES, 4)
                max_lon = round(lon_c + HALF_RES, 4)

                cell_box = box(min_lon, min_lat, max_lon, max_lat)
                if not self.boundary_geom.intersects(cell_box):
                    continue

                # Dinh danh grid_id duy nhat theo toa do tam
                # Vi du: VN_025_2150_10375
                lat_code = int(round(lat_c * 100))
                lon_code = int(round(lon_c * 100))
                grid_id = f"VN_025_{lat_code:04d}_{lon_code:05d}"

                # Gán tỉnh/thành
                pt_center = Point(lon_c, lat_c)
                province = self._assign_province(pt_center, cell_box)

                # Tính tỷ lệ rừng
                f_total, f_land = self._compute_forest_ratios(min_lat, max_lat, min_lon, max_lon)

                cells.append({
                    "grid_id": grid_id,
                    "lat_center": lat_c,
                    "lon_center": lon_c,
                    "min_lat": min_lat,
                    "max_lat": max_lat,
                    "min_lon": min_lon,
                    "max_lon": max_lon,
                    "province": province,
                    "forest_ratio": f_total,
                    "forest_ratio_land": f_land,
                    "geometry": cell_box,
                })

        gdf = gpd.GeoDataFrame(cells, crs="EPSG:4326")
        logger.info(f"Total Vietnam mainland intersecting grid cells: {len(gdf)}")

        # Loc theo nguong forest_ratio >= min_forest_ratio
        ratio_col = "forest_ratio_land" if use_land_ratio else "forest_ratio"
        filtered_gdf = gdf[gdf[ratio_col] >= min_forest_ratio].copy().reset_index(drop=True)
        logger.info(
            f"Filtered cells with {ratio_col} >= {min_forest_ratio:.2f}: "
            f"{len(gdf)} -> {len(filtered_gdf)} cells ({len(filtered_gdf)/len(gdf)*100:.1f}% retain rate)."
        )

        return filtered_gdf

    def save_grid(
        self,
        gdf: gpd.GeoDataFrame,
        output_dir: Union[str, Path] = "data/processed",
        base_name: str = "vietnam_grid_025_forest",
    ) -> Dict[str, Path]:
        """Luu luoi chuan ra dinh dang Parquet, GeoJSON va CSV."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        paths = {}

        # 1. Luu Parquet (chuẩn tối ưu cho MLOps)
        parquet_path = out_dir / f"{base_name}.parquet"
        # Chuyen geometry sang WKT de luu Parquet nhe hoac dung geoparquet
        df_export = pd.DataFrame(gdf.drop(columns=["geometry"]))
        df_export["geometry_wkt"] = gdf.geometry.apply(lambda g: g.wkt)
        df_export.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")
        paths["parquet"] = parquet_path
        logger.info(f"Saved Parquet: {parquet_path} ({parquet_path.stat().st_size / 1024:.1f} KB)")

        # 2. Luu GeoJSON (tiện trực quan hóa QGIS / Leaflet)
        geojson_path = out_dir / f"{base_name}.geojson"
        gdf.to_file(geojson_path, driver="GeoJSON")
        paths["geojson"] = geojson_path
        logger.info(f"Saved GeoJSON: {geojson_path} ({geojson_path.stat().st_size / 1024:.1f} KB)")

        # 3. Luu CSV tong hop
        csv_path = out_dir / f"{base_name}.csv"
        df_export.drop(columns=["geometry_wkt"]).to_csv(csv_path, index=False)
        paths["csv"] = csv_path
        logger.info(f"Saved CSV: {csv_path} ({csv_path.stat().st_size / 1024:.1f} KB)")

        return paths


def main():
    parser = argparse.ArgumentParser(
        description="NOAA GFS 0.25deg Standard Grid & WorldCover Forest Mask Builder for Vietnam"
    )
    parser.add_argument("--min-forest-ratio", type=float, default=0.15, help="Minimum forest cover ratio threshold (0.0 to 1.0)")
    parser.add_argument("--use-land-ratio", action="store_true", help="Calculate forest ratio over land area instead of full cell")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory for grid files")
    parser.add_argument("--base-name", type=str, default="vietnam_grid_025_forest", help="Base filename for exports")

    args = parser.parse_args()

    builder = StandardGrid025Builder()
    gdf = builder.build_grid(
        min_forest_ratio=args.min_forest_ratio,
        use_land_ratio=args.use_land_ratio,
    )
    paths = builder.save_grid(
        gdf=gdf,
        output_dir=args.output_dir,
        base_name=args.base_name,
    )

    print("\n" + "=" * 70)
    print("STANDARD GRID & FOREST MASK GENERATION COMPLETED SUCCESSFULLY!")
    print(f"Total forest grid cells (>= {args.min_forest_ratio*100:.0f}%): {len(gdf)}")
    print(f"Parquet file: {paths['parquet']}")
    print(f"GeoJSON file: {paths['geojson']}")
    print(f"CSV file:     {paths['csv']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
