"""
Geospatial utilities for Wildfire Forecasting.
Provides boundary loading, spatial filtering, province assignment, and island sovereignty annotations.
"""

import os
from pathlib import Path
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
from src.core.config.settings import EXISTING_GIS_PATH, VIETNAM_BBOX

# Sovereign islands bounding coordinates
VIETNAM_SOVEREIGN_ISLANDS = {
    "hoang_sa": {
        "name": "Quần đảo Hoàng Sa",
        "administrative": "TP. Đà Nẵng",
        "bbox": [111.0, 15.5, 113.2, 17.5],  # [lon_min, lat_min, lon_max, lat_max]
    },
    "truong_sa": {
        "name": "Quần đảo Trường Sa",
        "administrative": "Tỉnh Khánh Hòa",
        "bbox": [111.5, 6.5, 117.5, 12.5],
    },
    "phu_quoc": {
        "name": "TP. Phú Quốc",
        "administrative": "Tỉnh Kiên Giang",
        "bbox": [103.7, 9.8, 104.2, 10.5],
    },
    "con_dao": {
        "name": "Huyện Côn Đảo",
        "administrative": "Tỉnh Bà Rịa - Vũng Tàu",
        "bbox": [106.5, 8.55, 106.75, 8.85],
    }
}


def load_vietnam_provinces(geojson_path: Path = None) -> gpd.GeoDataFrame:
    """
    Load Vietnam provincial GeoDataFrame from existing GIS dataset.
    """
    if geojson_path is None:
        p63 = EXISTING_GIS_PATH / "vietnam_provinces_63.geojson"
        geojson_path = p63 if p63.exists() else EXISTING_GIS_PATH / "vietnam_provinces.geojson"

    if not geojson_path.exists():
        # Fallback to empty GeoDataFrame if not found
        return gpd.GeoDataFrame()

    gdf = gpd.read_file(geojson_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    else:
        gdf = gdf.to_crs(epsg=4326)
    return gdf


def filter_points_by_bbox(df: pd.DataFrame, bbox: dict = None) -> pd.DataFrame:
    """
    Filter DataFrame containing 'latitude' and 'longitude' by bounding box.
    """
    if bbox is None:
        bbox = VIETNAM_BBOX
    mask = (
        (df["latitude"] >= bbox["min_lat"]) &
        (df["latitude"] <= bbox["max_lat"]) &
        (df["longitude"] >= bbox["min_lon"]) &
        (df["longitude"] <= bbox["max_lon"])
    )
    return df[mask].copy()


def assign_provinces_to_fire_points(df: pd.DataFrame, provinces_gdf: gpd.GeoDataFrame = None) -> pd.DataFrame:
    """
    Perform a fast spatial join to attach province names to each active fire hotspot coordinate.
    """
    if df.empty:
        return df

    if provinces_gdf is None or provinces_gdf.empty:
        provinces_gdf = load_vietnam_provinces()

    if provinces_gdf.empty:
        df["province"] = "Unknown"
        return df

    # Create GeoDataFrame from fire points
    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    fire_gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

    # Spatial join (within)
    # Target column names in vietnam_provinces.geojson might be 'ten_tinh' or 'name' or 'NAME_1'
    name_cols = [c for c in provinces_gdf.columns if c.lower() in ["name", "ten_tinh", "name_1", "ten", "province"]]
    selected_name_col = name_cols[0] if name_cols else provinces_gdf.columns[0]

    joined = gpd.sjoin(fire_gdf, provinces_gdf[[selected_name_col, "geometry"]], how="left", predicate="within")
    joined = joined.rename(columns={selected_name_col: "province"})
    joined["province"] = joined["province"].fillna("Vùng biển / Biên giới")

    # Drop spatial index and geometry if returning regular pandas DataFrame
    result_df = pd.DataFrame(joined.drop(columns=["geometry", "index_right"], errors="ignore"))
    return result_df
