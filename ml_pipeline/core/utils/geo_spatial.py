"""
src/core/utils/geo_spatial.py
-----------------------------
[Cụm Core > Utils: Xử lý không gian GIS]
Xử lý dữ liệu không gian, ranh giới tỉnh thành và khẳng định chủ quyền hải đảo.
"""

from pathlib import Path
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from ml_pipeline.core.config.settings import EXISTING_GIS_PATH, VIETNAM_BBOX, SOVEREIGN_ISLANDS


def load_provinces_gdf(geojson_path: Path = None) -> gpd.GeoDataFrame:
    """Tải GeoDataFrame ranh giới các tỉnh thành Việt Nam."""
    if geojson_path is None:
        p63 = EXISTING_GIS_PATH / "vietnam_provinces_63.geojson"
        geojson_path = p63 if p63.exists() else EXISTING_GIS_PATH / "vietnam_provinces.geojson"

    if not geojson_path.exists():
        return gpd.GeoDataFrame()

    gdf = gpd.read_file(geojson_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    else:
        gdf = gdf.to_crs(epsg=4326)
    return gdf


def filter_by_vietnam_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Lọc các toạ độ nằm trong phạm vi vĩ độ/kinh độ của Việt Nam và Biển Đông."""
    mask = (
        (df["latitude"] >= VIETNAM_BBOX["min_lat"]) &
        (df["latitude"] <= VIETNAM_BBOX["max_lat"]) &
        (df["longitude"] >= VIETNAM_BBOX["min_lon"]) &
        (df["longitude"] <= VIETNAM_BBOX["max_lon"])
    )
    return df[mask].copy()


def attach_provinces(df: pd.DataFrame, provinces_gdf: gpd.GeoDataFrame = None) -> pd.DataFrame:
    """Thực hiện Spatial Join để gắn tên Tỉnh/Thành phố cho từng toạ độ điểm cháy."""
    if df.empty:
        return df

    if provinces_gdf is None or provinces_gdf.empty:
        provinces_gdf = load_provinces_gdf()

    if provinces_gdf.empty:
        df["province"] = "Việt Nam"
        return df

    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    fire_gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

    name_cols = [c for c in provinces_gdf.columns if c.lower() in ["name", "ten_tinh", "name_1", "ten", "province"]]
    selected_col = name_cols[0] if name_cols else provinces_gdf.columns[0]

    joined = gpd.sjoin(fire_gdf, provinces_gdf[[selected_col, "geometry"]], how="left", predicate="within")
    joined = joined.rename(columns={selected_col: "province"})
    joined["province"] = joined["province"].fillna("Vùng biển / Biên giới")

    return pd.DataFrame(joined.drop(columns=["geometry", "index_right"], errors="ignore"))
