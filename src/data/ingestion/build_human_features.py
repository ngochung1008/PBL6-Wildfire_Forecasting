"""Tổng hợp dân số (WorldPop 2020) và đường giao thông (OpenStreetMap) về lưới 460 ô rừng.

Hai lớp này được giữ cố định theo thời gian: dân số của năm 2020, đường theo bản OSM mới nhất khi tải.
OSM mới hơn các năm train nên có thể chứa đường chưa tồn tại lúc đó.

    python -m src.data_ingestion.build_human_features
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from rasterio.windows import from_bounds

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GRID_GEOJSON_PATH, HUMAN_CELLS_PATH, HUMAN_RAW_DIR

GRID_PATH = GRID_GEOJSON_PATH
POP_PATH = HUMAN_RAW_DIR / "vnm_ppp_2020.tif"
OSM_ZIP = HUMAN_RAW_DIR / "vietnam-free-shp.zip"
OUT_PATH = HUMAN_CELLS_PATH
HALF = 0.125
# Bỏ đường đi bộ, lối mòn và đường trong khu dân cư nhỏ, chỉ giữ đường xe chạy được
MAJOR_ROADS = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "track",
}


def population_by_cell(props: list[dict], path: Path = POP_PATH) -> dict[str, float]:
    result = {}
    with rasterio.open(path) as src:
        for cell in props:
            lat, lon = cell["lat_center"], cell["lon_center"]
            window = from_bounds(lon - HALF, lat - HALF, lon + HALF, lat + HALF, src.transform)
            data = src.read(1, window=window, boundless=True, fill_value=src.nodata or -99999)
            result[cell["grid_id"]] = float(data[data >= 0].sum())
    return result


def segment_lengths_km(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trả về độ dài và trung điểm của từng đoạn thẳng giữa hai đỉnh liên tiếp."""
    coords, index = shapely.get_coordinates(lines, return_index=True)
    same_line = index[1:] == index[:-1]
    start, end = coords[:-1][same_line], coords[1:][same_line]
    mid_lat = (start[:, 1] + end[:, 1]) / 2
    dx = (end[:, 0] - start[:, 0]) * 111.32 * np.cos(np.radians(mid_lat))
    dy = (end[:, 1] - start[:, 1]) * 110.57
    return np.hypot(dx, dy), mid_lat, (start[:, 0] + end[:, 0]) / 2


def road_km_by_cell(path: Path = OSM_ZIP) -> pd.Series:
    roads = pyogrio.read_dataframe(f"/vsizip/{path}/gis_osm_roads_free_1.shp", columns=["fclass"])
    roads = roads[roads["fclass"].isin(MAJOR_ROADS)]
    length, lat, lon = segment_lengths_km(roads.geometry.values)
    cell = "VN_025_" + pd.Series((np.round(lat * 4) * 25).astype(int).astype(str)) + "_" + pd.Series((np.round(lon * 4) * 25).astype(int).astype(str))
    return pd.Series(length).groupby(cell.values).sum()


def main() -> None:
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    props = [f["properties"] for f in grid["features"]]
    population = population_by_cell(props)
    roads = road_km_by_cell()

    rows = []
    for cell in props:
        lat = cell["lat_center"]
        area_km2 = (2 * HALF * 110.57) * (2 * HALF * 111.32 * np.cos(np.radians(lat)))
        rows.append(
            {
                "grid_id": cell["grid_id"],
                "population_density": population[cell["grid_id"]] / area_km2,
                "road_density": float(roads.get(cell["grid_id"], 0.0)) / area_km2,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_parquet(OUT_PATH, index=False)
    print(frame.describe().round(3).to_string())
    print(f"Tổng dân số trong 460 ô: {sum(population.values()):,.0f}. Tổng đường: {roads.reindex(frame['grid_id']).sum():,.0f} km")


if __name__ == "__main__":
    main()
