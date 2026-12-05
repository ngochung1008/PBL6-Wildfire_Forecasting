"""Tạo nhãn cháy từ Global Fire Atlas (GFA, Andela et al. 2019, bản cập nhật trên Zenodo 17669692).

Bước xử lý:
1. Lọc điểm bắt đầu cháy trong lãnh thổ Việt Nam bằng raster WorldCover đã cắt theo ranh giới.
2. Gắn lớp phủ tại điểm và 8 pixel xung quanh, gán vào lưới 0,25°.
3. Nhãn của ngày phát dự báo d: có đám cháy trong rừng bắt đầu vào ngày d+1.

Vì sao d+1: khoảng dự báo là 16:00 ngày d đến 16:00 ngày d+1 giờ Việt Nam. Vệ tinh MODIS chụp ban ngày,
nên ngày cháy d+1 nằm trong khoảng này, còn ban ngày của d đã qua trước giờ phát.

    python -m src.preprocessing.build_fire_labels
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

try:
    import rasterio
except ImportError:
    rasterio = None

from ml_pipeline.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pipeline.core.config.settings import (
    FIRE_LABELS_GFA_PATH,
    GFA_IGNITIONS_PATH,
    GFA_RAW_DIR,
    GRID_GEOJSON_PATH,
)

GFA_ZIP = GFA_RAW_DIR / "SHP_ignitions.zip"
WC_PATH = ROOT / "web" / "dataset_preview" / "processed" / "worldcover_preview.tif"
GRID_PATH = GRID_GEOJSON_PATH
IGNITIONS_PATH = GFA_IGNITIONS_PATH
LABEL_PATH = FIRE_LABELS_GFA_PATH
BBOX = (102.0, 8.0, 110.0, 23.6)
FOREST_CLASSES = (10, 95)
CROP_URBAN_CLASSES = (40, 50)


def read_ignitions() -> pd.DataFrame:
    with zipfile.ZipFile(GFA_ZIP) as archive:
        layers = sorted(name for name in archive.namelist() if name.endswith(".shp"))
    frames = []
    for layer in layers:
        data = gpd.read_file(f"zip://{GFA_ZIP}!{layer}", bbox=BBOX, ignore_geometry=True)
        frames.append(data[["fire_ID", "lat", "lon", "size", "start_date", "end_date", "duration", "landcover", "landc_frac"]])
    table = pd.concat(frames, ignore_index=True).drop_duplicates("fire_ID")
    table["start_date"] = pd.to_datetime(table["start_date"])
    table["end_date"] = pd.to_datetime(table["end_date"])
    return table


def attach_land_cover(table: pd.DataFrame, raster_path: Path = WC_PATH) -> pd.DataFrame:
    """Raster khoảng 550 m, đã đặt 0 ngoài lãnh thổ. Tương đương độ chính xác 500 m của điểm GFA."""
    if rasterio is None:
        raise ImportError("rasterio is required to attach land cover.")
    with rasterio.open(raster_path) as src:
        classes = src.read(1)
        rows, cols = rasterio.transform.rowcol(src.transform, table["lon"].to_numpy(), table["lat"].to_numpy())
    rows, cols = np.asarray(rows), np.asarray(cols)
    height, width = classes.shape
    inside = (rows >= 1) & (rows < height - 1) & (cols >= 1) & (cols < width - 1)

    result = table[inside].copy()
    rows, cols = rows[inside], cols[inside]
    center = classes[rows, cols]
    stack = np.stack([classes[rows + dr, cols + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
    result["wc_class"] = center
    result["in_vietnam"] = center > 0
    result["forest_pixels_3x3"] = np.isin(stack, FOREST_CLASSES).sum(axis=0)
    result["crop_urban_pixels_3x3"] = np.isin(stack, CROP_URBAN_CLASSES).sum(axis=0)
    return result[result["in_vietnam"]].drop(columns="in_vietnam")


def assign_cells(table: pd.DataFrame, grid_path: Path = GRID_PATH) -> pd.DataFrame:
    p = Path(grid_path)
    if p.suffix.lower() == ".parquet":
        forest_cells = set(pd.read_parquet(p, columns=["grid_id"])["grid_id"].astype(str).unique())
    else:
        grid = json.loads(p.read_text(encoding="utf-8"))
        forest_cells = {f["properties"]["grid_id"] for f in grid["features"]}
    lat_code = (np.round(table["lat"] * 4) * 25).astype(int).map(lambda x: f"{x:04d}")
    lon_code = (np.round(table["lon"] * 4) * 25).astype(int).map(lambda x: f"{x:05d}")
    result = table.copy()
    result["grid_id"] = "VN_025_" + lat_code + "_" + lon_code
    result["in_forest_grid"] = result["grid_id"].isin(forest_cells)
    return result


def is_forest_fire(table: pd.DataFrame) -> pd.Series:
    """Điểm bắt đầu có rừng ngay tại đó hoặc rừng chiếm từ 3/9 pixel, và không bị ruộng, đô thị áp đảo."""
    has_forest = np.isin(table["wc_class"], FOREST_CLASSES) | (table["forest_pixels_3x3"] >= 3)
    return pd.Series(has_forest & (table["crop_urban_pixels_3x3"] < 6), index=table.index)


def make_labels(table: pd.DataFrame) -> pd.DataFrame:
    selected = table[table["in_forest_grid"] & table["forest_fire"]]
    issue_date = (selected["start_date"] - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    labels = selected.groupby(["grid_id", issue_date]).agg(n_fires=("fire_ID", "count")).reset_index()
    labels = labels.rename(columns={"start_date": "date"})
    labels["fire_label"] = 1
    return labels


def main() -> None:
    table = read_ignitions()
    print(f"Điểm bắt đầu cháy trong khung tọa độ: {len(table):,}")
    table = attach_land_cover(table)
    print(f"Trong lãnh thổ Việt Nam: {len(table):,}")
    table = assign_cells(table)
    table["forest_fire"] = is_forest_fire(table)
    table.to_parquet(IGNITIONS_PATH, index=False)

    labels = make_labels(table)
    labels.to_parquet(LABEL_PATH, index=False)

    table["year"] = table["start_date"].dt.year
    summary = table.groupby("year").agg(
        all_fires=("fire_ID", "count"),
        forest_fires=("forest_fire", "sum"),
        in_grid=("in_forest_grid", "sum"),
        median_km2=("size", "median"),
        last=("start_date", "max"),
    )
    print(summary.to_string())
    print(table.loc[table["forest_fire"], "landcover"].value_counts().head(8).to_string())
    print(f"Ô-ngày dương: {len(labels):,}. Đã ghi {IGNITIONS_PATH.name}, {LABEL_PATH.name}")


if __name__ == "__main__":
    main()
