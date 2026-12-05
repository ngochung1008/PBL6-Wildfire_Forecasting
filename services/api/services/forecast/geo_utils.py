"""src/backend/services/forecast/geo_utils.py
--------------------------------------------
Tiện ích địa không gian (GIS): quản lý 460 ô lưới 0.25° Việt Nam, chuẩn hóa tên tỉnh/vùng,
dựng ma trận tiếp giáp Queen-8 (~30km) và giao cắt tài sản GeoJSON (rừng / hành lang lưới điện).
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import box, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

from ml_pipeline.core.config.settings import GRID_GEOJSON_PATH, VIETNAM_PROVINCES

ECOREGION_TO_REGION_VI: Dict[str, str] = {
    "tay_bac": "Tây Bắc",
    "dong_bac": "Đông Bắc",
    "bac_trung_bo": "Bắc Trung Bộ",
    "tay_nguyen": "Tây Nguyên",
    "dong_nam_bo": "Đông Nam Bộ",
}


def _nearest_province_name(lat: float, lon: float) -> str:
    best_name = "Lâm Đồng"
    best_d2 = float("inf")
    for info in VIETNAM_PROVINCES.values():
        d2 = (lat - float(info["lat"])) ** 2 + (lon - float(info["lng"])) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_name = str(info["name"])
    return best_name

REGION_BY_PROVINCE: Dict[str, str] = {
    "Lai Châu": "Tây Bắc", "Điện Biên": "Tây Bắc", "Sơn La": "Tây Bắc",
    "Lào Cai": "Tây Bắc", "Yên Bái": "Tây Bắc", "Hoà Bình": "Tây Bắc",
    "Hà Giang": "Đông Bắc", "Cao Bằng": "Đông Bắc", "Bắc Kạn": "Đông Bắc",
    "Lạng Sơn": "Đông Bắc", "Tuyên Quang": "Đông Bắc", "Thái Nguyên": "Đông Bắc",
    "Phú Thọ": "Đông Bắc", "Bắc Giang": "Đông Bắc", "Quảng Ninh": "Đông Bắc",
    "Hà Nội": "Đồng bằng sông Hồng", "Vĩnh Phúc": "Đồng bằng sông Hồng",
    "Hải Dương": "Đồng bằng sông Hồng", "Hải Phòng": "Đồng bằng sông Hồng",
    "Hưng Yên": "Đồng bằng sông Hồng", "Hà Nam": "Đồng bằng sông Hồng",
    "Ninh Bình": "Đồng bằng sông Hồng",
    "Thanh Hóa": "Bắc Trung Bộ", "Nghệ An": "Bắc Trung Bộ", "Hà Tĩnh": "Bắc Trung Bộ",
    "Quảng Bình": "Bắc Trung Bộ", "Quảng Trị": "Bắc Trung Bộ", "Thừa Thiên Huế": "Bắc Trung Bộ",
    "Đà Nẵng": "Nam Trung Bộ", "Quảng Nam": "Nam Trung Bộ", "Quảng Ngãi": "Nam Trung Bộ",
    "Bình Định": "Nam Trung Bộ", "Phú Yên": "Nam Trung Bộ", "Khánh Hòa": "Nam Trung Bộ",
    "Ninh Thuận": "Nam Trung Bộ", "Bình Thuận": "Nam Trung Bộ",
    "Kon Tum": "Tây Nguyên", "Gia Lai": "Tây Nguyên", "Đắk Lắk": "Tây Nguyên",
    "Đắk Nông": "Tây Nguyên", "Lâm Đồng": "Tây Nguyên",
    "Bình Phước": "Đông Nam Bộ", "Tây Ninh": "Đông Nam Bộ", "Bình Dương": "Đông Nam Bộ",
    "Đồng Nai": "Đông Nam Bộ", "Bà Rịa - Vũng Tàu": "Đông Nam Bộ", "TP. Hồ Chí Minh": "Đông Nam Bộ",
    "Long An": "Đồng bằng sông Cửu Long", "Tiền Giang": "Đồng bằng sông Cửu Long",
    "Bến Tre": "Đồng bằng sông Cửu Long", "Trà Vinh": "Đồng bằng sông Cửu Long",
    "Vĩnh Long": "Đồng bằng sông Cửu Long", "Đồng Tháp": "Đồng bằng sông Cửu Long",
    "An Giang": "Đồng bằng sông Cửu Long", "Kiên Giang": "Đồng bằng sông Cửu Long",
    "Cần Thơ": "Đồng bằng sông Cửu Long", "Hậu Giang": "Đồng bằng sông Cửu Long",
    "Sóc Trăng": "Đồng bằng sông Cửu Long", "Cà Mau": "Đồng bằng sông Cửu Long",
}


@dataclass(frozen=True)
class GridCellMeta:
    """Thông tin địa lý của một ô lưới 0.25°."""

    index: int
    grid_id: str
    lat_center: float
    lon_center: float
    province: str
    region: str
    forest_ratio: float
    forest_ratio_land: float
    bounds: Tuple[float, float, float, float]


@dataclass
class GridSpatialIndex:
    """Chỉ mục không gian toàn bộ 460 ô lưới, ma trận kề Queen-8 (~30km) và R-tree Shapely."""

    cells: Tuple[GridCellMeta, ...]
    grid_id_to_index: Dict[str, int]
    grid_ids: Tuple[str, ...]
    lats: np.ndarray
    lons: np.ndarray
    adj_q8: np.ndarray
    adj_q8_norm: np.ndarray
    adj_reg_norm: np.ndarray
    neighbor_indices: Tuple[Tuple[int, ...], ...]
    polygons: Tuple[BaseGeometry, ...]
    strtree: STRtree


def format_province_name(raw_name: str) -> str:
    """Chuẩn hóa tên tỉnh từ mã GADM viết liền (`CàMau` -> `Cà Mau`, `HồChíMinh` -> `TP. Hồ Chí Minh`)."""
    token = str(raw_name).strip()
    chars: List[str] = []
    for i, ch in enumerate(token):
        if i > 0 and ch.isupper() and token[i - 1] not in (" ", "-"):
            chars.append(" ")
        chars.append(ch)
    cleaned = "".join(chars).replace("-", " - ").strip()
    if cleaned == "Hồ Chí Minh":
        return "TP. Hồ Chí Minh"
    return cleaned


def _build_adjacency(lats: np.ndarray, lons: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dựng ma trận Queen-8 (`radius_deg=0.26`) và vùng (`0.51`) giống hệt `src/ai/dataset.py`."""
    dlat = np.abs(lats[:, None] - lats[None, :])
    dlon = np.abs(lons[:, None] - lons[None, :])
    self_mask = (dlat < 1e-5) & (dlon < 1e-5)

    adj_q8 = ((dlat <= 0.26) & (dlon <= 0.26) & (~self_mask)).astype(np.float32)
    deg_q8 = adj_q8.sum(axis=1, keepdims=True)
    adj_q8_norm = np.where(deg_q8 > 0.0, adj_q8 / np.maximum(deg_q8, 1.0), 0.0).astype(np.float32)

    adj_reg = ((dlat <= 0.51) & (dlon <= 0.51) & (~self_mask)).astype(np.float32)
    deg_reg = adj_reg.sum(axis=1, keepdims=True)
    adj_reg_norm = np.where(deg_reg > 0.0, adj_reg / np.maximum(deg_reg, 1.0), 0.0).astype(np.float32)
    return adj_q8, adj_q8_norm, adj_reg_norm


def _load_grid_index(geojson_path: Path) -> GridSpatialIndex:
    """Đọc bảng lưới 460 ô chuẩn (Parquet từ Nhánh 01/05 hoặc GeoJSON) và dựng chỉ mục không gian."""
    import pandas as pd

    cells: List[GridCellMeta] = []
    polygons: List[BaseGeometry] = []
    grid_id_to_index: Dict[str, int] = {}

    if geojson_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(geojson_path).sort_values("grid_id").reset_index(drop=True)
        for idx, row in df.iterrows():
            gid = str(row["grid_id"])
            parts = gid.split("_")
            min_lat = int(parts[2]) / 100.0
            min_lon = int(parts[3]) / 100.0
            max_lat = min_lat + 0.25
            max_lon = min_lon + 0.25
            lat_c = min_lat + 0.125
            lon_c = min_lon + 0.125
            prov = _nearest_province_name(lat_c, lon_c)
            eco = str(row.get("ecoregion", ""))
            region = ECOREGION_TO_REGION_VI.get(eco, REGION_BY_PROVINCE.get(prov, "Khác"))
            f_ratio = float(row.get("forest_ratio", row.get("fuel_ratio", 0.5)))
            geom = box(min_lon, min_lat, max_lon, max_lat)
            polygons.append(geom)
            grid_id_to_index[gid] = int(idx)
            cells.append(
                GridCellMeta(
                    index=int(idx),
                    grid_id=gid,
                    lat_center=lat_c,
                    lon_center=lon_c,
                    province=prov,
                    region=region,
                    forest_ratio=f_ratio,
                    forest_ratio_land=float(row.get("fuel_ratio", f_ratio)),
                    bounds=(min_lon, min_lat, max_lon, max_lat),
                )
            )
    else:
        raw = json.loads(geojson_path.read_text(encoding="utf-8"))
        features = sorted(raw["features"], key=lambda ft: str(ft["properties"]["grid_id"]))
        for idx, ft in enumerate(features):
            props = ft["properties"]
            gid = str(props["grid_id"])
            prov = format_province_name(str(props.get("province", "Không rõ")))
            region = REGION_BY_PROVINCE.get(prov, "Khác")
            geom = shape(ft["geometry"])
            polygons.append(geom)
            grid_id_to_index[gid] = idx
            cells.append(
                GridCellMeta(
                    index=idx,
                    grid_id=gid,
                    lat_center=float(props["lat_center"]),
                    lon_center=float(props["lon_center"]),
                    province=prov,
                    region=region,
                    forest_ratio=float(props.get("forest_ratio", 0.0)),
                    forest_ratio_land=float(props.get("forest_ratio_land", 0.0)),
                    bounds=(
                        float(props["min_lon"]),
                        float(props["min_lat"]),
                        float(props["max_lon"]),
                        float(props["max_lat"]),
                    ),
                )
            )

    lats = np.asarray([c.lat_center for c in cells], dtype=np.float32)
    lons = np.asarray([c.lon_center for c in cells], dtype=np.float32)
    adj_q8, adj_q8_norm, adj_reg_norm = _build_adjacency(lats, lons)
    nbrs = tuple(tuple(int(j) for j in np.flatnonzero(adj_q8[i] > 0.5)) for i in range(len(cells)))

    return GridSpatialIndex(
        cells=tuple(cells),
        grid_id_to_index=grid_id_to_index,
        grid_ids=tuple(c.grid_id for c in cells),
        lats=lats,
        lons=lons,
        adj_q8=adj_q8,
        adj_q8_norm=adj_q8_norm,
        adj_reg_norm=adj_reg_norm,
        neighbor_indices=nbrs,
        polygons=tuple(polygons),
        strtree=STRtree(polygons),
    )


def parse_geojson_geometries(geojson_obj: Dict[str, Any]) -> BaseGeometry:
    """Chuyển FeatureCollection, Feature hoặc Geometry JSON bất kỳ thành hình học Shapely thống nhất."""
    if not isinstance(geojson_obj, dict) or "type" not in geojson_obj:
        raise ValueError("Dữ liệu GeoJSON không hợp lệ: thiếu khóa 'type'.")

    gtype = geojson_obj["type"]
    geoms: List[BaseGeometry] = []
    if gtype == "FeatureCollection":
        for ft in geojson_obj.get("features", []):
            if isinstance(ft, dict) and ft.get("geometry") is not None:
                geoms.append(shape(ft["geometry"]))
    elif gtype == "Feature":
        if geojson_obj.get("geometry") is None:
            raise ValueError("GeoJSON Feature không có trường 'geometry'.")
        geoms.append(shape(geojson_obj["geometry"]))
    else:
        geoms.append(shape(geojson_obj))

    valid_geoms = [g for g in geoms if not g.is_empty]
    if not valid_geoms:
        raise ValueError("GeoJSON đầu vào không chứa hình học hợp lệ nào.")
    return unary_union(valid_geoms)


def intersect_asset_with_grid(
    spatial_index: GridSpatialIndex,
    asset_geom: BaseGeometry,
) -> Tuple[List[int], List[int]]:
    """Tìm các ô lưới cắt trực tiếp tài sản và vùng đệm tiếp giáp Queen-8 (~30km)."""
    hit_raw = spatial_index.strtree.query(asset_geom, predicate="intersects")
    core_set = sorted(int(idx) for idx in np.asarray(hit_raw, dtype=np.int64).tolist())

    buffer_candidates = set()
    for core_idx in core_set:
        buffer_candidates.update(spatial_index.neighbor_indices[core_idx])
    buffer_set = sorted(buffer_candidates - set(core_set))
    return core_set, buffer_set


_SPATIAL_LOCK = threading.Lock()
_SPATIAL_CACHE: Optional[GridSpatialIndex] = None


def get_grid_spatial_index(geojson_path: Optional[Path] = None) -> GridSpatialIndex:
    """Trả về singleton GridSpatialIndex đã được cache sẵn trong bộ nhớ."""
    global _SPATIAL_CACHE
    target = (geojson_path or GRID_GEOJSON_PATH).resolve()
    with _SPATIAL_LOCK:
        if _SPATIAL_CACHE is None or geojson_path is not None:
            _SPATIAL_CACHE = _load_grid_index(target)
        return _SPATIAL_CACHE

