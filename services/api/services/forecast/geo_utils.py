"""services/api/services/forecast/geo_utils.py
--------------------------------------------
Tiện ích địa không gian (GIS): quản lý 2.793 ô lưới chuẩn Quốc gia `0.10°` (~11 km × 11 km) đất liền Việt Nam,
chuẩn hóa tên tỉnh/vùng sinh thái, dựng ma trận tiếp giáp Queen-8 (`3×3` ~ 11–15 km) & vùng đệm ~30 km,
và giao cắt tài sản GeoJSON (lô rừng / hành lang lưới điện).
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from shapely.geometry import box, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.strtree import STRtree

from ml_pipeline.core.config.settings import (
    FOREST_GRID_010_PREDICTIONS_PATH,
    GRID_GEOJSON_010_PATH,
    GRID_GEOJSON_PATH,
    VIETNAM_PROVINCES,
)

ECOREGION_TO_REGION_VI: Dict[str, str] = {
    "tay_bac": "Tây Bắc",
    "dong_bac": "Đông Bắc",
    "bac_trung_bo": "Bắc Trung Bộ",
    "tay_nguyen": "Tây Nguyên",
    "dong_nam_bo": "Đông Nam Bộ",
}

ECO_CODE_MAP: Dict[str, int] = {
    "tay_bac": 0,
    "dong_bac": 1,
    "bac_trung_bo": 2,
    "tay_nguyen": 3,
    "dong_nam_bo": 4,
    "other": 5,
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
    "Lào Cai": "Tây Bắc", "Yên Bái": "Tây Bắc", "Hoà Bình": "Tây Bắc", "Hòa Bình": "Tây Bắc",
    "Hà Giang": "Đông Bắc", "Cao Bằng": "Đông Bắc", "Bắc Kạn": "Đông Bắc",
    "Lạng Sơn": "Đông Bắc", "Tuyên Quang": "Đông Bắc", "Thái Nguyên": "Đông Bắc",
    "Phú Thọ": "Đông Bắc", "Bắc Giang": "Đông Bắc", "Quảng Ninh": "Đông Bắc",
    "Hà Nội": "Đồng bằng sông Hồng", "Vĩnh Phúc": "Đồng bằng sông Hồng", "Bắc Ninh": "Đồng bằng sông Hồng",
    "Hải Dương": "Đồng bằng sông Hồng", "Hải Phòng": "Đồng bằng sông Hồng", "Thái Bình": "Đồng bằng sông Hồng",
    "Hưng Yên": "Đồng bằng sông Hồng", "Hà Nam": "Đồng bằng sông Hồng", "Nam Định": "Đồng bằng sông Hồng",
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
    "Sóc Trăng": "Đồng bằng sông Cửu Long", "Bạc Liêu": "Đồng bằng sông Cửu Long", "Cà Mau": "Đồng bằng sông Cửu Long",
}


@dataclass(frozen=True)
class GridCellMeta:
    """Thông tin địa lý của một ô lưới chuẩn Quốc gia `0.10°` (~11 km × 11 km)."""

    index: int
    grid_id: str
    lat_center: float
    lon_center: float
    province: str
    region: str
    ecoregion: str
    ecoregion_code: int
    forest_ratio: float
    forest_ratio_land: float
    bounds: Tuple[float, float, float, float]


@dataclass
class GridSpatialIndex:
    """Chỉ mục không gian toàn bộ 2.793 ô lưới `0.10°`, ma trận kề Queen-8 (`3×3`), vùng đệm ~30 km và R-tree Shapely."""

    cells: Tuple[GridCellMeta, ...]
    grid_id_to_index: Dict[str, int]
    grid_ids: Tuple[str, ...]
    lats: np.ndarray
    lons: np.ndarray
    adj_q8: np.ndarray
    adj_q8_norm: np.ndarray
    adj_reg_norm: np.ndarray
    neighbor_indices: Tuple[Tuple[int, ...], ...]
    neighbor_30km_indices: Tuple[Tuple[int, ...], ...]
    polygons: Tuple[BaseGeometry, ...]
    strtree: STRtree


def format_province_name(raw_name: str) -> str:
    """Chuẩn hóa tên tỉnh từ mã GADM viết liền (`CàMau` -> `Cà Mau`, `HồChíMinh` -> `TP. Hồ Chí Minh`)."""
    token = str(raw_name).strip()
    if not token or token == "Unknown":
        return "Không rõ"
    chars: List[str] = []
    for i, ch in enumerate(token):
        if i > 0 and ch.isupper() and token[i - 1] not in (" ", "-"):
            chars.append(" ")
        chars.append(ch)
    cleaned = "".join(chars).replace("-", " - ").strip()
    while "  " in cleaned:
        cleaned = cleaned.replace("  ", " ")
    if cleaned == "Hồ Chí Minh":
        return "TP. Hồ Chí Minh"
    return cleaned


def snap_lat_lon_to_grid_010(lat: float, lon: float) -> str:
    """Ánh xạ tọa độ `(lat, lon)` bất kỳ về mã chuẩn `VN_010_LLLL_LLLLL`."""
    lat_i = int(round(round(lat / 0.10) * 10))
    lon_i = int(round(round(lon / 0.10) * 10))
    return f"VN_010_{lat_i:04d}_{lon_i:05d}"


def _build_adjacency(
    lats: np.ndarray,
    lons: np.ndarray,
    cell_deg: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dựng ma trận Queen-8 (`3×3` kề trực tiếp) và vùng đệm ~30 km trên hệ lưới `0.10°`."""
    dlat = np.abs(lats[:, None] - lats[None, :])
    dlon = np.abs(lons[:, None] - lons[None, :])
    self_mask = (dlat < 1e-5) & (dlon < 1e-5)

    q8_tol = cell_deg * 1.12  # ~0.112° cho lưới 0.10° (8 ô tiếp giáp trực tiếp)
    adj_q8 = ((dlat <= q8_tol) & (dlon <= q8_tol) & (~self_mask)).astype(np.float32)
    deg_q8 = adj_q8.sum(axis=1, keepdims=True)
    adj_q8_norm = np.where(deg_q8 > 0.0, adj_q8 / np.maximum(deg_q8, 1.0), 0.0).astype(np.float32)

    # Vùng đệm không gian ~30 km (dlat*111 km, dlon*106 km)
    dist_km = np.hypot(dlat * 111.0, dlon * 106.0)
    adj_30km = ((dist_km <= 30.5) & (~self_mask)).astype(np.float32)
    deg_reg = adj_30km.sum(axis=1, keepdims=True)
    adj_reg_norm = np.where(deg_reg > 0.0, adj_30km / np.maximum(deg_reg, 1.0), 0.0).astype(np.float32)
    return adj_q8, adj_q8_norm, adj_reg_norm, adj_30km


def _load_grid_index(geojson_path: Path) -> GridSpatialIndex:
    """Đọc bảng lưới 2.793 ô chuẩn `0.10°` (`vietnam_grid_010_land.geojson` + `forest_model_predictions_grid_010.parquet`)."""
    cells: List[GridCellMeta] = []
    polygons: List[BaseGeometry] = []
    grid_id_to_index: Dict[str, int] = {}

    forest_lookup: Dict[str, Tuple[float, float, str]] = {}
    if FOREST_GRID_010_PREDICTIONS_PATH.is_file():
        fdf = pd.read_parquet(FOREST_GRID_010_PREDICTIONS_PATH)
        for r in fdf.itertuples(index=False):
            gid_r = str(getattr(r, "grid_id"))
            fr = float(getattr(r, "forest_ratio", 0.0))
            fl = float(getattr(r, "fuel_ratio", fr))
            ec = str(getattr(r, "ecoregion", "other"))
            forest_lookup[gid_r] = (fr, fl, ec)

    cell_deg = 0.10
    if geojson_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(geojson_path).sort_values("grid_id").reset_index(drop=True)
        is_010 = len(df) > 1000 or str(df["grid_id"].iloc[0]).startswith("VN_010_")
        cell_deg = 0.10 if is_010 else 0.25
        for idx, row in df.iterrows():
            gid = str(row["grid_id"])
            if is_010:
                lat_c = float(row.get("lat_center", int(gid.split("_")[2]) / 100.0))
                lon_c = float(row.get("lon_center", int(gid.split("_")[3]) / 100.0))
                min_lat, max_lat = round(lat_c - 0.05, 6), round(lat_c + 0.05, 6)
                min_lon, max_lon = round(lon_c - 0.05, 6), round(lon_c + 0.05, 6)
            else:
                parts = gid.split("_")
                min_lat = int(parts[2]) / 100.0
                min_lon = int(parts[3]) / 100.0
                max_lat = min_lat + 0.25
                max_lon = min_lon + 0.25
                lat_c = min_lat + 0.125
                lon_c = min_lon + 0.125
            raw_prov = str(row.get("province_name", row.get("province", "")))
            prov = format_province_name(raw_prov) if raw_prov else _nearest_province_name(lat_c, lon_c)
            eco = str(row.get("ecoregion", "other"))
            region = REGION_BY_PROVINCE.get(prov, ECOREGION_TO_REGION_VI.get(eco, "Khác"))
            f_ratio = float(row.get("forest_ratio", row.get("fuel_ratio", 0.0)))
            f_land = float(row.get("fuel_ratio", f_ratio))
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
                    ecoregion=eco,
                    ecoregion_code=int(ECO_CODE_MAP.get(eco, 5)),
                    forest_ratio=f_ratio,
                    forest_ratio_land=f_land,
                    bounds=(min_lon, min_lat, max_lon, max_lat),
                )
            )
    else:
        raw = json.loads(geojson_path.read_text(encoding="utf-8"))
        cell_deg = float(raw.get("metadata", {}).get("cell_size_deg", 0.10))
        features = sorted(raw["features"], key=lambda ft: str(ft["properties"]["grid_id"]))
        for idx, ft in enumerate(features):
            props = ft["properties"]
            gid = str(props["grid_id"])
            lat_c = float(props["lat_center"])
            lon_c = float(props["lon_center"])
            raw_prov = str(props.get("province_name") or props.get("province") or "")
            prov = format_province_name(raw_prov) if raw_prov else _nearest_province_name(lat_c, lon_c)
            if prov == "Không rõ":
                prov = _nearest_province_name(lat_c, lon_c)

            f_info = forest_lookup.get(gid)
            eco = str(props.get("ecoregion") or (f_info[2] if f_info else "other"))
            region = REGION_BY_PROVINCE.get(prov, ECOREGION_TO_REGION_VI.get(eco, "Khác"))
            f_ratio = float(f_info[0]) if f_info is not None else float(props.get("forest_ratio", 0.0))
            f_land = float(f_info[1]) if f_info is not None else float(props.get("forest_ratio_land", f_ratio))

            min_lon = float(props.get("min_lon", round(lon_c - cell_deg * 0.5, 6)))
            min_lat = float(props.get("min_lat", round(lat_c - cell_deg * 0.5, 6)))
            max_lon = float(props.get("max_lon", round(lon_c + cell_deg * 0.5, 6)))
            max_lat = float(props.get("max_lat", round(lat_c + cell_deg * 0.5, 6)))

            geom = shape(ft["geometry"]) if ft.get("geometry") else box(min_lon, min_lat, max_lon, max_lat)
            polygons.append(geom)
            grid_id_to_index[gid] = idx
            cells.append(
                GridCellMeta(
                    index=idx,
                    grid_id=gid,
                    lat_center=lat_c,
                    lon_center=lon_c,
                    province=prov,
                    region=region,
                    ecoregion=eco,
                    ecoregion_code=int(ECO_CODE_MAP.get(eco, 5)),
                    forest_ratio=f_ratio,
                    forest_ratio_land=f_land,
                    bounds=(min_lon, min_lat, max_lon, max_lat),
                )
            )

    lats = np.asarray([c.lat_center for c in cells], dtype=np.float32)
    lons = np.asarray([c.lon_center for c in cells], dtype=np.float32)
    adj_q8, adj_q8_norm, adj_reg_norm, adj_30km = _build_adjacency(lats, lons, cell_deg=cell_deg)
    nbrs_q8 = tuple(tuple(int(j) for j in np.flatnonzero(adj_q8[i] > 0.5)) for i in range(len(cells)))
    nbrs_30km = tuple(tuple(int(j) for j in np.flatnonzero(adj_30km[i] > 0.5)) for i in range(len(cells)))

    return GridSpatialIndex(
        cells=tuple(cells),
        grid_id_to_index=grid_id_to_index,
        grid_ids=tuple(c.grid_id for c in cells),
        lats=lats,
        lons=lons,
        adj_q8=adj_q8,
        adj_q8_norm=adj_q8_norm,
        adj_reg_norm=adj_reg_norm,
        neighbor_indices=nbrs_q8,
        neighbor_30km_indices=nbrs_30km,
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
    """Tìm các ô lưới `0.10°` cắt trực tiếp tài sản và vùng đệm không gian ~30 km xung quanh."""
    hit_raw = spatial_index.strtree.query(asset_geom, predicate="intersects")
    core_set = sorted(int(idx) for idx in np.asarray(hit_raw, dtype=np.int64).tolist())

    buffer_candidates = set()
    for core_idx in core_set:
        buffer_candidates.update(spatial_index.neighbor_30km_indices[core_idx])
    buffer_set = sorted(buffer_candidates - set(core_set))
    return core_set, buffer_set


_SPATIAL_LOCK = threading.Lock()
_CACHED_INDEX: Optional[GridSpatialIndex] = None


def get_grid_spatial_index(geojson_path: Optional[Path] = None) -> GridSpatialIndex:
    """Trả về singleton `GridSpatialIndex` (thread-safe) mặc định 2.793 ô `0.10°`."""
    global _CACHED_INDEX
    target_path = geojson_path or (GRID_GEOJSON_010_PATH if GRID_GEOJSON_010_PATH.is_file() else GRID_GEOJSON_PATH)
    if geojson_path is not None:
        return _load_grid_index(target_path)
    if _CACHED_INDEX is None:
        with _SPATIAL_LOCK:
            if _CACHED_INDEX is None:
                _CACHED_INDEX = _load_grid_index(target_path)
    return _CACHED_INDEX
