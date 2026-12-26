"""Dựng các lớp bản đồ tĩnh cho web: 34 tỉnh/thành mới, vườn quốc gia & khu bảo tồn, vùng có cây che phủ theo tỉnh.

    python -X utf8 scripts/build_map_layers.py             # dựng lại (dùng tên khu bảo tồn đã lưu)
    python -X utf8 scripts/build_map_layers.py --names     # hỏi lại tên ở Overpass (chỉ gửi mã osm_id công khai)
    python -X utf8 scripts/build_map_layers.py --check     # chỉ kiểm các file đã có

Kết quả ở ``apps/web/public/layers/`` (Vite tự chép vào dist):
    provinces_34.geojson, protected_areas.geojson, forest/index.json, forest/<slug>.geojson (34 file)
Bảng soát tay: ``reports/map_layers/protected_areas_review.csv``; số liệu dựng: ``reports/map_layers/build_summary.json``.

Nguồn và cách làm
- Ranh giới tỉnh: OpenStreetMap (ODbL), quan hệ hành chính cấp 4, gồm cả vùng biển. Không dùng GADM.
- Cắt biển: ESA WorldCover 10 m v200 2021 đọc ở ~80 m. Biển = nước nối liền biển khơi sau khi bỏ luồng hẹp hơn ~1,3 km,
  nên sông, hồ, đầm vẫn tính vào diện tích tỉnh. Đảo sát bờ qua eo hẹp hơn mức đó (vd. Cái Bầu ở Vân Đồn) vẽ dính vào bờ.
  Mảnh đất dưới 0,1 km² bị bỏ, trừ đảo có tên trong OSM (luôn được giữ).
- Trường Sa: WorldCover không phủ tới. Bảy mảnh của Khánh Hòa quanh các đảo Trường Sa trong OSM là vùng biển quanh đảo, được giữ
  nguyên thành đối tượng riêng (kind = "offshore"), không cộng vào diện tích đất. Đa giác Đà Nẵng của OSM không có Hoàng Sa:
  nhãn chủ quyền trên bản đồ không phụ thuộc dữ liệu này.
- Cây che phủ: lớp 10 (cây) và 95 (rừng ngập mặn) của WorldCover, ô ~300 m có từ 50 % cây, bỏ cụm và lỗ dưới 1,8 km².
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import requests
import shapely
from pyproj import Geod
from rasterio.features import rasterize, shapes, sieve
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.admin2025 import NEW_TO_OLD  # noqa: E402
from vnfire.ingest.admin_osm import RAW as ADMIN_RAW, _key, clean_name, relation_polygon  # noqa: E402

WORLDCOVER = ROOT / "data" / "01_forest_segmentation" / "raw" / "worldcover_10m"
SHP_ZIP = ROOT / "data" / "04_weather_risk_forecasting" / "raw" / "human" / "vietnam-free-shp.zip"
OUT = ROOT / "apps" / "web" / "public" / "layers"
REP = ROOT / "reports" / "map_layers"
NAMES = REP / "osm_protected_names.json"

W, S, E, N = 102, 8, 111, 24  # khung đọc WorldCover (độ)
PX = 1500  # số điểm mỗi độ khi đọc (~74 m): đúng mức tổng quan 1/8 của WorldCover
BLOCK = 4  # gộp 4×4 điểm thành ô ~300 m cho lớp cây che phủ
TREE = (10, 95)
MIN_CLUSTER_KM2 = 1.8
MIN_ISLAND_KM2 = 0.1
LAND_KM2 = (326_000, 334_000)  # số công bố ~331 nghìn km²

FOREST_LABEL = "vùng có cây che phủ theo vệ tinh (ESA WorldCover 10 m)"
FOREST_NOTE = "Có thể gồm rừng trồng, cao su, cây ăn quả; không phải ranh giới rừng do nhà nước quy hoạch."
CREDIT_OSM = "© OpenStreetMap contributors (ODbL)"
CREDIT_ESA = "© ESA WorldCover 10 m v200 2021 (CC BY 4.0)"

# Đảo phải còn sau khi cắt biển: (tỉnh, vĩ độ, kinh độ, diện tích đất tối thiểu km²). Ngưỡng ≈ một nửa diện tích công bố.
ISLANDS = {
    "Phú Quốc": ("An Giang", 10.23, 103.96, 400), "Thổ Chu": ("An Giang", 9.30, 103.48, 5),
    "Côn Đảo": ("Hồ Chí Minh", 8.70, 106.61, 30), "Phú Quý": ("Lâm Đồng", 10.52, 108.94, 8),
    "Lý Sơn": ("Quảng Ngãi", 15.38, 109.11, 5), "Cù Lao Chàm": ("Đà Nẵng", 15.95, 108.51, 6),
    "Cồn Cỏ": ("Quảng Trị", 17.16, 107.34, 1), "Cát Bà": ("Hải Phòng", 20.80, 107.00, 100),
    "Bạch Long Vĩ": ("Hải Phòng", 20.13, 107.73, 1), "Cô Tô": ("Quảng Ninh", 20.98, 107.76, 8),
}

GEOD = Geod(ellps="WGS84")
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:5.1f}s] {msg}", flush=True)


def km2(g) -> float:
    return abs(GEOD.geometry_area_perimeter(g)[0]) / 1e6 if not g.is_empty else 0.0


def polys(g) -> list[Polygon]:
    """Mọi đa giác con (bỏ đường và điểm sinh ra khi cắt)."""
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for x in getattr(g, "geoms", []) for p in polys(x)]


def multi(g) -> MultiPolygon:
    return MultiPolygon(polys(g))


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFD", name.replace("Đ", "D").replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def rounded(g, nd: int) -> dict:
    """GeoJSON với toạ độ làm tròn; vòng suy biến sau khi làm tròn thì giữ thêm 1 chữ số thay vì làm mất đảo."""
    out = []
    for p in polys(g):
        rings = []
        for i, r in enumerate([p.exterior, *p.interiors]):
            for d in (nd, nd + 1, nd + 2):
                pts = [(round(x, d), round(y, d)) for x, y in r.coords]
                pts = [q for k, q in enumerate(pts) if k == 0 or q != pts[k - 1]]
                if len(pts) >= 4 and Polygon(pts).area > 0:
                    rings.append(pts)
                    break
            else:
                if i == 0:
                    break  # đa giác nhỏ hơn ~0,1 m: không vẽ được
        if rings:
            out.append(rings)
    return {"type": "MultiPolygon", "coordinates": out}


def dump(path: Path, obj: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    path.write_bytes(raw)
    return {"bytes": len(raw), "gzip": len(gzip.compress(raw, 6))}


# ─────────────────────────────────────────── nguồn ───────────────────────────────────────────
def load_admin() -> gpd.GeoDataFrame:
    rels = json.loads(ADMIN_RAW.read_text(encoding="utf-8"))["elements"]
    canon = {_key(n): n for n in NEW_TO_OLD}
    rows = []
    for r in rels:
        full = unicodedata.normalize("NFC", r["tags"]["name"].strip())
        name = canon.get(_key(clean_name(full)))
        assert name, f"tên tỉnh lạ trong OSM: {full}"
        rows.append({"id": r["tags"]["ISO3166-2"], "name": name, "slug": slugify(name), "osm_relation": int(r["id"]), "geometry": relation_polygon(r)})
    g = gpd.GeoDataFrame(rows, crs=4326).sort_values("name", key=lambda s: s.map(_key)).reset_index(drop=True)
    assert set(g["name"]) == set(NEW_TO_OLD) and len(g) == 34 and g["slug"].is_unique
    return g


def load_worldcover() -> np.ndarray:
    a = np.zeros(((N - S) * PX, (E - W) * PX), np.uint8)
    files = sorted(WORLDCOVER.glob("*.tif"))
    assert len(files) == 17, f"cần 17 mảnh WorldCover, thấy {len(files)}"
    for f in files:
        with rasterio.open(f) as r:
            b, n = r.bounds, 3 * PX
            t = r.read(1, out_shape=(n, n))
        y0, x0 = round((N - b.top) * PX), round((b.left - W) * PX)
        ys, xs = max(0, y0), max(0, x0)
        ye, xe = min(a.shape[0], y0 + n), min(a.shape[1], x0 + n)
        a[ys:ye, xs:xe] = t[ys - y0:ye - y0, xs - x0:xe - x0]
    return a


def sea_mask(wc: np.ndarray) -> np.ndarray:
    """Biển: nước (hoặc ngoài vùng phủ) nối liền biển khơi. Phép mở bỏ luồng hẹp hơn ~1,3 km để không ăn sâu vào sông."""
    water = ((wc == 80) | (wc == 0)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    core = cv2.erode(water, k, borderType=cv2.BORDER_REPLICATE)
    small = core[2::4, 2::4]
    _, lab = cv2.connectedComponents(small, connectivity=4)
    # hai điểm giữa biển: Biển Đông và Vịnh Thái Lan
    ids = {int(lab[int((N - la) * PX / 4), int((lo - W) * PX / 4)]) for la, lo in ((12.0, 110.5), (8.5, 103.0), (19.0, 107.0))}
    assert 0 not in ids, "điểm mốc biển không nằm trên biển"
    big = cv2.resize(np.isin(lab, list(ids)).astype(np.uint8), (core.shape[1], core.shape[0]), interpolation=cv2.INTER_NEAREST)
    return (cv2.dilate(cv2.dilate(big, np.ones((5, 5), np.uint8)) & core, k) & water).astype(bool)


# ─────────────────────────────────────────── tỉnh ───────────────────────────────────────────
def osm_islands() -> gpd.GeoDataFrame:
    g = gpd.read_file(f"zip://{SHP_ZIP}!gis_osm_places_a_free_1.shp")
    return g[g["fclass"] == "island"].reset_index(drop=True)


def cut_sea(admin: gpd.GeoDataFrame, sea: np.ndarray, tr) -> tuple[gpd.GeoDataFrame, list[dict], dict]:
    """Trả về (đất liền + đảo của từng tỉnh, các mảnh ngoài khơi giữ nguyên, thống kê)."""
    cover = shapely.box(W, S, E, N)
    # bỏ mảnh đất lẻ dưới ngưỡng ngay trên raster cho nhanh (đảo có tên được cộng lại ở dưới)
    min_px = math.ceil(MIN_ISLAND_KM2 / (111.32 / PX) ** 2)
    m = sieve(sea.astype(np.uint8), min_px, connectivity=4)
    land_ish = [shape(g) for g, v in shapes(m, mask=m == 0, transform=tr, connectivity=4) if v == 0]
    log(f"  {len(land_ish)} mảnh đất trong khung (kể cả nước láng giềng)")
    isl = osm_islands()
    tree = shapely.STRtree(land_ish)
    isl_geoms = list(isl.geometry)
    isl_tree = shapely.STRtree(isl_geoms)
    land, offshore, kept_named = [], [], 0
    for r in admin.itertuples():
        parts = []
        for part in polys(r.geometry):
            if part.centroid.x > 111:  # ngoài tầm WorldCover: quần đảo Trường Sa
                offshore.append({"province": r.name, "slug": r.slug, "geometry": part, "km2": km2(part)})
                continue
            assert cover.contains(part.centroid)
            near = [land_ish[i] for i in tree.query(part, predicate="intersects")]
            parts.append(part.intersection(unary_union(near)))
        have = unary_union(parts)
        extra = []
        for i in isl_tree.query(r.geometry, predicate="contains"):
            if not have.intersects(isl_geoms[i]):
                extra.append(isl_geoms[i].buffer(0))
        kept_named += len(extra)
        land.append(unary_union([have, *extra]))
    out = admin.copy()
    out["geometry"] = [multi(x) for x in land]
    return out, offshore, {"osm_named_islands_added": kept_named, "min_island_km2": MIN_ISLAND_KM2}


def island_check(prov: gpd.GeoDataFrame) -> list[dict]:
    rows = []
    for name, (pr, la, lo, amin) in ISLANDS.items():
        g = prov.loc[prov["name"] == pr, "geometry"].iloc[0]
        near = min(polys(g), key=lambda p: p.distance(Point(lo, la)))
        a = km2(near)
        rows.append({"island": name, "province": pr, "km2": round(a, 2), "distance_deg": round(near.distance(Point(lo, la)), 4)})
        # đảo phải là mảnh rời, đúng chỗ, và không nhỏ đi quá nửa
        assert near.distance(Point(lo, la)) < 0.04 and amin <= a <= 4 * amin, f"mất đảo {name}: {rows[-1]}"
    return rows


# ─────────────────────────────────────── cây che phủ ───────────────────────────────────────
def forest_layers(wc: np.ndarray, land: gpd.GeoDataFrame, simp: gpd.GeoDataFrame, tr) -> list[dict]:
    ids = rasterize(((g, i + 1) for i, g in enumerate(land.geometry)), out_shape=wc.shape, transform=tr, fill=0, dtype="uint8")
    tree = np.isin(wc, TREE)
    # diện tích điểm ảnh thay đổi theo vĩ độ
    lat = N - (np.arange(wc.shape[0]) + 0.5) / PX
    px_km2 = np.array([km2(shapely.box(105, y - 0.5 / PX, 105 + 1 / PX, y + 0.5 / PX)) for y in lat[:: PX // 10]])
    px_km2 = np.interp(-lat, -lat[:: PX // 10], px_km2)
    tree_km2 = np.zeros(35)
    all_km2 = np.zeros(35)
    for y in range(0, wc.shape[0], 500):
        rows, w = ids[y:y + 500], np.repeat(px_km2[y:y + 500], wc.shape[1])
        all_km2 += np.bincount(rows.ravel(), w, 35)
        tree_km2 += np.bincount(rows.ravel(), w * tree[y:y + 500].ravel(), 35)
    log("  đã đo diện tích cây theo tỉnh")
    h, w = wc.shape[0] // BLOCK, wc.shape[1] // BLOCK
    frac = cv2.resize(tree.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    coarse = (frac >= 0.5).astype(np.uint8)
    cell = (111.32 * BLOCK / PX) ** 2 * math.cos(math.radians(16))
    coarse = sieve(coarse, math.ceil(MIN_CLUSTER_KM2 / cell), connectivity=4)
    ctr = from_origin(W, N, BLOCK / PX, BLOCK / PX)
    index = []
    for i, r in enumerate(simp.itertuples()):
        x0, y0, x1, y1 = r.geometry.bounds
        c0, c1 = max(0, int((x0 - W) * PX / BLOCK) - 2), min(w, int((min(x1, E) - W) * PX / BLOCK) + 3)
        r0, r1 = max(0, int((N - y1) * PX / BLOCK) - 2), min(h, int((N - max(y0, S)) * PX / BLOCK) + 3)
        win = coarse[r0:r1, c0:c1]
        t = from_origin(W + c0 * BLOCK / PX, N - r0 * BLOCK / PX, BLOCK / PX, BLOCK / PX)
        blobs = [shape(g) for g, v in shapes(win, mask=win == 1, transform=t, connectivity=4)]
        blobs = [b.simplify(0.0035).buffer(0) for b in blobs]
        g = unary_union(blobs).intersection(r.geometry) if blobs else Polygon()
        # bỏ mẩu vụn sinh ra khi cắt theo ranh giới tỉnh (đảo nhỏ có cây vẫn giữ nếu ≥ 0,3 km²)
        g = MultiPolygon([p for p in polys(g) if km2(p) >= 0.3])
        props = {"slug": r.slug, "name": r.name, "tree_km2": round(float(tree_km2[i + 1]), 1),
                 "land_km2": r.area_km2, "tree_share": round(float(tree_km2[i + 1] / all_km2[i + 1]), 4), "drawn_km2": round(km2(g), 1)}
        fc = {"type": "FeatureCollection", "label": FOREST_LABEL, "note": FOREST_NOTE, "source": CREDIT_ESA,
              "features": [{"type": "Feature", "properties": props, "geometry": rounded(g, 3)}]}
        size = dump(OUT / "forest" / f"{r.slug}.geojson", fc)
        index.append({**props, "file": f"forest/{r.slug}.geojson", **size})
    dump(OUT / "forest" / "index.json", {
        "label": FOREST_LABEL, "note": FOREST_NOTE, "source": CREDIT_ESA, "classes": {"10": "cây", "95": "rừng ngập mặn"},
        "detail_m": 300, "min_cluster_km2": MIN_CLUSTER_KM2, "provinces": index,
    })
    return index


# ─────────────────────────────────────── khu bảo tồn ───────────────────────────────────────
def fetch_names(ids: list[int]) -> dict:
    """Hỏi Overpass thẻ của các mã công khai. Shapefile không ghi mã là way hay relation nên hỏi cả hai, chọn theo vị trí sau."""
    q = f"[out:json][timeout:120];(way(id:{','.join(map(str, ids))});rel(id:{','.join(map(str, ids))}););out tags center;"
    err = None
    for attempt in range(4):
        for url in ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter"):
            try:
                r = requests.post(url, data={"data": q}, timeout=150, headers={"User-Agent": "osm-name-lookup/1.0"})
                if r.status_code == 200:
                    js = r.json()
                    keep = ("name:vi", "name", "official_name", "name:en", "alt_name", "protect_class", "protection_title", "boundary", "leisure", "wikidata")
                    return {"fetched_at": time.strftime("%Y-%m-%d"), "osm_base": js.get("osm3s", {}).get("timestamp_osm_base"), "license": CREDIT_OSM,
                            "elements": [{"type": e["type"], "id": e["id"], "center": e.get("center"),
                                          "tags": {k: v for k, v in e.get("tags", {}).items() if k in keep}} for e in js["elements"]]}
                err = f"HTTP {r.status_code}"
            except (requests.RequestException, ValueError) as exc:
                err = type(exc).__name__
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Overpass không trả lời: {err}")


def protected_layer(admin: gpd.GeoDataFrame, prov: gpd.GeoDataFrame, refresh: bool) -> dict:
    g = gpd.read_file(f"zip://{SHP_ZIP}!gis_osm_protected_areas_a_free_1.shp")
    n_raw = len(g)
    g["osm_id"] = g["osm_id"].astype(np.int64)
    # cùng một mã thường có ở cả hai lớp: giữ loại "vườn quốc gia"
    g = g.sort_values("fclass", key=lambda s: s != "national_park").drop_duplicates("osm_id")
    g["km2"] = [km2(x) for x in g.geometry]
    vn = unary_union(list(admin.geometry))
    inside = np.array([x.representative_point().within(vn) and km2(x.intersection(vn)) >= 0.5 * a for x, a in zip(g.geometry, g["km2"])])
    abroad, small = g[~inside], g[inside & (g["km2"] < 1)]
    g = g[inside & (g["km2"] >= 1)].copy()
    log(f"  {n_raw} dòng -> {len(g)} khu (loại {len(abroad)} ở ngoài Việt Nam, {len(small)} khu dưới 1 km²)")
    ids = sorted(int(i) for i in g["osm_id"])
    if refresh or not NAMES.is_file():
        REP.mkdir(parents=True, exist_ok=True)
        NAMES.write_text(json.dumps(fetch_names(ids), ensure_ascii=False, indent=1), encoding="utf-8")
        log("  đã hỏi tên ở Overpass")
    meta = json.loads(NAMES.read_text(encoding="utf-8"))
    by_id: dict[int, list] = {}
    for e in meta["elements"]:
        by_id.setdefault(int(e["id"]), []).append(e)
    rows = []
    for r in g.sort_values("km2", ascending=False).itertuples():
        c = r.geometry.centroid
        # way và relation có thể trùng số: chỉ nhận đối tượng có tâm gần đa giác
        cand = [e for e in by_id.get(r.osm_id, []) if e.get("center") and math.hypot(e["center"]["lon"] - c.x, e["center"]["lat"] - c.y) < 0.35]
        name, src, kind = None, "", ""
        flags = []
        if cand:
            e = min(cand, key=lambda e: math.hypot(e["center"]["lon"] - c.x, e["center"]["lat"] - c.y))
            kind = e["type"]
            for k in ("name:vi", "name", "official_name", "name:en"):
                if e["tags"].get(k, "").strip():
                    name, src = unicodedata.normalize("NFC", e["tags"][k].strip()), k
                    break
        cat = "Vườn quốc gia" if r.fclass == "national_park" else "Khu bảo tồn"
        if name is None:
            name, src = f"Chưa rõ tên (OSM {r.osm_id})", "không có"
            flags.append("chưa có tên trên OSM" if cand else "Overpass không trả về mã này")
        else:
            low = name.lower()
            if src == "name:en":
                flags.append("chỉ có tên tiếng Anh")
            if cat == "Vườn quốc gia" and "bảo tồn" in low or cat == "Khu bảo tồn" and ("vườn quốc gia" in low or "national park" in low):
                flags.append("loại trong shapefile khác với tên")
        inter = sorted(((km2(p.geometry.intersection(r.geometry)), p.name) for p in admin.itertuples() if p.geometry.intersects(r.geometry)), reverse=True)
        provs = [n for a, n in inter if a >= 0.02 * r.km2]
        rows.append({"osm_id": int(r.osm_id), "osm_type": kind, "category": cat, "name": name, "name_source": src, "km2": round(r.km2, 1),
                     "provinces": provs, "flags": flags, "geometry": r.geometry})
    # trùng tên hoặc chồng lấn: báo rõ để soát tay, không tự gộp
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if slugify(a["name"]) == slugify(b["name"]):
                a["flags"].append(f"trùng tên với OSM {b['osm_id']}")
                b["flags"].append(f"trùng tên với OSM {a['osm_id']}")
            elif a["geometry"].intersects(b["geometry"]):
                o = km2(a["geometry"].intersection(b["geometry"]))
                if o >= 0.2 * min(a["km2"], b["km2"]):
                    a["flags"].append(f"chồng lấn {o:.0f} km² với OSM {b['osm_id']}")
                    b["flags"].append(f"chồng lấn {o:.0f} km² với OSM {a['osm_id']}")
    feats = [{"type": "Feature", "properties": {**{k: v for k, v in r.items() if k not in ("geometry", "flags")}, "review": "; ".join(r["flags"])},
              "geometry": rounded(r["geometry"].simplify(0.002).buffer(0), 4)} for r in rows]
    size = dump(OUT / "protected_areas.geojson", {"type": "FeatureCollection", "source": CREDIT_OSM, "names_as_of": meta["osm_base"], "features": feats})
    with (REP / "protected_areas_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["osm_id", "osm_type", "loai", "ten", "dien_tich_km2", "tinh_giao_nhau", "nguon_ten", "can_soat", "ly_do", "lien_ket_osm"])
        for r in rows:
            w.writerow([r["osm_id"], r["osm_type"], r["category"], r["name"], str(r["km2"]).replace(".", ","), "; ".join(r["provinces"]), r["name_source"],
                        "có" if r["flags"] else "không", "; ".join(r["flags"]), f"https://www.openstreetmap.org/{r['osm_type'] or 'way'}/{r['osm_id']}"])
    return {"n": len(rows), "national_park": sum(r["category"] == "Vườn quốc gia" for r in rows), "reserve": sum(r["category"] == "Khu bảo tồn" for r in rows),
            "named": sum(r["name_source"] != "không có" for r in rows), "abroad_removed": [[int(i), round(a)] for i, a in zip(abroad["osm_id"], abroad["km2"])],
            "small_removed": [[int(i), round(a, 3)] for i, a in zip(small["osm_id"], small["km2"])],
            "flagged": [{"osm_id": r["osm_id"], "name": r["name"], "flags": r["flags"]} for r in rows if r["flags"]], **size}


# ─────────────────────────────────────────── kiểm ───────────────────────────────────────────
def check() -> dict:
    def load(p: Path) -> dict:
        def bad(x):
            raise AssertionError(f"{p.name} có {x}")
        return json.loads(p.read_text(encoding="utf-8"), parse_constant=bad)

    def geom(f: dict):
        g = shape(f["geometry"])
        assert not g.is_empty and all(map(math.isfinite, g.bounds)), f["properties"]
        return g

    pv = load(OUT / "provinces_34.geojson")
    prov = [f for f in pv["features"] if f["properties"]["kind"] == "province"]
    assert len(prov) == 34 and {f["properties"]["name"] for f in prov} == set(NEW_TO_OLD)
    df = gpd.GeoDataFrame([{**f["properties"], "geometry": geom(f)} for f in prov], crs=4326)
    isl = island_check(df)
    off = [f for f in pv["features"] if f["properties"]["kind"] == "offshore"]
    assert len(off) == 1 and off[0]["properties"]["slug"] == "khanh-hoa" and len(off[0]["geometry"]["coordinates"]) == 7, "mất mảnh Trường Sa"
    total = float(df["area_km2"].sum())
    drawn = sum(km2(g) for g in df.geometry)
    assert LAND_KM2[0] <= total <= LAND_KM2[1] and abs(drawn / total - 1) < 0.01, (total, drawn)
    for lat, lon, name in ((21.03, 105.85, "Hà Nội"), (21.33, 103.91, "Sơn La"), (12.25, 109.19, "Khánh Hòa"), (10.03, 105.78, "Cần Thơ"),
                           (15.12, 108.80, "Quảng Ngãi"), (14.35, 108.0, "Quảng Ngãi"), (16.07, 108.21, "Đà Nẵng"), (10.23, 103.96, "An Giang")):
        hit = [r.name for r in df.itertuples(index=False) if r.geometry.contains(Point(lon, lat))]
        assert hit == [name], (lat, lon, hit)
    idx = load(OUT / "forest" / "index.json")
    assert {p["slug"] for p in idx["provinces"]} == set(df["slug"]) and len(list((OUT / "forest").glob("*.geojson"))) == 34
    assert idx["label"] == FOREST_LABEL
    for p in idx["provinces"]:
        f = load(OUT / p["file"])
        g = geom(f["features"][0])
        host = df.loc[df["slug"] == p["slug"], "geometry"].iloc[0]
        assert f["label"] == FOREST_LABEL and g.buffer(0).difference(host.buffer(0.004)).area < 1e-6, p["slug"]
    pa = load(OUT / "protected_areas.geojson")
    names = [f["properties"]["name"] for f in pa["features"]]
    ids = [f["properties"]["osm_id"] for f in pa["features"]]
    for f in pa["features"]:
        geom(f)
    assert len(ids) == len(set(ids)) and not any("tao đàn" in n.lower() or "demo" in n.lower() for n in names)
    assert all(n.strip() for n in names) and all(f["properties"]["km2"] >= 1 and f["properties"]["provinces"] for f in pa["features"])
    files = [p for p in OUT.rglob("*") if p.is_file()]
    return {"land_km2": round(total), "drawn_km2": round(drawn), "islands": isl, "files": len(files),
            "bytes": sum(p.stat().st_size for p in files), "gzip": sum(len(gzip.compress(p.read_bytes(), 6)) for p in files)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--names", action="store_true", help="hỏi lại tên khu bảo tồn ở Overpass")
    ap.add_argument("--check", action="store_true", help="chỉ kiểm các file đã có")
    a = ap.parse_args()
    if a.check:
        print(json.dumps(check(), ensure_ascii=False, indent=1))
        return
    REP.mkdir(parents=True, exist_ok=True)
    admin = load_admin()
    osm_km2 = sum(km2(g) for g in admin.geometry)
    log(f"34 tỉnh từ OSM, {osm_km2:,.0f} km² gồm cả biển")
    tr = from_origin(W, N, 1 / PX, 1 / PX)
    wc = load_worldcover()
    sea = sea_mask(wc)
    log("đã tách biển")
    land, offshore, stats = cut_sea(admin, sea, tr)
    land["area_km2"] = [round(km2(g), 1) for g in land.geometry]
    log(f"đất sau cắt biển {land['area_km2'].sum():,.0f} km², thêm {stats['osm_named_islands_added']} đảo có tên từ OSM")
    simp = land.copy()
    simp["geometry"] = [multi(shapely.make_valid(g)) for g in shapely.coverage_simplify(np.array(land.geometry), 0.004, simplify_boundary=True)]
    before = island_check(simp)
    feats = []
    for r in simp.itertuples():
        main_part = max(polys(r.geometry), key=lambda p: p.area)
        c = main_part.centroid if main_part.contains(main_part.centroid) else main_part.representative_point()
        geo = rounded(r.geometry, 4)
        feats.append({"type": "Feature", "properties": {
            "kind": "province", "id": r.id, "slug": r.slug, "name": r.name, "osm_relation": r.osm_relation, "area_km2": r.area_km2,
            "bbox": [round(v, 4) for v in r.geometry.bounds], "centroid": [round(c.x, 4), round(c.y, 4)], "parts": len(geo["coordinates"])}, "geometry": geo})
    ts = MultiPolygon([o["geometry"] for o in offshore])
    feats.append({"type": "Feature", "properties": {
        "kind": "offshore", "slug": "khanh-hoa", "name": "Quần đảo Trường Sa (tỉnh Khánh Hòa)", "bbox": [round(v, 4) for v in ts.bounds],
        "note": "Bảy vùng biển quanh đảo có trong dữ liệu OSM, không phải toàn bộ quần đảo; không cộng vào diện tích đất."},
        "geometry": rounded(ts.simplify(0.005), 4)})
    size = dump(OUT / "provinces_34.geojson", {"type": "FeatureCollection", "source": CREDIT_OSM, "land_mask": CREDIT_ESA, "features": feats})
    log(f"provinces_34.geojson {size['bytes'] / 1e3:.0f} KB, gzip {size['gzip'] / 1e3:.0f} KB")
    pa = protected_layer(admin, simp, a.names)
    log(f"khu bảo tồn: {pa['national_park']} vườn quốc gia + {pa['reserve']} khu bảo tồn, {pa['named']}/{pa['n']} có tên")
    idx = forest_layers(wc, land, simp, tr)
    log("đã dựng 34 lớp cây che phủ")
    res = check()
    out = {"built_at": time.strftime("%Y-%m-%d"), "provinces": {**size, **stats, "osm_km2_with_sea": round(osm_km2), "offshore_parts": len(offshore),
                                                                "offshore_km2": round(sum(o["km2"] for o in offshore)), "islands_after_simplify": before},
           "protected": pa, "forest": {"tree_km2": round(sum(p["tree_km2"] for p in idx)), "drawn_km2": round(sum(p["drawn_km2"] for p in idx)),
                                       "bytes": sum(p["bytes"] for p in idx), "gzip": sum(p["gzip"] for p in idx),
                                       "largest": sorted(({"slug": p["slug"], "gzip": p["gzip"]} for p in idx), key=lambda p: -p["gzip"])[:3]}, "check": res}
    (REP / "build_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
