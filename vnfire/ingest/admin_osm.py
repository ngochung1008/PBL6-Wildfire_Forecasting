"""Tỉnh/thành (34 đơn vị sau 01/07/2025) cho từng ô 0,10° từ ranh giới OpenStreetMap (ODbL, dùng thương mại được).

Thay GADM (giấy phép phi thương mại) cho mọi thứ hiển thị tới người dùng. Ranh giới tải một lần từ Overpass API:

    rel["boundary"="administrative"]["admin_level"="4"]["ISO3166-2"~"^VN-"]; out geom;

và lưu ở ``data/v4/raw/osm_admin/vn_admin4_osm.json``. Ô có tâm nằm ngoài mọi tỉnh (ô ven biển, đảo) lấy tỉnh gần nhất.
Kết quả: ``data/v4/static/cell_province_osm.parquet`` (grid_id, province, iso3166_2, osm_relation, inside).
Ghi nguồn bắt buộc: "© OpenStreetMap contributors, ODbL".

Chạy:  python -X utf8 -m vnfire.ingest.admin_osm [--download]
"""

from __future__ import annotations

import argparse
import json
import time
import unicodedata

import numpy as np
import pandas as pd
import requests
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, polygonize, unary_union
from shapely.strtree import STRtree

from vnfire.config import V4_RAW, V4_STATIC

RAW = V4_RAW / "osm_admin" / "vn_admin4_osm.json"
OUT = V4_STATIC / "cell_province_osm.parquet"
QUERY = '[out:json][timeout:500];rel["boundary"="administrative"]["admin_level"="4"]["ISO3166-2"~"^VN-"];out geom;'
SERVERS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter")
PREFIXES = ("Thành phố ", "Tỉnh ")


def download(retries: int = 6) -> None:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        for url in SERVERS:
            try:
                r = requests.post(url, data={"data": QUERY}, timeout=600, headers={"User-Agent": "vnfire-research/1.0"})
                if r.status_code == 200 and r.text.rstrip().endswith("}"):
                    RAW.write_bytes(r.content)
                    print(f"[admin_osm] saved {len(r.content) / 1e6:.1f} MB from {url}", flush=True)
                    return
            except requests.RequestException:
                pass
        time.sleep(60 * (i + 1))  # public Overpass servers are often at capacity
    raise RuntimeError("Overpass API unavailable")


def clean_name(name: str) -> str:
    name = unicodedata.normalize("NFC", name.strip())
    for p in PREFIXES:
        if name.startswith(p):
            name = name[len(p):]
    return name


def _key(s: str) -> str:
    """Accent-insensitive key ("Thanh Hoá" == "Thanh Hóa")."""
    s = unicodedata.normalize("NFD", s.replace("Đ", "D").replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower().replace(" ", "")


def relation_polygon(rel: dict):
    lines = {"outer": [], "inner": []}
    for m in rel.get("members", []):
        if m.get("type") == "way" and m.get("geometry") and m.get("role") in ("outer", "inner", ""):
            coords = [(p["lon"], p["lat"]) for p in m["geometry"] if p]
            if len(coords) >= 2:
                lines["inner" if m.get("role") == "inner" else "outer"].append(LineString(coords))
    outer = unary_union(list(polygonize(linemerge(lines["outer"]))))
    if lines["inner"]:
        inner = unary_union(list(polygonize(linemerge(lines["inner"]))))
        outer = outer.difference(inner)
    return outer.buffer(0)


def build() -> pd.DataFrame:
    from vnfire.admin2025 import NEW_TO_OLD
    from vnfire.grid import load_grid

    rels = json.loads(RAW.read_text(encoding="utf-8"))["elements"]
    canon = {_key(n): n for n in NEW_TO_OLD}  # same spelling as the rest of the system
    names, isos, ids, polys = [], [], [], []
    for r in rels:
        n = clean_name(r["tags"].get("name", ""))
        names.append(canon.get(_key(n), n))
        isos.append(r["tags"].get("ISO3166-2", ""))
        ids.append(int(r["id"]))
        polys.append(relation_polygon(r))
    bad = [n for n, p in zip(names, polys) if p.is_empty or p.area < 0.01]
    if bad:
        raise RuntimeError(f"empty/degenerate OSM polygons: {bad}")
    g = load_grid()
    tree = STRtree(polys)
    prov, iso, rid, inside = [], [], [], []
    for lat, lon in zip(g["lat_center"], g["lon_center"]):
        pt = Point(lon, lat)
        hit = [i for i in tree.query(pt) if polys[i].contains(pt)]
        if hit:
            i = int(hit[0])
            inside.append(True)
        else:
            i = int(tree.nearest(pt))
            inside.append(False)
        prov.append(names[i])
        iso.append(isos[i])
        rid.append(ids[i])
    out = pd.DataFrame({"grid_id": g["grid_id"], "province": prov, "iso3166_2": iso, "osm_relation": rid, "inside": inside})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"[admin_osm] {len(rels)} units, {len(out)} cells ({int((~out['inside']).sum())} coastal cells -> nearest unit) -> {OUT}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="tải lại ranh giới từ Overpass API")
    a = ap.parse_args()
    if a.download or not RAW.is_file():
        download()
    t = build()
    from vnfire.admin2025 import province_table

    old = province_table(source="gadm")
    if old is not None:
        m = t.merge(old, on="grid_id", suffixes=("_osm", "_gadm"))
        agree = (m["province_osm"] == m["province_gadm"]).mean()
        print(f"[admin_osm] agreement with GADM→2025 lookup: {agree:.2%}")
        dis = m[m["province_osm"] != m["province_gadm"]]
        print(dis.groupby(["province_gadm", "province_osm"]).size().sort_values(ascending=False).head(15).to_string())
