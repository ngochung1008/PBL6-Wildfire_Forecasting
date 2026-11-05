"""Check real-data coverage, geometry, weather fields and secret exclusion."""

import csv
import json
import math
from pathlib import Path

from shapely.geometry import Point, shape

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / "processed" / f"{name}.json").read_text(encoding="utf-8"))


def main():
    gfs, firms, worldcover = read("gfs"), read("firms"), read("worldcover")
    assert gfs["status"] == "ready" and len(gfs["days"]) == 10
    assert gfs["files"] == 90 and len(list((ROOT / "raw/gfs").rglob("*.grib2"))) == 90
    assert len(gfs["grid"]) > 300
    for day in gfs["days"]:
        assert day["forecast_leads"] == list(range(9, 34, 3))
        for name in ("temp", "temp_max", "rh", "wind", "rain"):
            values = day[name]
            assert len(values) == len(gfs["grid"]) and all(math.isfinite(value) for value in values)
        assert all(-80 < value < 70 for value in day["temp"])
        assert all(0 <= value <= 105 for value in day["rh"])
        assert min(day["wind"]) >= 0 and min(day["rain"]) >= 0
    assert firms["status"] == "ready"
    for sensor in ("snpp", "noaa20"):
        data = firms["sensors"][sensor]
        assert data["status"] == "ready" and len(data["days_requested"]) == 10
        assert data["count"] == len(data["points"]) > 0
        for point in data["points"]:
            assert "2026-10-20" <= point["date"] <= "2026-10-29"
            assert 8 < point["lat"] < 24 and 102 < point["lon"] < 110
        with (ROOT / f"raw/firms/{sensor}/vietnam_10days.csv").open(encoding="utf-8", newline="") as source:
            assert len(list(csv.DictReader(source))) == data["count"]
    assert worldcover["native_resolution_m"] == 10 and len(worldcover["tiles"]) == 14
    assert len(list((ROOT / "raw/worldcover").glob("*_Map.tif"))) == 14
    forests = read("forests")
    assert forests["status"] == "ready" and len(forests["features"]) > 100
    original = json.loads((ROOT / "raw/named_forests/protected_areas_vietnamese.geojson").read_text(encoding="utf-8-sig"))
    provinces = json.loads((ROOT / "raw/named_forests/provinces_2026.geojson").read_text(encoding="utf-8"))
    province_names = {f["properties"]["name"] for f in provinces["features"]}
    identities = set()
    for feature in forests["features"]:
        properties, geometry = feature["properties"], shape(feature["geometry"])
        assert geometry.is_valid and not geometry.is_empty and geometry.geom_type in ("Polygon", "MultiPolygon")
        assert properties["id"] not in identities
        identities.add(properties["id"])
        assert properties["area_km2"] > 0 and 5 <= properties["tree_preview_percent"] <= 100
        assert properties["provinces"] and set(properties["provinces"]) <= province_names
        assert all(original["features"][index]["properties"]["Ten"].strip() == properties["name"].strip() for index in properties["source_record_indices"])
        assert geometry.covers(Point(*reversed(properties["label_point"])))
    cuc_phuong = next(f["properties"] for f in forests["features"] if f["properties"]["name"] == "Cúc Phương")
    assert 200 < cuc_phuong["area_km2"] < 240 and "Tỉnh Ninh Bình" in cuc_phuong["provinces"]
    key = (ROOT / ".env").read_text(encoding="utf-8").strip().split("=", 1)[1]
    for filename in ("index.html", "app.js", "app.css", "data.js", "manifest.json", "README.md", ".env.example"):
        text = (ROOT / filename).read_text(encoding="utf-8")
        assert key not in text, f"Credential leaked into {filename}"
    summary = {"status": "passed", "days": 10, "gfs_files": 90, "gfs_cells": len(gfs["grid"]),
               "snpp_points": firms["sensors"]["snpp"]["count"],
               "noaa20_points": firms["sensors"]["noaa20"]["count"], "worldcover_tiles": 14,
               "named_forest_areas": len(forests["features"]), "forest_reference_date": forests["source"]["reference_date"],
               "public_files_contain_credentials": False}
    (ROOT / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
