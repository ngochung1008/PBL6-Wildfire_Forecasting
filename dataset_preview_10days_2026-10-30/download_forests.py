"""Prepare named protected forest areas, retaining source boundaries and provenance."""

import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".deps"))

import numpy as np
import rasterio
from download_data import PROCESSED, RAW, assemble, download, dump, get, log
from pyproj import Geod
from rasterio.mask import mask
from shapely import make_valid
from shapely.geometry import MultiPolygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

SOURCE_PAGE = "https://data.vietnam.opendevelopmentmekong.net/vi/dataset/national-protected-areas-in-vietnam"
METADATA_URL = "https://data.opendevelopmentmekong.net/api/3/action/package_show?id=national-protected-areas-in-vietnam"
PROVINCES_URL = "https://tinhthanhpho.com/data/provinces.geojson"
GEOD = Geod(ellps="WGS84")


def polygonal(geometry):
    geometry = make_valid(geometry)
    if geometry.geom_type == "Polygon":
        return geometry
    if geometry.geom_type == "MultiPolygon":
        return unary_union(list(geometry.geoms))
    return unary_union([part for part in geometry.geoms if part.geom_type in ("Polygon", "MultiPolygon")])


def area_km2(geometry):
    parts = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
    return sum(abs(GEOD.geometry_area_perimeter(orient(part))[0]) for part in parts) / 1_000_000


def prepare_forests():
    folder = RAW / "named_forests"
    folder.mkdir(exist_ok=True)
    metadata_path = folder / "source_metadata.json"
    if not metadata_path.exists():
        dump(metadata_path, get(METADATA_URL).json()["result"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    resource = next(item for item in metadata["resources"] if item["id"] == "fba79c72-9cfa-4759-95c6-c7202ff74d2c")
    source_path = folder / "protected_areas_vietnamese.geojson"
    download(resource["url"], source_path)
    province_path = folder / "provinces_2026.geojson"
    download(PROVINCES_URL, province_path)
    download("https://tinhthanhpho.com/en/api-docs", folder / "provinces_documentation.html")
    province_source = {"url": PROVINCES_URL, "publisher": "tinhthanhpho.com / HVN Group",
                       "documentation": "https://tinhthanhpho.com/en/api-docs", "license": "CC BY 4.0",
                       "structure_effective_from": "2025-07-01", "documented_version": "2026.10.8",
                       "downloaded_at": datetime.now(UTC).isoformat()}
    if not (folder / "provinces_source.json").exists():
        dump(folder / "provinces_source.json", province_source)
    provinces = [(f["properties"]["name"], polygonal(shape(f["geometry"])))
                 for f in json.loads(province_path.read_text(encoding="utf-8"))["features"]]
    source = json.loads(source_path.read_text(encoding="utf-8-sig"))
    groups = defaultdict(list)
    for index, feature in enumerate(source["features"]):
        name = " ".join(str(feature["properties"].get("Ten") or "").split())
        if name and name.casefold() not in ("không biết", "không tên"):
            groups[name.casefold()].append((index, feature))
    features, excluded = [], []
    with rasterio.open(PROCESSED / "worldcover_preview.tif") as raster:
        for records in groups.values():
            original = records[0][1]["properties"]
            if all(f["properties"].get("Vitri") == "Nằm ngoài biển" for _, f in records):
                excluded.append({"name": original["Ten"], "reason": "Source classifies this area as offshore/marine"})
                continue
            geometry = polygonal(unary_union([polygonal(shape(f["geometry"])) for _, f in records]))
            if geometry.is_empty:
                continue
            try:
                sampled, _ = mask(raster, [mapping(geometry)], crop=True, filled=False)
                values = sampled[0].compressed()
                values = values[values != 0]
            except ValueError:
                values = np.array([])
            trees = int(np.isin(values, [10, 95]).sum())
            fraction = trees / len(values) if len(values) else 0
            if fraction < .05:
                excluded.append({"name": original["Ten"], "reason": "Below 5% tree/mangrove preview samples or no coverage"})
                continue
            locations = []
            for province_name, province in provinces:
                if not geometry.intersects(province):
                    continue
                overlap = geometry.intersection(province)
                if overlap.area > geometry.area * .01:
                    locations.append(province_name)
            display_geometry = polygonal(geometry.simplify(.0003, preserve_topology=True))
            point = display_geometry.representative_point()
            kinds = list(dict.fromkeys(f["properties"]["Kieu_BT"] for _, f in records))
            kind = "Vườn quốc gia" if "Vườn quốc gia" in kinds else kinds[0]
            properties = {"id": f"odv-{records[0][0] + 1:03}", "name": original["Ten"], "designation": kind,
                          "source_designations": kinds, "provinces": sorted(locations),
                          "area_km2": round(area_km2(geometry), 2), "tree_preview_percent": round(fraction * 100, 1),
                          "preview_samples": len(values), "label_point": [round(point.y, 6), round(point.x, 6)],
                          "manager": original.get("Quan_Ly", "Không có thông tin"),
                          "source_statuses": list(dict.fromkeys(f["properties"]["Trang_Thai"] for _, f in records)),
                          "source_record_indices": [index for index, _ in records]}
            # Display geometry only; original coordinates remain unchanged in raw/.
            features.append({"type": "Feature", "properties": properties, "geometry": mapping(display_geometry)})
    features.sort(key=lambda feature: (feature["properties"]["designation"] != "Vườn quốc gia", feature["properties"]["name"]))
    output = {"status": "ready", "type": "FeatureCollection", "features": features,
              "source": {"publisher": "Open Development Vietnam", "url": SOURCE_PAGE, "reference_date": "2016-07-28",
                         "license": metadata.get("license_id"), "source_records": len(source["features"]),
                         "restrictions": "Source metadata restricts commercial and administrative-boundary uses."},
              "province_source": json.loads((folder / "provinces_source.json").read_text(encoding="utf-8")), "excluded": excluded,
              "method": "Dissolve exact source names; exclude offshore areas; retain areas with >=5% valid WorldCover preview samples in classes 10/95. Province names from spatial overlap >1% of polygon area.",
              "coverage_note": "Named protected areas with tree cover, not a complete inventory of Vietnam's forests. Protected boundaries are not tree-cover outlines."}
    dump(PROCESSED / "forests.json", output)
    log(f"Named forest areas: {len(features)}; excluded non-tree/uncovered areas: {len(excluded)}")


if __name__ == "__main__":
    prepare_forests()
    assemble()
