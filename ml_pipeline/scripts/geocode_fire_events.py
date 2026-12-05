"""Geocode vụ cháy trong data/events/fire_events_vietnam.json bằng Photon (dữ liệu OpenStreetMap).

Chỉ xử lý vụ chưa có tọa độ. Kết quả là tâm của xã, huyện hoặc tỉnh, không phải điểm phát lửa,
và kết quả chỉ được nhận khi tỉnh trả về khớp với tỉnh của vụ cháy.

    python scripts/geocode_fire_events.py
"""

from __future__ import annotations

import json
import sys
import time
import unicodedata
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pipeline.core.config.settings import FIRE_EVENTS_JSON_PATH, GRID_GEOJSON_PATH

EVENTS_PATH = FIRE_EVENTS_JSON_PATH
GRID_PATH = GRID_GEOJSON_PATH
URL = "https://photon.komoot.io/api/"
VIETNAM_BBOX = "102.0,8.0,110.0,23.6"
PRECISION = {4: "xã", 3: "huyện", 2: "tỉnh"}


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("Đ", "D").replace("đ", "d"))
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn").lower()


def cell_id(lat: float, lon: float) -> tuple[str, tuple[float, float]]:
    center = (round(lat * 4) / 4, round(lon * 4) / 4)
    return f"VN_025_{round(center[0] * 100)}_{round(center[1] * 100)}", center


def search(session: requests.Session, text: str, province: str) -> dict | None:
    """Lấy kết quả đầu tiên có nhắc đúng tỉnh. Tên xã trùng nhau rất nhiều ở Việt Nam."""
    response = session.get(URL, params={"q": text, "limit": 8, "bbox": VIETNAM_BBOX}, timeout=30)
    time.sleep(1.1)
    response.raise_for_status()
    target = normalize(province)
    for feature in response.json().get("features", []):
        props = feature["properties"]
        haystack = normalize(" ".join(str(props.get(k, "")) for k in ("name", "county", "state", "city", "district")))
        if target in haystack:
            return feature
    return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads(EVENTS_PATH.read_text(encoding="utf-8"))
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    forest_cells = {(f["properties"]["lat_center"], f["properties"]["lon_center"]) for f in grid["features"]}

    session = requests.Session()
    session.headers["User-Agent"] = "pbl6-wildfire-event-geocoder/0.2"

    for event in data["events"]:
        if event.get("lat") is not None:
            continue
        parts = [part.strip() for part in event["geocode_query"].split(",")]
        found = False
        for start in range(len(parts) - 1):
            query = ", ".join(parts[start:])
            hit = search(session, query, event["province"])
            if hit:
                lon, lat = hit["geometry"]["coordinates"]
                lat, lon = round(float(lat), 4), round(float(lon), 4)
                grid_id, center = cell_id(lat, lon)
                event.update(
                    lat=lat,
                    lon=lon,
                    geocoded_from=query,
                    location_precision=PRECISION.get(len(query.split(",")), "tỉnh"),
                    grid_id_025=grid_id,
                    in_forest_grid=center in forest_cells,
                )
                print(f"{event['id']}: {lat}, {lon} ({event['location_precision']}) {grid_id} rừng={event['in_forest_grid']}")
                found = True
                break
        if not found:
            print(f"KHÔNG TÌM THẤY: {event['id']}")
        # Ghi sau từng vụ để lỗi mạng giữa chừng không làm mất kết quả đã có
        EVENTS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
