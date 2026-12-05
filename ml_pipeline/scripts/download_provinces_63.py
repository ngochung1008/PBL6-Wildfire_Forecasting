"""
scripts/download_provinces_63.py
---------------------------------
Tải và chuẩn hóa tập dữ liệu ranh giới GeoJSON 63 Tỉnh/Thành Việt Nam
Nguồn: GADM v4.1 Level 1 (Global Administrative Areas)
Đích: storage/raw/spatial_gis/vietnam_provinces_63.geojson
"""

import sys
import json
import urllib.request
from pathlib import Path
from shapely.geometry import shape

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

GADM_VNM_LEVEL1_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_VNM_1.json"
TARGET_FILE = PROJECT_ROOT / "storage" / "raw" / "spatial_gis" / "vietnam_provinces_63.geojson"


def download_and_verify_vietnam_provinces_63() -> Path:
    """Tải GeoJSON 63 tỉnh thành từ GADM v4.1, kiểm tra số lượng và lưu vào file đích."""
    print("=" * 70)
    print("[*] DOWNLOADING OFFICIAL GADM v4.1 LEVEL 1 GEOJSON FOR VIETNAM")
    print(f"[*] Source URL: {GADM_VNM_LEVEL1_URL}")
    print(f"[*] Target Path: {TARGET_FILE}")
    print("=" * 70)

    TARGET_FILE.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(
        GADM_VNM_LEVEL1_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) WildfireForecasting/1.0"}
    )

    with urllib.request.urlopen(req, timeout=60) as response:
        raw_content = response.read().decode("utf-8")
        geojson_data = json.loads(raw_content)

    features = geojson_data.get("features", [])
    total_count = len(features)
    print(f"[OK] Downloaded GeoJSON successfully. Found {total_count} administrative features.")

    if total_count != 63:
        raise ValueError(f"[!] Error: Expected 63 administrative units, but found {total_count}!")

    print("[*] Calculating centroid coordinates (lat, lon) for all 63 provinces...")
    provinces_summary = []

    for idx, feat in enumerate(features, start=1):
        props = feat.setdefault("properties", {})
        geom = shape(feat["geometry"])
        
        # Điểm đại diện (representative point) đảm bảo luôn nằm bên trong ranh giới đa giác
        rep_pt = geom.representative_point()
        centroid_pt = geom.centroid

        # Ghi nhận tọa độ trung tâm vào thuộc tính GeoJSON
        props["center_lat"] = round(float(rep_pt.y), 4)
        props["center_lon"] = round(float(rep_pt.x), 4)
        props["centroid_lat"] = round(float(centroid_pt.y), 4)
        props["centroid_lon"] = round(float(centroid_pt.x), 4)

        # Chuẩn hóa tên tỉnh
        prov_name = props.get("NAME_1", "")
        prov_varname = props.get("VARNAME_1", "")
        gid = props.get("GID_1", "")

        provinces_summary.append({
            "stt": idx,
            "gid": gid,
            "name": prov_name,
            "varname": prov_varname,
            "lat": props["center_lat"],
            "lon": props["center_lon"],
        })

    # Lưu đè file GeoJSON chuẩn 63 tỉnh
    with open(TARGET_FILE, "w", encoding="utf-8") as f:
        json.dump(geojson_data, f, ensure_ascii=False, indent=2)

    file_size_kb = TARGET_FILE.stat().st_size / 1024
    print(f"[SUCCESS] Saved standard 63-province GeoJSON to: {TARGET_FILE} ({file_size_kb:,.1f} KB)")
    print(f"[SUCCESS] Verified total provinces: {len(provinces_summary)} / 63.")

    # In mẫu kiểm tra
    print("\n[SAMPLE 5 PROVINCES]")
    for item in provinces_summary[:5]:
        print(f"  - #{item['stt']:02d} [{item['gid']}] {item['name']} ({item['varname']}): Lat={item['lat']}, Lon={item['lon']}")

    return TARGET_FILE


if __name__ == "__main__":
    download_and_verify_vietnam_provinces_63()
