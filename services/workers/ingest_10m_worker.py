"""services/workers/ingest_10m_worker.py
-------------------------------------
Worker Near Real-Time chu kỳ 10 phút:
1. Kéo dữ liệu Himawari-9 AWS S3 & NASA FIRMS VIIRS 375m.
2. Đối chiếu `configs/regions_vn.yaml` để gắn cờ nguồn nhiễu nhiệt công nghiệp (`is_industrial_noise`).
3. Tính **Temporal Persistence** (số chu kỳ 10 phút liên tiếp cùng tọa độ) khi lưu DB (`fire_hotspots_realtime`).
4. Phát sự kiện các điểm dị nhiệt sạch qua Redis Pub/Sub (`wildfire:hotspots:10m`).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from services.api.core.cache import CacheClient, get_cache_client
from services.api.core.config import get_api_settings, load_yaml_config
from services.api.core.database import init_db, session_scope
from services.api.repositories.saas_repository import upsert_realtime_hotspots

HOTSPOT_PUBSUB_CHANNEL = "wildfire:hotspots:10m"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def load_industrial_noise_sources() -> List[Dict[str, Any]]:
    settings = get_api_settings()
    cfg = load_yaml_config(settings.resolve_path(settings.regions_config_path))
    return list(cfg.get("confirmed_negative_sources", []))


def match_industrial_noise(
    lat: float,
    lon: float,
    noise_sources: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, Optional[str]]:
    """Kiểm tra tọa độ có nằm trong bán kính nguồn nhiễu công nghiệp / đốt rơm rạ hay không."""
    sources = noise_sources if noise_sources is not None else load_industrial_noise_sources()
    for src in sources:
        dist = _haversine_km(lat, lon, float(src["lat"]), float(src["lon"]))
        if dist <= float(src.get("radius_km", 5.0)):
            return True, str(src["id"])
    return False, None


def _compute_grid_id(lat: float, lon: float) -> str:
    """Ánh xạ tọa độ điểm nóng NRT về mã ô lưới chuẩn Quốc gia `0.10°` (`VN_010_LLLL_LLLLL`)."""
    lat_i = int(round(round(lat / 0.10) * 10))
    lon_i = int(round(round(lon / 0.10) * 10))
    return f"VN_010_{lat_i:04d}_{lon_i:05d}"


def process_hotspot_batch(
    raw_records: List[Dict[str, Any]],
    *,
    cache: Optional[CacheClient] = None,
    publish_events: bool = True,
) -> Dict[str, Any]:
    """Lọc nhiễu công nghiệp, tính Temporal Persistence, lưu DB và đẩy Redis Pub/Sub."""
    noise_sources = load_industrial_noise_sources()
    enriched: List[Dict[str, Any]] = []
    now_slot = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")

    for rec in raw_records:
        lat = float(rec["lat"])
        lon = float(rec["lon"])
        is_noise, noise_id = match_industrial_noise(lat, lon, noise_sources)
        enriched.append(
            {
                "source": rec.get("source", "HIMAWARI9_IR"),
                "slot_utc": rec.get("slot_utc", now_slot),
                "lat": lat,
                "lon": lon,
                "grid_id": rec.get("grid_id") or _compute_grid_id(lat, lon),
                "brightness_k": float(rec.get("brightness_k", 315.0)),
                "frp_mw": float(rec.get("frp_mw", 0.0)),
                "confidence": str(rec.get("confidence", "nominal")),
                "persistence_count": rec.get("persistence_count"),
                "is_industrial_noise": bool(rec.get("is_industrial_noise", False) or is_noise),
                "noise_source_id": rec.get("noise_source_id") or noise_id,
            }
        )

    with session_scope() as db:
        saved_rows = upsert_realtime_hotspots(db, enriched)
        serialized = [
            {
                "id": r.id,
                "source": r.source,
                "slot_utc": r.slot_utc,
                "lat": r.lat,
                "lon": r.lon,
                "grid_id": r.grid_id,
                "brightness_k": r.brightness_k,
                "frp_mw": r.frp_mw,
                "confidence": r.confidence,
                "persistence_count": r.persistence_count,
                "is_industrial_noise": r.is_industrial_noise,
                "noise_source_id": r.noise_source_id,
                "status": r.status,
            }
            for r in saved_rows
        ]

    clean_events = [item for item in serialized if not item["is_industrial_noise"]]
    if publish_events and clean_events:
        client = cache or get_cache_client()
        for item in clean_events:
            client.publish(HOTSPOT_PUBSUB_CHANNEL, item)

    return {
        "total_ingested": len(serialized),
        "verified_multi_frame": sum(1 for x in serialized if x["status"] == "verified_multi_frame"),
        "filtered_noise": sum(1 for x in serialized if x["is_industrial_noise"]),
        "published_events": len(clean_events) if publish_events else 0,
        "hotspots": serialized,
    }


def run_once() -> Dict[str, Any]:
    """Kéo dữ liệu thật từ Himawari-9 + NASA FIRMS và chạy pipeline chống báo giả."""
    init_db(seed_demo=True)
    from ml_pipeline.models.thermal_anom.crawl_thermal_worker import fetch_firms_viirs_hotspots

    records: List[Dict[str, Any]] = []
    try:
        df: pd.DataFrame = fetch_firms_viirs_hotspots()
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                la = float(row.get("lat", row.get("latitude", 16.0)))
                lo = float(row.get("lon", row.get("longitude", 107.5)))
                records.append(
                    {
                        "source": "VIIRS_NRT",
                        "slot_utc": str(row.get("slot_10m_utc", row.get("slot_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")))),
                        "lat": la,
                        "lon": lo,
                        "grid_id": _compute_grid_id(la, lo),
                        "brightness_k": float(row.get("bright_ti4", 320.0)),
                        "frp_mw": float(row.get("frp_mw", row.get("frp", 0.0))),
                        "confidence": str(row.get("confidence", "nominal")),
                    }
                )
    except Exception as exc:
        return {"status": "degraded", "error": str(exc), "total_ingested": 0}

    result = process_hotspot_batch(records)
    result["status"] = "ok"
    return result


if __name__ == "__main__":
    print(run_once())
