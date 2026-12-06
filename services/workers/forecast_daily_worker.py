"""services/workers/forecast_daily_worker.py
-----------------------------------------
Background worker chạy suy luận Multi-Modal `0.10°` (2.793 ô) ở chế độ Giám sát Thời gian thực (`live=True`)
kèm cache Redis/Memory với **TTL = 30 phút (`1800` giây)** và trả về `last_updated_utc`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from services.api.core.cache import CacheClient, get_cache_client
from services.api.services.forecast.live_weather import CACHE_TTL_SECONDS
from services.api.services.forecast.service import get_forecast_service


def run_once(live: bool = True, cache: Optional[CacheClient] = None) -> Dict[str, Any]:
    """Thực thi 1 lượt dự báo toàn quốc 2.793 ô lưới `0.10°` và đẩy vào cache (TTL = 30 phút)."""
    service = get_forecast_service()
    scored = service.get_daily_forecast(live=live)

    payload = {
        "issue_date": scored.issue_date,
        "target_date": scored.target_date,
        "model_version": scored.model_version,
        "resolution_deg": 0.10,
        "is_live": scored.is_live,
        "last_updated_utc": scored.last_updated_utc,
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
        "summary": scored.summary,
        "top_hotspots": scored.top_hotspots,
    }
    client = cache or get_cache_client()
    client.set_json("wildfire:forecast:daily:latest", payload, ttl_seconds=CACHE_TTL_SECONDS)
    client.set_json(f"wildfire:forecast:daily:{scored.issue_date}", payload, ttl_seconds=86400)
    return {
        "status": "ok",
        "cache_backend": client.backend_mode,
        "ttl_seconds": CACHE_TTL_SECONDS,
        "is_live": scored.is_live,
        "last_updated_utc": scored.last_updated_utc,
        "issue_date": scored.issue_date,
        "target_date": scored.target_date,
        "summary": scored.summary,
    }


if __name__ == "__main__":
    print(run_once())
