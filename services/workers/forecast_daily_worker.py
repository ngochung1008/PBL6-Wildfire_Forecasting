"""services/workers/forecast_daily_worker.py
-----------------------------------------
Background worker chạy suy luận Multi-Modal toàn quốc mỗi ngày và lưu cache vào Redis.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from services.api.core.cache import CacheClient, get_cache_client
from services.api.services.forecast.service import get_forecast_service


def run_once(live: bool = True, cache: Optional[CacheClient] = None) -> Dict[str, Any]:
    """Thực thi 1 lượt dự báo toàn quốc 460 ô lưới và đẩy vào Redis cache."""
    service = get_forecast_service()
    scored = service.get_daily_forecast(live=live)

    payload = {
        "issue_date": scored.issue_date,
        "target_date": scored.target_date,
        "model_version": scored.model_version,
        "summary": scored.summary,
        "top_hotspots": scored.top_hotspots,
    }
    client = cache or get_cache_client()
    client.set_json("wildfire:forecast:daily:latest", payload, ttl_seconds=21600)
    client.set_json(f"wildfire:forecast:daily:{scored.issue_date}", payload, ttl_seconds=86400)
    return {
        "status": "ok",
        "cache_backend": client.backend_mode,
        "issue_date": scored.issue_date,
        "target_date": scored.target_date,
        "summary": scored.summary,
    }


if __name__ == "__main__":
    print(run_once())
