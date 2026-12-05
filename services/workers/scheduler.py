"""services/workers/scheduler.py
-------------------------------
Bộ điều phối vòng lặp Production cho container `worker`:
- Chu kỳ 10 phút: chạy `ingest_10m_worker` & đẩy hotspot qua Redis Pub/Sub -> `alert_dispatcher`.
- Chu kỳ 6 giờ: chạy `forecast_daily_worker` làm mới dự báo Open-Meteo trên Redis.
"""

from __future__ import annotations

import time

from services.api.core.cache import get_cache_client
from services.api.core.database import init_db
from services.workers.alert_dispatcher import dispatch_hotspot_event
from services.workers.forecast_daily_worker import run_once as run_daily_forecast
from services.workers.ingest_10m_worker import HOTSPOT_PUBSUB_CHANNEL, run_once as run_ingest_10m


def run_scheduler_loop(ingest_interval_s: int = 600, forecast_interval_s: int = 21600) -> None:
    init_db(seed_demo=True)
    cache = get_cache_client()
    cache.subscribe_local(HOTSPOT_PUBSUB_CHANNEL, lambda event: dispatch_hotspot_event(event))

    last_forecast_ts = 0.0
    while True:
        now = time.time()
        try:
            res_10m = run_ingest_10m()
            print("[Worker 10m]", res_10m, flush=True)
        except Exception as exc:
            print("[Worker 10m ERROR]", exc, flush=True)

        if now - last_forecast_ts >= forecast_interval_s:
            try:
                res_daily = run_daily_forecast(live=True, cache=cache)
                print("[Worker Daily]", res_daily.get("issue_date"), res_daily.get("status"), flush=True)
                last_forecast_ts = now
            except Exception as exc:
                print("[Worker Daily ERROR]", exc, flush=True)

        time.sleep(ingest_interval_s)


if __name__ == "__main__":
    run_scheduler_loop()
