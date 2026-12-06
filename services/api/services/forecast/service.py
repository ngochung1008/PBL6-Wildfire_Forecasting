"""services/api/services/forecast/service.py
------------------------------------------
Lớp điều phối dịch vụ dự báo B2B cho mạng lưới chuẩn Quốc gia `0.10°` (2.793 ô đất liền Việt Nam):
- Chế độ Lịch sử (`2023-01-01 .. 2026-11-13`): truy vấn cửa sổ 15 ngày qua PyArrow Predicate Pushdown + LRU cache.
- Chế độ Giám sát Thời gian thực (`live=True`, TTL = 30 phút): Open-Meteo Forecast + Open-Meteo AQ (CAMS) + NASA FIRMS VIIRS NRT.
- Chi tiết ô lưới TreeSHAP Top 4 (`get_cell_detail`), Soi lưới con `0.025°` (`get_cell_subgrid`) & Giao cắt tài sản (`intersect_asset`).
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional

import pandas as pd

from services.api.core.model_registry import get_model_bundle
from services.api.services.forecast.data_loader import (
    extract_cell_weather_history_14d,
    get_base_dataset,
    load_window_for_issue_date,
    merge_weather_forecast_rows,
    resolve_issue_date,
    resolve_issue_date_fast,
)
from services.api.services.forecast.explainer import explain_cell_treeshap
from services.api.services.forecast.geo_utils import (
    get_grid_spatial_index,
    intersect_asset_with_grid,
    parse_geojson_geometries,
)
from services.api.services.forecast.live_weather import (
    CACHE_TTL_SECONDS,
    get_live_openmeteo_forecast,
    get_vn_today_str,
)
from services.api.services.forecast.predictor import (
    RISK_TIER_RANK,
    ScoredDailyForecast,
    score_issue_date,
)
from services.api.services.forecast.subgrid import compute_cell_subgrid_0025


class WildfireForecastService:
    """Bộ điều phối suy luận B2B `0.10°` (LRU cache 32 ngày + Live TTL 30 phút)."""

    def __init__(self, max_cached_days: int = 32) -> None:
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, ScoredDailyForecast] = OrderedDict()
        self._live_cached_at: Dict[str, float] = {}
        self._max_cached_days = max_cached_days

    def get_daily_forecast(
        self,
        requested_date: Optional[str] = None,
        weather_forecast_df: Optional[pd.DataFrame] = None,
        live: bool = False,
    ) -> ScoredDailyForecast:
        """Lấy dự báo 2.793 ô lưới `0.10°` tại `requested_date` hoặc chế độ Live Real-Time (TTL 30m)."""
        bundle = get_model_bundle()
        spatial_index = get_grid_spatial_index()
        req_clean = str(requested_date).strip() if requested_date is not None else ""
        today_vn = get_vn_today_str()
        is_live = bool(live) or req_clean.lower() == "live" or (bool(req_clean) and req_clean == today_vn)

        if is_live and (weather_forecast_df is None or weather_forecast_df.empty):
            cache_key = f"LIVE::{today_vn}"
            with self._lock:
                cached = self._cache.get(cache_key)
                age = time.time() - self._live_cached_at.get(cache_key, 0.0)
                if cached is not None and age <= CACHE_TTL_SECONDS:
                    self._cache.move_to_end(cache_key)
                    return cached

            live_df, live_meta = get_live_openmeteo_forecast(spatial_index)
            merged_df = merge_weather_forecast_rows(get_base_dataset(), live_df)
            issue_ts = resolve_issue_date(merged_df, live_meta["issue_date"])
            scored = score_issue_date(
                merged_df,
                issue_ts,
                bundle,
                spatial_index,
                is_live_meteo=True,
                live_meta=live_meta,
            )
            with self._lock:
                self._cache[cache_key] = scored
                self._live_cached_at[cache_key] = time.time()
                if len(self._cache) > self._max_cached_days:
                    self._cache.popitem(last=False)
            return scored

        use_cache = weather_forecast_df is None or weather_forecast_df.empty
        if use_cache:
            issue_ts = resolve_issue_date_fast(requested_date)
            date_key = issue_ts.strftime("%Y-%m-%d")
            with self._lock:
                cached = self._cache.get(date_key)
                if cached is not None:
                    self._cache.move_to_end(date_key)
                    return cached
            window_df = load_window_for_issue_date(issue_ts, window_days=16)
            scored = score_issue_date(window_df, issue_ts, bundle, spatial_index)
            with self._lock:
                self._cache[date_key] = scored
                if len(self._cache) > self._max_cached_days:
                    self._cache.popitem(last=False)
            return scored

        base_df = get_base_dataset()
        merged_custom = merge_weather_forecast_rows(base_df, weather_forecast_df)
        issue_ts = resolve_issue_date(merged_custom, requested_date)
        return score_issue_date(merged_custom, issue_ts, bundle, spatial_index)

    def get_cell_detail(
        self,
        grid_id: str,
        requested_date: Optional[str] = None,
        live: bool = False,
    ) -> Dict[str, Any]:
        """Trả về chuỗi thời tiết - CAMS 14 ngày, XAI TreeSHAP Top 4 và ngữ cảnh lân cận ~30km."""
        spatial_index = get_grid_spatial_index()
        if grid_id not in spatial_index.grid_id_to_index:
            raise KeyError(f"Không tìm thấy mã ô lưới '{grid_id}' trong mạng lưới 2.793 ô 0.10° Việt Nam.")

        scored = self.get_daily_forecast(requested_date=requested_date, live=live)
        bundle = get_model_bundle()
        idx = spatial_index.grid_id_to_index[grid_id]
        xai = explain_cell_treeshap(bundle, scored.feature_pack.feature_matrix[idx], top_k=4)
        history_14d = extract_cell_weather_history_14d(scored.feature_pack.window_df, grid_id, days=14)
        neighbors = [
            {
                "grid_id": scored.cells[nbr_i]["grid_id"],
                "province": scored.cells[nbr_i]["province"],
                "probability": scored.cells[nbr_i]["probability"],
                "risk_tier": scored.cells[nbr_i]["risk_tier"],
            }
            for nbr_i in spatial_index.neighbor_30km_indices[idx]
        ]
        neighbors.sort(key=lambda item: item["probability"], reverse=True)

        return {
            "issue_date": scored.issue_date,
            "target_date": scored.target_date,
            "is_live": scored.is_live,
            "last_updated_utc": scored.last_updated_utc,
            "cell": scored.cells[idx],
            "weather_history_14d": history_14d,
            "xai_top_drivers": xai.top_drivers,
            "base_log_odds": xai.base_log_odds,
            "predicted_log_odds": xai.predicted_log_odds,
            "neighbors_30km": neighbors[:12],
            "data_quality": scored.data_quality,
        }

    def get_cell_subgrid(
        self,
        grid_id: str,
        requested_date: Optional[str] = None,
        live: bool = False,
    ) -> Dict[str, Any]:
        """Phân rã ô lưới `0.10°` thành 16 ô con `0.025°` (~2.7 km) theo rừng 10m & điểm nóng VIIRS 375m."""
        spatial_index = get_grid_spatial_index()
        if grid_id not in spatial_index.grid_id_to_index:
            raise KeyError(f"Không tìm thấy mã ô lưới '{grid_id}' trong mạng lưới 2.793 ô 0.10° Việt Nam.")

        scored = self.get_daily_forecast(requested_date=requested_date, live=live)
        idx = spatial_index.grid_id_to_index[grid_id]
        return compute_cell_subgrid_0025(
            cell_meta=spatial_index.cells[idx],
            parent_cell_dict=scored.cells[idx],
            issue_date_str=scored.issue_date,
            target_date_str=scored.target_date,
            thresholds=scored.thresholds_used,
            is_live=scored.is_live,
            last_updated_utc=scored.last_updated_utc,
        )

    def intersect_asset(
        self,
        geojson_obj: Dict[str, Any],
        requested_date: Optional[str] = None,
        asset_name: str = "Tài sản khách hàng",
        live: bool = False,
    ) -> Dict[str, Any]:
        """Giao cắt lô rừng / hành lang lưới điện với lưới nguy cơ `0.10°` và vùng đệm ~30 km."""
        spatial_index = get_grid_spatial_index()
        geom = parse_geojson_geometries(geojson_obj)
        core_idx, buf_idx = intersect_asset_with_grid(spatial_index, geom)
        scored = self.get_daily_forecast(requested_date=requested_date, live=live)

        core_cells = sorted((scored.cells[i] for i in core_idx), key=lambda c: c["probability"], reverse=True)
        buf_cells = sorted((scored.cells[i] for i in buf_idx), key=lambda c: c["probability"], reverse=True)

        highest_tier = "LOW"
        for item in core_cells + buf_cells:
            if RISK_TIER_RANK[item["risk_tier"]] > RISK_TIER_RANK[highest_tier]:
                highest_tier = item["risk_tier"]

        max_core = max((c["probability"] for c in core_cells), default=0.0)
        max_buf = max((c["probability"] for c in buf_cells), default=0.0)
        return {
            "asset_name": asset_name,
            "issue_date": scored.issue_date,
            "target_date": scored.target_date,
            "highest_risk_tier": highest_tier,
            "max_core_probability": round(max_core, 6),
            "max_buffer_probability": round(max_buf, 6),
            "alert_triggered": RISK_TIER_RANK[highest_tier] >= RISK_TIER_RANK["WATCH"],
            "core_cell_count": len(core_cells),
            "buffer_30km_cell_count": len(buf_cells),
            "data_quality": scored.data_quality,
            "core_cells": core_cells,
            "buffer_30km_cells": buf_cells,
        }


_SERVICE_LOCK = threading.Lock()
_SERVICE_INSTANCE: Optional[WildfireForecastService] = None


def get_forecast_service() -> WildfireForecastService:
    """Trả về singleton WildfireForecastService dùng chung trong tầng API."""
    global _SERVICE_INSTANCE
    with _SERVICE_LOCK:
        if _SERVICE_INSTANCE is None:
            _SERVICE_INSTANCE = WildfireForecastService()
        return _SERVICE_INSTANCE
