"""services/api/services/forecast/predictor.py
---------------------------------------------
Bộ chấm điểm rủi ro cháy rừng Multi-Modal AI Fusion cho 460 ô lưới Việt Nam:
1. Model 4 (Weather Risk): LightGBM (+ CatBoost nếu có) + Platt Calibration.
2. Model 3 (Thermal Anomaly): Isolation Forest + Deep Autoencoder.
3. Model 1 (Forest Mask): Mật độ rừng chuẩn hóa theo lưới.
4. Model 2 (Smoke Detection): Tắt mặc định qua `ENABLE_SMOKE_MODEL=false` (`smoke_score = 0.0`).
5. Fusion Meta-Learner: `SpatialMaskedMetaLearner` + phân rã đóng góp từng modality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from services.api.core.model_registry import MultiModalBundle
from services.api.services.forecast.data_loader import DataQualityAudit, audit_issue_date_quality
from services.api.services.forecast.feature_builder import DailyFeaturePack, build_daily_feature_pack
from services.api.services.forecast.geo_utils import GridSpatialIndex

RISK_TIER_RANK: Dict[str, int] = {"LOW": 0, "WATCH": 1, "HIGH": 2, "CRITICAL": 3}
RISK_LABELS_VI: Dict[str, str] = {
    "LOW": "Thấp / An toàn",
    "WATCH": "Theo dõi (Quét sớm)",
    "HIGH": "Cao (Cân bằng F1*)",
    "CRITICAL": "Rất cao / Khẩn cấp",
}


@dataclass
class ScoredDailyForecast:
    """Kết quả dự báo đã chấm điểm đầy đủ cho 460 ô lưới tại 1 ngày phát tin."""

    issue_date: str
    target_date: str
    model_version: str
    data_quality: DataQualityAudit
    feature_pack: DailyFeaturePack
    thresholds_used: Dict[str, float]
    cells: List[Dict[str, Any]]
    top_hotspots: List[Dict[str, Any]]
    summary: Dict[str, Any]


def _classify_risk_tier(prob: float, t_watch: float, t_high: float, t_crit: float) -> Tuple[str, str]:
    if prob >= t_crit:
        return "CRITICAL", RISK_LABELS_VI["CRITICAL"]
    if prob >= t_high:
        return "HIGH", RISK_LABELS_VI["HIGH"]
    if prob >= t_watch:
        return "WATCH", RISK_LABELS_VI["WATCH"]
    return "LOW", RISK_LABELS_VI["LOW"]


def _opt_float(val: Any, digits: int = 4) -> Optional[float]:
    try:
        f = float(val)
        return round(f, digits) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def score_issue_date(
    df: pd.DataFrame,
    issue_ts: pd.Timestamp,
    bundle: MultiModalBundle,
    spatial_index: GridSpatialIndex,
    is_live_meteo: bool = False,
    live_meta: Optional[Dict[str, Any]] = None,
) -> ScoredDailyForecast:
    """Thực thi trọn vẹn chuỗi Multi-Modal: Model 4 + Model 3 + Model 1 (+ Model 2=0.0) -> Meta-Fusion."""
    quality = audit_issue_date_quality(
        df,
        issue_ts,
        expected_cells=len(spatial_index.cells),
        is_live_meteo=is_live_meteo,
        live_meta=live_meta,
    )
    degraded_set = set(quality.degraded_cell_ids)
    pack = build_daily_feature_pack(df, issue_ts, bundle, spatial_index)

    weather_probs = (
        pack.today_df["weather_risk_24h"].fillna(0.0).to_numpy(dtype=np.float64)
        if "weather_risk_24h" in pack.today_df.columns
        else bundle.weather_model.predict_proba(pack.weather_X)
    )
    thermal_scores = bundle.thermal_model.score_dataframe(pack.today_df)
    smoke_scores = (
        pack.today_df["smoke_sensor_prob"].fillna(0.0).to_numpy(dtype=np.float32)
        if bundle.smoke_model_enabled and "smoke_sensor_prob" in pack.today_df.columns
        else np.zeros(len(spatial_index.cells), dtype=np.float32)
    )

    fusion_input = pd.DataFrame(
        {
            "grid_id": [c.grid_id for c in spatial_index.cells],
            "issue_date": issue_ts.strftime("%Y-%m-%d"),
            "forest_density": pack.forest_density,
            "smoke_prob": smoke_scores,
            "thermal_anomaly_score": thermal_scores,
            "weather_risk_prob": weather_probs,
        }
    )
    fused_df = bundle.meta_fusion.predict_with_attribution(fusion_input)
    fusion_probs = fused_df["fusion_wildfire_prob"].to_numpy(dtype=np.float64)

    t_watch = float(bundle.thresholds.get("watch", 0.08))
    t_high = float(bundle.thresholds.get("high", bundle.meta_fusion.optimal_threshold))
    t_crit = float(bundle.thresholds.get("critical", 0.45))

    tier_counts = {k: 0 for k in RISK_TIER_RANK}
    alert_counts = {"NORMAL": 0, "WATCH": 0, "WARNING": 0, "CRITICAL": 0}
    cells_out: List[Dict[str, Any]] = []
    buffer_cells_count = 0
    issue_date_str = issue_ts.strftime("%Y-%m-%d")

    for i, meta in enumerate(spatial_index.cells):
        prob = float(fusion_probs[i])
        tier, label_vi = _classify_risk_tier(prob, t_watch, t_high, t_crit)
        tier_counts[tier] += 1

        nbrs = spatial_index.neighbor_indices[i]
        nbr_max = float(np.max(fusion_probs[list(nbrs)])) if nbrs else 0.0
        in_buffer = bool(nbr_max >= t_high)
        if in_buffer:
            buffer_cells_count += 1

        row_today = pack.today_df.iloc[i]
        row_fus = fused_df.iloc[i]
        comm_info = bundle.commercial_alerts_map.get(meta.grid_id, {})
        comm_date_str = str(comm_info.get("date", ""))[:10]
        fuel_frac = float(bundle.forest_fuel_map.get(meta.grid_id, meta.forest_ratio))
        smk_sensor = float(row_today.get("smoke_sensor_prob", smoke_scores[i]) or 0.0)
        smk_visual = float(row_today.get("smoke_visual_prob", 0.0) or 0.0)
        if not np.isfinite(smk_sensor):
            smk_sensor = 0.0
        if not np.isfinite(smk_visual):
            smk_visual = float(comm_info.get("smoke_visual_prob", 0.0) or 0.0)

        if comm_info and (comm_date_str == issue_date_str or not comm_date_str):
            act_prob = float(comm_info.get("active_fire_prob", thermal_scores[i] * pack.forest_density[i]))
            fc_24 = float(comm_info.get("forecast_risk_24h", prob))
            fc_48 = float(comm_info.get("forecast_risk_48h", row_today.get("weather_risk_48h", prob)))
            fc_72 = float(comm_info.get("forecast_risk_72h", row_today.get("weather_risk_72h", prob)))
            c_alert = str(comm_info.get("commercial_alert_level", "NORMAL"))
            if c_alert not in {"NORMAL", "WATCH", "WARNING", "CRITICAL"}:
                c_alert = "NORMAL"
            c_reasons = str(comm_info.get("trigger_reasons", "CLEAR_LOW_RISK"))
        else:
            therm_p = float(thermal_scores[i])
            fc_24 = float(row_today.get("weather_risk_24h", prob) or prob)
            fc_48 = float(row_today.get("weather_risk_48h", fc_24) or fc_24)
            fc_72 = float(row_today.get("weather_risk_72h", fc_48) or fc_48)
            if fuel_frac < 0.15:
                act_prob = 0.0
                fc_24 = round(fc_24 * 0.1, 5)
                fc_48 = round(fc_48 * 0.1, 5)
                fc_72 = round(fc_72 * 0.1, 5)
                c_alert = "NORMAL"
                c_reasons = "NON_FOREST_FUEL_GATE_VETO"
            else:
                act_prob = float(np.clip(max(prob, 0.65 * therm_p + 0.25 * smk_sensor + 0.10 * fc_24), 0.0, 1.0))
                max_fc = max(fc_24, fc_48, fc_72)
                if act_prob >= 0.42 or (therm_p >= 0.50 and smk_sensor >= 0.35):
                    c_alert = "CRITICAL"
                    c_reasons = (
                        "THERMAL+SMOKE_CONFIRMED|ACTIVE_FIRE_HIGH"
                        if (therm_p >= 0.50 and smk_sensor >= 0.35)
                        else "ACTIVE_FIRE_PROB_CRITICAL"
                    )
                elif act_prob >= 0.20 or max_fc >= 0.68:
                    c_alert = "WARNING"
                    c_reasons = "ELEVATED_WEATHER_RISK_24H_72H" if max_fc >= 0.68 else "THERMAL_ANOMALY_WARNING"
                elif max_fc >= 0.42 or act_prob >= 0.08:
                    c_alert = "WATCH"
                    c_reasons = "ELEVATED_WEATHER_RISK_24H_72H" if max_fc >= 0.42 else "DRY_FUEL_WEATHER_WATCH"
                else:
                    c_alert = "NORMAL"
                    c_reasons = "CLEAR_LOW_RISK"

        alert_counts[c_alert] = alert_counts.get(c_alert, 0) + 1

        cells_out.append(
            {
                "grid_id": meta.grid_id,
                "lat_center": meta.lat_center,
                "lon_center": meta.lon_center,
                "province": meta.province,
                "region": meta.region,
                "forest_ratio": meta.forest_ratio,
                "probability": round(prob, 6),
                "raw_probability": round(float(weather_probs[i]), 6),
                "risk_tier": tier,
                "risk_label_vi": label_vi,
                "neighbor_max_prob": round(nbr_max, 6),
                "in_spatial_buffer_30km": in_buffer,
                "spatial_veto_passed": bool(row_fus["spatial_veto_passed"]),
                "data_quality": (
                    "LIVE_METEO"
                    if quality.status == "LIVE_METEO"
                    else ("DEGRADED" if meta.grid_id in degraded_set else "OK")
                ),
                "modality_scores": {
                    "weather_risk": round(float(weather_probs[i]), 6),
                    "thermal_anom": round(float(thermal_scores[i]), 6),
                    "forest_mask": round(float(pack.forest_density[i]), 6),
                    "smoke_det": round(float(smoke_scores[i]), 6),
                },
                "modality_attribution": {
                    "weather_risk": round(float(row_fus["attr_weather_risk"]), 6),
                    "thermal_anom": round(float(row_fus["attr_thermal_anom"]), 6),
                    "forest_mask": round(float(row_fus["attr_forest_mask"]), 6),
                    "smoke_det": round(float(row_fus["attr_smoke_det"]), 6),
                },
                "active_fire_prob": round(act_prob, 5),
                "forecast_risk_24h": round(fc_24, 5),
                "forecast_risk_48h": round(fc_48, 5),
                "forecast_risk_72h": round(fc_72, 5),
                "smoke_visual_prob": round(smk_visual, 5),
                "smoke_sensor_prob": round(smk_sensor, 5),
                "alert_level": c_alert,
                "trigger_reasons": c_reasons,
                "forest_fuel_fraction": round(fuel_frac, 4),
                "industrial_heat_penalty": round(float(comm_info.get("industrial_heat_penalty", 0.0) or 0.0), 4),
                "rank_daily": int(comm_info.get("rank_daily", 0) or 0),
                "rh_min": _opt_float(row_today.get("rh_min"), 2),
                "ffmc": _opt_float(row_today.get("ffmc"), 2),
                "fwi": _opt_float(row_today.get("fwi"), 2),
                "dmc": _opt_float(row_today.get("dmc"), 2),
                "dc": _opt_float(row_today.get("dc"), 2),
                "vpd_mean": _opt_float(row_today.get("vpd_mean"), 4),
                "rain_mm": _opt_float(row_today.get("rain_mm"), 2),
                "rain_3d": _opt_float(row_today.get("rain_3d"), 2),
                "consecutive_dry_days": _opt_float(row_today.get("consecutive_dry_days"), 1),
                "t2m_max": _opt_float(row_today.get("t2m_max"), 1),
                "wind_kmh": _opt_float(row_today.get("wind_kmh"), 1),
                "fire_prev_30d": _opt_float(row_today.get("fire_prev_30d"), 2),
                "days_since_fire": _opt_float(row_today.get("days_since_fire"), 1),
            }
        )

    # Đảm bảo mọi ô đều có rank_daily (1..460) ngay cả khi truy vấn ngày lịch sử không trùng snapshot cuối
    if any(c["rank_daily"] <= 0 for c in cells_out):
        ranked_order = sorted(
            cells_out,
            key=lambda c: (max(c["active_fire_prob"], c["forecast_risk_24h"], c["probability"]), c["forecast_risk_72h"]),
            reverse=True,
        )
        for rank_idx, item in enumerate(ranked_order, start=1):
            item["rank_daily"] = rank_idx

    top_hotspots = sorted(
        cells_out,
        key=lambda c: (c["rank_daily"] if c["rank_daily"] > 0 else 9999, -max(c["probability"], c["forecast_risk_24h"], c["active_fire_prob"])),
    )[:15]
    thresholds_used = {
        "watch": round(t_watch, 6),
        "high": round(t_high, 6),
        "critical": round(t_crit, 6),
        "forest_veto": round(float(bundle.thresholds.get("forest_veto", 0.20)), 6),
    }

    return ScoredDailyForecast(
        issue_date=issue_ts.strftime("%Y-%m-%d"),
        target_date=(issue_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        model_version=bundle.model_version,
        data_quality=quality,
        feature_pack=pack,
        thresholds_used=thresholds_used,
        cells=cells_out,
        top_hotspots=top_hotspots,
        summary={
            "total_cells": len(cells_out),
            "tier_counts": tier_counts,
            "alert_counts": alert_counts,
            "spatial_buffer_cells": buffer_cells_count,
            "max_probability": round(float(np.max(fusion_probs)), 6),
            "mean_probability": round(float(np.mean(fusion_probs)), 6),
            "thresholds_used": thresholds_used,
        },
    )
