"""services/api/services/forecast/predictor.py
---------------------------------------------
Bộ chấm điểm rủi ro cháy rừng Multi-Modal AI Fusion chuẩn Quốc gia `0.10°` (2.793 ô đất liền Việt Nam):
1. Stage 04a Temporal DL (`weather_temporal_dl_010.pt`): PyTorch `1D-CNN + BiGRU + Temporal Attention` (14 ngày × 48 biến).
2. Stage 04b Weather Risk (`weather_forecaster_010_prod.joblib`): Hybrid DL + GBDT Stacking (87 biến, 24h/48h/72h).
3. Stage 03 Thermal Fire (`thermal_detector_010_prod.joblib`): LightGBM + XGBoost + CatBoost + Isotonic.
4. Stage 01 & 02b: Lớp phủ nhiên liệu rừng 10m SegFormer + Khí dung vệ tinh CAMS thực tế (`PM2.5`, `AOD`, `CO`).
5. Stage 05 Meta-Fusion (`multimodal_fusion_010_prod.joblib`): Physical Gates + **Split Conformal Prediction**
   trả về `uncertainty_score` và `confidence_level` (`HIGH` / `MEDIUM` / `LOW`) cho từng ô lưới `0.10°`.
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
    """Kết quả dự báo đã chấm điểm đầy đủ cho 2.793 ô lưới `0.10°` tại 1 ngày phát tin."""

    issue_date: str
    target_date: str
    model_version: str
    is_live: bool
    last_updated_utc: Optional[str]
    cache_ttl_seconds: Optional[int]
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


def _opt_arr_val(arr: np.ndarray, idx: int, digits: int = 4) -> Optional[float]:
    v = float(arr[idx])
    return round(v, digits) if np.isfinite(v) else None


def score_issue_date(
    df: pd.DataFrame,
    issue_ts: pd.Timestamp,
    bundle: MultiModalBundle,
    spatial_index: GridSpatialIndex,
    is_live_meteo: bool = False,
    live_meta: Optional[Dict[str, Any]] = None,
) -> ScoredDailyForecast:
    """Thực thi trọn vẹn chuỗi suy luận lai `0.10°`: Temporal DL + Weather GBDT + Thermal + Meta-Fusion + Conformal."""
    n_cells = len(spatial_index.cells)
    quality = audit_issue_date_quality(
        df,
        issue_ts,
        expected_cells=n_cells,
        is_live_meteo=is_live_meteo,
        live_meta=live_meta,
    )
    degraded_set = set(quality.degraded_cell_ids)
    pack = build_daily_feature_pack(df, issue_ts, bundle, spatial_index)

    ctx_df = pack.today_df.copy()
    ctx_df["forest_prob"] = pack.forest_density
    elig_default = np.array(
        [bundle.forest_eligible_map.get(c.grid_id, float(pack.forest_density[idx]) >= bundle.meta_fusion.forest_veto_threshold) for idx, c in enumerate(spatial_index.cells)],
        dtype=bool,
    )
    if "is_forest_eligible" not in ctx_df.columns:
        ctx_df["is_forest_eligible"] = elig_default
    else:
        ctx_df["is_forest_eligible"] = (
            pd.to_numeric(ctx_df["is_forest_eligible"], errors="coerce")
            .fillna(pd.Series(elig_default.astype(np.float32), index=ctx_df.index))
            .to_numpy(dtype=np.float32)
            > 0.5
        )

    # 1. Stage 04a: Temporal Deep Learning (`1D-CNN + BiGRU + Temporal Attention`)
    need_dl = is_live_meteo or any(
        f"dl_temporal_risk_{h}" not in ctx_df.columns or pd.to_numeric(ctx_df[f"dl_temporal_risk_{h}"], errors="coerce").isna().any()
        for h in ("24h", "48h", "72h")
    )
    if need_dl and bundle.temporal_dl_model is not None and pack.dl_seq_tensor is not None:
        dl_preds = bundle.temporal_dl_model.predict_calibrated(pack.dl_seq_tensor, bundle.weather_model.dl_calibrators)
        for h_name in ("24h", "48h", "72h"):
            ctx_df[f"dl_temporal_risk_{h_name}"] = dl_preds[h_name]
    else:
        for h_name in ("24h", "48h", "72h"):
            col_dl = f"dl_temporal_risk_{h_name}"
            if col_dl in ctx_df.columns:
                ctx_df[col_dl] = pd.to_numeric(ctx_df[col_dl], errors="coerce").fillna(0.0).astype(np.float32)
            else:
                ctx_df[col_dl] = np.float32(0.0)

    # 2. Stage 04b: Hybrid Weather Risk (GBDT + Temporal DL Stacking)
    for h_name in ("24h", "48h", "72h"):
        col_w = f"weather_risk_{h_name}"
        has_valid_w = col_w in ctx_df.columns and not pd.to_numeric(ctx_df[col_w], errors="coerce").isna().any()
        if is_live_meteo or not has_valid_w:
            dl_vec = ctx_df[f"dl_temporal_risk_{h_name}"].to_numpy(dtype=np.float32)
            ctx_df[col_w] = bundle.weather_model.predict_horizon(pack.weather_X, h_name, dl_calibrated_prob=dl_vec).astype(np.float32)
        else:
            ctx_df[col_w] = pd.to_numeric(ctx_df[col_w], errors="coerce").fillna(0.0).astype(np.float32)

    weather_probs = ctx_df["weather_risk_24h"].to_numpy(dtype=np.float64)

    # 3. Stage 03: Thermal Fire Detector (`thermal_detector_010_prod.joblib`)
    thermal_scores = bundle.thermal_model.score_dataframe(ctx_df)
    ctx_df["thermal_fire_prob"] = thermal_scores.astype(np.float32)

    # 4. Stage 02a: Visual Smoke (mặc định 0.0 trên lưới khi ENABLE_SMOKE_MODEL=false)
    smoke_scores = (
        pd.to_numeric(ctx_df["smoke_sensor_prob"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        if bundle.smoke_model_enabled and "smoke_sensor_prob" in ctx_df.columns
        else np.zeros(n_cells, dtype=np.float32)
    )
    ctx_df["smoke_sensor_prob"] = smoke_scores

    # 5. Stage 05: Multimodal Fusion + Physical Gates + Split Conformal Uncertainty
    fused_df = bundle.meta_fusion.score_all_channels(ctx_df)
    fusion_probs = fused_df["fusion_wildfire_prob"].to_numpy(dtype=np.float64)

    t_watch = float(bundle.thresholds.get("watch", 0.08))
    t_high = float(bundle.thresholds.get("high", bundle.meta_fusion.optimal_threshold))
    t_crit = float(bundle.thresholds.get("critical", 0.45))

    # Trích trước thành mảng NumPy phẳng để lắp ráp 2.793 ô trong < 10 ms
    veto_arr = fused_df["spatial_veto_passed"].to_numpy(dtype=bool)
    attr_wr = fused_df["attr_weather_risk"].to_numpy(dtype=np.float64)
    attr_th = fused_df["attr_thermal_anom"].to_numpy(dtype=np.float64)
    attr_fd = fused_df["attr_forest_mask"].to_numpy(dtype=np.float64)
    attr_sm = fused_df["attr_smoke_det"].to_numpy(dtype=np.float64)

    def _zero_or_col(col_name: str) -> np.ndarray:
        if col_name in fused_df.columns:
            arr = pd.to_numeric(fused_df[col_name], errors="coerce").to_numpy(dtype=np.float64)
            return np.where(np.isfinite(arr), arr, 0.0)
        return np.zeros(n_cells, dtype=np.float64)

    act_arr = fused_df["active_fire_prob"].to_numpy(dtype=np.float64)
    fc24_arr = fused_df["forecast_risk_24h"].to_numpy(dtype=np.float64)
    fc48_arr = fused_df["forecast_risk_48h"].to_numpy(dtype=np.float64)
    fc72_arr = fused_df["forecast_risk_72h"].to_numpy(dtype=np.float64)
    dl24_arr = _zero_or_col("dl_temporal_risk_24h")
    dl48_arr = _zero_or_col("dl_temporal_risk_48h")
    dl72_arr = _zero_or_col("dl_temporal_risk_72h")

    unc_arr = fused_df["uncertainty_score"].to_numpy(dtype=np.float64)
    conf_list = fused_df["confidence_level"].astype(str).tolist()
    lo24_arr = fused_df["conformal_lower_24h"].to_numpy(dtype=np.float64)
    hi24_arr = fused_df["conformal_upper_24h"].to_numpy(dtype=np.float64)

    pm25_arr = _zero_or_col("pm2_5_mean")
    aod_arr = _zero_or_col("aod_mean")
    co_arr = _zero_or_col("co_ugm3_mean")
    cams_idx_arr = _zero_or_col("cams_smoke_index")
    road_edge_arr = _zero_or_col("forest_edge_road_density")

    ind_pen_arr = _zero_or_col("industrial_heat_penalty")
    rank_arr = fused_df["rank_daily"].to_numpy(dtype=np.int32)
    alerts_list = fused_df["commercial_alert_level"].astype(str).tolist()
    reasons_list = fused_df["trigger_reasons"].astype(str).tolist()

    def _f_arr(col_name: str) -> np.ndarray:
        if col_name in fused_df.columns:
            return pd.to_numeric(fused_df[col_name], errors="coerce").to_numpy(dtype=np.float64)
        return np.full(n_cells, np.nan, dtype=np.float64)

    rh_arr = _f_arr("rh_min")
    ffmc_arr = _f_arr("ffmc")
    fwi_arr = _f_arr("fwi")
    dmc_arr = _f_arr("dmc")
    dc_arr = _f_arr("dc")
    vpd_arr = _f_arr("vpd_mean")
    rain_arr = _f_arr("rain_mm")
    rain3_arr = _f_arr("rain_3d")
    dry_arr = _f_arr("consecutive_dry_days")
    t2m_arr = _f_arr("t2m_max")
    wind_arr = _f_arr("wind_kmh")
    f30_arr = _f_arr("fire_prev_30d")
    dsf_arr = _f_arr("days_since_fire")

    tier_counts = {k: 0 for k in RISK_TIER_RANK}
    alert_counts = {"NORMAL": 0, "WATCH": 0, "WARNING": 0, "CRITICAL": 0}
    conf_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    cells_out: List[Dict[str, Any]] = []
    buffer_cells_count = 0

    for i, meta in enumerate(spatial_index.cells):
        prob = float(fusion_probs[i])
        tier, label_vi = _classify_risk_tier(prob, t_watch, t_high, t_crit)
        tier_counts[tier] += 1

        nbrs = spatial_index.neighbor_30km_indices[i]
        nbr_max = float(np.max(fusion_probs[list(nbrs)])) if nbrs else 0.0
        in_buffer = bool(nbr_max >= t_high)
        if in_buffer:
            buffer_cells_count += 1

        c_alert = alerts_list[i] if alerts_list[i] in alert_counts else "NORMAL"
        alert_counts[c_alert] += 1
        c_conf = conf_list[i] if conf_list[i] in conf_counts else "HIGH"
        conf_counts[c_conf] += 1
        fuel_frac = float(bundle.forest_fuel_map.get(meta.grid_id, meta.forest_ratio_land))

        cells_out.append(
            {
                "grid_id": meta.grid_id,
                "lat_center": meta.lat_center,
                "lon_center": meta.lon_center,
                "province": meta.province,
                "region": meta.region,
                "forest_ratio": round(float(meta.forest_ratio), 4),
                "probability": round(prob, 6),
                "raw_probability": round(float(weather_probs[i]), 6),
                "risk_tier": tier,
                "risk_label_vi": label_vi,
                "neighbor_max_prob": round(nbr_max, 6),
                "in_spatial_buffer_30km": in_buffer,
                "spatial_veto_passed": bool(veto_arr[i]),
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
                    "weather_risk": round(float(attr_wr[i]), 6),
                    "thermal_anom": round(float(attr_th[i]), 6),
                    "forest_mask": round(float(attr_fd[i]), 6),
                    "smoke_det": round(float(attr_sm[i]), 6),
                },
                "active_fire_prob": round(float(act_arr[i]), 5),
                "forecast_risk_24h": round(float(fc24_arr[i]), 5),
                "forecast_risk_48h": round(float(fc48_arr[i]), 5),
                "forecast_risk_72h": round(float(fc72_arr[i]), 5),
                "dl_temporal_risk": round(float(dl24_arr[i]), 5),
                "dl_temporal_risk_48h": round(float(dl48_arr[i]), 5),
                "dl_temporal_risk_72h": round(float(dl72_arr[i]), 5),
                "uncertainty_score": round(float(unc_arr[i]), 4),
                "confidence_level": c_conf,
                "conformal_lower_24h": round(float(lo24_arr[i]), 4),
                "conformal_upper_24h": round(float(hi24_arr[i]), 4),
                "cams_pm25": round(float(pm25_arr[i]), 2),
                "cams_aod": round(float(aod_arr[i]), 4),
                "cams_co": round(float(co_arr[i]), 1),
                "cams_smoke_index": round(float(cams_idx_arr[i]), 4),
                "forest_edge_road_density": round(float(road_edge_arr[i]), 4),
                "smoke_visual_prob": 0.0,
                "smoke_sensor_prob": round(float(smoke_scores[i]), 5),
                "alert_level": c_alert,
                "trigger_reasons": reasons_list[i],
                "forest_fuel_fraction": round(fuel_frac, 4),
                "industrial_heat_penalty": round(float(ind_pen_arr[i]), 4),
                "rank_daily": int(rank_arr[i]),
                "rh_min": _opt_arr_val(rh_arr, i, 2),
                "ffmc": _opt_arr_val(ffmc_arr, i, 2),
                "fwi": _opt_arr_val(fwi_arr, i, 2),
                "dmc": _opt_arr_val(dmc_arr, i, 2),
                "dc": _opt_arr_val(dc_arr, i, 2),
                "vpd_mean": _opt_arr_val(vpd_arr, i, 4),
                "rain_mm": _opt_arr_val(rain_arr, i, 2),
                "rain_3d": _opt_arr_val(rain3_arr, i, 2),
                "consecutive_dry_days": _opt_arr_val(dry_arr, i, 1),
                "t2m_max": _opt_arr_val(t2m_arr, i, 1),
                "wind_kmh": _opt_arr_val(wind_arr, i, 1),
                "fire_prev_30d": _opt_arr_val(f30_arr, i, 2),
                "days_since_fire": _opt_arr_val(dsf_arr, i, 1),
            }
        )

    top_hotspots = sorted(
        cells_out,
        key=lambda c: (c["rank_daily"] if c["rank_daily"] > 0 else 99999, -max(c["probability"], c["forecast_risk_24h"], c["active_fire_prob"])),
    )[:15]

    thresholds_used = {
        "watch": round(t_watch, 6),
        "high": round(t_high, 6),
        "critical": round(t_crit, 6),
        "forest_veto": round(float(bundle.thresholds.get("forest_veto", 0.15)), 6),
    }

    last_upd = str(live_meta.get("last_updated_utc")) if (is_live_meteo and live_meta and live_meta.get("last_updated_utc")) else None
    ttl_sec = int(live_meta.get("cache_ttl_seconds", 1800)) if is_live_meteo and live_meta else None

    return ScoredDailyForecast(
        issue_date=issue_ts.strftime("%Y-%m-%d"),
        target_date=(issue_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        model_version=bundle.model_version,
        is_live=bool(is_live_meteo),
        last_updated_utc=last_upd,
        cache_ttl_seconds=ttl_sec,
        data_quality=quality,
        feature_pack=pack,
        thresholds_used=thresholds_used,
        cells=cells_out,
        top_hotspots=top_hotspots,
        summary={
            "total_cells": len(cells_out),
            "tier_counts": tier_counts,
            "alert_counts": alert_counts,
            "confidence_counts": conf_counts,
            "spatial_buffer_cells": buffer_cells_count,
            "max_probability": round(float(np.max(fusion_probs)) if len(fusion_probs) else 0.0, 6),
            "mean_probability": round(float(np.mean(fusion_probs)) if len(fusion_probs) else 0.0, 6),
            "thresholds_used": thresholds_used,
        },
    )
