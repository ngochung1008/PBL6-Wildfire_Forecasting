"""src/backend/services/forecast/predictor.py
--------------------------------------------
Bộ chấm điểm rủi ro cháy rừng cho 460 ô lưới Việt Nam:
1. Chạy ensemble LightGBM trên vector 51 đặc trưng.
2. Áp dụng hiệu chuẩn xác suất Platt `sigmoid(a * logit(p) + b)`.
3. Phân tầng 4 mức rủi ro vận hành B2B dựa trên ngưỡng từ `artifact_manifest.json`.
4. Tính toán mức lan tỏa lân cận trong vùng đệm ~30km (Queen-8).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.backend.core.model_registry import ModelBundle
from src.backend.services.forecast.data_loader import DataQualityAudit, audit_issue_date_quality
from src.backend.services.forecast.feature_builder import DailyFeaturePack, build_daily_feature_pack
from src.backend.services.forecast.geo_utils import GridSpatialIndex

RISK_TIER_RANK: Dict[str, int] = {"LOW": 0, "WATCH": 1, "HIGH": 2, "CRITICAL": 3}
RISK_LABELS_VI: Dict[str, str] = {
    "LOW": "Thấp / An toàn",
    "WATCH": "Theo dõi (Recall ≥ 88%)",
    "HIGH": "Cao (Ngưỡng Max F1*)",
    "CRITICAL": "Rất cao / Khẩn cấp (Spec > 96%)",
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


def apply_platt_calibration(raw_probs: np.ndarray, platt_a: float, platt_b: float) -> np.ndarray:
    """Áp dụng hiệu chuẩn Platt `sigmoid(a * logit(p) + b)` khớp 100% với `src/ai/training/train.py`."""
    p_clip = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    z = np.clip(float(platt_a) * logits + float(platt_b), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _predict_raw_ensemble(bundle: ModelBundle, feature_matrix: np.ndarray) -> np.ndarray:
    """Trung bình xác suất thô từ toàn bộ các booster LightGBM trong ensemble."""
    preds = np.zeros(feature_matrix.shape[0], dtype=np.float64)
    for clf in bundle.models:
        preds += np.asarray(clf.booster_.predict(feature_matrix), dtype=np.float64)
    preds /= float(len(bundle.models))
    return preds


def _classify_risk_tier(prob: float, t_watch: float, t_high: float, t_crit: float) -> Tuple[str, str]:
    """Ánh xạ xác suất đã hiệu chuẩn sang 4 cấp độ rủi ro hành động B2B."""
    if prob >= t_crit:
        return "CRITICAL", RISK_LABELS_VI["CRITICAL"]
    if prob >= t_high:
        return "HIGH", RISK_LABELS_VI["HIGH"]
    if prob >= t_watch:
        return "WATCH", RISK_LABELS_VI["WATCH"]
    return "LOW", RISK_LABELS_VI["LOW"]


def _opt_float(val: float, digits: int = 4) -> Optional[float]:
    return round(float(val), digits) if np.isfinite(val) else None


def score_issue_date(
    df: pd.DataFrame,
    issue_ts: pd.Timestamp,
    bundle: ModelBundle,
    spatial_index: GridSpatialIndex,
    is_live_meteo: bool = False,
    live_meta: Optional[Dict[str, Any]] = None,
) -> ScoredDailyForecast:
    """Thực thi trọn vẹn chuỗi: đặc trưng -> LightGBM -> Platt -> cảnh báo không gian 30km."""
    quality = audit_issue_date_quality(
        df,
        issue_ts,
        expected_cells=len(spatial_index.cells),
        is_live_meteo=is_live_meteo,
        live_meta=live_meta,
    )
    degraded_set = set(quality.degraded_cell_ids)
    pack = build_daily_feature_pack(df, issue_ts, bundle, spatial_index)

    raw_probs = _predict_raw_ensemble(bundle, pack.feature_matrix)
    cal_probs = apply_platt_calibration(raw_probs, bundle.platt_a, bundle.platt_b)

    t_watch = float(bundle.thresholds["safety_high_recall"]["threshold"])
    t_high = float(bundle.thresholds["max_f1"]["threshold"])
    t_crit = float(bundle.thresholds["high_specificity"]["threshold"])
    t_sp_buffer = float(bundle.spatial_thresholds.get("max_f1", {}).get("threshold", t_high))

    static_cols = bundle.static_feature_cols
    idx_col = {
        c: static_cols.index(c)
        for c in ("rh_min", "ffmc", "vpd_mean", "rain_3d", "fire_prev_30d", "days_since_fire")
    }

    tier_counts = {k: 0 for k in RISK_TIER_RANK}
    cells_out: List[Dict[str, Any]] = []
    buffer_cells_count = 0

    for i, meta in enumerate(spatial_index.cells):
        prob = float(cal_probs[i])
        tier, label_vi = _classify_risk_tier(prob, t_watch, t_high, t_crit)
        tier_counts[tier] += 1

        nbrs = spatial_index.neighbor_indices[i]
        nbr_max = float(np.max(cal_probs[list(nbrs)])) if nbrs else 0.0
        in_buffer = bool(nbr_max >= t_sp_buffer)
        if in_buffer:
            buffer_cells_count += 1

        row_raw = pack.static_raw_today[i]
        cells_out.append(
            {
                "grid_id": meta.grid_id,
                "lat_center": meta.lat_center,
                "lon_center": meta.lon_center,
                "province": meta.province,
                "region": meta.region,
                "forest_ratio": meta.forest_ratio,
                "probability": round(prob, 6),
                "raw_probability": round(float(raw_probs[i]), 6),
                "risk_tier": tier,
                "risk_label_vi": label_vi,
                "neighbor_max_prob": round(nbr_max, 6),
                "in_spatial_buffer_30km": in_buffer,
                "data_quality": (
                    "LIVE_METEO"
                    if quality.status == "LIVE_METEO"
                    else ("DEGRADED" if meta.grid_id in degraded_set else "OK")
                ),
                "rh_min": _opt_float(row_raw[idx_col["rh_min"]], 2),
                "ffmc": _opt_float(row_raw[idx_col["ffmc"]], 2),
                "vpd_mean": _opt_float(row_raw[idx_col["vpd_mean"]], 4),
                "rain_3d": _opt_float(row_raw[idx_col["rain_3d"]], 2),
                "fire_prev_30d": _opt_float(row_raw[idx_col["fire_prev_30d"]], 2),
                "days_since_fire": _opt_float(row_raw[idx_col["days_since_fire"]], 1),
            }
        )

    top_hotspots = sorted(cells_out, key=lambda c: c["probability"], reverse=True)[:15]
    thresholds_used = {
        "watch_safety_high_recall": round(t_watch, 6),
        "high_max_f1": round(t_high, 6),
        "critical_high_specificity": round(t_crit, 6),
        "spatial_buffer_max_f1": round(t_sp_buffer, 6),
    }

    return ScoredDailyForecast(
        issue_date=issue_ts.strftime("%Y-%m-%d"),
        target_date=(issue_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        model_version=f"lgbm_{bundle.manifest.get('target_type', 'single_day')}_v3",
        data_quality=quality,
        feature_pack=pack,
        thresholds_used=thresholds_used,
        cells=cells_out,
        top_hotspots=top_hotspots,
        summary={
            "total_cells": len(cells_out),
            "tier_counts": tier_counts,
            "spatial_buffer_cells": buffer_cells_count,
            "max_probability": round(float(np.max(cal_probs)), 6),
            "mean_probability": round(float(np.mean(cal_probs)), 6),
            "thresholds_used": thresholds_used,
        },
    )
