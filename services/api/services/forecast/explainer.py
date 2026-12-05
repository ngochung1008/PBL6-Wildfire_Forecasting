"""services/api/services/forecast/explainer.py
---------------------------------------------
Giải thích quyết định mô hình AI (XAI) bằng cơ chế TreeSHAP gốc của LightGBM (`pred_contrib=True`)
trên 23 đặc trưng nhân quả của Model 4 (Weather Risk), trích xuất Top 4 yếu tố tác động mạnh nhất.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from services.api.core.model_registry import MultiModalBundle

FEATURE_META_VI: Dict[str, Tuple[str, str, str]] = {
    "rh_min": ("Độ ẩm không khí cực tiểu (RH min)", "%", "low"),
    "ffmc": ("Chỉ số khô hạn vật liệu cháy nhỏ (FFMC)", "", "high"),
    "vpd_mean": ("Chênh lệch áp suất hơi bão hòa (VPD)", "kPa", "high"),
    "dswrf": ("Bức xạ mặt trời xuống bề mặt", "W/m²", "high"),
    "tcdc_mean": ("Độ che phủ mây trung bình", "%", "low"),
    "rain_3d": ("Tổng lượng mưa 3 ngày", "mm", "low"),
    "t2m_max_7d": ("Nhiệt độ tối đa 7 ngày", "°C", "high"),
    "days_since_fire": ("Số ngày kể từ lần cháy gần nhất", "ngày", "low"),
    "fire_prev_30d": ("Mật độ cháy lịch sử 30 ngày qua", "điểm", "high"),
    "gfa_climatology": ("Tần suất cháy khí hậu nhiều năm (GFA)", "", "high"),
    "forest_loss_ratio_2001_2020": ("Tỷ lệ mất rừng giai đoạn 2001–2020", "", "neutral"),
    "tree_cover_mean": ("Độ che phủ tán rừng", "%", "neutral"),
    "slope_mean": ("Độ dốc địa hình trung bình", "°", "neutral"),
    "vietnam_fraction": ("Tỷ lệ diện tích đất liền Việt Nam", "", "neutral"),
    "sin_doy": ("Chu kỳ mùa vụ theo năm (sin DOY)", "", "neutral"),
    "cos_doy": ("Chu kỳ mùa vụ theo năm (cos DOY)", "", "neutral"),
    "lat_center": ("Vĩ độ địa lý của ô lưới", "°N", "neutral"),
    "lon_center": ("Kinh độ địa lý của ô lưới", "°E", "neutral"),
    "crop_ratio": ("Tỷ lệ đất nông nghiệp", "", "neutral"),
    "urban_ratio": ("Tỷ lệ đất đô thị", "", "neutral"),
    "shrub_ratio": ("Tỷ lệ cây bụi", "", "neutral"),
    "grass_ratio": ("Tỷ lệ đồng cỏ", "", "neutral"),
    "elevation_mean": ("Độ cao địa hình trung bình", "m", "neutral"),
}


@dataclass(frozen=True)
class CellExplanation:
    """Kết quả phân tích XAI cho một ô lưới cụ thể."""

    base_log_odds: float
    predicted_log_odds: float
    top_drivers: List[Dict[str, object]]


def _format_driver_sentence(
    feature_name: str,
    label_vi: str,
    unit: str,
    raw_val: Optional[float],
    shap_val: float,
) -> str:
    is_risk_up = shap_val >= 0.0
    impact = (
        "đẩy tăng mạnh nguy cơ cháy"
        if is_risk_up and abs(shap_val) >= 0.25
        else (
            "góp phần làm tăng nguy cơ cháy"
            if is_risk_up
            else (
                "kìm hãm đáng kể nguy cơ cháy"
                if abs(shap_val) >= 0.25
                else "hỗ trợ giảm nhẹ nguy cơ cháy"
            )
        )
    )
    if raw_val is None or not np.isfinite(raw_val):
        return f"{label_vi} đang thiếu dữ liệu quan sát, {impact}."

    val_str = f"{raw_val:.2f}{(' ' + unit) if unit else ''}".strip()
    if feature_name == "ffmc" and is_risk_up:
        return f"Khô hạn vật liệu cháy cao (FFMC = {raw_val:.1f}), vật liệu dễ bắt lửa và {impact}."
    if feature_name == "rh_min" and is_risk_up:
        return f"Độ ẩm không khí cực tiểu giảm sâu ({val_str}) làm khô thảm thực vật, {impact}."
    if feature_name == "rain_3d" and not is_risk_up:
        return f"Lượng mưa tích lũy ({val_str}) giúp tăng ẩm vật liệu cháy và {impact}."
    return f"{label_vi} ở mức {val_str} {impact} (SHAP {shap_val:+.3f})."


def explain_cell_treeshap(
    bundle: MultiModalBundle,
    x_row_23: np.ndarray,
    top_k: int = 4,
) -> CellExplanation:
    """Tính TreeSHAP từ `lgbm_model.booster_.predict(..., pred_contrib=True)` cho 1 ô lưới."""
    raw_arr = np.asarray(x_row_23, dtype=np.float32).ravel()
    n_expected = len(bundle.weather_feature_cols)
    if len(raw_arr) < n_expected:
        padded = np.zeros(n_expected, dtype=np.float32)
        padded[: len(raw_arr)] = raw_arr
        raw_arr = padded
    elif len(raw_arr) > n_expected:
        raw_arr = raw_arr[:n_expected]

    x_2d = raw_arr.reshape(1, -1)
    contrib = np.asarray(
        bundle.weather_model.lgbm_model.booster_.predict(x_2d, pred_contrib=True),
        dtype=np.float64,
    )[0]

    feat_contribs = contrib[:-1]
    base_log_odds = float(contrib[-1])
    pred_log_odds = float(feat_contribs.sum() + base_log_odds)

    top_indices = np.argsort(np.abs(feat_contribs))[::-1][:top_k]
    drivers: List[Dict[str, object]] = []
    for idx in top_indices:
        fname = bundle.weather_feature_cols[int(idx)]
        shap_val = float(feat_contribs[int(idx)])
        raw_scalar = float(raw_arr[int(idx)])
        raw_val: Optional[float] = round(raw_scalar, 4) if np.isfinite(raw_scalar) else None
        label_vi, unit, _ = FEATURE_META_VI.get(fname, (fname, "", "neutral"))
        drivers.append(
            {
                "feature": fname,
                "label_vi": label_vi,
                "raw_value": raw_val,
                "shap_contribution": round(shap_val, 5),
                "direction": "Tăng nguy cơ" if shap_val >= 0.0 else "Giảm nguy cơ",
                "explanation_vi": _format_driver_sentence(fname, label_vi, unit, raw_val, shap_val),
            }
        )

    return CellExplanation(
        base_log_odds=round(base_log_odds, 5),
        predicted_log_odds=round(pred_log_odds, 5),
        top_drivers=drivers,
    )
