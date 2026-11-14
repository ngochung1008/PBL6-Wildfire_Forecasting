"""src/backend/services/forecast/explainer.py
--------------------------------------------
Giải thích quyết định mô hình AI (XAI) bằng cơ chế TreeSHAP gốc của LightGBM (`pred_contrib=True`),
trích xuất Top 4 yếu tố tác động mạnh nhất và chuyển ngữ sang giải thích nghiệp vụ tiếng Việt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.backend.core.model_registry import ModelBundle

# (Nhãn hiển thị tiếng Việt, đơn vị đo, hướng làm tăng nguy cơ cháy: "high" | "low" | "neutral")
FEATURE_META_VI: Dict[str, Tuple[str, str, str]] = {
    "rh_min": ("Độ ẩm không khí cực tiểu (RH min)", "%", "low"),
    "ffmc": ("Chỉ số khô hạn vật liệu cháy nhỏ (FFMC)", "", "high"),
    "vpd_mean": ("Chênh lệch áp suất hơi bão hòa (VPD)", "kPa", "high"),
    "dswrf": ("Bức xạ mặt trời xuống bề mặt", "W/m²", "high"),
    "tcdc_mean": ("Độ che phủ mây trung bình", "%", "low"),
    "rain_3d": ("Tổng lượng mưa 3 ngày", "mm", "low"),
    "rain_9d_sum": ("Tổng lượng mưa 9 ngày", "mm", "low"),
    "t2m_max_7d": ("Nhiệt độ tối đa 7 ngày", "°C", "high"),
    "days_since_fire": ("Số ngày kể từ lần cháy gần nhất", "ngày", "low"),
    "fire_prev_30d": ("Mật độ cháy lịch sử 30 ngày qua", "điểm", "high"),
    "fire_history_7d": ("Điểm cháy tích lũy 7 ngày trước", "điểm", "high"),
    "fire_history_3d": ("Điểm cháy tích lũy 3 ngày trước", "điểm", "high"),
    "fire_days_3d": ("Số ngày có cháy trong 3 ngày qua", "ngày", "high"),
    "fire_days_7d": ("Số ngày có cháy trong 7 ngày qua", "ngày", "high"),
    "fire_days_14d": ("Số ngày có cháy trong 14 ngày qua", "ngày", "high"),
    "fire_frp_max_7d": ("Công suất bức xạ lửa cực đại 7 ngày (FRP)", "MW", "high"),
    "nonforest_fire_7d": ("Điểm cháy ngoài đất rừng 7 ngày", "điểm", "high"),
    "lowconf_fire_7d": ("Cảnh báo cháy độ tin cậy thấp 7 ngày", "điểm", "high"),
    "neighbor_fire_prev_3d": ("Điểm cháy tại vùng lân cận 3 ngày trước", "điểm", "high"),
    "neighbor_rh_min_mean": ("Độ ẩm cực tiểu trung bình vùng lân cận", "%", "low"),
    "neighbor_fire_7d": ("Tần suất cháy lân cận 7 ngày", "ngày", "high"),
    "neighbor_pixels_3d": ("Mật độ điểm cháy lân cận 3 ngày", "điểm", "high"),
    "regional_fire_7d": ("Hoạt động cháy cấp tiểu vùng (bán kính ~55km)", "ngày", "high"),
    "neighbor_ffmc_mean": ("Chỉ số khô hạn FFMC trung bình vùng lân cận", "", "high"),
    "rh_min_rolling_3d_mean": ("Độ ẩm cực tiểu trung bình 3 ngày", "%", "low"),
    "rh_min_rolling_7d_mean": ("Độ ẩm cực tiểu trung bình 7 ngày", "%", "low"),
    "rh_drop_vs_7d": ("Biến động độ ẩm so với nền 7 ngày", "%", "low"),
    "vpd_rolling_3d_mean": ("Chênh lệch áp suất hơi VPD trung bình 3 ngày", "kPa", "high"),
    "ffmc_rolling_3d_mean": ("Chỉ số FFMC trung bình 3 ngày", "", "high"),
    "aridity_index": ("Chỉ số khô hạn tổng hợp (VPD × FFMC / RH)", "", "high"),
    "active_fire_persistence": ("Chỉ số duy trì & bùng phát cháy tích hợp", "", "high"),
    "neighbor_spread_risk": ("Nguy cơ cháy lan từ vùng tiếp giáp", "", "high"),
    "gfa_climatology": ("Tần suất cháy khí hậu nhiều năm (GFA)", "", "high"),
    "forest_loss_ratio_2001_2020": ("Tỷ lệ mất rừng giai đoạn 2001–2020", "", "neutral"),
    "tree_cover_mean": ("Độ che phủ tán rừng", "%", "neutral"),
    "slope_mean": ("Độ dốc địa hình trung bình", "°", "neutral"),
    "vietnam_fraction": ("Tỷ lệ diện tích đất liền Việt Nam", "", "neutral"),
    "sin_doy": ("Chu kỳ mùa vụ theo năm (sin DOY)", "", "neutral"),
    "cos_doy": ("Chu kỳ mùa vụ theo năm (cos DOY)", "", "neutral"),
    "lat_center": ("Vĩ độ địa lý của ô lưới", "°N", "neutral"),
    "lon_center": ("Kinh độ địa lý của ô lưới", "°E", "neutral"),
}


@dataclass(frozen=True)
class CellExplanation:
    """Kết quả phân tích XAI cho một ô lưới cụ thể."""

    base_log_odds: float
    predicted_log_odds: float
    top_drivers: List[Dict[str, object]]


def _resolve_feature_meta(feature_name: str) -> Tuple[str, str, str]:
    """Lấy nhãn tiếng Việt cho cả 41 biến tĩnh và 10 biến động học (`_d1`, `_d3`)."""
    if feature_name in FEATURE_META_VI:
        return FEATURE_META_VI[feature_name]
    if feature_name.endswith("_d1"):
        base = feature_name[:-3]
        base_label, _, high_dir = FEATURE_META_VI.get(base, (base, "", "neutral"))
        return f"Biến động 24h của {base_label}", "σ", high_dir
    if feature_name.endswith("_d3"):
        base = feature_name[:-3]
        base_label, _, high_dir = FEATURE_META_VI.get(base, (base, "", "neutral"))
        return f"Biến động 3 ngày của {base_label}", "σ", high_dir
    return feature_name, "", "neutral"


def _format_driver_sentence(
    feature_name: str,
    label_vi: str,
    unit: str,
    raw_val: Optional[float],
    shap_val: float,
) -> str:
    """Sinh câu giải thích nghiệp vụ dễ hiểu cho kiểm lâm và doanh nghiệp."""
    is_risk_up = shap_val >= 0.0
    impact = "đẩy tăng mạnh nguy cơ cháy" if is_risk_up and abs(shap_val) >= 0.25 else (
        "góp phần làm tăng nguy cơ cháy" if is_risk_up else (
            "kìm hãm đáng kể nguy cơ cháy" if abs(shap_val) >= 0.25 else "hỗ trợ giảm nhẹ nguy cơ cháy"
        )
    )

    if raw_val is None or not np.isfinite(raw_val):
        return f"{label_vi} đang thiếu dữ liệu quan sát vệ tinh (dùng nhánh định tuyến mặc định), {impact}."

    val_str = f"{raw_val:.2f}{(' ' + unit) if unit else ''}".strip()
    if feature_name in ("ffmc", "ffmc_rolling_3d_mean") and is_risk_up:
        return f"Khô hạn vật liệu cháy cao (FFMC = {raw_val:.1f}), vật liệu dễ bắt lửa và {impact}."
    if feature_name in ("rh_min", "rh_min_rolling_3d_mean", "rh_min_rolling_7d_mean", "neighbor_rh_min_mean") and is_risk_up:
        return f"Độ ẩm không khí cực tiểu giảm sâu ({val_str}) làm khô lớp thảm thực vật, {impact}."
    if feature_name in ("neighbor_fire_prev_3d", "neighbor_fire_7d", "neighbor_pixels_3d", "neighbor_spread_risk") and is_risk_up:
        return f"Ghi nhận điểm cháy tại các ô lân cận ({val_str}), cảnh báo nguy cơ cháy lan sang khu vực."
    if feature_name in ("rain_3d", "rain_9d_sum") and not is_risk_up:
        return f"Lượng mưa tích lũy ({val_str}) giúp tăng ẩm vật liệu cháy và {impact}."

    return f"{label_vi} ở mức {val_str} {impact} (SHAP {shap_val:+.3f})."


def explain_cell_treeshap(
    bundle: ModelBundle,
    x_row_51: np.ndarray,
    top_k: int = 4,
) -> CellExplanation:
    """Tính TreeSHAP trung bình qua toàn bộ các booster trong ensemble cho 1 ô lưới."""
    x_2d = np.asarray(x_row_51, dtype=np.float32).reshape(1, -1)
    contrib_acc = np.zeros(x_2d.shape[1] + 1, dtype=np.float64)
    for clf in bundle.models:
        contrib_acc += np.asarray(clf.booster_.predict(x_2d, pred_contrib=True), dtype=np.float64)[0]
    contrib_avg = contrib_acc / float(len(bundle.models))

    feat_contribs = contrib_avg[:-1]
    base_log_odds = float(contrib_avg[-1])
    pred_log_odds = float(feat_contribs.sum() + base_log_odds)

    top_indices = np.argsort(np.abs(feat_contribs))[::-1][:top_k]
    drivers: List[Dict[str, object]] = []
    for idx in top_indices:
        fname = bundle.lightgbm_feature_cols[int(idx)]
        shap_val = float(feat_contribs[int(idx)])
        raw_scalar = float(x_row_51[int(idx)])
        raw_val: Optional[float] = round(raw_scalar, 4) if np.isfinite(raw_scalar) else None
        label_vi, unit, _ = _resolve_feature_meta(fname)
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
