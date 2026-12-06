"""services/api/services/forecast/explainer.py
---------------------------------------------
Giải thích quyết định mô hình AI (XAI) bằng cơ chế TreeSHAP gốc của LightGBM (`pred_contrib=True`)
trên đủ 87 đặc trưng vật lý, khí dung CAMS & giao thông bìa rừng OSM của `weather_forecaster_010_prod.joblib`,
trích xuất Top 4 nguyên nhân tác động mạnh nhất cho từng ô lưới `0.10°`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from services.api.core.model_registry import MultiModalBundle

FEATURE_META_VI: Dict[str, Tuple[str, str, str]] = {
    "rh_min": ("Độ ẩm không khí cực tiểu (RH min)", "%", "low"),
    "ffmc": ("Chỉ số khô hạn vật liệu cháy nhỏ (FFMC)", "", "high"),
    "ffmc_mean_7d": ("FFMC trung bình 7 ngày", "", "high"),
    "ffmc_max_7d": ("FFMC cực đại 7 ngày", "", "high"),
    "dmc": ("Chỉ số độ ẩm tầng thảm mục trung bình (DMC)", "", "high"),
    "dmc_mean_14d": ("DMC tích lũy trung bình 14 ngày", "", "high"),
    "dc": ("Chỉ số khô hạn đất sâu (DC)", "", "high"),
    "dc_mean_14d": ("DC tích lũy trung bình 14 ngày", "", "high"),
    "isi": ("Chỉ số tốc độ cháy lan ban đầu (ISI)", "", "high"),
    "bui": ("Chỉ số tích tụ vật liệu cháy (BUI)", "", "high"),
    "fwi": ("Chỉ số thời tiết cháy rừng (FWI)", "", "high"),
    "fwi_mean_7d": ("FWI trung bình 7 ngày", "", "high"),
    "fwi_max_7d": ("FWI cực đại 7 ngày", "", "high"),
    "fwi_mean_14d": ("FWI trung bình 14 ngày", "", "high"),
    "fwi_max_14d": ("FWI cực đại 14 ngày", "", "high"),
    "fwi_trend_3d": ("Xu hướng biến thiên FWI 3 ngày", "", "high"),
    "fwi_x_fuel": ("Tương tác FWI × Mật độ nhiên liệu rừng", "", "high"),
    "vpd_mean": ("Chênh lệch áp suất hơi bão hòa TB (VPD)", "kPa", "high"),
    "vpd_max_kpa": ("Áp suất hơi bão hòa cực đại (VPD max)", "kPa", "high"),
    "vpd_mean_7d": ("VPD trung bình 7 ngày", "kPa", "high"),
    "vpd_max_7d": ("VPD cực đại 7 ngày", "kPa", "high"),
    "vpd_x_fuel": ("Tương tác khô hạn VPD × Nhiên liệu rừng", "", "high"),
    "vpd_x_dry_days": ("Tương tác VPD × Chuỗi ngày khô hạn", "", "high"),
    "t2m_max": ("Nhiệt độ tối đa trong ngày (Tmax)", "°C", "high"),
    "t2m_mean": ("Nhiệt độ trung bình ngày", "°C", "high"),
    "t2m_max_7d": ("Nhiệt độ tối đa 7 ngày", "°C", "high"),
    "delta_t2m_3d": ("Biến thiên nhiệt độ 3 ngày qua", "°C", "high"),
    "delta_rh_3d": ("Biến thiên độ ẩm 3 ngày qua", "%", "low"),
    "wind_kmh": ("Tốc độ gió cực đại 10m", "km/h", "high"),
    "ssrd_wm2": ("Bức xạ mặt trời xuống bề mặt (SSRD)", "W/m²", "high"),
    "rain_mm": ("Lượng mưa ngày hiện tại", "mm", "low"),
    "rain_3d": ("Tổng lượng mưa 3 ngày", "mm", "low"),
    "rain_7d": ("Tổng lượng mưa 7 ngày", "mm", "low"),
    "rain_14d": ("Tổng lượng mưa 14 ngày", "mm", "low"),
    "rain_30d": ("Tổng lượng mưa 30 ngày", "mm", "low"),
    "rain_sum_7d": ("Lượng mưa tích lũy 7 ngày", "mm", "low"),
    "rain_sum_14d": ("Lượng mưa tích lũy 14 ngày", "mm", "low"),
    "rain_sum_30d": ("Lượng mưa tích lũy 30 ngày", "mm", "low"),
    "rain_deficit_7d": ("Thâm hụt mưa 7 ngày so với nền khí hậu", "mm", "high"),
    "rain_deficit_14d": ("Thâm hụt mưa 14 ngày so với nền khí hậu", "mm", "high"),
    "rain_deficit_30d": ("Thâm hụt mưa 30 ngày so với nền khí hậu", "mm", "high"),
    "consecutive_dry_days": ("Số ngày khô hạn liên tiếp không mưa", "ngày", "high"),
    "aridity_index": ("Chỉ số khô hạn khí hậu", "", "high"),
    "cloud_obscured": ("Cờ mây che phủ / ẩm cao", "", "low"),
    "days_since_fire": ("Số ngày kể từ lần cháy gần nhất", "ngày", "low"),
    "fire_prev_30d": ("Mật độ cháy lịch sử 30 ngày qua", "điểm", "high"),
    "fire_self_1d": ("Điểm nóng tại ô lưới ngày hôm qua (t-1)", "điểm", "high"),
    "fire_self_3d": ("Quán tính cháy tại ô lưới 3 ngày qua", "điểm", "high"),
    "fire_self_7d": ("Quán tính cháy tại ô lưới 7 ngày qua", "điểm", "high"),
    "fire_momentum_3d_vs_30d": ("Động lượng bùng phát cháy (3d vs 30d)", "", "high"),
    "neighbor_3x3_fire_lag1_3d": ("Lan truyền cháy vùng kề 3×3 (lag 1–3d)", "điểm", "high"),
    "neighbor_3x3_fire_lag1_7d": ("Lan truyền cháy vùng kề 3×3 (lag 1–7d)", "điểm", "high"),
    "seasonal_fire_climatology": ("Tần suất cháy khí hậu theo mùa & ô 0.10°", "", "high"),
    "oni": ("Chỉ số El Niño / La Niña (ONI)", "°C", "high"),
    "oni_lag1m": ("Chỉ số ENSO ONI trễ 1 tháng", "°C", "high"),
    "forest_ratio": ("Tỷ lệ che phủ rừng (WorldCover 10m)", "", "high"),
    "dense_forest_ratio": ("Tỷ lệ rừng tự nhiên tán dày 10m", "", "high"),
    "surface_fuel_ratio": ("Tỷ lệ thảm thực bì/trảng cỏ dễ bén lửa", "", "high"),
    "fuel_ratio": ("Tổng tỷ lệ vật liệu cháy rừng", "", "high"),
    "fuel_prob_mean": ("Xác suất vật liệu cháy từ SegFormer", "", "high"),
    "hansen_loss_post2021_ratio": ("Tỷ lệ biến động tán rừng sau 2021 (Hansen 30m)", "", "high"),
    "is_forest_eligible": ("Điều kiện ngưỡng nhiên liệu lâm nghiệp", "", "high"),
    "elevation_mean": ("Độ cao địa hình trung bình", "m", "neutral"),
    "slope_mean": ("Độ dốc địa hình trung bình", "°", "neutral"),
    "population": ("Tổng dân số trong ô lưới 0.10°", "người", "neutral"),
    "population_density_km2": ("Mật độ dân số quanh vùng rừng", "người/km²", "neutral"),
    "population_log": ("Mật độ dân số (log)", "", "neutral"),
    "road_length_km": ("Tổng chiều dài đường giao thông OSM", "km", "high"),
    "road_segment_count": ("Số đoạn tuyến giao thông OSM", "đoạn", "high"),
    "road_density_km_per_km2": ("Mật độ đường giao thông OSM", "km/km²", "high"),
    "forest_access_road_density": ("Mật độ đường dân sinh xuyên rừng", "km/km²", "high"),
    "forest_edge_interface": ("Chỉ số vùng đệm giao thoa bìa rừng (WUI)", "", "high"),
    "forest_edge_road_density": ("Mật độ đường giao thông sát bìa rừng OSM", "km/km²", "high"),
    "forest_edge_access_road_density": ("Mật độ đường mòn tiếp cận bìa rừng", "km/km²", "high"),
    "forest_interior_road_density": ("Mật độ đường lâm nghiệp nội khu", "km/km²", "high"),
    "road_edge_x_vpd": ("Tương tác Đường bìa rừng × Khô hạn VPD", "", "high"),
    "road_dist_km": ("Khoảng cách tới đường giao thông gần nhất", "km", "low"),
    "pm2_5_mean": ("Nồng độ bụi mịn PM2.5 trung bình ngày (CAMS)", "µg/m³", "high"),
    "pm2_5_max": ("Nồng độ bụi mịn PM2.5 cực đại ngày (CAMS)", "µg/m³", "high"),
    "pm10_mean": ("Nồng độ bụi PM10 trung bình ngày (CAMS)", "µg/m³", "high"),
    "co_ugm3_mean": ("Nồng độ khí CO tầng mặt (CAMS Copernicus)", "µg/m³", "high"),
    "aod_mean": ("Độ dày quang học khí dung AOD 550nm (CAMS)", "", "high"),
    "pm25_pm10_ratio": ("Tỷ số hạt mịn khói sinh khối PM2.5/PM10", "", "high"),
    "pm2_5_anom_7d": ("Dị thường bụi mịn PM2.5 so với 7 ngày trước", "µg/m³", "high"),
    "co_anom_7d": ("Dị thường khí CO so với 7 ngày trước", "µg/m³", "high"),
    "aod_anom_7d": ("Dị thường độ dày khí dung AOD 7 ngày", "", "high"),
    "pm25_z": ("Điểm chuẩn hóa Z-score PM2.5", "σ", "high"),
    "co_z": ("Điểm chuẩn hóa Z-score khí CO", "σ", "high"),
    "aod_z": ("Điểm chuẩn hóa Z-score AOD", "σ", "high"),
    "cams_smoke_index": ("Chỉ số khói sinh khối tổng hợp CAMS", "", "high"),
    "sin_doy": ("Chu kỳ mùa vụ theo năm (sin DOY)", "", "neutral"),
    "cos_doy": ("Chu kỳ mùa vụ theo năm (cos DOY)", "", "neutral"),
    "month": ("Tháng trong năm", "", "neutral"),
    "is_dry_season_vn": ("Cờ mùa khô sinh thái Việt Nam", "", "high"),
    "lat_center": ("Vĩ độ tâm ô lưới 0.10°", "°N", "neutral"),
    "lon_center": ("Kinh độ tâm ô lưới 0.10°", "°E", "neutral"),
    "grid_lat": ("Vĩ độ địa lý của ô lưới", "°N", "neutral"),
    "grid_lon": ("Kinh độ địa lý của ô lưới", "°E", "neutral"),
    "ecoregion_code": ("Mã vùng sinh thái lâm nghiệp Việt Nam", "", "neutral"),
    "ecoregion_id": ("Mã vùng sinh thái Việt Nam", "", "neutral"),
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
            else ("kìm hãm đáng kể nguy cơ cháy" if abs(shap_val) >= 0.25 else "hỗ trợ giảm nhẹ nguy cơ cháy")
        )
    )
    if raw_val is None or not np.isfinite(raw_val):
        return f"{label_vi} đang thiếu dữ liệu quan sát, {impact}."

    val_str = f"{raw_val:.2f}{(' ' + unit) if unit else ''}".strip()
    if feature_name in ("ffmc", "ffmc_max_7d", "ffmc_mean_7d") and is_risk_up:
        return f"Khô hạn vật liệu cháy cao ({feature_name.upper()} = {raw_val:.1f}), thực bì dễ bắt lửa và {impact}."
    if feature_name == "rh_min" and is_risk_up:
        return f"Độ ẩm không khí cực tiểu giảm sâu ({val_str}) làm khô thảm thực vật, {impact}."
    if feature_name in ("vpd_max_kpa", "vpd_mean", "vpd_max_7d", "vpd_mean_7d") and is_risk_up:
        return f"Thâm hụt áp suất hơi bão hòa cao ({val_str}) hút ẩm nhanh từ thảm mục, {impact}."
    if feature_name in ("rain_mm", "rain_3d", "rain_sum_7d", "rain_sum_14d", "rain_sum_30d") and not is_risk_up:
        return f"Lượng mưa tích lũy ({val_str}) giúp giữ ẩm vật liệu cháy và {impact}."
    if feature_name in ("forest_edge_road_density", "road_edge_x_vpd", "forest_access_road_density") and is_risk_up:
        return f"Mật độ đường giao thông sát bìa rừng cao ({val_str}) làm tăng nguy cơ bắt lửa do hoạt động con người và {impact}."
    if feature_name in ("pm2_5_mean", "pm2_5_max", "aod_mean", "cams_smoke_index", "co_ugm3_mean") and is_risk_up:
        return f"Khí dung vệ tinh CAMS ({val_str}) ghi nhận dấu hiệu khói sinh khối tích tụ và {impact}."
    if feature_name in ("neighbor_3x3_fire_lag1_3d", "neighbor_3x3_fire_lag1_7d", "fire_self_1d", "fire_self_3d") and is_risk_up:
        return f"Quán tính điểm nóng gần đây ({val_str}) cho thấy hoạt động đốt/cháy đang lan trong vùng và {impact}."
    return f"{label_vi} ở mức {val_str} {impact} (SHAP {shap_val:+.3f})."


def explain_cell_treeshap(
    bundle: MultiModalBundle,
    x_row: np.ndarray,
    top_k: int = 4,
) -> CellExplanation:
    """Tính TreeSHAP từ `lgbm_model.booster_.predict(..., pred_contrib=True)` trên đủ 87 đặc trưng."""
    raw_arr = np.asarray(x_row, dtype=np.float32).ravel()
    n_expected = len(bundle.weather_feature_cols)
    if len(raw_arr) != n_expected:
        raise ValueError(
            f"Vector đặc trưng TreeSHAP có {len(raw_arr)} chiều, không khớp {n_expected} cột của weather_forecaster_010_prod.joblib."
        )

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
