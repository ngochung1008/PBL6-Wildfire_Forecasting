"""
src/analytics/nowcasting/fire_spread_nowcast.py
-----------------------------------------------
[Analytics > Nowcasting: Động cơ Dự báo Cực ngắn 30 phút - 120 phút]

Mô hình hóa động lực học bùng phát và lan truyền ngọn lửa tức thời:
- Phân giải thời gian: 30 phút, 60 phút, 90 phút, 120 phút (+30m, +60m, +90m, +120m).
- Áp dụng phương trình Rothermel kết hợp elip lan truyền theo vector gió ECMWF/GFS (u10, v10)
  và độ dốc địa hình (Slope).
- Tính toán:
  1. Tốc độ lan truyền ngọn lửa R (Rate of Spread, m/min)
  2. Chiều dài ngọn lửa L_f (Flame Length, m)
  3. Cường độ đường ranh cháy I_B (Byram's Fireline Intensity, kW/m)
  4. Đa giác elip chu vi vết cháy lan sau 30, 60, 90, 120 phút.
"""

import math
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd


class WildfireNowcastEngine:
    """Động cơ dự báo bùng phát và lan truyền đám cháy cực ngắn (30m - 120m)."""

    def __init__(self):
        pass

    @staticmethod
    def interpolate_30min_weather(
        weather_hourly: Dict[str, List[float]],
        hours_ahead: int = 2
    ) -> List[Dict[str, float]]:
        """
        Nội suy chuỗi thời tiết từ độ chia 1 giờ sang độ chia 30 phút (0m, 30m, 60m, 90m, 120m).
        Sử dụng nội suy tuyến tính bảo toàn vật lý (Conserving Linear Spline).
        """
        temps = weather_hourly.get("ecmwf_temp", [30.0, 31.0, 32.0])
        u_winds = weather_hourly.get("ecmwf_wind_u", [2.0, 2.5, 3.0])
        v_winds = weather_hourly.get("ecmwf_wind_v", [1.0, 1.5, 2.0])

        steps_30m = []
        # Tạo 5 mốc thời gian: 0m, +30m, +60m, +90m, +120m
        for step_idx in range(5):
            t_hour = step_idx * 0.5  # 0.0, 0.5, 1.0, 1.5, 2.0
            h0 = int(math.floor(t_hour))
            h1 = min(h0 + 1, len(temps) - 1)
            frac = t_hour - h0

            # Nội suy các biến khí quyển
            t_interp = temps[h0] + frac * (temps[h1] - temps[h0]) if h1 < len(temps) else temps[-1]
            u_interp = u_winds[h0] + frac * (u_winds[h1] - u_winds[h0]) if h1 < len(u_winds) else u_winds[-1]
            v_interp = v_winds[h0] + frac * (v_winds[h1] - v_winds[h0]) if h1 < len(v_winds) else v_winds[-1]

            wind_speed = math.sqrt(u_interp**2 + v_interp**2)
            wind_heading_deg = (math.degrees(math.atan2(u_interp, v_interp)) + 360) % 360

            steps_30m.append({
                "minute_offset": int(step_idx * 30),
                "label": f"+{int(step_idx * 30)} phút" if step_idx > 0 else "Hiện tại (0m)",
                "temp_c": round(t_interp, 1),
                "wind_speed_ms": round(wind_speed, 2),
                "wind_speed_kmh": round(wind_speed * 3.6, 1),
                "wind_u": round(u_interp, 2),
                "wind_v": round(v_interp, 2),
                "wind_heading_deg": round(wind_heading_deg, 1)
            })

        return steps_30m

    @staticmethod
    def compute_rothermel_spread(
        wind_speed_ms: float,
        slope_pct: float = 15.0,  # Độ dốc địa hình (%)
        fuel_moisture_pct: float = 10.0,  # Độ ẩm thảm mục (%)
        fuel_load_kg_m2: float = 0.6  # Tải lượng thực bì khô (kg/m2)
    ) -> Dict[str, float]:
        """
        Phương trình Rothermel tính toán tốc độ lan truyền ngọn lửa R (Rate of Spread):
        R = R_0 * (1 + Phi_W + Phi_S)
        """
        # 1. Tốc độ cơ bản theo độ ẩm vật liệu cháy R_0 (m/min)
        # Độ ẩm dập tắt ngọn lửa (extinction moisture) ~ 25%
        m_f = max(2.0, min(24.0, fuel_moisture_pct)) / 100.0
        r_0 = 0.45 * (1.0 - 2.59 * m_f + 5.11 * (m_f**2) - 3.52 * (m_f**3))

        # 2. Hệ số khuếch đại gió Phi_W
        u_mid = wind_speed_ms * 3.28084 * 60.0  # chuyển sang ft/min
        phi_w = 0.04 * (u_mid ** 0.65) if u_mid > 0 else 0.0

        # 3. Hệ số khuếch đại độ dốc Phi_S (lửa bốc lên dốc nhanh gấp bội)
        phi_s = 5.275 * ((slope_pct / 100.0) ** 2)

        # 4. Tốc độ lan truyền đầu ngọn lửa R_forward (m/phút)
        r_forward = r_0 * (1.0 + phi_w + phi_s)
        r_forward = max(0.2, min(45.0, r_forward))  # giới hạn vật lý 0.2 -> 45 m/min

        # 5. Cường độ nhiệt Byram (kW/m): I_B = H * w * R (H ~ 18,000 kJ/kg nhiệt trị gỗ)
        h_heat = 18000.0  # kJ/kg
        w_eff = fuel_load_kg_m2  # kg/m2
        r_ms = r_forward / 60.0  # m/s
        fireline_intensity = h_heat * w_eff * r_ms  # kW/m

        # 6. Chiều dài ngọn lửa L_f (m)
        flame_length = 0.0775 * (fireline_intensity ** 0.46)

        return {
            "rate_of_spread_m_per_min": round(r_forward, 2),
            "rate_of_spread_km_per_h": round(r_forward * 0.06, 2),
            "fireline_intensity_kw_m": round(fireline_intensity, 1),
            "flame_length_m": round(flame_length, 2),
            "phi_wind": round(phi_w, 2),
            "phi_slope": round(phi_s, 2)
        }

    @classmethod
    def simulate_perimeter_nowcast(
        cls,
        start_lat: float,
        start_lon: float,
        weather_steps: List[Dict[str, float]],
        slope_pct: float = 12.0
    ) -> List[Dict[str, Any]]:
        """
        Mô phỏng chu vi elip vết cháy lan trong 30, 60, 90, 120 phút.
        Tọa độ elip được tính từ vector gió u, v tại từng mốc thời gian.
        """
        nowcast_timeline = []

        cumulative_distance_m = 0.0

        for step in weather_steps:
            dt_min = step["minute_offset"]
            wind_speed = step["wind_speed_ms"]
            heading = step["wind_heading_deg"]

            # Tính toán Rothermel
            spread = cls.compute_rothermel_spread(wind_speed, slope_pct=slope_pct)
            r_min = spread["rate_of_spread_m_per_min"]

            if dt_min > 0:
                cumulative_distance_m += r_min * 30.0  # lan thêm trong 30 phút

            # Bán kính elip lan truyền
            major_axis_m = max(20.0, cumulative_distance_m)
            # Tỷ lệ dài/rộng elip (Length-to-Breadth ratio) theo vận tốc gió
            lb_ratio = max(1.1, min(4.5, 1.0 + 0.25 * wind_speed))
            minor_axis_m = major_axis_m / lb_ratio

            # Dịch tâm elip theo hướng gió
            # 1 độ vĩ ~ 111,000m; 1 độ kinh ~ 111,000m * cos(lat)
            lat_rad = math.radians(start_lat)
            head_rad = math.radians(heading)

            offset_lat = (major_axis_m * 0.5 * math.cos(head_rad)) / 111000.0
            offset_lon = (major_axis_m * 0.5 * math.sin(head_rad)) / (111000.0 * math.cos(lat_rad))

            center_lat = start_lat + offset_lat
            center_lon = start_lon + offset_lon

            # Diện tích cháy dự kiến (Hecta)
            area_ha = (math.pi * major_axis_m * minor_axis_m) / 10000.0

            nowcast_timeline.append({
                "minute": dt_min,
                "label": step["label"],
                "center_lat": round(center_lat, 5),
                "center_lon": round(center_lon, 5),
                "major_axis_m": round(major_axis_m, 1),
                "minor_axis_m": round(minor_axis_m, 1),
                "heading_deg": round(heading, 1),
                "area_burned_ha": round(area_ha, 2),
                "flame_length_m": spread["flame_length_m"],
                "rate_of_spread_kmh": spread["rate_of_spread_km_per_h"],
                "intensity_kw_m": spread["fireline_intensity_kw_m"],
                "weather": step
            })

        return nowcast_timeline
