"""
src/analytics/daily_forecast_pipeline.py
-----------------------------------------
[Analytics > Daily Forecast Pipeline: Tự động Dự báo Rủi ro Cháy rừng 7 Ngày Tới]
Quy trình thực thi chuẩn khoa học:
1. Đọc danh sách tọa độ (Lat, Lon) trung tâm 63 tỉnh thành từ GeoJSON chuẩn (GADM v4.1 Level 1).
2. Truy vấn Open-Meteo Forecast API lấy dự báo khí tượng thời gian thực 7 ngày tới (Daily NWP).
3. Sử dụng Động cơ Vật lý FWIEngine tính toán chỉ số Canadian FWI và phân cấp nguy cơ cháy rừng (Cấp 1-5 theo Cục Kiểm Lâm Việt Nam).
4. Xuất kết quả dự báo ra storage/processed/forecast_vietnam_7days.json theo định dạng chuẩn hóa.
"""

import sys
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config.settings import PROCESSED_DATA_DIR, GIS_DATA_DIR
from src.analytics.physics_fwi.fwi_engine import FWIEngine

# Đường dẫn mặc định
DEFAULT_GEOJSON_PATH = GIS_DATA_DIR / "vietnam_provinces_63.geojson"
DEFAULT_OUTPUT_PATH = PROCESSED_DATA_DIR / "forecast_vietnam_7days.json"

# Bảng chuẩn hóa tên 63 Tỉnh/Thành phố Việt Nam từ mã định danh GADM
PROVINCE_DISPLAY_NAMES: Dict[str, str] = {
    "AnGiang": "An Giang",
    "BàRịa-VũngTàu": "Bà Rịa - Vũng Tàu",
    "BắcGiang": "Bắc Giang",
    "BắcKạn": "Bắc Kạn",
    "BạcLiêu": "Bạc Liêu",
    "BắcNinh": "Bắc Ninh",
    "BếnTre": "Bến Tre",
    "BìnhĐịnh": "Bình Định",
    "BìnhDương": "Bình Dương",
    "BìnhPhước": "Bình Phước",
    "BìnhThuận": "Bình Thuận",
    "CàMau": "Cà Mau",
    "CầnThơ": "Cần Thơ",
    "CaoBằng": "Cao Bằng",
    "ĐàNẵng": "Đà Nẵng",
    "ĐắkLắk": "Đắk Lắk",
    "ĐắkNông": "Đắk Nông",
    "ĐiệnBiên": "Điện Biên",
    "ĐồngNai": "Đồng Nai",
    "ĐồngTháp": "Đồng Tháp",
    "GiaLai": "Gia Lai",
    "HàGiang": "Hà Giang",
    "HàNam": "Hà Nam",
    "HàNội": "Hà Nội",
    "HàTĩnh": "Hà Tĩnh",
    "HảiDương": "Hải Dương",
    "HảiPhòng": "Hải Phòng",
    "HậuGiang": "Hậu Giang",
    "HồChíMinh": "TP. Hồ Chí Minh",
    "HoàBình": "Hòa Bình",
    "HòaBình": "Hòa Bình",
    "HưngYên": "Hưng Yên",
    "KhánhHòa": "Khánh Hòa",
    "KiênGiang": "Kiên Giang",
    "KonTum": "Kon Tum",
    "LaiChâu": "Lai Châu",
    "LâmĐồng": "Lâm Đồng",
    "LạngSơn": "Lạng Sơn",
    "LàoCai": "Lào Cai",
    "LongAn": "Long An",
    "NamĐịnh": "Nam Định",
    "NghệAn": "Nghệ An",
    "NinhBình": "Ninh Bình",
    "NinhThuận": "Ninh Thuận",
    "PhúThọ": "Phú Thọ",
    "PhúYên": "Phú Yên",
    "QuảngBình": "Quảng Bình",
    "QuảngNam": "Quảng Nam",
    "QuảngNgãi": "Quảng Ngãi",
    "QuảngNinh": "Quảng Ninh",
    "QuảngTrị": "Quảng Trị",
    "SócTrăng": "Sóc Trăng",
    "SơnLa": "Sơn La",
    "TâyNinh": "Tây Ninh",
    "TháiBình": "Thái Bình",
    "TháiNguyên": "Thái Nguyên",
    "ThanhHóa": "Thanh Hóa",
    "ThừaThiênHuế": "Thừa Thiên Huế",
    "TiềnGiang": "Tiền Giang",
    "TràVinh": "Trà Vinh",
    "TuyênQuang": "Tuyên Quang",
    "VĩnhLong": "Vĩnh Long",
    "VĩnhPhúc": "Vĩnh Phúc",
    "YênBái": "Yên Bái"
}


class DailyNWPForecastPipeline:
    """
    Pipeline tự động lấy dự báo thời tiết NWP từ Open-Meteo API
    và tính toán nguy cơ cháy rừng 7 ngày tới cho 63 tỉnh thành Việt Nam.
    """

    def __init__(
        self,
        geojson_path: Optional[Path] = None,
        output_path: Optional[Path] = None
    ):
        self.geojson_path = Path(geojson_path) if geojson_path else DEFAULT_GEOJSON_PATH
        self.output_path = Path(output_path) if output_path else DEFAULT_OUTPUT_PATH
        self.fwi_engine = FWIEngine()

    def load_provinces(self) -> List[Dict[str, Any]]:
        """Đọc danh sách tọa độ trung tâm và thông tin 63 tỉnh thành từ GeoJSON."""
        if not self.geojson_path.exists():
            raise FileNotFoundError(
                f"[!] Provincial GeoJSON not found at: {self.geojson_path}\n"
                f"    Please run `python scripts/download_provinces_63.py` first."
            )

        with open(self.geojson_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        features = data.get("features", [])
        if len(features) != 63:
            print(f"[!] Warning: GeoJSON contains {len(features)} features (expected 63).")

        provinces = []
        for feat in features:
            props = feat.get("properties", {})
            raw_name = props.get("NAME_1", "")
            gid_1 = props.get("GID_1", "")
            varname = props.get("VARNAME_1", "")

            # Ưu tiên tọa độ đã tính toán từ script tải GeoJSON
            lat = props.get("center_lat") or props.get("centroid_lat")
            lon = props.get("center_lon") or props.get("centroid_lon")

            # Fallback tính toán nếu chưa có trong properties
            if lat is None or lon is None:
                from shapely.geometry import shape
                geom = shape(feat["geometry"])
                rep_pt = geom.representative_point()
                lat = round(float(rep_pt.y), 4)
                lon = round(float(rep_pt.x), 4)

            display_name = PROVINCE_DISPLAY_NAMES.get(raw_name, raw_name)

            provinces.append({
                "gid_1": gid_1,
                "raw_name": raw_name,
                "name": display_name,
                "varname": varname,
                "lat": float(lat),
                "lon": float(lon)
            })

        return provinces

    def fetch_openmeteo_batch(
        self,
        provinces: List[Dict[str, Any]],
        forecast_days: int = 8
    ) -> List[Dict[str, Any]]:
        """
        Truy vấn Open-Meteo Forecast API theo lô (Batch Request).
        Lấy các biến khí tượng hàng ngày:
        - temperature_2m_max
        - relative_humidity_2m_min
        - precipitation_sum
        - wind_speed_10m_max
        """
        base_url = "https://api.open-meteo.com/v1/forecast"
        lat_str = ",".join(str(p["lat"]) for p in provinces)
        lon_str = ",".join(str(p["lon"]) for p in provinces)

        params = {
            "latitude": lat_str,
            "longitude": lon_str,
            "daily": "temperature_2m_max,relative_humidity_2m_min,precipitation_sum,wind_speed_10m_max",
            "timezone": "Asia/Bangkok",
            "forecast_days": forecast_days
        }

        print(f"[*] Querying Open-Meteo Forecast API for {len(provinces)} provinces (Batch API)...")
        headers = {"User-Agent": "WildfireForecastingVietnam/1.0"}

        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.get(base_url, params=params, headers=headers, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    # Open-Meteo trả về list khi truyền nhiều tọa độ, hoặc dict nếu 1 tọa độ
                    if isinstance(data, list):
                        return data
                    elif isinstance(data, dict):
                        return [data]
                else:
                    print(f"  [!] HTTP {response.status_code} on attempt {attempt}: {response.text[:200]}")
            except Exception as e:
                print(f"  [!] Connection attempt {attempt} failed: {e}")

            time.sleep(1.5 * attempt)

        # Fallback: Nếu batch lớn bị giới hạn, chia đôi thành 2 lô nhỏ
        print("[!] Falling back to 2 sub-batches (32 + 31)...")
        mid = len(provinces) // 2
        batch1 = self.fetch_openmeteo_batch(provinces[:mid], forecast_days)
        time.sleep(0.5)
        batch2 = self.fetch_openmeteo_batch(provinces[mid:], forecast_days)
        return batch1 + batch2

    def compute_daily_province_fwi(
        self,
        t2m_max: float,
        rh_min: float,
        wind_kmh: float,
        precip_mm: float
    ) -> Dict[str, Any]:
        """
        Tính toán chỉ số FWI Canada và xếp cấp nguy cơ cháy rừng Việt Nam (Cấp 1 - 5).
        """
        t2m_max = float(t2m_max)
        rh_min = float(rh_min)
        wind_kmh = max(0.0, float(wind_kmh))
        precip_mm = max(0.0, float(precip_mm))

        # Tính toán FWI theo động cơ vật lý chuẩn hóa
        ffmc = FWIEngine.compute_ffmc(t2m_max, rh_min, wind_kmh, precip_mm, ffmc_prev=85.0)
        isi = FWIEngine.compute_isi(ffmc, wind_kmh)
        dmc = max(5.0, 20.0 + (t2m_max - 20.0) * 0.6 - (rh_min - 60.0) * 0.25 - precip_mm * 1.5)
        dc = max(50.0, 200.0 + (t2m_max - 20.0) * 2.5 - precip_mm * 3.0)
        bui = (0.8 * dmc * dc) / (dmc + 0.4 * dc + 1e-5)
        fwi = FWIEngine.compute_fwi(isi, bui)

        # Xếp cấp cảnh báo Cục Kiểm Lâm Việt Nam
        danger_info = FWIEngine.classify_fpd_vietnam(fwi)

        return {
            "t2m_max": round(t2m_max, 2),
            "rh_min": round(rh_min, 2),
            "wind_speed": round(wind_kmh, 2),  # Tốc độ gió cực đại (km/h)
            "fwi": round(fwi, 2),
            "danger_level": int(danger_info["level"]),
            "danger_name": danger_info["name"],
            "danger_code": danger_info["code"],
            "precip_sum": round(precip_mm, 2)
        }

    def run(self, save_file: bool = True) -> Dict[str, Any]:
        """
        Thực thi toàn bộ chu trình dự báo:
        1. Đọc 63 tỉnh từ GeoJSON
        2. Lấy dữ liệu NWP từ Open-Meteo
        3. Tính FWI và danger_level cho từng ngày (+1d đến +7d)
        4. Xuất file storage/processed/forecast_vietnam_7days.json
        """
        print("=" * 75)
        print("STARTING DAILY NWP WILDFIRE FORECAST PIPELINE (7 DAYS AHEAD)")
        print("=" * 75)

        # 1. Đọc danh sách 63 tỉnh
        provinces = self.load_provinces()
        print(f"[OK] 1/4. Loaded {len(provinces)} province coordinates from: {self.geojson_path.name}")

        # 2. Truy vấn Open-Meteo API
        # Lấy 8 ngày: Ngày 0 là hôm nay, Ngày 1..7 là +1d đến +7d tới
        raw_responses = self.fetch_openmeteo_batch(provinces, forecast_days=8)
        print(f"[OK] 2/4. Received NWP forecast data for all {len(raw_responses)} provinces.")

        # 3. Xử lý và tính FWI cho từng tỉnh trong từng ngày (+1d đến +7d)
        print("[*] 3/4. Calculating Canadian FWI & Vietnam FPD Danger Levels (+1d to +7d)...")

        # Xác định mốc thời gian từ phản hồi đầu tiên
        sample_daily = raw_responses[0]["daily"]
        forecast_dates = sample_daily["time"]  # [day_0 (today), day_1 (+1d), ..., day_7 (+7d)]

        # Danh sách 7 ngày tới (+1d đến +7d)
        lead_dates = forecast_dates[1:8]
        date_tomorrow = lead_dates[0]

        # Cấu trúc lưu trữ đa chiều
        daily_forecasts_list = []
        forecasts_by_date: Dict[str, Any] = {}

        # Khởi tạo khung cho từng ngày
        for lead_idx, f_date in enumerate(lead_dates, start=1):
            forecasts_by_date[f_date] = {
                "date": f_date,
                "lead_day": lead_idx,
                "provinces": {}
            }

        # Duyệt qua từng tỉnh thành
        tomorrow_provinces: Dict[str, Any] = {}

        for p_info, resp in zip(provinces, raw_responses):
            p_name = p_info["name"]
            daily_data = resp["daily"]

            # Xử lý 7 ngày (+1d đến +7d)
            province_7days_history = []
            for lead_idx in range(1, 8):
                f_date = forecast_dates[lead_idx]

                t_max = daily_data["temperature_2m_max"][lead_idx]
                rh_min = daily_data["relative_humidity_2m_min"][lead_idx]
                ws_max = daily_data["wind_speed_10m_max"][lead_idx]
                pr_sum = daily_data["precipitation_sum"][lead_idx]

                calc = self.compute_daily_province_fwi(t_max, rh_min, ws_max, pr_sum)

                prov_day_record = {
                    "t2m_max": calc["t2m_max"],
                    "rh_min": calc["rh_min"],
                    "wind_speed": calc["wind_speed"],
                    "fwi": calc["fwi"],
                    "danger_level": calc["danger_level"]
                }

                # Ghi vào danh mục ngày tương ứng
                forecasts_by_date[f_date]["provinces"][p_name] = prov_day_record

                # Lưu vào danh sách 7 ngày của tỉnh
                province_7days_history.append({
                    "date": f_date,
                    "lead_day": lead_idx,
                    **prov_day_record
                })

                # Nếu là ngày mai (+1d), ghi nhận vào cấu trúc chính của ngày mai
                if lead_idx == 1:
                    tomorrow_provinces[p_name] = prov_day_record

        # Tạo danh sách daily_forecasts
        for f_date in lead_dates:
            daily_forecasts_list.append(forecasts_by_date[f_date])

        # 4. Đóng gói kết quả chuẩn theo yêu cầu:
        # {
        #   "date": "YYYY-MM-DD",  # Ngày mai (+1d)
        #   "provinces": {
        #     "Mã_Tỉnh_hoặc_Tên_Tỉnh": {
        #       "t2m_max": float,
        #       "rh_min": float,
        #       "wind_speed": float,
        #       "fwi": float,
        #       "danger_level": int
        #     }
        #   }
        # }
        output_payload = {
            "date": date_tomorrow,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "provinces": tomorrow_provinces,
            "daily_forecasts": daily_forecasts_list,
            "by_date": forecasts_by_date
        }

        # Lưu ra ổ đĩa
        if save_file:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.output_path, "w", encoding="utf-8") as f:
                json.dump(output_payload, f, ensure_ascii=False, indent=2)

            file_size_kb = self.output_path.stat().st_size / 1024
            print(f"[OK] 4/4. Saved 7-day forecast output to: {self.output_path} ({file_size_kb:.1f} KB)")

        print("=" * 75)
        print("[SUCCESS] DAILY NWP FORECAST PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"  - Forecast Target (+1d): {date_tomorrow}")
        print(f"  - Forecast Horizon:      7 Days (+1d to +7d: {lead_dates[0]} -> {lead_dates[-1]})")
        print(f"  - Total Provinces:       {len(tomorrow_provinces)} / 63")
        print("=" * 75)

        return output_payload

    def get_sample_provinces(self, payload: Dict[str, Any], province_names: List[str]) -> Dict[str, Any]:
        """Trích xuất mẫu dự báo ngày mai (+1d) của các tỉnh được yêu cầu."""
        provinces_data = payload.get("provinces", {})
        samples = {}
        for p in province_names:
            if p in provinces_data:
                samples[p] = provinces_data[p]
            else:
                # Tìm kiếm tương đối nếu không khớp tuyệt đối
                for k, v in provinces_data.items():
                    if p.lower().replace(" ", "") in k.lower().replace(" ", ""):
                        samples[k] = v
                        break
        return samples


def main():
    """Hàm chạy dòng lệnh chính."""
    pipeline = DailyNWPForecastPipeline()
    payload = pipeline.run(save_file=True)

    # In kết quả kiểm tra mẫu ngày mai (+1d) cho 3 tỉnh: Hà Tĩnh, Gia Lai, Cà Mau
    target_provinces = ["Hà Tĩnh", "Gia Lai", "Cà Mau"]
    samples = pipeline.get_sample_provinces(payload, target_provinces)
    date_tomorrow = payload.get("date")

    print(f"\n[SAMPLE FORECAST FOR TOMORROW (+1d: {date_tomorrow})]")
    print("-" * 75)
    for prov_name, metrics in samples.items():
        print(f"  Tỉnh: {prov_name:<12} | T2m_Max: {metrics['t2m_max']:>5.1f}°C | RH_Min: {metrics['rh_min']:>5.1f}% | Wind: {metrics['wind_speed']:>5.1f} km/h | FWI: {metrics['fwi']:>5.2f} | Cấp: {metrics['danger_level']}")
    print("-" * 75)
    print("JSON Snippet:")
    print(json.dumps({prov: samples[prov] for prov in samples}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
