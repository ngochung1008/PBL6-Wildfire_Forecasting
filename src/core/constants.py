"""src/core/constants.py
---------------------
[Core Constants & Domain Knowledge]
Định nghĩa các hằng số không gian địa lý, bounding box chuẩn của Việt Nam,
và danh mục các nguồn nhiệt tĩnh công nghiệp / đốt nương rẫy confirmed negative.
"""

from typing import Any, Dict, List, Tuple

# Bounding box chuẩn cho phạm vi lãnh thổ và vùng biển phụ cận Việt Nam (WGS84 EPSG:4326)
DEFAULT_BBOX: Tuple[float, float, float, float] = (102.0, 8.0, 110.0, 23.6)  # (min_lon, min_lat, max_lon, max_lat)

# Độ phân giải ô lưới chuẩn NOAA GFS và WorldCover Forest Mask
CELL_SIZE_DEG: float = 0.25
TOTAL_FOREST_CELLS: int = 460

# Các lớp phủ rừng theo ESA WorldCover 2021 (Class 10: Rừng cây gỗ, Class 95: Rừng ngập mặn)
FOREST_CLASSES: Tuple[int, int] = (10, 95)
CROP_URBAN_CLASSES: Tuple[int, int] = (40, 50)

# ==============================================================================
# NGUỒN NHIỆT TĨNH CÔNG NGHIỆP VÀ VÙNG ĐỐT NÔNG NGHIỆP (CONFIRMED NEGATIVE)
# ==============================================================================
CONFIRMED_NEGATIVE_SOURCES: List[Dict[str, Any]] = [
    {
        "id": "NEG_01_OFFSHORE_VUNG_TAU",
        "name": "Cụm giàn khoan & đuốc đốt khí ngoài khơi Mỏ Bạch Hổ / Rồng (Vũng Tàu)",
        "category": "offshore_gas_flare",
        "lat": 9.850,
        "lon": 107.980,
        "radius_km": 35.0,
        "note": "Nguồn nhiệt vĩnh cửu từ hoạt động khai thác dầu khí thềm lục địa phía Nam, thường xuyên bị vệ tinh gắn tọa độ ngoài biển."
    },
    {
        "id": "NEG_02_BIM_SON_CEMENT",
        "name": "Cụm nhà máy xi măng Bỉm Sơn & Tam Điệp (Thanh Hóa / Ninh Bình)",
        "category": "industrial_cement",
        "lat": 20.082,
        "lon": 105.865,
        "radius_km": 6.0,
        "note": "Lò nung clinker nhiệt độ cao (>1400°C) phát nhiệt liên tục quanh năm cả ngày lẫn đêm."
    },
    {
        "id": "NEG_03_KIEN_LUONG_CEMENT",
        "name": "Cụm nhà máy xi măng Kiên Lương & Hà Tiên (Kiên Giang)",
        "category": "industrial_cement",
        "lat": 10.252,
        "lon": 104.582,
        "radius_km": 8.0,
        "note": "Cụm nhà máy sản xuất xi măng lớn nhất ĐBSCL, phát nhiệt hồng ngoại mạnh."
    },
    {
        "id": "NEG_04_KINH_MON_STEEL",
        "name": "Khu liên hợp gang thép Hòa Phát & xi măng Kinh Môn (Hải Dương)",
        "category": "industrial_steel",
        "lat": 21.002,
        "lon": 106.552,
        "radius_km": 6.0,
        "note": "Lò cao luyện thép và lò xi măng phát nhiệt độ sáng cực cao quanh năm."
    },
    {
        "id": "NEG_05_AN_GIANG_STUBBLE",
        "name": "Vùng thuần nông lúa nước Châu Phú / Phú Tân (An Giang)",
        "category": "agricultural_stubble",
        "lat": 10.550,
        "lon": 105.250,
        "radius_km": 15.0,
        "note": "Đốt rơm rạ rộ vào mùa thu hoạch vụ Đông Xuân (tháng 3-4) và Hè Thu (tháng 8-9) trên đất lúa thuần."
    },
    {
        "id": "NEG_06_DONG_THAP_STUBBLE",
        "name": "Vùng thuần nông lúa nước Tháp Mười / Tam Nông (Đồng Tháp)",
        "category": "agricultural_stubble",
        "lat": 10.605,
        "lon": 105.652,
        "radius_km": 15.0,
        "note": "Đốt đồng lúa nước sau thu hoạch, không phải cháy rừng tự nhiên."
    },
    {
        "id": "NEG_07_THAI_BINH_STUBBLE",
        "name": "Vùng đồng bằng trồng lúa Kiến Xương / Vũ Thư (Thái Bình)",
        "category": "agricultural_stubble",
        "lat": 20.352,
        "lon": 106.350,
        "radius_km": 12.0,
        "note": "Đốt rơm rạ mùa gặt đồng bằng sông Hồng vào tháng 5-6 và tháng 10."
    },
    {
        "id": "NEG_08_DUNG_QUAT_REFINERY",
        "name": "Nhà máy lọc dầu Dung Quất & Đuốc khí Flare (Quảng Ngãi)",
        "category": "industrial_refinery",
        "lat": 15.242,
        "lon": 108.802,
        "radius_km": 6.0,
        "note": "Đuốc xả khí ngọn lửa cao hàng chục mét phát tín hiệu nhiệt liên tục."
    },
    {
        "id": "NEG_09_FORMOSA_VUNG_ANG",
        "name": "Khu liên hợp gang thép Formosa Hà Tĩnh (Kỳ Anh)",
        "category": "industrial_steel",
        "lat": 18.025,
        "lon": 106.452,
        "radius_km": 8.0,
        "note": "Khu vực lò luyện cốc và luyện thép bờ biển Vũng Áng."
    },
    {
        "id": "NEG_10_PHA_LAI_THERMAL",
        "name": "Trung tâm Nhiệt điện Phả Lại (Chí Linh, Hải Dương)",
        "category": "industrial_power",
        "lat": 21.122,
        "lon": 106.312,
        "radius_km": 5.0,
        "note": "Nhà máy nhiệt điện than công suất lớn, ống khói xả nhiệt liên tục."
    }
]

