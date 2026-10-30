"""
configs/benchmark_ground_truth.py
---------------------------------
[Ground Truth Verification Benchmark Suite]

Tập dữ liệu đối chứng thực địa độc lập (Independent Ground Truth Benchmark)
phục vụ kiểm định chất lượng nhãn (Label QA) cho bài toán Wildfire Forecasting tại Việt Nam.

Bao gồm 2 tập kiểm thử nghiêm ngặt:
1. CONFIRMED_POSITIVE_WILDFIRES: Các vụ cháy rừng lịch sử lớn đã xác minh thực địa/báo chí (Yêu cầu: Recall >= 95%).
2. CONFIRMED_NEGATIVE_SOURCES: Nguồn nhiệt tĩnh công nghiệp, đuốc khí, đốt rơm rạ (Yêu cầu: Specificity = 100%, False Alarm = 0%).
"""

from typing import Dict, List, Any

# ==============================================================================
# 1. TẬP ÁN TÍCH CHÁY RỪNG THỰC TẾ (CONFIRMED POSITIVE BENCHMARK)
# Dữ liệu đối chứng từ hồ sơ Chi cục Kiểm lâm & cơ quan báo chí chính thống
# ==============================================================================
CONFIRMED_POSITIVE_WILDFIRES: List[Dict[str, Any]] = [
    {
        "id": "POS_01_HOANG_LIEN_2024",
        "name": "Cháy Vườn quốc gia Hoàng Liên (Sa Pa, Lào Cai)",
        "province": "Lào Cai",
        "date_start": "2024-02-18",
        "date_end": "2024-02-24",
        "lat": 22.312,
        "lon": 103.815,
        "radius_km": 15.0,
        "area_ha_est": 35.0,
        "description": "Vụ cháy rừng Hoàng Liên tại tiểu khu 286 xã Tả Van, kéo dài nhiều ngày do gió Ô Quý Hồ thổi mạnh và thời tiết khô hạn cực đoan.",
        "source_ref": "Cục Kiểm lâm & Báo Nhân Dân (21/02/2024)"
    },
    {
        "id": "POS_02_NGHI_XUAN_2019",
        "name": "Cháy rừng phòng hộ Hồng Lĩnh (Nghi Xuân, Hà Tĩnh)",
        "province": "Hà Tĩnh",
        "date_start": "2019-06-27",
        "date_end": "2019-07-02",
        "lat": 18.665,
        "lon": 105.778,
        "radius_km": 18.0,
        "area_ha_est": 60.0,
        "description": "Vụ cháy rừng thông kinh hoàng tại núi Hồng Lĩnh (xã Xuân Hồng, thị trấn Xuân An) dưới thời tiết gió Lào cấp 7-8 và nhiệt độ > 40°C.",
        "source_ref": "Chi cục Kiểm lâm Hà Tĩnh & Báo Tuổi Trẻ (29/06/2019)"
    },
    {
        "id": "POS_03_HUONG_SON_2020",
        "name": "Cháy rừng phòng hộ Hương Sơn (Hà Tĩnh)",
        "province": "Hà Tĩnh",
        "date_start": "2020-07-06",
        "date_end": "2020-07-14",
        "lat": 18.350,
        "lon": 105.550,
        "radius_km": 25.0,
        "area_ha_est": 45.0,
        "description": "Cháy rừng keo và rừng tự nhiên tại Hương Sơn và các huyện lân cận tỉnh Hà Tĩnh trong đợt nắng nóng gay gắt tháng 7/2020.",
        "source_ref": "UBND Huyện Hương Sơn & Báo Tiền Phong (09/07/2020)"
    },
    {
        "id": "POS_04_NAM_DAN_2020",
        "name": "Cháy rừng núi Đại Huệ (Nam Đàn, Nghệ An)",
        "province": "Nghệ An",
        "date_start": "2020-06-26",
        "date_end": "2020-06-30",
        "lat": 18.735,
        "lon": 105.518,
        "radius_km": 22.0,
        "area_ha_est": 30.0,
        "description": "Cháy rừng thông và keo tại dãy Đại Huệ (Nam Đàn, Thanh Chương), gió phơn Tây Nam thổi cấp 6-7.",
        "source_ref": "Chi cục Kiểm lâm Nghệ An & VnExpress (28/06/2020)"
    },
    {
        "id": "POS_05_U_MINH_HA_2024",
        "name": "Cháy rừng tràm VQG U Minh Hạ (Trần Văn Thời, Cà Mau)",
        "province": "Cà Mau",
        "date_start": "2024-04-10",
        "date_end": "2024-04-14",
        "lat": 9.180,
        "lon": 104.870,
        "radius_km": 20.0,
        "area_ha_est": 42.0,
        "description": "Vụ cháy rừng tràm tại Nông lâm trường 402 xã Khánh Bình Tây Bắc ngày 10/04/2024 trong đợt hạn hán El Niño kỷ lục ở ĐBSCL.",
        "source_ref": "Sở NN&PTNT Cà Mau & Báo Tuổi Trẻ (11/04/2024)"
    },
    {
        "id": "POS_06_KON_PLONG_2021",
        "name": "Cháy rừng Măng Đen (Kon Plông, Kon Tum)",
        "province": "Kon Tum",
        "date_start": "2021-03-15",
        "date_end": "2021-03-25",
        "lat": 14.612,
        "lon": 108.315,
        "radius_km": 15.0,
        "area_ha_est": 25.0,
        "description": "Cháy thảm mục rừng tự nhiên và rừng trồng tại huyện Kon Plông trong cao điểm mùa khô Tây Nguyên.",
        "source_ref": "Chi cục Kiểm lâm Kon Tum (03/2021)"
    },
    {
        "id": "POS_07_DAK_DOA_2023",
        "name": "Cháy rừng Đắk Đoa (Gia Lai)",
        "province": "Gia Lai",
        "date_start": "2023-03-10",
        "date_end": "2023-03-20",
        "lat": 14.154,
        "lon": 108.125,
        "radius_km": 20.0,
        "area_ha_est": 20.0,
        "description": "Cháy rừng bán ngập và thực bì khô tại xã Hà Đông, huyện Đắk Đoa trong mùa khô hạn cao điểm.",
        "source_ref": "Báo Gia Lai (15/03/2023)"
    },
    {
        "id": "POS_08_QUYNH_LUU_2020",
        "name": "Cháy rừng Quỳnh Lưu / Hoàng Mai (Nghệ An)",
        "province": "Nghệ An",
        "date_start": "2020-06-20",
        "date_end": "2020-06-25",
        "lat": 19.320,
        "lon": 105.650,
        "radius_km": 20.0,
        "area_ha_est": 28.0,
        "description": "Cháy rừng thông phòng hộ ven biển Quỳnh Lưu và Hoàng Mai trong đợt nắng nóng kỷ lục miền Trung năm 2020.",
        "source_ref": "Báo Nghệ An (23/06/2020)"
    },
    {
        "id": "POS_09_MU_CANG_CHAI_2023",
        "name": "Cháy rừng Mù Cang Chải / Trạm Tấu (Yên Bái)",
        "province": "Yên Bái",
        "date_start": "2023-03-04",
        "date_end": "2023-03-12",
        "lat": 21.848,
        "lon": 104.102,
        "radius_km": 25.0,
        "area_ha_est": 18.0,
        "description": "Cháy rừng tự nhiên tại sườn núi dốc đứng huyện Mù Cang Chải và Trạm Tấu trong mùa hanh khô.",
        "source_ref": "Chi cục Kiểm lâm Yên Bái (03/2023)"
    },
    {
        "id": "POS_10_DIEN_BIEN_2023",
        "name": "Đợt cháy rừng quy mô lớn Mường Nhé / Nậm Pồ (Điện Biên)",
        "province": "Điện Biên",
        "date_start": "2023-04-04",
        "date_end": "2023-04-09",
        "lat": 21.826,
        "lon": 102.986,
        "radius_km": 25.0,
        "area_ha_est": 50.0,
        "description": "Đợt cháy rừng dữ dội tại Tây Bắc tháng 4/2023 với gần 700 điểm nhiệt bùng phát trong cùng một ngày do nắng nóng cực đoan.",
        "source_ref": "Chi cục Kiểm lâm Điện Biên & Báo Điện Biên Phủ (04/2023)"
    },
    {
        "id": "POS_11_SON_LA_2019",
        "name": "Cháy rừng Sốp Cộp / Sông Mã (Sơn La)",
        "province": "Sơn La",
        "date_start": "2019-04-18",
        "date_end": "2019-04-22",
        "lat": 21.211,
        "lon": 103.870,
        "radius_km": 25.0,
        "area_ha_est": 40.0,
        "description": "Đợt cháy rừng phòng hộ biên giới Tây Bắc tháng 4/2019, ghi nhận bức xạ nhiệt FRP lên tới gần 500 MW.",
        "source_ref": "Chi cục Kiểm lâm Sơn La & Báo Sơn La (04/2019)"
    }
]

# ==============================================================================
# 2. TẬP NGUỒN NHIỆT TĨNH & GIẢ CHÁY (CONFIRMED NEGATIVE BENCHMARK)
# Bắt buộc phải lọc sạch 100% (False Alarm = 0%)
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
