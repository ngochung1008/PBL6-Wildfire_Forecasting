# BÁO CÁO TỔNG HỢP DỮ LIỆU TOÀN HỆ THỐNG DỰ BÁO CHÁY RỪNG VIỆT NAM (2000–2026) — PHIÊN BẢN ZERO-CHEATING & PURE REAL DATA

**Mã tệp:** `reports/01_COMPREHENSIVE_DATA_REPORT.md`  
**Phạm vi không gian chuẩn:** Toàn lãnh thổ Việt Nam chuẩn hóa theo **460 ô lưới `0.25° × 0.25°`** (`VN_025_LLLL_LLLLL`), phân bổ theo 5 vùng sinh thái (`tay_bac`, `dong_bac`, `bac_trung_bo`, `tay_nguyen`, `dong_nam_bo`).  
**Nguyên tắc Toàn vẹn Dữ liệu (Zero-Cheating & Zero-Leakage):**
1. **Hệ thống giám sát toàn quốc 460 ô lưới (`01 + 03 + 04 → 05`) sử dụng 100% dữ liệu vệ tinh & khí tượng thật**, xóa bỏ hoàn toàn mọi biến khói mô phỏng (`smoke_visual_prob`, `smoke_sensor_prob` không còn được sinh từ `thermal_fire_prob` / `frp_max`).
2. **Mô-đun Cảm biến cục bộ (`02a` Camera Khói & `02b` Trạm IoT)** được tách biệt hoàn toàn thành mô-đun xác thực theo sự kiện (On-Demand Edge Verification) tại các điểm có thiết bị thật, không trộn vào bảng huấn luyện/đánh giá 460 ô lưới toàn quốc.
3. **Nhãn mục tiêu độc lập (`gt_real_fire` + tách vùng `Uncertain = -1`)**: Không dùng công thức từ đặc trưng đầu vào $X$ để định nghĩa nhãn $Y$.

---

## 1. Bảng Tổng quan Dữ liệu Toàn Hệ thống (6 Nhánh Chuẩn)

| Nhánh Dữ liệu | Vai trò Vận hành | Nguồn gốc Dữ liệu Gốc | Khoảng thời gian | Độ phủ Lưới VN | Quy mô Mẫu Chính |
|---|---|---|---|---|---|
| **01_forest_segmentation** | Lớp nền Cổng Rừng toàn quốc | Sentinel-2 L2A STAC (469 patch thật), ESA WorldCover 10m, Hansen Global Forest Change v1.11 | 2020–2025 | **460 / 460** | 469 patch 9 kênh (`328` Train / `72` Val / `69` Test = 4.41M px) |
| **02a_smoke_detection** | Mô-đun Edge Camera (Độc lập) | Pyronear `pyro-sdis` (3,259 ảnh), Simuletic Long-Distance Smoke (239 ảnh), Himawari-9 Hard-Negatives VN (300 ảnh) | 2020–2026 | Camera / ROI ảnh | **3,798** ảnh thật (`2,689` Train / `583` Val / `526` Test; 716 ROI crops) |
| **02b_smoke_sensor_aerosol** | Khí dung Vệ tinh (Tháng) & IoT Edge | Sentinel-5P CO & MODIS AOD 550nm thật (theo tháng) + tập IoT thí điểm cục bộ | 2024–2025 | **460 / 460** (vệ tinh) | `11,040` dòng Khí dung vệ tinh thật + `62,630` mẫu IoT độc lập |
| **03_thermal_fire_detection** | Giám sát Dị nhiệt Toàn quốc | NASA FIRMS MODIS (2000–2026), VIIRS 375m (2012–2026), Global Fire Atlas (`SHP_ignitions.zip`), Catalog 229 vụ cháy VN | 2000-11-01 → 2026-11-20 | **460 / 460** | `10.89M` thô → `4.51M` sạch → **`290,853`** dòng `(grid_id, date)` (`116,244` Cháy thật / `125,881` Không cháy / `48,728` Uncertain) |
| **04_weather_risk_forecasting** | Dự báo Khí tượng & Hạn hán Toàn quốc | ERA5-Land `0.10°`, NOAA GFS `0.25°`, MODIS NDVI/EVI, NOAA ONI, WorldPop 2020, OSM Roads | 2000-01-01 → 2026-11-16 | **460 / 460** | **`4,472,580`** dòng `(grid_id, date)` × **84 cột** (`0` null), bổ sung chuỗi hạn hán tích lũy 7/14/30d, VPD Tetens & quán tính cháy `3×3` |
| **05_multimodal_fusion** | Hợp nhất Thuần Dữ liệu Thật Toàn quốc | Đầu ra Out-of-Time `2023–2026` từ `01 + 03 + 04` + Khí dung tháng thật + GFA `SHP_ignitions.zip` + Catalog 229 vụ cháy VN | OOT: 2023-01-01 → 2026-11-13 | **460 / 460** | **`649,980`** dòng thuần dữ liệu thật (`33,817` Cháy thật / `607,802` Không cháy / `8,361` Uncertain), **`229`** sự kiện cháy thật |

---

## 2. Chi tiết Nâng cấp Dữ liệu & Nhãn Độc lập (Zero-Cheating Upgrade)

### 2.1. Nhãn Thực địa Độc lập & Tách vùng `Uncertain (-1)` (Nhánh `03` & `05`)
- **Nhãn Cháy Thực tại (`gt_real_fire = 1`):** Xác thực hoàn toàn từ bằng chứng vật lý ngoài đời thực (không nằm trong ma trận đầu vào $X_t$):
  1. **Vết sẹo cháy vệ tinh Global Fire Atlas (`GFA 2002–2026`):** `11,948` cặp `(grid_id, date)` trên toàn bộ 2002–2026 (`14,911` cặp OOT 2023–2026).
  2. **Danh mục 229 vụ cháy rừng lịch sử Việt Nam (`vietnam_real_wildfire_catalog_2000_2026.json`):** `2,678` cặp `(grid_id, date)` xác thực từ báo chí chính thống, Vườn Quốc gia và ReliefWeb.
  3. **Xác thực duy trì cháy tương lai (`_future_1d_hotspots > 0`) trong lõi rừng (`fuel_prob_mean >= 0.25`)** ngoài vùng nhiễu công nghiệp trong `configs/regions_vn.yaml`.
- **Tách nhãn `Uncertain (-1)`:** Các điểm dị nhiệt cô lập yếu trong lõi rừng không có sẹo cháy GFA và không cháy tiếp ngày hôm sau (`48,728` dòng ở Nhánh `03`, `8,361` dòng ở Nhánh `05`) được gán `-1` và loại khỏi hàm mất mát tập Train để không làm nhiễu nhãn âm, trong khi các ngày mưa lớn (`rain_mm > 5 mm`) được giữ chắc chắn ở nhãn `0` (An toàn vật lý).

### 2.2. Nâng cấp Đặc trưng Hạn hán Tích lũy, `VPD` & Quán tính `3×3` (Nhánh `04` — 84 cột, 0 null)
- **Chuỗi khô hạn tích lũy nhân quả:** `rain_sum_7d`, `rain_sum_14d`, `rain_sum_30d`, thiếu hụt mưa so với nền khí hậu Train-only (`rain_deficit_7d`, `rain_deficit_14d`, `rain_deficit_30d`), `consecutive_dry_days`, và trung bình/cực đại trượt `fwi_mean_7d`, `fwi_max_7d`, `fwi_mean_14d`, `fwi_max_14d`, `ffmc_mean_7d`, `ffmc_max_7d`, `dmc_mean_14d`, `dc_mean_14d`.
- **Áp suất hơi bão hòa (`VPD` — Phương trình Tetens):** `vpd_max_kpa`, `vpd_mean_7d`, `vpd_max_7d` cùng các tương tác vật lý `vpd_x_fuel`, `fwi_x_fuel`, `vpd_x_dry_days`.
- **Quán tính Không gian – Thời gian (`3×3` Queen-8):** `neighbor_3x3_fire_lag1_3d`, `neighbor_3x3_fire_lag1_7d`, `fire_momentum_3d_vs_30d` tính hoàn toàn từ quá khứ `[t-3..t-1]` (Zero Future Leakage).
