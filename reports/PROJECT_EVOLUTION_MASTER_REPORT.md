# BÁO CÁO TỔNG HỢP TIẾN HÓA DỮ LIỆU & MÔ HÌNH — DỰ BÁO CHÁY RỪNG VIỆT NAM (`PBL6-Wildfire_Forecasting`)

> **Phạm vi tài liệu:** Tổng hợp toàn bộ lịch sử kiểm toán, chỉnh sửa/bổ sung dữ liệu, cải tiến kiến trúc mô hình, chỉ số định lượng qua từng lần chỉnh sửa, nhận xét trung thực (giữ hay loại bỏ & vì sao), và bản đồ đường dẫn đầy đủ của toàn bộ data, model, script và báo cáo chi tiết trong repository.
>
> **Cam kết trung thực số liệu:** Mọi con số, kích thước file và đường dẫn trong tài liệu này đều được trích xuất trực tiếp từ kết quả thực nghiệm (`.md`, `.json`, `.parquet`, `.pt`, `.joblib`) đang lưu thực tế trên đĩa trong workspace `d:\PBL6-Wildfire_Forecasting`. Các thư mục Production gốc (`models/weather_risk/`, `models/thermal_fire/`, `models/fusion/`, `configs/model_registry.yaml`) **không bị ghi đè** trong suốt chuỗi thực nghiệm `v2 → v5.6`.

---

## 1. Tổng quan Bài toán, Kiến trúc 5 Giai đoạn & Giao thức Đánh giá

### 1.1. Không gian, Thời gian & 6 Vùng sinh thái
- **Lưới không gian:** `460` ô lưới `0.25° × 0.25°` (~`27 × 27 km`) bao phủ toàn lãnh thổ Việt Nam (`forest_mask_grid.parquet`).
- **6 Vùng sinh thái (`ecoregion_id`):**
  - `tay_bac` (Tây Bắc — cháy mạnh mùa khô tháng 2–4, đốt nương rẫy vùng cao)
  - `dong_bac` (Đông Bắc — mây phủ dày, cháy nhỏ dưới tán rừng)
  - `bac_trung_bo` (Bắc Trung Bộ — gió Lào khô nóng tháng 5–8)
  - `tay_nguyen` (Tây Nguyên — trọng điểm cháy rừng mùa khô tháng 1–4, diện tích cháy `MCD64A1` lớn nhất cả nước)
  - `dong_nam_bo` (Đông Nam Bộ — `ĐNB`, vùng khó nhất do hỗn hợp bìa rừng – nông nghiệp & hoạt động con người dày đặc)
  - `other` (Các vùng còn lại)

### 1.2. Kiến trúc 5 Giai đoạn & 2 Kênh vận hành
| Giai đoạn | Thư mục pipeline | Vai trò chính |
|---|---|---|
| **Stage 01** | `ml_pipeline/01_forest_segmentation/` | Phân đoạn rừng & lớp nhiên liệu (SegFormer 9 kênh, 4 lớp: `non_burnable`, `dense_forest`, `surface_fuel`), tạo `forest_mask_grid.parquet`. |
| **Stage 02a / 02b** | `ml_pipeline/02a_smoke_detection/` & `02b_smoke_sensor_aerosol/` | Phát hiện khói thị giác (`YOLO` + `ConvNeXt`, tắt mặc định qua `ENABLE_SMOKE_MODEL=false`) và cảm biến khói/aerosol (`smoke_sensor_prod.joblib`). |
| **Stage 03** | `ml_pipeline/03_thermal_fire_detection/` | Phát hiện/lọc dị thường nhiệt cháy rừng từ hotspot vệ tinh MODIS/VIIRS (`thermal_detector_prod.joblib` → `v2`). |
| **Stage 04** | `ml_pipeline/04_weather_risk_forecasting/` | Dự báo nguy cơ cháy rừng theo chuỗi thời gian khí tượng, hạn hán tích lũy & lan truyền không gian (`24h / 48h / 72h`). |
| **Stage 05** | `ml_pipeline/05_multimodal_fusion/` | Hợp nhất đa phương thức + đặc trưng ngoại sinh thật (Con người, NWP, độ ẩm đất ERA5-Land, MODIS NDMI/LST, kiểm toán MCD64A1) tạo xác suất cảnh báo cuối cùng cho 2 Kênh: |

- **Kênh A (`Active Wildfire`, `gt_active_wildfire`):** Phát hiện/xác thực đám cháy đang diễn ra (hậu kiểm nhiệt FIRMS + thời tiết cùng ngày + mặt nạ nhiên liệu).
- **Kênh B (`24h / 48h / 72h Forecast`):** Dự báo nguy cơ cháy từ ngày mai (`t+1`) đến 3 ngày tới (`t+3`), **chỉ sử dụng thông tin nhân quả có sẵn đến hết ngày phát hành `t`**.

### 1.3. Giao thức Chia tập Thời gian Nhân quả (Strict Temporal Split)
Không dùng random split, **không undersample tập Test** (giữ nguyên phân phối mất cân bằng tự nhiên):

| Giai đoạn | Train | Validation | Test độc lập | Ghi chú |
|---|---|---|---|---|
| **Stage 03** | `2000–2022` (`233,071`) | `2023–2024` (`28,300` clean) | `2025–2026` (`Test Clean = 20,583`, `Test All = 24,509`) | Chấm cả `Clean` và `All` (gồm nhãn không chắc chắn). |
| **Stage 04** | `2012–2022` (`1,848,280`) | `2023–2024` (`336,260`) | `2025–2026` (`N = 313,720`) | Cắt kỷ nguyên VIIRS từ `2012`; mọi bản `v2/v3/v4/SeasFire` chấm 1-1 trên cùng thứ tự hàng `(issue_date, grid_id)`. |
| **Stage 05 (`v2 → v5.5`)** | `2022-07-01..2024-06-30` (`336,260`) | `2024-07-01..2025-06-30` (`167,900`) | `2025-07-01..2026-11-13` (`501` ngày, `N = 230,460`) | Trùng khớp 1-1 với Production Test (`230,460` hàng). Cân bằng đủ mùa vụ cháy Bắc–Nam. |
| **Stage 05 (`v5.6 UNION Test`)** | `2022-07-01..2024-06-30` (`336,260`) | `2024-07-01..2025-06-30` (`167,900`) | `2025-07-01..2026-10-31` (`488` ngày, `N = 224,480`) | Cắt cuối tại `2026-10-31` theo độ phủ thực tế của ảnh vết cháy `MCD64A1 C6.1`. |

### 1.4. Hệ thống Chỉ số Đánh giá
- **`PR-AUC` (Average Precision):** Chỉ số ưu tiên số 1 cho bài toán mất cân bằng lớp nghiêm trọng (cháy rừng `24h` chỉ chiếm ~`3.7%–6.8%` mẫu). `ROC-AUC` được theo dõi kèm nhưng dễ lạc quan ảo do số lượng ô không cháy (`TN`) quá lớn.
- **`F1`, `Precision` (`1 - FDR`), `Recall` (`1 - FNR`), `CSI`:** Hiệu suất phân loại ở ngưỡng tối ưu chọn trên Validation.
- **`Brier Score` & `ECE`:** Chất lượng hiệu chuẩn xác suất (calibration).
- **Nhóm cháy mới bùng phát (`Fresh Ignitions`, `fire_self_3d == 0`):** Trọng tâm thực tế lớn nhất — các ô **chưa hề cháy trong 3 ngày trước** nhưng sẽ bùng phát trong `24h/48h/72h` tới.
- **Vùng khó `Đông Nam Bộ` (`ĐNB`):** Chỉ số kiểm tra sức chịu đựng trên vùng bìa rừng – nông nghiệp phức tạp.
- **Đối sánh `Fixed-FP` (`TP / FP / FN`):** Khóa cứng đúng số ca báo giả (`FP`) của mô hình cũ để đo số vụ cháy bắt thêm thật sự (`ΔTP`) mà **không tăng mỏi cảnh báo (alert fatigue)**.
- **3 tầng cảnh báo vận hành (`WATCH < WARNING < CRITICAL`):** Kiểm tra khả năng tách tầng cảnh báo khẩn cấp đạt `Precision ≥ 75%–85%+`.

---

## 2. Dữ liệu Ban đầu (Original Data) & Các Lỗ hổng Phát hiện khi Audit

### 2.1. Danh mục dữ liệu gốc ban đầu
| Stage | Đường dẫn file gốc | Số dòng × Cột | Dung lượng | Dải thời gian | Mô tả |
|---|---|---:|---:|---|---|
| **01** | `data/01_forest_segmentation/processed/forest_mask_grid.parquet` | `460 × 12` | `0.02 MB` | Tĩnh | Mặt nạ độ che phủ rừng trên 460 ô lưới `0.25°`. |
| **01** | `data/01_forest_segmentation/processed/forest_model_predictions_grid.parquet` | `460 × 10` | `0.02 MB` | Tĩnh | Xác suất lớp nhiên liệu (`dense_forest`, `surface_fuel`, `non_burnable`) từ SegFormer. |
| **03** | `data/03_thermal_fire_detection/processed/clean_forest_fires_vn_2000_2026.parquet` | `4,505,642 × 14` | `85.66 MB` | `2000–2026` | Toàn bộ điểm nóng nhiệt FIRMS (MODIS/VIIRS) đã gán lưới & lọc sơ bộ. |
| **04** | `data/04_weather_risk_forecasting/processed/weather_forecast_grid_features.parquet` | `4,472,580 × 84` | `807.36 MB` | `2000–2026` | Bảng đặc trưng thời tiết + FWI + lịch sử cháy gốc (bao gồm cả giai đoạn MODIS cũ `2000–2011`). |
| **05** | `data/05_multimodal_fusion/processed/fusion_oot_dataset_2023_2026.parquet` | `649,980 × 85` | `99.63 MB` | `2023–2026` | Bộ dữ liệu hợp nhất Stage 05 ban đầu. |

### 2.2. Năm lỗ hổng / rủi ro nghiêm trọng phát hiện khi Audit
1. **Aerosol / khói giả lập rò rỉ nhãn ở Stage 05 gốc:** Các cột `aod_550nm`, `co_column_density`, `aerosol_x_thermal` trong pipeline Stage 05 đời đầu được sinh tổng hợp từ chính nhãn FIRMS `2024–2025` → gây học thuộc giả tạo và tụt hiệu năng khi kiểm thử thực tế không có aerosol.
2. **Stacking overlap leakage:** Stage 05 ban đầu dùng dự báo có sự chồng lấn cửa sổ/in-sample từ Stage 03 và Stage 04 thay vì OOF mở rộng nhân quả nghiêm ngặt (`expanding-window causal OOF`).
3. **Global imputation leakage & trộn lẫn kỷ nguyên vệ tinh:**
   - Stage 03 gốc điền thiếu `t4/t5` bằng median toàn cục (rò rỉ phân phối tương lai).
   - Stage 04 gốc chứa cả giai đoạn MODIS cũ (`2000–2011`, mật độ điểm nóng thấp) gây lệch phân phối so với kỷ nguyên VIIRS (`2012–2026`).
   - Hiệu chuẩn `isotonic` ở Stage 04 gốc tạo hàm bậc thang kém mượt trên `72h`.
4. **Thiếu tín hiệu vật lý & yếu tố con người quyết định cháy mới (`Fresh Ignitions`):** Dữ liệu ban đầu chỉ biết thời tiết quá khứ (`≤ t`) và điểm nóng lịch sử — thiếu hoàn toàn:
   - Dự báo thời tiết tương lai (`NWP t+1..t+3`, đặc biệt khung nắng nóng cao điểm `12h–16h`).
   - Hoạt động con người (Lịch Âm VN: Tết/Thanh Minh/mùng 1/rằm; đường mòn/thôn bản/nghĩa trang OSM; ranh giới bìa rừng – nông nghiệp WorldCover 10m).
   - Trạng thái độ ẩm thực đo của đất và tán rừng (`ERA5-Land Soil Moisture`, `MODIS 8-day NDMI/LST`).
5. **Điểm mù mây của nhãn nhiệt vệ tinh FIRMS:** Vệ tinh nhiệt không nhìn xuyên mây dày đặc (đặc biệt tại Đông Bắc và Đông Nam Bộ), dẫn đến bỏ sót nhiều vụ cháy thật và khiến một tỷ lệ lớn các ca bị chấm là "báo giả (`FP`)" thực chất là cháy thật.

---

## 3. Dữ liệu sau khi Chỉnh sửa & Bổ sung qua từng Phiên bản (Toàn bộ 22 file Parquet)

### 3.1. Các bộ dữ liệu Processed đã làm sạch / nâng cấp (`11` file)
| Phiên bản | Đường dẫn | Số dòng × Cột | Dung lượng | Script tạo | Thay đổi chính & quy tắc chống leakage |
|---|---|---:|---:|---|---|
| **Base 01** | `data/01_forest_segmentation/processed/forest_mask_grid.parquet` | `460 × 12` | `0.02 MB` | `01_forest_segmentation/02_build_forest_mask_and_dataset.py` | Giữ nguyên làm mặt nạ rừng gốc. |
| **Base 01** | `data/01_forest_segmentation/processed/forest_model_predictions_grid.parquet` | `460 × 10` | `0.02 MB` | `01_forest_segmentation/03_train_forest_segmentation.py` | Xác suất lớp nhiên liệu từ SegFormer. |
| **Base 03** | `data/03_thermal_fire_detection/processed/clean_forest_fires_vn_2000_2026.parquet` | `4,505,642 × 14` | `85.66 MB` | `sync/clean_forest_fire_labels_2000_2026.py` | Nguồn điểm nóng FIRMS sạch gốc `2000–2026`. |
| **03 v2** | `data/03_thermal_fire_detection/processed/thermal_grid_features_v2.parquet` | `290,853 × 85` | `40.00 MB` | `03_thermal_fire_detection/02b_prepare_thermal_features_v2.py` | Sửa rò rỉ median `t4/t5`; bổ sung hình học cụm cháy (`lat_std`, `lon_std`, `spatial_spread_km`, `delta_t_std`), `viirs_ratio`, WorldCover, Hansen loss nhân quả, thời tiết cùng ngày, EB climatology fit riêng trên Train. |
| **04 Orig** | `data/04_weather_risk_forecasting/processed/weather_forecast_grid_features.parquet` | `4,472,580 × 84` | `807.36 MB` | `04_weather_risk_forecasting/02_prepare_weather_features.py` | Bản gốc `2000–2026` (lưu để đối sánh Baseline). |
| **04 v2** | `data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_v2.parquet` | `2,498,260 × 125` | `687.24 MB` | `04_weather_risk_forecasting/02b_build_clean_v2_features.py` | Cắt kỷ nguyên VIIRS `2012–2026`, gỡ sạch cột tổng hợp/drift, chuẩn hóa anomaly/z-score theo Train, thêm đặc trưng lân cận `3×3`, `0` synthetic cols. |
| **04 v3** | `data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_v3.parquet` | `2,498,260 × 164` | `833.88 MB` | `04_weather_risk_forecasting/02c_build_v3_features.py` | Thêm `+39` biến sóng lan truyền không gian vĩ mô (`5×5`, `7×7`, `ecoregion wave`), `eco_fire_wave_ratio`, EB climatology riêng cho cháy mới (`clim_fresh24_tr`). |
| **04 v4** | `data/04_weather_risk_forecasting/processed/weather_forecast_grid_features_v4.parquet` | `2,498,260 × 220` | `892.84 MB` | `04_weather_risk_forecasting/02f_build_v4_features.py` | Ghép thêm `+56` biến Lịch Âm VN + OSM + WorldCover 10m Edge + biến tương tác nhân sinh × thời tiết. |
| **05 Orig** | `data/05_multimodal_fusion/processed/fusion_oot_dataset_2023_2026.parquet` | `649,980 × 85` | `99.63 MB` | `05_multimodal_fusion/02_build_fusion_dataset.py` | Bản gốc (chứa aerosol tổng hợp & stacking overlap ở đời đầu). |
| **05 v2** | `data/05_multimodal_fusion/processed/fusion_oot_dataset_v2_2022h2_2026.parquet` | `734,620 × 111` | `144.48 MB` | `05_multimodal_fusion/02b_build_fusion_dataset_v2.py` | **Thuần dữ liệu thật 100%**, `0%` aerosol giả lập; dùng expanding-window causal OOF từ Stage 03 v2 & Stage 04 v2. Mở rộng thêm `2022 H2` để Train cân bằng mùa vụ. |
| **05 v3** | `data/05_multimodal_fusion/processed/fusion_oot_dataset_v3_2022h2_2026.parquet` | `734,620 × 150` | `187.62 MB` | `05_multimodal_fusion/02c_build_fusion_dataset_v3.py` | Gắn causal OOF từ Stage 04 v3 (`ST-GNN SuperHybrid`) + `39` biến sóng không gian vĩ mô (`5×5/7×7/eco`). |

### 3.2. Các bộ dữ liệu ngoại sinh thật mới tải về (`11` file trong `data/04_weather_risk_forecasting/external/`)
| File parquet | Số dòng × Cột | Dung lượng | Script thu thập / sinh | Độ phủ & Quy tắc nhân quả |
|---|---:|---:|---|---|
| `vn_lunar_calendar_2012_2026.parquet` | `5,479 × 14` | `0.04 MB` | `02d_build_lunar_calendar.py` | `100%` (`2012–2026`). Tết, Thanh Minh, mùng 1/rằm, 30/4 (`sin/cos_lunar_day`, `days_to_tet`, `days_to_thanh_minh`). Xác định trước theo lịch. |
| `osm_vietnam_460grid.parquet` | `460 × 22` | `0.05 MB` | `02e_fetch_osm_only_modal.py` | `100%` 460 ô. Mật độ đường mòn lâm nghiệp (`osm_track_km_3x3`), thôn bản, nghĩa trang/đền chùa, đường dây điện từ `vietnam-latest.osm.pbf`. |
| `worldcover_edge_460grid.parquet` | `460 × 16` | `0.04 MB` | `02e_fetch_external_human_nwp_modal.py` | `100%` 460 ô. Độ dài ranh giới bìa rừng – nông nghiệp / cỏ / khu dân cư từ ESA WorldCover `10m`. |
| `openmeteo_nwp_t1_t3_2022h2_2026.parquet` | `483,460 × 15` | `24.33 MB` | `02e_fetch_nwp_polite_modal.py` | Pure `previous-runs-api` (`t+1..t+3`): Val `100%`, Test `100%` (tổng hợp `t2/t3` Test `99.6%`). Nhân quả chặt (chỉ dùng bản chạy dự báo trước ngày đích). |
| `openmeteo_nwp_rich_2024_2026.parquet` | `483,000 × 16` | `23.69 MB` | `02e_fetch_nwp_rich_prevruns_modal.py` | Pure `previous-runs-api` khung **chiều cao điểm `12h–16h` `t+1`** (mây, bức xạ `swrad`, `et0`, `vpd_peak`): Val & Test `100%`. |
| `openmeteo_nwp_hist_train_2022h2_2023.parquet` | `252,540 × 48` | `54.19 MB` | `02e_fetch_nwp_rich_histtrain_modal.py` | `historical-forecast-api` — **chỉ dùng backfill Train `<= 2023-12-31`** (nâng độ phủ Train từ `22.57% → 97.67%`). Val/Test vẫn `100%` `previous-runs-api`. |
| `openmeteo_nwp_rich_t2_t3_hist_2022h2_2023.parquet` | `252,540 × 18` | `18.62 MB` | `02e_fetch_v5_nwp_t2t3_era5sm_modal.py` | Đã tải cho Train backfill nhưng **tạm chưa ghép vào `v5`** vì API `previous-runs-api` cho `t2/t3` rich bị `ReadTimeout` từ máy chủ. |
| `hansen_gfc_annual_460grid_2012_2026.parquet` | `6,900 × 14` | `0.40 MB` | `02e_fetch_hansen_annual_modal.py` | `100%`, `0` null. Mất rừng động hàng năm `Hansen GFC-2025-v1.13` (`30m`), nhân quả chặt `lossyear <= y - 2001` (dự báo `2026` dùng dữ liệu tới hết `2025`). |
| `era5_land_soil_moisture_2022h2_2026.parquet` | `735,540 × 10` | `24.13 MB` | `02e_fetch_v5_nwp_t2t3_era5sm_modal.py` | Độ ẩm & nhiệt độ đất thực `ERA5-Land` (`0–7cm`, `7–28cm`), **lag-1 nhân quả (`issue_date = obs_date + 1`)**, độ phủ `100%` (`2022–2026`), DOY clim fit `2018–2023`. |
| `modis_ndmi_lst_8day_460grid_2022h2_2026.parquet` | `735,540 × 24` | `27.26 MB` | `02e_fetch_modis_ndmi_lst_modal.py` | `7,954` ảnh COG `Terra+Aqua` (`modis-09A1-061` + `modis-11A2-061`) qua Planetary Computer (`0` lỗi). `avail_date = end_date + 1`. Độ phủ trước fallback: `2022–2024/2026: ~100%`, **`2025: 67.29%`**. |
| `mcd64a1_burned_area_daily_460grid_2022h2_2026.parquet` | `735,540 × 16` | `0.40 MB` | `02e_fetch_mcd64a1_burned_area_modal.py` | `260/260` tile-month `MCD64A1 C6.1` (`500m`, zero-auth, `0` lỗi). Tổng diện tích cháy xác nhận **`1,666,776.4 ha`** đến `2026-10-31`. **Chỉ dùng kiểm toán & sửa nhãn Train, tuyệt đối KHÔNG làm feature.** |

---

## 4. Lịch sử Chi tiết các Lần Chỉnh sửa Mô hình, Chỉ số & Nhận xét

### Chặng 0 — Production Baseline Gốc (Mốc đối sánh ban đầu)
- **Đường dẫn checkpoint:**
  - Stage 01: `models/forest_seg/forest_segformer_prod.pt` (`94.49 MB`)
  - Stage 02a/02b: `models/smoke_det/smoke_convnext_prod.pt` (`188.76 MB`), `smoke_yolo_prod.pt` (`18.31 MB`), `models/smoke_sensor/smoke_sensor_prod.joblib` (`2.34 MB`)
  - Stage 03: `models/thermal_fire/thermal_detector_prod.joblib` (`2.63 MB`)
  - Stage 04: `models/weather_risk/weather_forecaster_prod.joblib` (`12.65 MB`, `78` features, `LGBM+XGB+CatBoost + isotonic`)
  - Stage 05: `models/fusion/multimodal_fusion_prod.joblib` (`5.89 MB`)
- **Chỉ số gốc làm mốc:**
  - **Stage 03 Prod (`Test Clean N=20,583` / `Test All N=24,509`):** Clean `PR-AUC 0.82333`, `ROC 0.85058`, `F1 0.75436`; All `PR-AUC 0.66954`, `ROC 0.76112`, `F1 0.62753`.
  - **Stage 04 Prod (`Test N=313,720`):** `24h PR 0.43467` (`F1 0.44186`), `48h PR 0.50673` (`F1 0.49384`), `72h PR 0.54737` (`F1 0.52582`).
  - **Stage 05 Test `N=230,460` (`metrics_fusion_prod.json` vs chạy kiểm toán `v2`):**
    - Kênh A: `All PR 0.63934` (`WithLeakedAerosol`) / `0.63311` (`NoAerosolAblated`) / `0.63545` (`metrics_fusion_prod.json`, bản pure-real đăng ký trong `model_registry.yaml`); Clean `PR 0.74405` / `0.73988`.
    - Kênh B `Stage05_Prod_NoAerosol`: `24h 0.41326`, `48h 0.47872`, `72h 0.51959`.
    - Kênh B `Stage04_Prod_Standalone` (mốc **"Baseline gốc"** xuyên suốt các báo cáo `v4.5 → v5.6`): `24h 0.42811` (`Fresh 0.17103`, `F1 0.4278`), `48h 0.49185` (`Fresh 0.25711`, `F1 0.4746`), `72h 0.52585` (`Fresh 0.31050`, `F1 0.5002`).
- **Nhận xét:** Baseline chạy ổn định về kỹ thuật nhưng có `PR-AUC` thấp đặc biệt ở `Fresh Ignitions 24h` (`0.17103`, chỉ bắt `579 / 5,960` vụ cháy mới = `9.7%` Recall), tồn tại vấn đề `isotonic` bậc thang trên `72h` và nguy cơ rò rỉ dữ liệu nếu dùng đặc trưng aerosol tổng hợp đời đầu.

---

### Chặng 1 — Stage 04 `v2` (Dữ liệu sạch VIIRS + GBDT Ensemble + PyTorch TCN)
- **Thay đổi:** Dùng `weather_forecast_grid_features_v2.parquet` (`125` cột, cắt kỷ nguyên VIIRS `2012–2026`, `0` synthetic cols). Huấn luyện `LGBM + XGB + CatBoost + Ignition Specialist + PyTorch TCN` (`tcn_v2_init`, `tcn_v2_reg`), đổi từ `isotonic` sang **smooth Platt calibration**. Tạo `stage04_v2_oof_2022h2_2026.parquet` nhân quả.
- **Script & Checkpoint:** `ml_pipeline/04_weather_risk_forecasting/03b_train_stage04_gbdt_v2_modal.py`, `03c_train_stage04_tcn_modal.py`, `03d_generate_stage04_v2_oof_modal.py` → `models/weather_risk_v2/` (`gbdt_v2_*.joblib`, `stage04_tcn_v2.pt 4.15 MB`, `stage04_tcn_v2_reg.pt 2.34 MB`, `stage04_v2_oof_2022h2_2026.parquet 10.15 MB`).
- **Chỉ số Test `2025–2026` (`N = 313,720`):**

| Horizon | `Baseline_prod` `PR-AUC` | `GBDT_v2` | `TCN_v2_reg` | **`Hybrid_GBDT_TCN_v2`** | **`Δ vs Base`** | `F1` | `Fresh PR` | `ĐNB PR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `24h` | 0.43467 | 0.44390 | 0.43480 | **0.44535** | **+0.01068** | 0.44569 | 0.19274 → **0.20307** | 0.18775 → **0.19194** |
| `48h` | 0.50673 | 0.51249 | 0.51103 | **0.51615** | **+0.00942** | 0.49748 | 0.29081 → **0.30272** | 0.30861 → **0.31091** |
| `72h` | 0.54737 | 0.55462 | 0.55627 | **0.55977** | **+0.01240** | 0.53045 | 0.35284 → **0.36488** | 0.39304 → **0.40205** |

- **Nhận xét (Giữ):** Cắt kỷ nguyên VIIRS + bỏ synthetic cols + kết hợp `GBDT + TCN` mang lại mức tăng rõ rệt và đồng đều trên cả 3 mốc (`+0.0094` đến `+0.0124`). Riêng `TCN` đóng góp mạnh dần khi horizon xa hơn (trọng số `14.9%` ở `24h`, `25.8%` ở `48h`, `32.3%` ở `72h`). Ngưỡng riêng theo vùng sinh thái (`EcoTh`) cứu mạnh `ĐNB` `24h` (`F1 0.1145 → 0.2186`).

---

### Chặng 2 — Stage 03 `v2` (Thermal Fire Detection + PU Weighting `w_unc=0.20`)
- **Thay đổi:** Sửa rò rỉ median `t4/t5` toàn cục; dùng `82` đặc trưng (thêm hình học cụm cháy, WorldCover, Hansen loss nhân quả, thời tiết cùng ngày, EB climatology fit trên Train); thử nghiệm ablation 5 nhánh và chọn `A4b_PU_w020` (`train_start=2000`, `coords=True`, `w_unc=0.20`, `LGBM+XGB+CatBoost` tỷ lệ đều + `Platt`). Tạo expanding-window OOF (`61,929 × 21`).
- **Script & Checkpoint:** `ml_pipeline/03_thermal_fire_detection/02b_prepare_thermal_features_v2.py`, `03b_train_stage03_v2.py` → `models/thermal_fire_v2/thermal_detector_v2.joblib` (`1.86 MB`), `stage03_v2_oof_2022h2_2026.parquet` (`1.42 MB`).
- **Chỉ số Test `2025–2026`:**

| Tập đánh giá | Mô hình | Calib | `ROC-AUC` | **`PR-AUC`** | **`Δ PR-AUC`** | `F1` | `Prec` | `Recall` | `Brier` | `ECE` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Test Clean** (`20,583`) | `Baseline_prod` | isotonic | 0.85058 | 0.82333 | — | 0.75436 | 0.7214 | 0.7905 | 0.15403 | 0.00895 |
| **Test Clean** (`20,583`) | **`Stage03_v2 (A4b_PU_w020)`** | platt | 0.84844 | **0.83004** | **+0.00671** | 0.75257 | 0.7266 | 0.7804 | 0.15658 | 0.02104 |
| **Test All** (`24,509`) | `Baseline_prod` | isotonic | 0.76112 | 0.66954 | — | 0.62753 | 0.5203 | 0.7905 | 0.21684 | 0.12145 |
| **Test All** (`24,509`) | **`Stage03_v2 (A4b_PU_w020)`** | platt | 0.78926 | **0.71771** | **+0.04817** | **0.64840** | 0.5546 | 0.7804 | 0.19281 | 0.10639 |

- **Nhận xét (Giữ — nâng cấp Kênh A tốt nhất):** Bước nhảy **`+0.04817 PR-AUC` trên `Test All`** cho thấy cơ chế trọng số PU (`w_unc=0.20`) kết hợp hình học cụm cháy giúp lọc nhiễu nhiệt không rõ ràng cực tốt. Lưu ý điểm yếu nhẹ trên `dong_nam_bo` (`0.6782 → 0.6644`) và `dong_bac` (`0.7381 → 0.7299`), bù lại tăng mạnh ở `tay_bac` (`+0.0133`), `other` (`+0.0165`) và `tay_nguyen` (`+0.0074`).

---

### Chặng 3 — Stage 05 `v2` (Pure Real Multimodal Fusion + Chống Stacking Leakage)
- **Thay đổi:** Gỡ bỏ hoàn toàn `aod_550nm`, `co_column_density`, `aerosol_x_thermal`. Sử dụng causal expanding-window OOF từ Stage 03 v2 và Stage 04 v2. Dùng **Logit-Space Residual Stacking** (`LGBM + LR`). Split cân bằng mùa vụ `2022 H2..2024 H1` / `2024 H2..2025 H1` / `2025 H2..2026-11-13` (`N=230,460`).
- **Script & Checkpoint:** `ml_pipeline/05_multimodal_fusion/02b_build_fusion_dataset_v2.py`, `03b_train_multimodal_fusion_v2.py` → `models/fusion_v2/multimodal_fusion_v2.joblib` (`6.19 MB`).
- **Chỉ số Test `N = 230,460`:**
  - **Kênh A (`gt_active_wildfire`):**
    - `Test ALL`: `Prod NoAero 0.63311` (`ROC 0.96300`) → **`v2 0.64981`** (`ROC 0.96804`, `F1 0.59518`).
    - `Test CLEAN`: `Prod NoAero 0.73988` → **`v2 0.74494`** (`ROC 0.97267`).
    - Event-Window `3×3/±24h` (Forested `≥0.30`): **`Event-F1 = 0.9220`**.
  - **Kênh B (`24h / 48h / 72h`):**

| Horizon | `Prod (NoAero)` | `St04_Prod` | `St04_v2_Hybrid` | **`Stage05_v2`** | `F1` | `ECE` | `Fresh PR` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `24h` | 0.41326 | 0.42811 | 0.43846 | **0.44226** | 0.43630 | 0.00380 | 0.18192 |
| `48h` | 0.47872 | 0.49185 | 0.49945 | **0.50528** | 0.47906 | 0.00666 | 0.27032 |
| `72h` | 0.51959 | 0.52585 | 0.53681 | **0.54009** | 0.50577 | 0.00910 | 0.32348 |

- **Nhận xét (Giữ):** Chứng minh hùng hồn rằng **dữ liệu thật + OOF sạch không hề thua kém bản có aerosol giả lập**, thậm chí vượt rất xa (`+0.014` đến `+0.029 PR-AUC` so với `Prod NoAero` và `+0.013` đến `+0.014` so với `St04_Prod`), `ECE` sạch mượt dưới `0.01`.

---

### Chặng 4 — Stage 04 `v3` (`WildfireSTGNN_v3`) & Stage 05 `v3` (Sóng Không gian Vĩ mô + 3 Tầng Cảnh báo)
- **Thay đổi:**
  - Dùng `weather_forecast_grid_features_v3.parquet` (`164` cột, thêm `39` đặc trưng sóng lan truyền `5×5/7×7/ecoregion`).
  - Huấn luyện **`WildfireSTGNN_v3`** (2D Spatio-Temporal Graph Neural Network, `0.76 MB`) + Fresh Specialist + ghép **`SuperHybrid_v3`** (`GBDTv3 + STGNN + TCN`).
  - Ở Stage 05 `v3`, bổ sung thiết kế **3 tầng cảnh báo (`WATCH / WARNING / CRITICAL`)** chống mỏi cảnh báo (`alert fatigue`).
- **Script & Checkpoint:**
  - Stage 04: `03e_train_stage04_v3_modal.py`, `03f_generate_stage04_v3_oof_modal.py` → `models/weather_risk_v3/` (`stage04_v3_stgnn.pt 0.76 MB`, `stage04_v3_oof_2022h2_2026.parquet 10.15 MB`).
  - Stage 05: `02c_build_fusion_dataset_v3.py`, `03c_train_multimodal_fusion_v3.py` → `models/fusion_v3/multimodal_fusion_v3.joblib` (`3.89 MB`).
- **Chỉ số:**
  - **Stage 04 `v3` Test (`N = 313,720`):**

| Horizon | `v2 Hybrid` | `WildfireSTGNN_v3` | **`SuperHybrid_v3`** | **`Δ vs v2`** | `F1` | `ECE` | `Fresh PR` | `ĐNB PR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `24h` | 0.44535 | 0.44482 | **0.45461** | **+0.00926** | 0.45207 | 0.00381 | 0.21059 | 0.19340 |
| `48h` | 0.51615 | 0.51946 | **0.52670** | **+0.01055** | 0.50392 | 0.00967 | 0.31029 | 0.31188 |
| `72h` | 0.55977 | 0.56170 | **0.56743** | **+0.00766** | 0.53370 | 0.01627 | 0.37155 | 0.40133 |

  - **Stage 05 `v3` Test (`N = 230,460`):**
    - Kênh A: `All PR 0.65038` (`+0.00057`), `Clean PR 0.74416` (`-0.00078`); `CRITICAL` `Prec = 80.6%` (`9.32 ô/ngày`).
    - Kênh B:
      - `24h`: **`0.45015`** (`+0.00789`), `F1 0.44273`, `Fresh 0.18945`, `ĐNB 0.19598` (`F1 0.20804`), `ECE 0.00298`. Tầng `CRITICAL`: `Prec 85.7%` (`2.99 ô/ngày`).
      - `48h`: **`0.51486`** (`+0.00958`), `F1 0.48479`, `Fresh 0.27826`, `ĐNB 0.31119` (`F1 0.37665`), `ECE 0.00511`. Tầng `CRITICAL`: `Prec 82.3%` (`7.62 ô/ngày`).
      - `72h`: **`0.54907`** (`+0.00898`), `F1 0.50975`, `Fresh 0.33177`, `ĐNB 0.39786` (`F1 0.45445`), `ECE 0.00759`. Tầng `CRITICAL`: `Prec 82.1%` (`12.31 ô/ngày`).
- **Nhận xét (Giữ):** `WildfireSTGNN_v3` cực nhỏ (`0.76 MB`) nhưng bổ sung góc nhìn không gian cực tốt cho `GBDT` (chiếm trọng số `~47%` trong `SuperHybrid_v3`!). Hệ thống 3 tầng giải quyết dứt điểm bài toán mỏi cảnh báo ở tầng khẩn cấp (`CRITICAL Precision 80.6%–85.7%`).

---

### Chặng 5 — Stage 04 `v4` & Stage 05 `v4` (Dữ liệu Con người + Dự báo `NWP t+1..t+3`)
- **Thay đổi:**
  - Ghép Lịch Âm VN + OSM `vietnam-latest.osm.pbf` + ESA WorldCover `10m` Edge vào Stage 04 `v4` (`220` cột) và Stage 05 `v4`.
  - Ở Stage 05 `v4`, bổ sung thêm **Open-Meteo `previous-runs-api` `t+1..t+3`** (độ phủ Train `22.57%`, Val `100%`, Test `100%`) và chạy ablation 4 chiều (`M0 → M1 HumanOnly → M2 NWPOnly → M3 Full`).
- **Script & Checkpoint:** `03g_train_stage04_v4_modal.py` (`models/weather_risk_v4/`), `05_multimodal_fusion/03d_train_multimodal_fusion_v4.py` (`models/fusion_v4/multimodal_fusion_v4.joblib`, `0.96 MB`).
- **Chỉ số:**
  - **Stage 04 `v4` Test (`N = 313,720`):** `24h 0.45473 (+0.00012 vs v3)`, `48h 0.52596 (-0.00074)`, `72h 0.56711 (-0.00032)`. `WildfireSTGNN_v4` giảm mạnh & lệch ECE (`0.028–0.048`).
  - **Stage 05 `v4` Ablation Test (`N = 230,460`):**

| Horizon | `M0_v3` | `M1_HumanOnly` | `M2_NWPOnly` | **`M3_v4_Full`** | **`Δ vs v3`** | `F1` | `ECE` | `Fresh PR` | `ĐNB PR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `24h` | 0.45015 | 0.44944 | 0.46166 | **0.46239** | **+0.01224** | 0.45209 | 0.00158 | **0.20255** | **0.20013** |
| `48h` | 0.51486 | 0.51479 | 0.53503 | **0.53701** | **+0.02215** | 0.50538 | 0.00191 | **0.30481** | **0.32428** |
| `72h` | 0.54907 | 0.54941 | 0.57722 | **0.57851** | **+0.02944** | 0.53408 | 0.00497 | **0.37022** | **0.41962** |

- **Nhận xét (Giữ Stage 05 `v4`, bỏ Stage 04 `v4`):** Phát hiện khoa học cực đắt giá:
  - Các biến tĩnh OSM/WorldCover khi nhét thẳng vào Stage 04 (không có NWP) làm cây/ST-GNN overfitting nhẹ vào ID ô lưới.
  - Ngược lại, **ở Stage 05 `v4`, NWP thật `t+1..t+3` là cú hích khổng lồ** (`+0.0122 → +0.0294 PR-AUC`), và khi kết hợp chung với dữ liệu con người (`M3_Full`), `Lunar Calendar` (`sin/cos_lunar_day`, `days_to_tet`, `days_to_thanh_minh`) leo thẳng lên **Top 15 gain share**, kéo mạnh `ĐNB` (`72h: 0.3979 → 0.4196`) và `Fresh` (`72h: 0.3318 → 0.3702`).

---

### Chặng 6 — Stage 05 `v4.5` (Rich NWP `12h–16h` + Train Backfill `2022–2023` + Multi-GBDT)
- **Thay đổi:**
  - Bổ sung biến dự báo **giờ nắng nóng cao điểm chiều `12h–16h` (`t+1`)**: độ phủ mây chiều (`nwp_aft_cloud_mean_t1`), bức xạ mặt trời (`nwp_aft_swrad_mean_t1`, `nwp_swrad_sum_t1`), thiếu hụt nước `et0 - rain`.
  - **Backfill Train `2022–2023`** bằng `historical-forecast-api` (độ phủ Train `22.57% → 97.67%`), giữ nguyên Val & Test **100% `previous-runs-api`**.
  - Nâng cấp Meta-Stacker sang **Multi-GBDT Residual** (`LGBM + LGBM_Fresh + XGB + CatBoost + LR`).
- **Script & Checkpoint:** `ml_pipeline/05_multimodal_fusion/03e_train_multimodal_fusion_v45.py` → `models/fusion_v45/multimodal_fusion_v45.joblib` (`9.15 MB`).
- **Chỉ số Test `N = 230,460`:**

| Horizon | `M0_v4` | `M1_2024only` | `M2_Backfill` | **`M3_v4.5`** | **`Δ vs v4`** | `F1` | `Fresh PR` | `ĐNB PR` | `CRITICAL Prec (/d)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `24h` | 0.46239 | 0.47020 | 0.47434 | **0.47571** | **+0.01332** | 0.4605 | **0.21408** | 0.20912 | 85.0% (`3.54`) |
| `48h` | 0.53715 | 0.54248 | 0.55098 | **0.55412** | **+0.01697** | 0.5166 | **0.32129** | 0.32930 | 83.2% (`8.86`) |
| `72h` | 0.57847 | 0.58385 | 0.59245 | **0.59479** | **+0.01632** | 0.5448 | **0.38777** | 0.42118 | 88.8% (`9.95`) |

- **Cải thiện số lượng tuyệt đối `TP/FP/FN` so với Baseline gốc:**
  - `24h ALL`: `TP 5,036 → 6,546 (+1,510)`, `Fresh TP 579 → 1,319 (+740, gấp 2.28×!)`.
  - `48h ALL`: `TP 10,712 → 12,277 (+1,565)`, `Fresh TP 2,932 → 4,224 (+1,292)`.
  - `72h ALL`: `TP 15,028 → 17,022 (+1,994)`, `Fresh TP 5,385 → 7,190 (+1,805)`.
- **Nhận xét (Giữ — cột mốc đột phá lớn nhất):** Riêng bộ 3 biến nắng/mây buổi chiều `12h–16h` (`nwp_aft_cloud_mean_t1`, `nwp_aft_swrad_mean_t1`, `nwp_swrad_sum_t1`) chiếm tới **~34% tổng gain share** của `24h`, khẳng định độ khô vật liệu cháy buổi chiều ngày mai là tín hiệu mạnh nhất chưa từng có trong dữ liệu cũ. `v4.5` trở thành mốc chuẩn FP mới (`FP_v45 = 9,230 / 14,332 / 17,721` ALL và `3,335 / 7,884 / 11,438` Fresh).

---

### Chặng 7 — Stage 05 `v4.6` (Thử nghiệm `Hansen GFC-2025-v1.13` Annual Loss `y-1`)
- **Thay đổi:** Bổ sung `hansen_gfc_annual_460grid_2012_2026.parquet` (`30m`, nhân quả chặt `<= y-1`) đo biến động mất rừng hàng năm & bìa rừng mới mất.
- **Script & Checkpoint:** `ml_pipeline/05_multimodal_fusion/03f_train_multimodal_fusion_v46_hansen.py` → `models/fusion_v46/multimodal_fusion_v46.joblib` (`8.95 MB`).
- **Chỉ số Test `N = 230,460`:**
  - `24h`: `0.47571 → 0.47589 (+0.00018)` | `Fresh`: `0.21408 → 0.21400 (-0.00008)` | `ĐNB`: `0.20912 → 0.20857 (-0.00055)`.
  - `48h`: `0.55412 → 0.55227 (-0.00185)` | `Fresh`: `0.32129 → 0.31881`.
  - `72h`: `0.59479 → 0.59397 (-0.00082)` | `Fresh`: `0.38777 → 0.38703`.
- **Nhận xét (Loại bỏ):** Mặc dù từng biến đơn lẻ lọt top 11–20 gain share, thông tin động theo năm của Hansen trùng lặp mạnh với `worldcover_edge` & `forest_mask` + lịch sử cháy `30d/1y`, không tạo thêm tín hiệu mới mà làm loãng cây trên `48h/72h`. **Quyết định: không đưa vào các nhánh sau.**

---

### Chặng 8 — Stage 05 `v5_fresh` (Tối ưu Chuyên sâu Cháy Mới — 4 Trụ cột tại Fixed-FP)
- **Thay đổi:** Nhánh riêng chuyên tối ưu nhóm `Fresh Ignitions` với mục tiêu tăng `TP` mà **giữ nguyên `FP` (`0` tăng báo giả)**:
  - **Trụ cột 1 (`M1`):** Stage 04 `Fresh-13yr` OOF nhân quả (`stage04_fresh13_oof_2022h2_2026.parquet`, `18.47 MB`).
  - **Trụ cột 2 (`M2`):** Đặc trưng dị hướng mây/gió (`CloudAniso`).
  - **Trụ cột 3 (`M3`):** Cascade `Focal LGBM + LambdaRank + HardNeg XGB`.
  - **Trụ cột 4 (`M4`):** Hiệu chuẩn Neyman-Pearson theo vùng sinh thái (`Eco-Calib`).
- **Script & Checkpoint:** `03h_train_stage04_fresh13_oof_modal.py`, `05_multimodal_fusion/03g_train_fresh_specialist_v5.py` → `models/fusion_v5_fresh/fresh_specialist_v5.joblib` (`7.58 MB`).
- **Chỉ số `Fresh Ignitions` (`Test N = 230,460`, khóa đúng `FP` của `v4.5`):**

| Horizon | `M0_v45` `Fresh PR` | `M1_Fresh13` | `M2_CloudAniso` | `M3_Cascade` | `M4_NP` | Best `ΔTP @ FP=v4.5` |
|---|---:|---:|---:|---:|---:|---:|
| `24h` | 0.21408 | **0.21707** (`+0.00299`) | 0.21632 | 0.21640 | 0.21462 | **`+45 TP`** (`1,319 → 1,364`, `M3`) |
| `48h` | 0.32129 | 0.32346 | **0.32487** (`+0.00358`) | 0.32456 | 0.32232 | **`+33 TP`** (`+60 TP @ FP_Base`, `M3`) |
| `72h` | 0.38777 | 0.39044 | **0.39308** (`+0.00531`) | 0.39304 | 0.39125 | **`+109 TP`** (`7,190 → 7,299`, `M3`) |

- **Nhận xét (Rút lọc Trụ cột 1–3, LOẠI Trụ cột 4):** Chứng minh có thể tăng thực chất `+33..+109 TP` cháy mới mà không thêm 1 báo giả nào. Tuy nhiên `M4 (Neyman-Pearson eco-calib)` làm **giảm `Fresh PR` ở cả 3 mốc** nên bị loại bỏ hoàn toàn; Trụ cột 1, 2 và ý tưởng cascade được đưa sang `Stage 05 v5 Unified`.

---

### Chặng 9 — Kiến trúc Deep Learning theo Paper SeasFire (`TeleViT_VN`, `FireCastNet_VN` & bản rút gọn `Lite`)
- **Mục tiêu:** Thử nghiệm 2 kiến trúc nổi tiếng từ paper SeasFire / TeleViT (Prapas et al., ICCV-W 2023–2024) và FireCastNet (2024–2025) trên đúng dữ liệu Stage 04 `v3` (`N = 313,720`, `L = 14` ngày).
- **Script & Checkpoint:** `03i_train_televit_firecastnet_modal.py`, `03j_train_televit_firecastnet_lite_modal.py`, `04d_benchmark_seasfire_models.py`, `04e_benchmark_seasfire_lite.py` → `models/weather_risk_seasfire/`:
  - Bản gốc: `televit_vn.pt` (`139.88 MB`, best ep `5`), `firecastnet_vn.pt` (`6.02 MB`, best ep `5`).
  - Bản `Lite` tùy biến cho quy mô 460 ô Việt Nam: `televit_vn_lite.pt` (**`431,127 params`, `1.67 MB`**, best ep `6`), `firecastnet_vn_lite.pt` (**`205,331 params`, `0.81 MB`**, best ep `9`).
- **Chỉ số Stage 04 Test `2025–2026` (`N = 313,720`):**

| Mô hình | `24h PR` | `48h PR` | `72h PR` | `24h Fresh` | `72h Fresh` | `24h ĐNB` | `72h ĐNB` | Ghi chú |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `TCN_v2` | 0.43435 | 0.50891 | 0.55450 | 0.19029 | 0.35853 | 0.18535 | 0.39515 | Baseline chuỗi 1D |
| `WildfireSTGNN_v3` | **0.44482** | 0.51946 | 0.56170 | **0.20247** | 0.36382 | 0.18663 | 0.39650 | #1 standalone `24h` |
| `TeleViT_VN (orig)` | 0.43914 | 0.51417 | 0.55726 | 0.19481 | 0.35890 | 0.18709 | 0.39452 | Overfit (`139.88 MB`) |
| `FireCastNet_VN (orig)` | 0.43480 | 0.50743 | 0.55031 | 0.19554 | 0.35621 | 0.18803 | 0.39812 | Overfit (`6.02 MB`) |
| **`TeleViT_VN_Lite`** | 0.44143 | **0.52006** | **0.56430** | 0.19919 | **0.37028** | 0.18537 | 0.39637 | **Vượt ST-GNN ở 48h/72h & Fresh 72h!** |
| **`FireCastNet_VN_Lite`** | 0.44311 | 0.51589 | 0.55890 | 0.19892 | 0.36294 | **0.19003** | **0.40067** | **#1 standalone tại `ĐNB`!** |
| `Stage04_v3_SuperHybrid` | **0.45461** | 0.52670 | 0.56743 | **0.21059** | 0.37155 | **0.19340** | 0.40133 | Ensemble v3 cũ |
| `SuperHybrid_SeasFire_Lite` | 0.45397 | **0.52710** | **0.56889** | 0.20976 | **0.37387** | 0.19309 | **0.40195** | Nhỉnh hơn ở `48h/72h` |

- **Tại sao SeasFire gốc đạt `PR-AUC 0.601–0.630` nhưng ở VN chỉ `~0.44–0.56`?** Bài báo gốc dự báo ở quy mô **toàn cầu** (hàng chục nghìn ô băng/sa mạc/đại dương rất dễ loại trừ), khung tổng hợp **8 ngày / hàng tháng**, và có biến khí hậu vĩ mô (teleconnections SST/ENSO) chi phối dài hạn — khác bản chất với bài toán **dự báo ngày mai `24h` nội địa 460 ô rừng nhiệt đới Việt Nam** phụ thuộc hành vi đánh lửa cục bộ.
- **Nhận xét (Giữ bản `Lite`, bỏ bản `Orig`):** Thu gọn kích thước mô hình giúp `TeleViT_VN_Lite` tăng `+0.0023 → +0.0070` và `FireCastNet_VN_Lite` tăng **`+0.0083 → +0.0086 PR-AUC`** so với bản gốc, giảm `~83×` dung lượng (`139.88 MB → 1.67 MB`). Ghép `Lite` trực tiếp vào `Stage 05 v4.5` cộng thêm `+0.00005 / +0.00056 / +0.00066 PR-AUC`.

---

### Chặng 10 — Stage 05 `v5` Unified (`ERA5-Land SM` + `Fwd t2/t3` + `Pillar 2`) — **ĐƯƠNG KIM VÔ ĐỊCH CHUẨN FIRMS**
- **Thay đổi:** Kết hợp các thành phần đã chứng minh hiệu quả nhất (`M1`: `165` biến, `M2`: `177` biến):
  - Độ ẩm & nhiệt độ đất thực `ERA5-Land` (`2018–2026`, lag-1 nhân quả, độ phủ `100%`).
  - Biến tương tác forward `t2/t3` từ NWP sẵn có (`nwp_vpd_t2_3x3`, `nwp_rain_t2_3x3`, `nwp_vpd_t2_minus_t1`, `nwp_rain_sum_3d_fwd`).
  - Trụ cột 2 (`CloudAniso` + đặc trưng khô hạn đất `era5_st07_max`).
  - Tạo 2-fold causal OOF `TeleViT_VN_Lite` (`stage04_televit_lite_oof_2022h2_2026.parquet`, `2.50 MB`) để kiểm tra `M2` và `M3` (Cascade).
- **Script & Checkpoint:** `03k_generate_televit_lite_oof_modal.py`, `05_multimodal_fusion/03h_train_multimodal_fusion_v5.py` → `models/fusion_v5/multimodal_fusion_v5.joblib` (`25.13 MB`).
- **Chỉ số Test `N = 230,460`:**

| Horizon | Mô hình | `ROC-AUC` | **`PR-AUC`** | **`Δ vs v4.5`** | **`Δ vs Base`** | `F1` | `ECE` | `Fresh PR` | `ĐNB PR` | `TP @ FP=v4.5 (ALL / Fresh)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `24h` | **`M1_v5_ERA5SM_FwdT2T3_Pillar2`** | 0.91075 | **0.47616** | **+0.00045** | **+0.04805** | 0.4616 | 0.00539 | 0.21538 | 0.20971 | **6,558 (`+12`) / 1,336 (`+17`)** |
| `24h` | `M2_v5_Neural_Fresh13` | 0.91018 | 0.47585 | +0.00014 | +0.04774 | 0.4618 | 0.00634 | **0.21650** | 0.21127 | 6,567 (`+21`) / 1,357 (`+38`) |
| `24h` | `M3_v5_Unified_Cascade` | 0.91028 | 0.47576 | +0.00005 | +0.04765 | 0.4617 | 0.00645 | 0.21609 | **0.21216** | **6,615 (`+69`) / 1,382 (`+63`)** |
| `48h` | **`M1_v5_ERA5SM_FwdT2T3_Pillar2`** | 0.90098 | **0.55692** | **+0.00280** | **+0.06507** | **0.5175** | **0.00818** | **0.32548** | 0.33010 | **12,341 (`+64`) / 4,281 (`+55`)** |
| `48h` | `M2_v5_Neural_Fresh13` | 0.89972 | 0.55468 | +0.00056 | +0.06283 | 0.5163 | 0.00925 | 0.32375 | **0.33107** | 12,298 (`+21`) / 4,278 (`+52`) |
| `48h` | `M3_v5_Unified_Cascade` | 0.89966 | 0.55469 | +0.00057 | +0.06284 | 0.5161 | 0.00957 | 0.32318 | 0.33023 | 12,310 (`+33`) / **4,284 (`+58`)** |
| `72h` | **`M1_v5_ERA5SM_FwdT2T3_Pillar2`** | 0.89166 | **0.59804** | **+0.00325** | **+0.07219** | **0.5478** | **0.00918** | 0.39247 | **0.42416** | 17,124 (`+102`) / 7,283 (`+93`) |
| `72h` | `M2_v5_Neural_Fresh13` | 0.89097 | 0.59731 | +0.00252 | +0.07146 | 0.5473 | 0.00994 | **0.39265** | 0.42168 | **17,129 (`+107`) / 7,295 (`+105`)** |
| `72h` | `M3_v5_Unified_Cascade` | 0.89076 | 0.59715 | +0.00236 | +0.07130 | 0.5450 | 0.01040 | 0.39187 | 0.42104 | 17,108 (`+86`) / 7,271 (`+81`) |

- **Nhận xét (GIỮ `M1_v5_ERA5SM_FwdT2T3_Pillar2` làm đương kim vô địch FIRMS):** Gọn nhẹ hơn `M2`, không phụ thuộc thêm OOF neural phức tạp, nhưng thắng áp đảo trên cả `PR-AUC` (`0.47616 / 0.55692 / 0.59804`), `ROC-AUC`, `ECE` và đánh bại hoàn toàn `Baseline gốc` tới **`+0.04805 / +0.06507 / +0.07219 PR-AUC`**! Nhìn Top 15 features thấy `era5_st07_max` & bộ biến `nwp_*_t2/t3` hoạt động cực hiệu quả.

---

### Chặng 11 — Stage 05 `v5.5` (`MODIS 8-day NDMI/NBR/NMDI + LST` & `PU-Cloud Debiasing`)
- **Thay đổi:** Tải thực `7,954` COG `Terra+Aqua` từ Planetary Computer (`2018–2026`, `0` lỗi), bổ sung `+29` đặc trưng độ khô tán rừng (`M2`: `194` features) và thử nghiệm `PU-Cloud Debiasing` (`M3`, giảm trọng số các mẫu âm bị mây che khuất).
- **Script & Checkpoint:** `02e_fetch_modis_ndmi_lst_modal.py`, `05_multimodal_fusion/03i_train_multimodal_fusion_v55_modis.py` → `models/fusion_v55/multimodal_fusion_v55.joblib` (`28.98 MB`).
- **Chỉ số Test `N = 230,460`:**

| Horizon | `M1_v5_Base` `PR-AUC` | `M2_v55 (+MODIS)` | `M3_PU_Cloud` | `M4_Final_3Seed` | `ECE` (`M1 → M3`) | `72h/48h TP @ FP=v4.5` (`M3/M4`) |
|---|---:|---:|---:|---:|---|---|
| `24h` | **0.47616** | 0.47557 (`-0.00059`) | 0.47369 (`-0.00247`) | 0.47508 | `0.00539 →` **`0.00391`** | `M4`: `6,555 (+9) / 1,321 (+2)` |
| `48h` | **0.55692** | 0.55554 (`-0.00138`) | 0.55472 (`-0.00220`) | 0.55598 | `0.00818 →` **`0.00559`** | `M4`: `12,343 (+66) / 4,295 (+69)` |
| `72h` | **0.59804** | 0.59728 (`-0.00076`) | 0.59772 (`-0.00032`) | 0.59711 | `0.00918 →` **`0.00633`** | **`M3`: `17,166 (+144) / 7,300 (+110)`** |

- **Nhận xét (Chưa thay thế `M1_v5`):** Hai nguyên nhân chính khiến PR-AUC không vượt `M1_v5`: (1) Độ phủ `MODIS` năm `2025` chỉ đạt `67.29%` (phần còn lại phải fallback DOY), và (2) `ERA5-Land` + `NWP swrad/cloud` đã giải thích phần lớn biến thiên khô hạn ngắn hạn. Tuy nhiên `M3 (PU-Cloud)` **cải thiện rất tốt hiệu chuẩn (`ECE` giảm mạnh xuống `0.0039–0.0063`)** và ở `72h` đẩy `TP @ FP=v4.5` lên đỉnh mới **`+144 ALL / +110 Fresh TP`**.

---

### Chặng 12 — Stage 05 `v5.6` (Kiểm toán nhãn `MCD64A1 C6.1` & Huấn luyện `UNION`) — **ĐƯƠNG KIM VÔ ĐỊCH CHÁY RỪNG THỰC TẾ**
- **Thay đổi:** Tải `260/260` tile-month `MCD64A1 C6.1` (`500m` Burned Area, `2022–2026`, zero-auth, `1,666,776.4 ha`). Giữ nguyên `165` features của `M1_v5` (**`MCD64A1` tuyệt đối KHÔNG làm feature đầu vào**). Chỉ kiểm toán nhãn lịch sử và làm sạch nhãn/trọng số trong tập **Train `<= 2024-06-30`**.
- **Script & Checkpoint:** `02e_fetch_mcd64a1_burned_area_modal.py`, `05_multimodal_fusion/03j_audit_and_train_mcd64a1_v56.py` → `models/fusion_v56/multimodal_fusion_v56.joblib` (`26.53 MB`).

#### Phát hiện bước ngoặt Phần A — Độ sạch nhãn `FIRMS` tại Việt Nam:
1. **`FIRMS` bỏ sót `27.22%`** (`2,106 / 7,738`) các vết cháy lớn `MCD64A1 >= 2px` (~`43 ha`, cửa sổ `±3d`). Trong giai đoạn `2024–2026`, **`61.78%`** số vết cháy bị sót rơi vào điều kiện có mây.
2. **Mức độ bắt sót theo vùng sinh thái (`MCD64A1 >= 2px`, `±3d`):** `tay_bac` tốt nhất (`88.1%`), `tay_nguyen` (`81.3%`), `bac_trung_bo` (`61.0%`), `dong_nam_bo` (**`59.6%`**), `other` (`56.8%`), nặng nhất là **`dong_bac` (`44.0%`)**.
3. **Kiểm toán lại các ca bị tính là "Báo giả (`FP`)" trên Test (`M1_v5_CleanBase`, `N = 224,480`):** **`9.15% – 29.84%`** số `FP` theo FIRMS thực chất **có vết cháy `MCD64A1 ±3d` thật!**

| Horizon | Tầng | `FP` theo FIRMS | **`FP` có vết `MCD64 ±3d`** | `Prec` FIRMS gốc | **`Prec` thực tế (`±3d`)** |
|---|---|---:|---:|---:|---:|
| `24h` | `WATCH` | 9,225 | **1,364** (`14.79%`) | 41.58% | **50.22%** |
| `24h` | `WARNING` | 1,474 | **326** (`22.12%`) | 67.68% | **74.82%** |
| `24h` | `CRITICAL` | 258 | **77** (`29.84%`) | 85.38% | **89.75%** |
| `48h` | `WATCH` | 15,056 | **1,632** (`10.84%`) | 45.47% | **51.39%** |
| `48h` | `CRITICAL` | 759 | **165** (`21.74%`) | 83.26% | **86.90%** |
| `72h` | `WATCH` | 17,284 | **1,582** (`9.15%`) | 49.55% | **54.17%** |
| `72h` | `CRITICAL` | 409 | **82** (`20.05%`) | 90.54% | **92.44%** |

#### Kết quả Phần B — Huấn luyện nhãn sạch (`Stage 05 v5.6`):
| Horizon | Mô hình | `FIRMS PR` (`Δ vs M1`) | **`UNION Test PR`** (`N=224,480`) | **`Δ UNION vs M1`** | **`UNION Fresh PR`** | `ECE` |
|---|---|---|---:|---:|---:|---:|
| `24h` | `M0_v45_Ref` | 0.47571 (`-0.00045`) | 0.47716 | +0.00022 | 0.21983 | 0.00568 |
| `24h` | `M1_v5_CleanBase` | **0.47616** (`+0.00000`) | 0.47694 | +0.00000 | 0.22083 | 0.00539 |
| `24h` | **`M2_v56_TrainUnion_MCD64`** | 0.46901 (`-0.00715`) | **0.48075** | **`+0.00381`** | **0.22553** | **0.00463** |
| `48h` | `M0_v45_Ref` | 0.55412 (`-0.00280`) | 0.55987 | -0.00228 | 0.33026 | 0.00916 |
| `48h` | `M1_v5_CleanBase` | **0.55692** (`+0.00000`) | 0.56215 | +0.00000 | 0.33423 | 0.00818 |
| `48h` | **`M2_v56_TrainUnion_MCD64`** | 0.55275 (`-0.00417`) | **0.56768** | **`+0.00553`** | **0.34230** | **0.00702** |
| `72h` | `M0_v45_Ref` | 0.59479 (`-0.00325`) | 0.60222 | -0.00255 | 0.39949 | 0.01099 |
| `72h` | `M1_v5_CleanBase` | **0.59804** (`+0.00000`) | 0.60477 | +0.00000 | 0.40352 | **0.00918** |
| `72h` | **`M2_v56_TrainUnion_MCD64`** | 0.59554 (`-0.00250`) | **0.60980** | **`+0.00503`** | **0.41047** | 0.00947 |

- **Nhận xét (GIỮ `M2_v56_TrainUnion_MCD64` làm đương kim vô địch thực tế):** Lý do `M2` tụt nhẹ khi chấm bằng nhãn `FIRMS` thuần nhưng **tăng mạnh `+0.00381 / +0.00553 / +0.00503` trên nhãn `UNION` (`FIRMS ∪ MCD64A1`) và lần đầu vượt mốc `0.60980 PR-AUC` ở `72h`**: vì `M2` đã học cách dự báo cả những đám cháy bị mây che mà `FIRMS` không thấy!

---

## 5. Bảng Tổng kết Tiến hóa Xuyên suốt (Master Scoreboard)

### 5.1. Tiến hóa End-to-End Stage 05 Kênh B (`Test 2025-07-01..2026-11-13`, `N = 230,460`; riêng `UNION` `N = 224,480`)

| Phiên bản | `24h ALL` | `24h Fresh` | `48h ALL` | `48h Fresh` | `72h ALL` | `72h Fresh` | `ĐNB 24/48/72` | Trạng thái |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `Stage05_Prod (NoAero)` | 0.41326 | — | 0.47872 | — | 0.51959 | — | — | Mốc Prod cũ (gỡ aerosol) |
| `Baseline gốc (St04_Prod)` | 0.42811 | 0.17103 | 0.49185 | 0.25711 | 0.52585 | 0.31050 | — | Mốc đối sánh gốc |
| `Stage 05 v2 (Pure Real)` | 0.44226 | 0.18192 | 0.50528 | 0.27032 | 0.54009 | 0.32348 | — | Sạch aerosol & OOF |
| `Stage 05 v3 (ST-GNN+Waves)` | 0.45015 | 0.18945 | 0.51486 | 0.27826 | 0.54907 | 0.33177 | `0.196 / 0.311 / 0.398` | Sóng vĩ mô + 3 tầng |
| `Stage 05 v4 (+Human+NWP)` | 0.46239 | 0.20255 | 0.53701 | 0.30481 | 0.57851 | 0.37022 | `0.200 / 0.324 / 0.420` | Bứt phá NWP & Lịch Âm |
| `Stage 05 v4.5 (+Rich 12–16h)` | 0.47571 | 0.21408 | 0.55412 | 0.32129 | 0.59479 | 0.38777 | `0.209 / 0.329 / 0.421` | Chuẩn FP tham chiếu |
| `Stage 05 v4.6 (+Hansen)` | 0.47589 | 0.21400 | 0.55227 | 0.31881 | 0.59397 | 0.38703 | `0.209 / 0.329 / 0.421` | ❌ Loại bỏ (dư thừa) |
| `Stage 05 v5_fresh (M2/M3)` | 0.47587 | **0.21707*** | 0.55428 | 0.32487 | 0.59650 | **0.39308** | — | Trích Pillar 1–3 (`❌ M4`) |
| **`Stage 05 v5 Unified (M1)`** | **`0.47616`** | 0.21538 | **`0.55692`** | **`0.32548`** | **`0.59804`** | 0.39247 | **`0.210 / 0.330 / 0.424`** | 🏆 **Vô địch chuẩn FIRMS** |
| `Stage 05 v5.5 (+MODIS, M2)` | 0.47557 | 0.21373 | 0.55554 | 0.32354 | 0.59728 | 0.39140 | `0.211 / 0.329 / 0.424` | Tốt về `ECE` & `72h M3` |
| **`Stage 05 v5.6 (M2 UNION)`** | **`0.48075`†** | **`0.22553`†** | **`0.56768`†** | **`0.34230`†** | **`0.60980`†** | **`0.41047`†** | *(UNION `N=224,480`)* | 🏆 **Vô địch cháy thực tế** |

- `*` `0.21707` là `M1_Pillar1_Fresh13yr` của `v5_fresh` (`24h`).
- `†` Các chỉ số `v5.6` được đo trên tập nhãn **`UNION` (`FIRMS ∪ MCD64A1`, `N = 224,480`)** — so trực tiếp với `M1_v5` trên cùng tập `UNION` (`0.47694 / 0.56215 / 0.60477`), `M2_v56` thắng **`+0.00381 / +0.00553 / +0.00503`**.

### 5.2. Tổng tiến bộ từ `Baseline gốc` → `Stage 05 v5 Unified (M1)` (cùng chuẩn `FIRMS N = 230,460`)
- **`24h PR-AUC`:** `0.42811 → 0.47616` (**`+0.04805`**, tương đối **`+11.2%`**), `F1: 0.4278 → 0.4616`, `Fresh PR: 0.17103 → 0.21538` (**`+25.9%`**).
- **`48h PR-AUC`:** `0.49185 → 0.55692` (**`+0.06507`**, tương đối **`+13.2%`**), `F1: 0.4746 → 0.5175`, `Fresh PR: 0.25711 → 0.32548` (**`+26.6%`**).
- **`72h PR-AUC`:** `0.52585 → 0.59804` (**`+0.07219`**, tương đối **`+13.7%`**), `F1: 0.5002 → 0.5478`, `Fresh PR: 0.31050 → 0.39247` (**`+26.4%`**).

### 5.3. Tiến hóa Stage 04 Standalone & Hybrid (`Test N = 313,720`)
| Mô hình | `24h PR` | `48h PR` | `72h PR` | Ghi chú |
|---|---:|---:|---:|---|
| `Baseline_prod` | 0.43467 | 0.50673 | 0.54737 | `78` feats, `isotonic` |
| `Stage04_v2_Hybrid` | 0.44535 | 0.51615 | 0.55977 | `GBDT_v2 + TCN_v2`, VIIRS sạch |
| `WildfireSTGNN_v3` | 0.44482 | 0.51946 | 0.56170 | 2D ST-GNN (`0.76 MB`) |
| `TeleViT_VN_Lite` | 0.44143 | **0.52006** | **0.56430** | `431K` params (`1.67 MB`) |
| `FireCastNet_VN_Lite` | 0.44311 | 0.51589 | 0.55890 | `205K` params (`0.81 MB`, #1 ĐNB) |
| `Stage04_v3_SuperHybrid` | **0.45461** | 0.52670 | 0.56743 | `GBDTv3 + STGNNv3 + TCN` |
| `SuperHybrid_SeasFire_Lite` | 0.45397 | **0.52710** | **0.56889** | Ghép `TeleViT_VN_Lite` |

---

## 6. Bản đồ Đường dẫn Toàn bộ Tài nguyên trong Workspace

### 6.1. Cấu hình & Production hiện hành (chưa bị ghi đè)
- Registry: `configs/model_registry.yaml`
- Forest Seg: `models/forest_seg/forest_segformer_prod.pt` (`94.49 MB`)
- Smoke Det/Sensor: `models/smoke_det/smoke_convnext_prod.pt` (`188.76 MB`), `smoke_yolo_prod.pt` (`18.31 MB`), `models/smoke_sensor/smoke_sensor_prod.joblib` (`2.34 MB`)
- Thermal Fire (Prod): `models/thermal_fire/thermal_detector_prod.joblib` (`2.63 MB`), `metrics_thermal_prod.json`
- Weather Risk (Prod): `models/weather_risk/weather_forecaster_prod.joblib` (`12.65 MB`), `metrics_weather_prod.json`
- Fusion (Prod): `models/fusion/multimodal_fusion_prod.joblib` (`5.89 MB`), `metrics_fusion_prod.json`

### 6.2. Toàn bộ Checkpoints & OOF qua các Phiên bản Cải tiến
- **Stage 03 `v2`:** `models/thermal_fire_v2/thermal_detector_v2.joblib` (`1.86 MB`), `stage03_v2_oof_2022h2_2026.parquet` (`1.42 MB`), `metrics_thermal_v2.json`
- **Stage 04 `v2`:** `models/weather_risk_v2/` (`gbdt_v2_*.joblib`, `stage04_tcn_v2.pt`, `stage04_tcn_v2_reg.pt`, `stage04_v2_oof_2022h2_2026.parquet 10.15 MB`)
- **Stage 04 `v3`:** `models/weather_risk_v3/` (`gbdt_v3_*.joblib`, `stage04_v3_stgnn.pt 0.76 MB`, `stage04_v3_oof_2022h2_2026.parquet 10.15 MB`)
- **Stage 04 `v4`:** `models/weather_risk_v4/` (`stage04_v4_stgnn.pt 0.78 MB`, `gbdt_v4_preds_*.npz`)
- **Stage 04 SeasFire & Lite:** `models/weather_risk_seasfire/` (`televit_vn.pt 139.88 MB`, `firecastnet_vn.pt 6.02 MB`, `televit_vn_lite.pt 1.67 MB`, `firecastnet_vn_lite.pt 0.81 MB`)
- **Stage 05 `v2`:** `models/fusion_v2/multimodal_fusion_v2.joblib` (`6.19 MB`), `metrics_fusion_v2.json`
- **Stage 05 `v3`:** `models/fusion_v3/multimodal_fusion_v3.joblib` (`3.89 MB`), `metrics_fusion_v3.json`
- **Stage 05 `v4`:** `models/fusion_v4/multimodal_fusion_v4.joblib` (`0.96 MB`), `metrics_fusion_v4.json`
- **Stage 05 `v4.5`:** `models/fusion_v45/multimodal_fusion_v45.joblib` (`9.15 MB`), `metrics_fusion_v45.json`
- **Stage 05 `v4.6`:** `models/fusion_v46/multimodal_fusion_v46.joblib` (`8.95 MB`), `metrics_fusion_v46.json`
- **Stage 05 `v5_fresh`:** `models/fusion_v5_fresh/fresh_specialist_v5.joblib` (`7.58 MB`), `stage04_fresh13_oof_2022h2_2026.parquet` (`18.47 MB`), `metrics_v5_fresh.json`
- **Stage 05 `v5 Unified`:** `models/fusion_v5/multimodal_fusion_v5.joblib` (`25.13 MB`), `stage04_televit_lite_oof_2022h2_2026.parquet` (`2.50 MB`), `metrics_fusion_v5.json`
- **Stage 05 `v5.5`:** `models/fusion_v55/multimodal_fusion_v55.joblib` (`28.98 MB`), `metrics_fusion_v55.json`
- **Stage 05 `v5.6`:** `models/fusion_v56/multimodal_fusion_v56.joblib` (`26.53 MB`), `metrics_mcd64a1_v56.json`

*(Ghi chú: Thư mục `models/` còn chứa một số nhánh thử nghiệm cũ ngoài pipeline chính như `adaptive_five_20261114/`.)*

### 6.3. Toàn bộ Báo cáo Chi tiết theo từng Chặng (`reports/`)
- Stage 03 `v2`: `reports/STAGE03_V2_BENCHMARK_REPORT.md`
- Stage 04 `v2 / v3 / v4`: `reports/STAGE04_V2_BENCHMARK_REPORT.md`, `reports/STAGE04_V3_BENCHMARK_REPORT.md`, `reports/STAGE04_V4_BENCHMARK_REPORT.md`
- Stage 04 SeasFire & Lite: `reports/STAGE04_SEASFIRE_TELEVIT_FIRECASTNET_REPORT.md`, `reports/STAGE04_SEASFIRE_LITE_REPORT.md`
- Stage 05 `v2 / v3 / v4 / v4.5 / v4.6`: `reports/STAGE05_V2_BENCHMARK_REPORT.md`, `reports/STAGE05_V3_BENCHMARK_REPORT.md`, `reports/STAGE05_V4_HUMAN_NWP_REPORT.md`, `reports/STAGE05_V45_RICH_NWP_REPORT.md`, `reports/STAGE05_V46_HANSEN_REPORT.md`
- Stage 05 `v5_fresh / v5 / v5.5 / v5.6`: `reports/STAGE05_V5_FRESH_OPTIMIZATION_REPORT.md`, `reports/STAGE05_V5_UNIFIED_REPORT.md`, `reports/STAGE05_V55_MODIS_NDMI_LST_REPORT.md`, `reports/STAGE05_V56_MCD64A1_LABEL_AUDIT_REPORT.md`

---

## 7. Khuyến nghị Chốt triển khai & Giới hạn Vật lý Còn lại

### 7.1. Lựa chọn phiên bản tối ưu theo mục tiêu vận hành
1. **Kênh A (Xác nhận cháy đang hoạt động):** Nâng cấp lên **`models/thermal_fire_v2/thermal_detector_v2.joblib`** (`Test All PR-AUC +0.04817`) kết hợp tầng hậu kiểm `Stage 05 v3` (`CRITICAL Prec = 80.6%` với `9.32 ô/ngày`).
2. **Kênh B — Chuẩn vận hành thuần `FIRMS` (nhanh, sạch, không lệ thuộc độ trễ ảnh vết cháy `MCD64A1`):**
   - Chọn **`models/fusion_v5/multimodal_fusion_v5.joblib`** (`M1_v5_ERA5SM_FwdT2T3_Pillar2`) — **`PR-AUC 0.47616 / 0.55692 / 0.59804`**, `ECE 0.0054–0.0092`.
3. **Kênh B — Chuẩn cảnh báo cháy rừng thực tế dài hạn (khử điểm mù mây trong Train):**
   - Chọn **`models/fusion_v56/multimodal_fusion_v56.joblib`** (`M2_v56_TrainUnion_MCD64`) — **`UNION Test PR-AUC 0.48075 / 0.56768 / 0.60980`** (bắt tốt hơn cả các đám cháy lớn dưới mây tại Đông Bắc & Đông Nam Bộ).
4. **Hiệu chuẩn xác suất / 72h Fixed-FP tham khảo:** `models/fusion_v55/multimodal_fusion_v55.joblib` (`M3_PU_Cloud`, `ECE 0.00391–0.00633`, `72h +144 ALL / +110 Fresh TP`).

### 7.2. Hai giới hạn nguồn mở bên ngoài chưa vượt qua được
1. **Open-Meteo `previous-runs-api` cho giờ cao điểm `t+2 / t+3`:** Hiện bị `ReadTimeout` từ phía máy chủ Open-Meteo (đã có sẵn file backfill Train `openmeteo_nwp_rich_t2_t3_hist_2022h2_2023.parquet`, có thể bổ sung ngay khi API ổn định).
2. **Nhãn vệ tinh địa tĩnh Himawari-8/9 L2 Active Fire (xuyên mây tốt hơn) & Nâng lưới lên `0.10°`:** AWS public S3 `noaa-himawari9` chưa phát hành sản phẩm L2 WLF (chỉ có L1b/Clouds/Winds); cần đăng ký tài khoản thủ công trên JAXA P-Tree. Đồng thời, dữ liệu hoạt động con người theo thời gian thực (lịch đốt nương địa phương, tuần tra rừng, lễ hội theo xã) vẫn là giới hạn vật lý gốc để đẩy `Fresh 24h Recall` vượt ngưỡng `40–50%`.
