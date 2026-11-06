# Lọc feature và gán nhãn

Kết quả trực quan: mở `docs/feature_selection.html`. Chạy lại: `python -m src.preprocessing.build_labels`, `python -m src.features.build_dataset`, `python scripts/select_features.py`, `python scripts/report_feature_selection.py`.

## Kết quả

- **67 feature ứng viên → chọn 17.** PR-AUC 0,253, bộ tốt nhất (37 feature) 0,256, đoán ngẫu nhiên 0,027.
- **Nhãn chính:** MODIS, điểm cháy trong Việt Nam, che phủ cây từ 30%, độ tin cậy 8-9, cháy ngày d+1. Tỷ lệ dương 2021-2023: 2,66%.
- **Nhãn để train (`label_train`):** Chỉ nhãn chính. Không cách dùng nhãn phụ nào làm PR-AUC tăng rõ ràng, nên train bằng nhãn chính; nhãn phụ vẫn giữ trong bảng.
- Chỉ dùng 2021-2023, đánh giá leave-one-year-out (train 2 năm, đo năm còn lại). 2024 và 2025 chưa được nhìn tới.

## Feature được chọn

| Feature | Nhóm | Ý nghĩa | Đóng góp (giảm PR-AUC khi xáo trộn) |
|---|---|---|---:|
| `ffmc` | Chỉ số FWI | FFMC: độ khô lớp vật liệu cháy mỏng trên mặt | 0,0471 |
| `forest_loss_ratio_2001_2020` | Vị trí, địa hình, lớp phủ | Tỷ lệ mất rừng 2001-2020 | 0,0420 |
| `dswrf` | Thời tiết dự báo | Bức xạ mặt trời | 0,0372 |
| `gfa_climatology` | Khí hậu | Tần suất cháy rừng của ô theo tháng, 2003-2020 | 0,0359 |
| `rh_min` | Thời tiết dự báo | Độ ẩm thấp nhất 24h tới (%) | 0,0349 |
| `lat_center` | Vị trí, địa hình, lớp phủ | Vĩ độ tâm ô | 0,0289 |
| `days_since_fire` | Lịch sử cháy | Số ngày từ lần cháy rừng gần nhất (tối đa 60) | 0,0254 |
| `vpd_mean` | Thời tiết dự báo | Độ khô không khí (VPD) trung bình 24h tới | 0,0178 |
| `tcdc_mean` | Thời tiết dự báo | Mây che phủ trung bình | 0,0159 |
| `fire_prev_30d` | Lịch sử cháy | Số ngày có cháy rừng trong 30 ngày trước | 0,0154 |
| `t2m_max_7d` | Khô hạn tích lũy | Nhiệt độ cao nhất trung bình 7 ngày trước | 0,0140 |
| `rain_3d` | Khô hạn tích lũy | Tổng mưa 3 ngày trước | 0,0133 |
| `slope_mean` | Vị trí, địa hình, lớp phủ | Độ dốc trung bình | 0,0131 |
| `sin_doy` | Mùa | Mùa trong năm (sin) | 0,0120 |
| `lon_center` | Vị trí, địa hình, lớp phủ | Kinh độ tâm ô | 0,0103 |
| `tree_cover_mean` | Vị trí, địa hình, lớp phủ | Che phủ cây trung bình (Hansen) | 0,0097 |
| `vietnam_fraction` | Vị trí, địa hình, lớp phủ | Phần ô nằm trong Việt Nam | 0,0068 |

## Cách lọc

| Bước | Quy tắc | Còn lại |
|---|---|---:|
| 1. Chất lượng | Bỏ nếu thiếu trên 20% hoặc một giá trị chiếm trên 99% | 67 |
| 2. Từng feature | ROC-AUC riêng theo từng năm, dùng để xếp hạng | 67 |
| 3. Trùng thông tin | Cặp \|Spearman\| ≥ 0,9: giữ feature có ROC-AUC riêng cao hơn | 57 |
| 4. Loại dần bằng mô hình | Gradient boosting, mỗi vòng bỏ feature đóng góp ít nhất; chọn bộ nhỏ nhất kém bộ tốt nhất không quá 1 sai số chuẩn | 17 |

Bị bỏ vì trùng thông tin: `rh_mean` (trùng `rh_min`, 0,91), `isi` (trùng `ffmc`, 0,98), `fwi` (trùng `ffmc`, 0,97), `vpd_max` (trùng `rh_min`, 0,93), `bui` (trùng `dmc`, 0,99), `forest_loss_ratio_2016_2020` (trùng `forest_loss_ratio_2001_2020`, 0,91), `vpd_max_7d` (trùng `rh_min_7d`, 0,90), `forest30_ratio` (trùng `tree_cover_mean`, 0,99), `t2m_mean` (trùng `t2m_max`, 0,94), `wind_mean` (trùng `wind_max`, 0,95).

## Nhóm nào quan trọng

PR-AUC giảm bao nhiêu khi bỏ cả nhóm khỏi bộ đã chọn (khoảng tin cậy 95%, bootstrap theo ngày):

| Nhóm | Feature | Giảm PR-AUC | Khoảng tin cậy |
|---|---|---:|---|
| Vị trí, địa hình, lớp phủ | forest_loss_ratio_2001_2020, tree_cover_mean, slope_mean, vietnam_fraction, lon_center, lat_center | 0,036 | 0,029 đến 0,044 |
| Thời tiết dự báo | rh_min, vpd_mean, tcdc_mean, dswrf | 0,021 | 0,013 đến 0,030 |
| Lịch sử cháy | days_since_fire, fire_prev_30d | 0,016 | 0,011 đến 0,021 |
| Khí hậu | gfa_climatology | 0,005 | 0,002 đến 0,008 |
| Khô hạn tích lũy | rain_3d, t2m_max_7d | 0,004 | 0,000 đến 0,007 |
| Chỉ số FWI | ffmc | 0,003 | 0,000 đến 0,005 |
| Mùa | sin_doy | -0,005 | -0,010 đến 0,000 |

Chưa chắc có ích: Chỉ số FWI (`ffmc`), Mùa (`sin_doy`). Khoảng tin cậy chạm 0, tức là bỏ đi chưa chắc làm mô hình kém hơn. Thuật toán vẫn giữ vì bộ 17 feature được chọn theo quy tắc đặt trước (bước 4); nhóm có thể thử bỏ khi train chính thức và so trên validation.

## Nhãn phụ

Train bằng từng cách, đo trên nhãn chính. Chỉ nhận cách dùng nhãn phụ khi cận dưới khoảng tin cậy của mức tăng lớn hơn 0.

| Cách train | Tỷ lệ dương | PR-AUC | Chênh so với nhãn chính | Cận dưới 95% |
|---|---:|---:|---:|---:|
| Chỉ nhãn chính | 2,66% | 0,253 | 0,0000 | 0,0000 |
| Thêm GFA | 3,06% | 0,247 | -0,0069 | -0,0099 |
| Thêm MODIS tin cậy thấp | 2,74% | 0,251 | -0,0026 | -0,0052 |
| Bỏ dòng chỉ có tin cậy thấp | 2,66% | 0,251 | -0,0022 | -0,0042 |
| Thêm cháy ngoài rừng | 3,88% | 0,247 | -0,0064 | -0,0101 |

## Đồng nhất thời gian

Mọi feature của dòng ngày d đều có trước 16:00 ngày d, cùng quy tắc cho mọi năm.

| Nguồn | Lấy dữ liệu | Ghi chú |
|---|---|---|
| Dự báo GFS | Run 00 UTC ngày d, khoảng 16:00 ngày d đến 16:00 ngày d+1 | Có từ khoảng 12:00 ngày d |
| Tích lũy, FWI | Chuỗi dự báo của các ngày phát trước d | FWI để trống đến khi ổn định (DC 223 ngày) |
| NDVI, EVI | Kỳ 16 ngày kết thúc ngày e dùng từ e+8 | Cùng một độ trễ cho mọi năm |
| ONI | Tháng M-1 nếu đã qua ngày 10, nếu chưa thì M-2 |  |
| Lịch sử cháy | MODIS đến hết ngày UTC d-1 (07:00 ngày d) | Kiểm tra: fire_prev_1d khớp 100% với nhãn ngày d-2 |
| Khí hậu cháy, lớp tĩnh | GFA 2003-2020, WorldCover, DEM, Hansen, dân số | Trước toàn bộ giai đoạn dữ liệu |
| Nhãn | MODIS ngày UTC d+1, hai lượt bay ban ngày nằm trong khoảng dự báo | Bỏ ngày thiếu Terra hoặc Aqua |

## Bộ dữ liệu

`data/processed/dataset.parquet`: 825.240 dòng ô-ngày, 460 ô, từ 2021-01-31 đến 2025-12-31.

| Năm | Dòng | Có nhãn | Nhãn chính | label_train | GFA |
|---|---:|---:|---:|---:|---:|
| 2021 | 153.640 | 153.640 | 2,81% | 2,81% | 0,47% |
| 2022 | 167.440 | 152.720 | 1,97% | 1,97% | 0,30% |
| 2023 | 167.900 | 160.540 | 3,16% | 3,16% | 0,77% |
| 2024 | 168.360 | 165.600 | 3,23% | 3,23% | 0,67% |
| 2025 | 167.900 | 101.660 | 3,86% | 3,86% | 0,66% |

Cột nhãn: `label` nhãn chính (NaN khi thiếu vệ tinh, bỏ khi train và đánh giá), `label_train` nhãn dùng để train, `label_gfa`, `label_lowconf`, `label_nonforest` nhãn phụ, `n_pixels`, `frp_max` số điểm cháy và công suất, `n_satellites`.

## Cần lưu ý

- Tháng 7 đến giữa 11/2025 không có dữ liệu MODIS: không có nhãn, lịch sử cháy và NDVI bị trống hoặc cũ. Khi chia test cần tính đến.
- `lat_center`, `lon_center` cho mô hình nhớ vùng hay cháy. Nếu muốn mô hình dùng được cho vùng chưa có dữ liệu thì nên thử bỏ hai feature này.
- `vietnam_fraction` có ích vì nhãn chỉ đếm điểm cháy trong Việt Nam: ô nằm một phần ngoài biên giới có ít nhãn hơn.
- Nhãn MODIS vẫn chứa một phần đốt nương rẫy sát rừng, và bỏ sót cháy dưới mây.
- Đánh giá luôn dùng `label`, kể cả khi train bằng `label_train`.
- Bước tiếp theo: nhóm duyệt bộ feature và nhãn, rồi chia train, validation, test.
