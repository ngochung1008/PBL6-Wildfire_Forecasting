> **Bản cũ:** viết trước khi có MODIS, NDVI, Hansen, ONI. Dữ liệu hiện tại xem `DATA_GUIDE.md`.

# So sánh và đánh giá đặc trưng

Cập nhật 03/11/2026. **Trạng thái: mới chấm theo tài liệu và khả năng vận hành. Chưa đo trên dữ liệu vì máy hiện tại chưa có bảng ô-ngày.** Quyết định cuối cùng phải dựa trên Bước 2.

## Quy trình hai bước

**Bước 1. Lọc trước khi tốn công tải dữ liệu.** Chấm mỗi đặc trưng theo 5 tiêu chí, mỗi tiêu chí 0–2 điểm. Điểm là nhận định của em theo các bằng chứng bên dưới, nhóm có thể sửa.

| Mã | Tiêu chí | 2 điểm | 1 điểm | 0 điểm |
|---|---|---|---|---|
| BC | Bằng chứng khoa học | Có nghiên cứu ở Việt Nam | Có cơ chế rõ hoặc nghiên cứu nơi khác | Không có |
| CS | Có sẵn lúc 16:00 khi phát dự báo | Luôn có | Có nhưng trễ, phải dùng bản cũ | Không có |
| DN | Train và chạy thật cùng nguồn | Cùng sản phẩm | Cùng nguồn, khác cách cập nhật | Khác nguồn |
| AT | An toàn, không lộ nhãn | Không có rủi ro | Cần kiểm soát thời điểm | Sinh ra sau khi cháy |
| CP | Chi phí lấy dữ liệu | Có sẵn hoặc rất rẻ | Cần tải và xử lý vừa phải | Cần đăng ký hoặc xử lý lớn |

**CS = 0 hoặc AT = 0 thì loại, bất kể tổng điểm.**

**Bước 2. Đo trên dữ liệu.** Chạy `python scripts/evaluate_features.py --data <bảng ô-ngày>`, train 2023, validation 2024, không dùng năm test. Một nhóm được giữ khi cận dưới khoảng tin cậy 95% của mức tăng PR-AUC so với baseline lớn hơn 0. Cặp có |Spearman| ≥ 0,9 thì giữ một đặc trưng. Script lấy mẫu lại theo ngày vì các ô cùng ngày tương quan mạnh.

## Bảng chấm

Tổng tối đa 10. "Chọn" nghĩa là đưa vào bản đầu tiên, "Thử" là chỉ thêm khi vượt Bước 2.

| Đặc trưng | Nhóm | BC | CS | DN | AT | CP | Tổng | Quyết định |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `t2m_max`, `t2m_mean` (GFS) | Thời tiết | 2 | 2 | 2 | 2 | 2 | 10 | Chọn |
| `rh_min`, `rh_mean` (GFS `RH:2 m`) | Thời tiết | 2 | 2 | 2 | 2 | 2 | 10 | Chọn |
| `rain_24h` (GFS `APCP`) | Thời tiết | 2 | 2 | 2 | 2 | 2 | 10 | Chọn |
| `wind_max`, `wind_mean` | Thời tiết | 2 | 2 | 2 | 2 | 2 | 10 | Chọn |
| `sin_doy`, `cos_doy` | Mùa vụ | 2 | 2 | 2 | 2 | 2 | 10 | Chọn, thuộc baseline |
| `forest_ratio` (WorldCover) | Tĩnh | 2 | 2 | 2 | 2 | 2 | 10 | Chọn, thuộc baseline |
| `elevation_mean`, `slope_mean` | Tĩnh | 2 | 2 | 2 | 2 | 1 | 9 | Chọn, thuộc baseline |
| `cropland_ratio` (WorldCover) | Tĩnh | 1 | 2 | 2 | 2 | 2 | 9 | Chọn, thuộc baseline |
| `vpd_max` (từ T và RH cùng bước) | Thời tiết | 1 | 2 | 2 | 2 | 2 | 9 | Chọn |
| `rain_7d`, `rain_30d`, `dry_days` | Khô hạn | 1 | 2 | 2 | 2 | 1 | 8 | Chọn |
| `soilw_mean` (GFS `SOILW` 0–0,1 m) | Khô hạn | 1 | 2 | 2 | 2 | 2 | 9 | Chọn |
| `gust_max` (GFS `GUST`) | Thời tiết | 1 | 2 | 2 | 2 | 2 | 9 | Thử, có thể trùng `wind_max` |
| `ffmc`, `dmc`, `dc`, `isi`, `bui`, `fwi` tính liên tục | Chỉ số cháy | 1 | 2 | 2 | 2 | 1 | 8 | Thử, phụ thuộc Bước 2 |
| `population_density` | Con người | 2 | 2 | 1 | 2 | 1 | 8 | Thử |
| `road_density` | Con người | 2 | 2 | 1 | 1 | 1 | 7 | Thử, OSM mới hơn năm xảy ra cháy |
| `ndvi_latest`, `evi_latest` | Thực vật | 2 | 1 | 2 | 1 | 1 | 7 | Thử, phải dùng bản phát hành trước giờ dự báo |
| `ndmi_latest` | Thực vật | 2 | 1 | 2 | 1 | 1 | 7 | Thử |
| `plantation_ratio` (JAXA) | Tĩnh | 2 | 2 | 2 | 2 | 0 | 8 | Thử, cần đăng ký |
| `fire_climatology` (tính từ tập train) | Lịch sử | 1 | 2 | 2 | 1 | 2 | 8 | Dùng làm baseline so sánh, thử làm đặc trưng |
| `hotspot_prev_7d` | Lịch sử | 1 | 1 | 1 | 1 | 2 | 6 | Thử, kế hoạch 30/10 chưa đưa FIRMS vào đầu vào |
| `tcdc_mean`, `dswrf_mean` | Mây, bức xạ | 1 | 2 | 2 | 1 | 2 | 8 | Thử, xem cảnh báo bên dưới |
| `lat_center`, `lon_center` | Vị trí | 1 | 2 | 2 | 1 | 2 | 8 | Không dùng bản đầu, dễ học thuộc vị trí |
| `msl_mean` | Thời tiết | 0 | 2 | 2 | 2 | 2 | 8 | Không dùng bản đầu, thiếu bằng chứng |

## Đã loại

| Đặc trưng | Lý do |
|---|---|
| `fire_count`, `max_frp`, `mean_frp`, `confidence`, `brightness`, `label_tier` | Chỉ có sau khi điểm nhiệt xuất hiện, lộ nhãn |
| ERA5 cùng ngày | Không có lúc phát dự báo. Chỉ dùng để đo sai số do dự báo |
| Độ ẩm tính từ biên độ nhiệt và ngày trong năm | Là ước lượng, GFS có sẵn `RH:2 m` |
| `danger_level` | Cắt từ `fwi`, không thêm thông tin |
| `sin_month`, `cos_month`, `month`, `day_of_year` | Trùng `sin_doy`, `cos_doy` |
| `year`, `date`, `grid_id`, `province` | Định danh, dễ học thuộc |
| ENSO | Chỉ có 3 năm 2023–2025 nên không đủ để học |

## Điều cần lưu ý khi đọc kết quả

- **Mây ảnh hưởng đến nhãn.** Vệ tinh không thấy cháy dưới mây, nên `tcdc_mean` có thể làm tăng điểm vì nó dự đoán khả năng quan sát, không phải khả năng cháy. Nếu nhóm này có ích, cần báo cáo rõ.
- **Mùa vụ rất mạnh.** Đỉnh cháy rơi vào tháng 3 ([Le et al. 2014](https://eprints.uet.vnu.edu.vn/eprints/id/eprint/1419/)). Mọi đặc trưng thời tiết phải vượt baseline mùa vụ, không chỉ vượt mức ngẫu nhiên.
- **Điểm nhiệt phản ánh cả hoạt động của con người.** Đốt nương có thể chiếm phần đáng kể ([NASA](https://science.nasa.gov/earth/earth-observatory/fires-in-burma-thailand-laos-and-vietnam-42614)), nên thời tiết có thể giải thích ít hơn mong đợi.

## Bằng chứng đã dùng

| Nguồn | Kết quả liên quan | Giới hạn |
|---|---|---|
| [Pham et al. 2024, Tây Bắc](https://doi.org/10.15625/2615-9783/20366) | MaxEnt, AUC > 0,88. Khí hậu theo mùa đóng góp nhiều nhất, tiếp theo là dân số và độ cao. Lớp phủ đóng góp nhỏ | Bản đồ nguy cơ tĩnh 2003–2016, không phải dự báo hằng ngày |
| [Trang et al. 2022, 3 tỉnh miền Bắc](https://www.publish.csiro.au/WF/WF21078) | Cháy nhiều hơn khi nóng, xa đường, ít dân, độ cao lớn và rừng tự nhiên. Cháy tập trung cuối mùa khô | Chỉ đọc được phần tóm tắt, chưa xem tỷ lệ đóng góp |
| [Le et al. 2025, Gia Lai](https://vjol.vista.gov.vn/tcidhmodiachat/article/view/111476) | NDVI, NDWI quan trọng nhất, Random Forest AUC 0,9083 | Bản đồ nguy cơ, phạm vi một tỉnh |
| [Eaturu & Vadrevu 2025, Đông Nam Á](https://pmc.ncbi.nlm.nih.gov/articles/PMC12122932/) | Dự báo số điểm cháy theo tháng chỉ từ lịch sử cháy | Không dùng thời tiết, không xếp hạng biến |
| [Mortelmans et al. 2025](https://www.publish.csiro.au/wf/wf24057) | Drought Code giải thích cháy tốt trên than bùn nhiệt đới chưa bị tháo nước | Đối tượng than bùn, gần U Minh hơn là rừng núi |

**Khoảng trống quan trọng:** em chưa tìm được nghiên cứu nào về dự báo hằng ngày ở Việt Nam có so sánh đóng góp của từng biến. Phần lớn nghiên cứu trong nước là bản đồ nguy cơ tĩnh, nên điểm BC chỉ là gợi ý và Bước 2 mới quyết định. Với VPD, độ ẩm đất và khô hạn tích lũy, điểm BC = 1 dựa trên cơ chế làm khô vật liệu cháy, chưa có nghiên cứu Việt Nam đi kèm.

Biến GFS đã xác nhận trong chỉ mục run `gfs.20240315/00`, `f024`: `TMP`, `DPT`, `RH`, `UGRD`, `VGRD`, `GUST`, `APCP`, `SOILW`, `TSOIL`, `TCDC`, `DSWRF`, `HPBL`. Mới kiểm tra một run, cần quét toàn giai đoạn khi tải.

## Kết quả đo

Chưa có. Sau khi chạy Bước 2, ghi vào đây bảng `group_addition.csv` và quyết định cuối cho từng nhóm.
