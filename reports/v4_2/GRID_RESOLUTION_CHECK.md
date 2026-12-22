# Lưới 0,1° so với 0,05° — đo trên điểm cháy VIIRS thật (21/12/2026, giờ VN)

Tái lập: `python -X utf8 scripts/grid_resolution_check.py`. Nhãn giống v4: điểm cháy trên rừng, một cảm biến mỗi ngày (S-NPP, từ 02/11/2026 là NOAA-20).

| | 0,1° (~11 km, hiện tại) | 0,05° (~5,5 km) |
|---|---:|---:|
| Số ô | 2.793 | khoảng 11.172 (gấp 4) |
| Tỉ lệ ô-ngày có cháy, train 2012–2023 | 2,16% | 0,65% |
| Tỉ lệ ô-ngày có cháy, test 2025 → 20/11/2026 | 1,60% | 0,46% |
| Số ô 0,05° cháy trong một ô 0,1° đang cháy | — | 1,14 trên 4 |
| PR-AUC của baseline khí hậu (ô × tháng) trên test | 0,101 | 0,037 |
| Tỉ lệ cháy bắt được khi tuần tra 5% diện tích rủi ro nhất (baseline khí hậu) | 34,6% | **39,6%** |

**Kết luận**
- PR-AUC sẽ **giảm** khi chia ô nhỏ hơn, vì bài toán khó hơn (cháy hiếm hơn khoảng 3,5 lần). PR-AUC hai độ phân giải không so trực tiếp được.
- Tính theo diện tích tuần tra thì ô nhỏ **có ích hơn**: cùng 5% diện tích, bắt thêm khoảng 5 điểm phần trăm số vụ cháy.
- Thời tiết ERA5-Land gốc chỉ có ở 0,1°. Ở 0,05°, phần thông tin mới chỉ đến từ dữ liệu tĩnh (rừng, DEM, lịch sử cháy, dân cư). Lớp 1 km (`models/v4/downscale_1km.txt`) đã khai thác đúng phần này: top 20% pixel trong ô bắt được 42,7% điểm cháy.
