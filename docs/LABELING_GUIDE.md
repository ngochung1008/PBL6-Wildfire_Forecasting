> **Bản cũ:** viết trước khi có Global Fire Atlas và MODIS; nhãn chưa chốt. Dữ liệu hiện tại xem `DATA_GUIDE.md`.

# Gán nhãn cháy rừng

Cập nhật 03/11/2026. **Trạng thái: đã có quy trình và danh sách 18 vụ. Chưa chạy đối chiếu với FIRMS vì chưa có dữ liệu lịch sử, và tọa độ vụ cháy chưa geocode được do máy này không kết nối được Nominatim.**

## Quyết định chính

**Lịch sử vụ cháy không đủ để làm nhãn train, nên dùng nó để kiểm định nhãn.**

- Số vụ công bố khá ít: 89 vụ trong [4 tháng đầu 2024](https://nongnghiepmoitruong.vn/radio/ban-tin-lam-nghiep-ngay-7-5-2024-chay-gan-500ha-rung-trong-4-thang-dau-nam-d385197.html), 129 vụ [đến 19/04/2025](https://vov.vn/xa-hoi/ca-nuoc-ghi-nhan-129-vu-chay-rung-post1193203.vov). Nhiều vụ không có tọa độ.
- Một ô-ngày không có trong danh sách chưa chắc là không cháy, vì báo chí chỉ đưa một phần số vụ.
- Điểm nhiệt phủ đều nhưng không phải lúc nào cũng là cháy rừng.

Vì vậy mỗi nguồn làm một việc:

| Nguồn | Vai trò |
|---|---|
| FIRMS VIIRS + lớp phủ | Nhãn train: có điểm nhiệt hợp lệ trong vùng cây gỗ |
| Danh sách vụ cháy | Chọn quy tắc lọc và báo cáo độ tin cậy của nhãn |
| Vùng cháy MCD64A1, FireCCI51 | Xác nhận thêm cho điểm nhiệt |
| Nguồn nhiệt công nghiệp đã biết | Loại khỏi nhãn, không dùng để chấm chính bộ lọc |

Khi báo cáo phải gọi đúng tên: mô hình dự báo **nguy cơ xuất hiện điểm nhiệt trong rừng**, chưa phải dự báo vụ cháy đã xác nhận.

## Định nghĩa nhãn

| Giá trị | Điều kiện |
|---|---|
| `1` | Có ít nhất một điểm nhiệt hợp lệ trong ô, trong khoảng 16:00 hôm nay đến 16:00 hôm sau giờ Việt Nam |
| `0` | Vệ tinh có dữ liệu nhưng không ghi nhận điểm nhiệt. Nghĩa là "không phát hiện", không phải "chắc chắn không cháy" |
| Bỏ qua | Ngày thiếu sản phẩm vệ tinh hoặc thiếu dữ liệu thời tiết |

Phải dùng cả `acq_date` và `acq_time` theo UTC, không chỉ theo ngày. Tập validation và test giữ đủ mọi ô và mọi ngày. Chỉ tập train được lấy mẫu, và phải lấy mẫu âm từ cả 12 tháng.

## Điểm nhiệt hợp lệ

Mỗi quy tắc dưới đây được so sánh bằng `scripts/match_fire_events.py`:

| Quy tắc | Điều kiện |
|---|---|
| R1 | `type = 0`, confidence nominal hoặc high |
| R2 | R1 và điểm nằm trên hoặc cách pixel cây gỗ, rừng ngập mặn tối đa 1 pixel VIIRS (WorldCover 10 m) |
| R3 | R2 và không thuộc vùng nguồn nhiệt cố định |
| R4 | R3 và có ít nhất 2 điểm cùng cụm trong 3 ngày, hoặc nằm trong vùng cháy MCD64A1 |

Cách chọn: lấy quy tắc chặt nhất mà vẫn giữ được ít nhất 80% số vụ có điểm nhiệt ở R1. Ngưỡng 80% là đề xuất của em, nhóm có thể đổi. Chọn quy tắc bằng các vụ đến hết 2024; các vụ từ 2025 chỉ dùng để báo cáo.

Nguồn nhiệt cố định chỉ dựng từ dữ liệu **trước năm test**. Cụm lặp lại nhiều năm trong vùng rừng phải được xem trên ảnh vệ tinh trước khi loại, vì nơi cháy thường xuyên cũng có dạng này.
## Danh sách vụ cháy

File: `data/events/fire_events_vietnam.json`. Hiện có 18 vụ từ 2019 đến 2026, trong đó 13 vụ cấp A, 3 vụ cấp B, 2 vụ cấp C.

| Cấp | Điều kiện | Dùng để |
|---|---|---|
| A | Có ngày, xã hoặc tiểu khu, nguồn đọc được | Chọn quy tắc và báo cáo |
| B | Ngày gần đúng hoặc chỉ đến huyện | Báo cáo, kèm bán kính lớn hơn |
| C | Cấp tỉnh hoặc nguồn thứ cấp | Chỉ so sánh thống kê |

**Mục tiêu tiếp theo:** ít nhất 50 vụ cấp A hoặc B, có đủ Tây Bắc, Bắc Trung Bộ, Tây Nguyên và Tây Nam Bộ. Hiện chưa có vụ nào ở Tây Nguyên.

Khi thêm vụ: mở trực tiếp bài báo gốc, ghi đúng năm vì nhiều trang không hiện năm, và không suy đoán năm từ ngữ cảnh. Các nguồn thường khác nhau về diện tích, nên giữ `area_ha_min` và `area_ha_max`. Sau sáp nhập tỉnh 2025 cần ghi địa danh theo thời điểm xảy ra.

### Kiểm tra 11 vụ trong danh sách cũ

Danh sách cũ không có link nguồn. Em đã bỏ nó khỏi `configs/benchmark_ground_truth.py` và chỉ chuyển sang danh sách mới những vụ tìm được nguồn. "Chưa tìm thấy" nghĩa là chưa có nguồn sau vài lượt tìm kiếm, không có nghĩa là vụ đó không xảy ra.

| Vụ cũ | Kết quả |
|---|---|
| Hoàng Liên, 02/2024 | Có nguồn, sửa ngày bắt đầu thành 19/02 |
| Hồng Lĩnh, 06/2019 | Có nguồn |
| U Minh Hạ, 04/2024 | Sửa: vụ ở Nông trường 402, xã Khánh Bình Tây, là rừng sản xuất, không phải trong VQG |
| Hương Sơn, 07/2020 | Sửa: nguồn ghi 29/06 đến 01/07/2020 tại núi Mồng Gà, không phải 06–14/07 |
| Núi Đại Huệ, Nam Đàn, 06/2020 | Chưa tìm thấy. Có đám cháy Thiên Nhẫn nhưng bài báo không ghi rõ năm |
| Quỳnh Lưu, Hoàng Mai, 06/2020 | Chưa tìm thấy. Có tin ở Quỳnh Phú nhưng không rõ năm |
| Mù Cang Chải, 03/2023 | Chưa xác nhận năm. Có tin cháy 9/3 và 18/3 nhưng không ghi năm |
| Kon Plông, 03/2021 | Chưa tìm thấy |
| Đắk Đoa, 03/2023 | Chưa tìm thấy |
| Mường Nhé, Nậm Pồ, 04/2023 | Chưa tìm thấy |
| Sốp Cộp, Sông Mã, 04/2019 | Chưa tìm thấy, chưa tìm riêng vụ này |

## Vị trí rừng khi gán nhãn

1. Dùng WorldCover 10 m để kiểm tra từng điểm nhiệt, không dùng bản giảm mẫu 0,005° (khoảng 550 m).
2. Dùng lưới 460 ô (`forest_ratio` ≥ 15%) làm không gian dự báo. Kiểm tra số vụ cấp A nằm ngoài lưới; nếu nhiều thì giảm ngưỡng.
3. Dùng 154 khu bảo tồn có tên để hiển thị và thống kê, không dùng để lọc, vì đây không phải toàn bộ rừng.
4. Thử JAXA để tách nhãn theo rừng tự nhiên và rừng trồng khi đã có đăng ký.

## Các bước thực hiện

1. Chạy `python scripts/geocode_fire_events.py` trên máy có mạng, rồi kiểm tra tọa độ trên bản đồ.
2. Có dữ liệu FIRMS thì tạo các cột R1 đến R4.
3. Chạy `python scripts/match_fire_events.py --firms <file> --rule-cols rule_r1 rule_r2 rule_r3 rule_r4`.
4. Chọn quy tắc, ghi kết quả vào tài liệu này.
5. Mở rộng danh sách vụ đến 50 vụ và chạy lại.
6. Tạo nhãn theo khoảng 16:00–16:00, kèm cột trạng thái dữ liệu.

## Kết quả đối chiếu

Chưa có. Điền sau bước 4.
