# Kiểm chứng nhánh phân tích ảnh khói (02a) trên ảnh camera THẬT — 16/12/2026 (giờ VN)

## Vì sao cần kiểm chứng lại
- Ba "ảnh mẫu thực tế" trong tab web (`/api/v1/smoke/samples`) thật ra là **ảnh vẽ tổng hợp** (`syn_*.jpg`, 320×320: một hình elip xám hoặc cam trên nền trời/rừng). Mô tả cũ ghi "ảnh thực tế từ tập kiểm thử" là sai và đã được sửa.
- Khi gọi `/api/v1/smoke/detect` với `sample_id` mà không gửi ảnh, API trả về **số liệu cố định viết sẵn**, không chạy mô hình. Phản hồi nay có cờ `is_canned_demo: true`.

## Cách làm
- Lấy 200 ảnh từ tập `pyronear/pyro-sdis` (tách `val`, ảnh camera tháp quan sát của lực lượng cứu hoả Pháp/Tây Ban Nha): 100 ảnh có khói đã gán nhãn, 100 ảnh không có khói. Chọn ngẫu nhiên, seed 7.
- Chạy đúng hàm suy luận của API (`_infer_smoke_on_pil` + `_classify_smoke_alert`), trên CPU.
- Script: `scripts/eval/eval_smoke_real.py`. Kết quả từng ảnh: `reports/02a_smoke_real_check.csv`.
- **Lưu ý:** mô hình được train một phần trên pyro-sdis, nên có thể đã thấy một số ảnh này hoặc ảnh cùng camera. Con số dưới đây vì vậy có thể còn **lạc quan** hơn thực tế ở Việt Nam.

## Kết quả

| Thành phần | Loại | Bắt được ảnh có khói | Báo nhầm ảnh sạch | Precision |
|---|---|---:|---:|---:|
| YOLO11s (conf ≥ 0,25) | mô hình đã train | 59% | 16% | 0,79 |
| YOLO11s + ConvNeXt-Small (≥ ngưỡng 0,585) | mô hình đã train | 70% | 31% | 0,69 |
| Kết luận API "phát hiện khói" (≥ 0,38 hoặc lửa ≥ 0,5) | | 72% | 35% | 0,67 |
| **Kết luận API mức CRITICAL** | | **70%** | **32%** | 0,69 |
| "Xác suất lửa" | luật màu viết tay | 0% | 1% | — |

- Hồ sơ mô hình (`models/smoke_det/metrics_smoke_prod.json`) ghi recall 94% và báo nhầm 13%. Trên ảnh thật ở đây kém hơn rõ.
- Chính hồ sơ đó cũng ghi `targets_met: false` (mAP50 0,66 so với mục tiêu 0,80; báo nhầm 13,4% so với mục tiêu 10%).
- "Xác suất lửa", "tỉ lệ nền rừng" và "lọc sương mù" là luật ngưỡng màu RGB viết tay, không phải mô hình học. Trên ảnh camera thật, chúng gần như không bao giờ kích hoạt.
- Thời gian khoảng 1 giây/ảnh trên CPU.

## Khi upload một ảnh, những gì chạy và không chạy

| Thành phần | Có chạy với ảnh upload? | Thiếu gì |
|---|---|---|
| YOLO11s + ConvNeXt (khói) | Có | — |
| Luật màu (lửa, nền rừng, sương mù) | Có | — (không phải mô hình học) |
| Cảm biến khói IoT (`smoke_sensor_prod`) | Không | số đo cảm biến (PM2.5, CO, nhiệt độ, độ ẩm...) |
| Khí dung vệ tinh CAMS | Không | vị trí + thời gian của ảnh |
| Phát hiện điểm nóng vệ tinh (`thermal_detector_010`) | Không | vị trí + thời gian (để tra FIRMS) |
| Dự báo nguy cơ v4 | Không | vị trí + ngày |
| Hợp nhất đa nguồn (`multimodal_fusion_010`) | Không | chạy theo ô lưới từ dữ liệu vệ tinh/thời tiết; không nhận đầu vào từ ảnh |

Hiện **không có bước nào gộp kết quả ảnh với các mô hình khác**. Kết luận cho một ảnh upload chỉ đến từ nhánh khói.
