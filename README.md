# Dự báo nguy cơ cháy rừng Việt Nam (PBL6)

Mục tiêu: hằng ngày phát bản đồ nguy cơ cháy rừng trong 24 giờ tới theo ô lưới.

Trạng thái: đang xây lại bộ dữ liệu, đặc trưng và nhãn. Kết quả của lần train trước không còn được dùng;
có thể xem lại code cũ tại commit `30da563`.

## Tài liệu

| File | Nội dung |
|---|---|
| `docs/DATA_GUIDE.md` | **Đọc đầu tiên:** cách lấy dữ liệu từ Drive, từng bộ dữ liệu, cột, hạn chế |
| `docs/data_exploration.html` | Biểu đồ và bản đồ khám phá dữ liệu |
| `docs/FEATURE_EVALUATION.md` | Phương pháp đánh giá đặc trưng (bản trước khi có MODIS, NDVI) |
| `docs/LABELING_GUIDE.md` | Phương pháp gán nhãn (bản trước khi có Global Fire Atlas, MODIS) |
| `docs/implementation_plan.md` | Kế hoạch vận hành GFS, FIRMS, WorldCover ngày 30/10/2026 |

## Cấu trúc

```text
apps/          Lệnh xem bản đồ và sinh biểu đồ
configs/       Sự kiện cháy, nguồn nhiệt dùng để đối chiếu
data/          Lưới rừng 0,25 độ; dữ liệu lớn không commit
docs/          Tài liệu dự án
scripts/       Script tải và xử lý một lần
src/           Mã nguồn
tests/         Kiểm thử
web/           Giao diện xem dữ liệu 10 ngày (dataset_preview)
```

## Chạy

```bash
pip install -r requirements.txt
pytest tests
python -m src.data_ingestion.download_reference --only gadm
python scripts/check_data.py
python web/dataset_preview/serve.py
```

`tests/test_daily_forecast.py` có 2 test cần dữ liệu trong `storage/` nên sẽ lỗi trên máy chưa có dữ liệu.
