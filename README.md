# HỆ THỐNG DỰ BÁO & GIÁM SÁT CHÁY RỪNG VIỆT NAM (WILDFIRE SATELLITE RADAR)
### Nền tảng Viễn thám Phân tích Dữ liệu Lớn & Bản Đồ Vệ Tinh Trực Quan Phong Cách Windy.com

---

## 🎯 1. HƯỚNG DẪN CHẠY ĐỂ XEM BẢN ĐỒ NGAY LẬP TỨC

Bạn có thể xem bản đồ vệ tinh tương tác theo **3 cách cực kỳ đơn giản**:

### 🌟 Cách 1: Chạy 1 Lệnh Tự Động Mở Trình Duyệt (Khuyên Dùng)
Mở terminal tại máy tính của bạn và gõ:
```bash
cd d:/pbl6/Wildfire_Forecasting
python apps/web/view_app.py
```
👉 Hệ thống sẽ khởi động máy chủ Web và **tự động bật trình duyệt (Chrome/Edge/Firefox)** mở thẳng vào bản đồ `http://localhost:8000/windy_satellite_vietnam.html`. Nhấn `Ctrl+C` trong terminal khi muốn dừng.

---

### 🌐 Cách 2: Mở Trực Tiếp File HTML (Không Cần Bật Server)
Bạn có thể vào thư mục sau và nhấp đúp chuột để mở trực tiếp trên trình duyệt:
📁 **`d:\pbl6\Wildfire_Forecasting\storage\exports\windy_satellite\windy_satellite_vietnam.html`**

Hoặc chạy lệnh từ terminal:
```powershell
Start-Process "d:\pbl6\Wildfire_Forecasting\storage\exports\windy_satellite\windy_satellite_vietnam.html"
```

---

### ☁️ Cách 3: Chạy Trên Modal.com Với Cờ `--detach` (Serverless Cloud)
Khi gửi tác vụ lên Modal Cloud với cờ `--detach`, lệnh sẽ gửi lên cloud và terminal thoát ngay lập tức, bạn có thể tắt máy tính mà Modal vẫn tiếp tục chạy độc lập:

```bash
# 1. Chạy crawl dữ liệu nền trên Modal Cloud:
modal run --detach src/platforms/modal_cloud/modal_pipeline.py --action crawl --years 2018,2019,2020,2021,2022,2023,2024,2025

# 2. Xem trạng thái dữ liệu lưu trong Modal Volume:
modal run src/platforms/modal_cloud/modal_pipeline.py --action status

# 3. Khởi chạy máy chủ Web công khai trên Modal (cung cấp đường link HTTPS chia sẻ cho thầy cô):
modal serve src/platforms/modal_cloud/modal_pipeline.py
```

---

## 🌲 2. CẤU TRÚC THƯ MỤC DẠNG NHÁNH THEO CHIỀU SÂU (DEEP HIERARCHICAL TREE)

Dự án được tái cấu trúc thành các nhánh phân cấp sâu theo chuẩn Kiến trúc miền (Domain-Driven Design), tầng gốc chỉ gồm các nhánh chính:

```
d:/pbl6/Wildfire_Forecasting/
│
├── 📂 src/                                 # [NHÁNH 1: TOÀN BỘ MÃ NGUỒN LÕI HỆ THỐNG]
│   ├── 📂 core/                            # Tầng nền tảng lõi
│   │   ├── 📂 config/                      # Cấu hình toạ độ, URLs, sensor, dải năm
│   │   │   ├── __init__.py
│   │   │   └── settings.py
│   │   └── 📂 utils/                       # Tiện ích dùng chung
│   │       ├── __init__.py
│   │       ├── checkpoint_manager.py       # Checkpoint an toàn ghi nguyên tử (Atomic write)
│   │       └── geo_spatial.py              # Xử lý không gian GIS & chủ quyền Hoàng Sa, Trường Sa
│   │
│   ├── 📂 ingestion/                       # Tầng thu thập dữ liệu viễn thám
│   │   ├── 📂 firms/                       # Vệ tinh NASA FIRMS
│   │   │   ├── __init__.py
│   │   │   └── firms_crawler.py            # Crawler đa năm (VIIRS 375m & MODIS 1km)
│   │   └── 📂 schedulers/                  # Tác vụ đồng bộ định kỳ
│   │       ├── __init__.py
│   │       └── scheduled_updater.py        # Kịch bản cập nhật chu kỳ / daemon
│   │
│   ├── 📂 analytics/                       # Tầng xử lý số liệu & mô hình vật lý
│   │   ├── 📂 preprocessing/               # Làm sạch & chuẩn hóa dữ liệu
│   │   │   ├── __init__.py
│   │   │   └── cleaner.py                  # Khử nhiễu, chuẩn hóa schema & gán Tỉnh/Thành
│   │   └── 📂 physics_fwi/                 # Động cơ vật lý khí quyển
│   │       ├── __init__.py
│   │       └── fwi_engine.py               # Tính toán Canadian FWI & 5 Cấp Cục Kiểm Lâm VN
│   │
│   ├── 📂 presentation/                    # Tầng trình diễn & trực quan hóa
│   │   ├── 📂 webgis_windy/                # Bản đồ vệ tinh tương tác
│   │   │   ├── __init__.py
│   │   │   └── windy_satellite_map.py      # Bộ sinh WebGIS phong cách Windy.com
│   │   └── 📂 static_eda/                  # Đồ thị tĩnh báo cáo khoa học
│   │       ├── __init__.py
│   │       └── static_plots.py             # Xuất đồ thị chu kỳ, xu hướng năm (300 DPI)
│   │
│   └── 📂 platforms/                       # Tầng hạ tầng thực thi
│       ├── 📂 modal_cloud/                 # Nền tảng Serverless Modal Cloud
│       │   ├── __init__.py
│       │   └── modal_pipeline.py           # Pipeline phân tán (hỗ trợ cờ --detach)
│       └── 📂 local_server/                # Nền tảng Web cục bộ
│           ├── __init__.py
│           └── server.py                   # Máy chủ FastAPI / ASGI phục vụ bản đồ
│
├── 📂 apps/                                # [NHÁNH 2: GIAO DIỆN KHỞI CHẠY & CLI]
│   ├── 📂 cli/                             # Kịch bản dòng lệnh CLI
│   │   ├── run_crawl.py                    # Lệnh tải dữ liệu các năm
│   │   └── run_visualize.py                # Lệnh sinh đồ thị EDA & WebGIS map
│   └── 📂 web/                             # Ứng dụng xem trực tiếp
│       └── view_app.py                     # Khởi chạy server & tự mở trình duyệt
│
├── 📂 storage/                             # [NHÁNH 3: KHO LƯU TRỮ DỮ LIỆU ĐA TẦNG]
│   ├── 📂 raw/                             # Dữ liệu thô tải từ vệ tinh
│   │   └── 📂 firms/                       # 16 file CSV gốc (583,409 điểm cháy)
│   ├── 📂 processed/                       # Dữ liệu sạch đã chuẩn hóa và gán tỉnh
│   ├── 📂 checkpoints/                     # File trạng thái checkpoint JSON
│   └── 📂 exports/                         # Toàn bộ sản phẩm xuất ra
│       ├── 📂 figures/                     # 4 biểu đồ EDA chất lượng cao (300 DPI)
│       └── 📂 windy_satellite/             # Bản đồ Windy HTML tương tác
│
├── 📂 tests/                               # [NHÁNH 4: BỘ KIỂM THỬ TỰ ĐỘNG]
│   └── test_pipeline.py                    # Unit tests kiểm thử toàn bộ các nhánh
│
├── 📂 docs/                                # [NHÁNH 5: TÀI LIỆU NGHIÊN CỨU]
│   └── WILDFIRE_DATASET_REPORT.md          # Báo cáo chuyên sâu và lộ trình mô hình hóa
│
├── requirements.txt
└── README.md
```

---

## 🛰️ 3. CÁC TÍNH NĂNG NỔI BẬT CỦA BẢN ĐỒ VỆ TINH PHONG CÁCH WINDY

1. **Nền ảnh vệ tinh độ phân giải cao:**
   - Chuyển đổi mượt mà giữa **Vệ tinh Google Hybrid (Màu thực)**, **Vệ tinh Esri HD**, và **Nền tối Radar Viễn thám**.
2. **Điểm cháy phát sáng động (Animated Glowing Embers):**
   - Hơn **583,000 điểm nhiệt** nhấp nháy phát sáng (**Pulse Glow**) theo mức độ giải phóng năng lượng bức xạ (FRP), kết hợp bản đồ nhiệt mượt mà (**Dynamic Heatmap**).
3. **Thanh trượt thời gian Glassmorphism (Windy Timeline Player Bar):**
   - Nút **Play / Pause** tự động chạy hoạt họa mô phỏng đám cháy lan tỏa theo chu kỳ thời gian.
   - Nút chỉnh tốc độ (`1x`, `2x`, `4x`), tiến/lùi từng mốc.
   - Kéo thả thanh trượt để quay ngược thời gian từ năm 2018 đến 2025.
4. **Bảng số liệu nổi (Telemetry HUD Card):**
   - Hiển thị trực tiếp: Tổng số điểm cháy trong kho dữ liệu, FRP cực đại, số điểm đang kích hoạt trên màn hình.
   - Nhấp vào bất kỳ điểm cháy nào để mở bảng Popup: Vĩ độ, Kinh độ, Tỉnh/thành, Cảm biến vệ tinh, Bức xạ nhiệt FRP (MW), Nhiệt độ sáng Kelvin & Celsius.
5. **Khẳng định toàn vẹn chủ quyền lãnh thổ:**
   - Đánh dấu vị trí danh dự và gắn cờ chủ quyền tại **Quần đảo Hoàng Sa (TP. Đà Nẵng)** và **Quần đảo Trường Sa (Tỉnh Khánh Hòa)**.
