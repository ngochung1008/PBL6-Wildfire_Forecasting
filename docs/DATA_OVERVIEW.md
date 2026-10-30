# HƯỚNG DẪN TỔNG QUAN DỮ LIỆU & BẢN ĐỒ TRỰC QUAN HÓA CHÁY RỪNG
**Dành cho:** Thành viên nhóm Đồ án Tốt nghiệp / Nghiên cứu Wildfire Forecasting  
**Tài liệu kỹ thuật:** v1.0  
**Tệp trực quan hóa tương tác:** `reports/data_visualizer.html`

---

## 1. DỮ LIỆU TRONG DỰ ÁN GỒM NHỮNG GÌ? (GIẢI THÍCH DỄ HIỂU)

Hiện tại toàn bộ dữ liệu của đề tài được gom gọn gàng trong 2 thư mục chính: `storage/` và `data/`:

### A. Dữ liệu Điểm Cháy Vệ Tinh (NASA FIRMS)
* **Vị trí file:** [`storage/processed/vietnam_wildfire_cleaned_all.csv`](file:///d:/pbl6/Wildfire_Forecasting/storage/processed/vietnam_wildfire_cleaned_all.csv) (Dung lượng: ~72 MB).
* **Quy mô:** **583,409 điểm cháy** được ghi nhận liên tục suốt 8 năm từ **01/01/2018 đến 31/12/2025**.
* **Được chụp bởi ai?** Hai loại cảm biến viễn thám hồng ngoại từ NASA:
  1. **VIIRS 375m (Vệ tinh Suomi-NPP):** Chiếm $78.8\%$ dữ liệu. Đây là cảm biến hiện đại, nhạy bén nhất, phát hiện được các đám cháy nhỏ dưới tán rừng.
  2. **MODIS 1km (Vệ tinh Terra & Aqua):** Chiếm $21.2\%$ dữ liệu. Cảm biến kinh điển dùng để đối chiếu lịch sử.
* **Các trường thông tin quan trọng nhất:**
  * `latitude`, `longitude`: Tọa độ chính xác của đám cháy (kinh độ, vĩ độ).
  * `acq_date`: Ngày phát hiện đám cháy (ví dụ: `2024-03-15`).
  * `frp` (Fire Radiative Power): Năng lượng bức xạ nhiệt (tính bằng Megawatt - MW). FRP càng lớn nghĩa là đám cháy càng dữ dội, bốc khói dữ dội và lan nhanh.
  * `confidence`: Độ tin cậy của thuật toán NASA (`nominal` = trung bình, `high` = rất chắc chắn là lửa thật). $96.8\%$ điểm trong kho đã được lọc là cháy thực bì rừng tự nhiên (`type = 0`).
  * `province`: Tỉnh thành xảy ra đám cháy (Điện Biên, Sơn La, Gia Lai, Kon Tum, Cà Mau...).
* **LƯU Ý CỐT TỬ VỀ NHÃN (LABEL):**
  > File CSV này **100% LÀ MẪU CÓ CHÁY (NHÃN DƯƠNG $Y=1$)**!  
  > Nó **chưa hề có mẫu âm ($Y=0$, tức ngày đó ô rừng đó bình yên không cháy)**.  
  > Muốn huấn luyện AI phân loại dự báo (Classification), chúng ta phải dùng thuật toán **Hard Negative Sampling** (đã viết sẵn trong `src/preprocessing/target_labeler.py`) để tạo mẫu âm $Y=0$ theo tỷ lệ $4:1$.

---

### B. Dữ liệu Khí Tượng Tái Phân Tích (ECMWF ERA5 NetCDF)
* **Vị trí file:** Thư mục [`storage/raw/meteorology/ecmwf_era5/`](file:///d:/pbl6/Wildfire_Forecasting/storage/raw/meteorology/ecmwf_era5/) gồm **72 tệp `.nc`** (Tổng cộng ~1.46 GB).
* **Phạm vi:** Lưới không gian $81 \times 81$ điểm phủ khắp Việt Nam và Biển Đông ($0.25^\circ \times 0.25^\circ$, tương đương ô $27\text{km} \times 27\text{km}$), tần suất **từng giờ một** trong 3 năm gần nhất (2023 - 2025).
* **Các biến khí quyển có trong file:**
  * `t2m`: Nhiệt độ không khí ở độ cao 2 mét (đơn vị Kelvin, trừ $273.15$ ra $^\circ\text{C}$).
  * `u10`, `v10`: Hai thành phần vector gió Đông-Tây và Nam-Bắc ở độ cao 10 mét. Tốc độ gió được tính bằng $\sqrt{u10^2 + v10^2}$ (m/s).
  * `msl`: Áp suất khí quyển mực nước biển (Pascal).
  * `tp`: Tổng lượng mưa tích lũy (Total Precipitation, mét hoặc mm).

---

### C. Dữ liệu Lớp Phủ Rừng & Bản Đồ Hành Chính (GIS & Land Cover)
* **Lớp ranh giới hành chính 63 Tỉnh Thành:** [`storage/raw/spatial_gis/vietnam_provinces_63.geojson`](file:///d:/pbl6/Wildfire_Forecasting/storage/raw/spatial_gis/vietnam_provinces_63.geojson) chứa polygon ranh giới và tọa độ trọng tâm của từng tỉnh.
* **Lưới rừng chuẩn $0.25^\circ$ đã lọc:** File [`data/processed/vietnam_grid_025_forest.parquet`](file:///d:/pbl6/Wildfire_Forecasting/data/processed/vietnam_grid_025_forest.parquet).
  * Toàn bộ Việt Nam có 616 ô lưới $0.25^\circ$.
  * Bằng cách đối soát với bản đồ vệ tinh thảm phủ thực vật **ESA WorldCover 2021 v200**, hệ thống đã tính tỷ lệ cây rừng (`forest_ratio`) cho từng ô.
  * Chỉ giữ lại **460 ô lưới có tỷ lệ cây rừng $\ge 15\%$** để đưa vào bài toán dự báo cháy rừng (loại bỏ hoàn toàn các ô ngoài biển, đô thị, hồ nước).

---

## 2. HƯỚNG DẪN CHẠY SCRIPT PHÂN TÍCH DỮ LIỆU

Mỗi khi bạn vừa cập nhật dữ liệu mới từ GitHub về, hoặc muốn in ra toàn bộ thống kê schema, bạn chỉ cần mở terminal và chạy lệnh duy nhất:

```bash
python scripts/inspect_and_visualize_data.py
```

### Script này sẽ tự động:
1. Đọc và đếm số bản ghi trong file CSV điểm cháy, in bảng schema 25 cột chi tiết ra terminal.
2. Mở các tệp NetCDF thời tiết ERA5, đo đạc giá trị Min/Max/Mean của các biến gió, nhiệt độ, áp suất, lượng mưa.
3. Quét tệp GeoJSON 63 tỉnh thành.
4. **Tự động sinh ra Dashboard trực quan hóa tương tác:** [`reports/data_visualizer.html`](file:///d:/pbl6/Wildfire_Forecasting/reports/data_visualizer.html).

---

## 3. HƯỚNG DẪN MỞ BẢN ĐỒ TRỰC QUAN HÓA TƯƠNG TÁC (`reports/data_visualizer.html`)

Trang Dashboard được đóng gói dưới dạng **Single-file HTML độc lập**, nghĩa là toàn bộ bản đồ Leaflet, biểu đồ Chart.js và mẫu dữ liệu 8,000 điểm cháy đã được nhúng sẵn vào trong một tệp duy nhất, **không cần cài đặt web server phức tạp**:

### Cách 1: Mở trực tiếp bằng trình duyệt Web (Khuyên dùng)
* Nhấp đúp chuột vào tệp: `d:\pbl6\Wildfire_Forecasting\reports\data_visualizer.html`
* Hoặc kéo thả tệp này vào trình duyệt Google Chrome / Microsoft Edge / Brave.
* Hoặc gõ lệnh trong PowerShell:
  ```powershell
  Start-Process "reports/data_visualizer.html"
  ```

### Cách 2: Mở qua VS Code Live Server
* Trong VS Code, nhấp chuột phải vào tệp `reports/data_visualizer.html` $\to$ Chọn **"Open with Live Server"**.

---

## 4. BẠN SẼ THẤY GÌ TRÊN TRANG DASHBOARD?

```
┌────────────────────────────────────────────────────────────────────────┐
│  🔥 Bản Đồ Điểm Cháy & Khí Tượng Rừng Việt Nam (2018 - 2025)           │
├──────────────┬──────────────┬──────────────┬───────────────────────────┤
│  583,409     │  460 Ô RỪNG  │  72 TỆP .NC  │  100% NHÃN Y = 1          │
│  Điểm Cháy   │  WorldCover  │  1.46 GB     │  (Cần Hard Negative Y=0)  │
├──────────────┴──────────────┴──────────────┴───────────────────────────┤
│                                                                        │
│  [BẢN ĐỒ LEAFLET VIỆT NAM]        [3 BIỂU ĐỒ THỐNG KÊ KHOA HỌC]        │
│  - 8,000 điểm cháy chấm màu      1. Phân bố theo tháng (Tháng 1-5 cao)│
│  - Xanh: < 10 MW (Cháy nhẹ)      2. Xu hướng cháy 2018 - 2025          │
│  - Vàng/Cam: 10 - 50 MW          3. Mức độ khốc liệt bức xạ FRP        │
│  - Đỏ: > 50 MW (Rất dữ dội)                                           │
│  - Click xem Popup chi tiết                                            │
│                                                                        │
├────────────────────────────────────────────────────────────────────────┤
│  [BẢNG XEM DỮ LIỆU SỐNG - LIVE DATA PREVIEW (20 DÒNG MẪU ĐẦU TIÊN)]    │
└────────────────────────────────────────────────────────────────────────┘
```

1. **Thẻ KPI đầu trang:** Cung cấp con số tổng quan tức thì về số lượng điểm cháy, số ô lưới rừng và trạng thái nhãn.
2. **Bản đồ nhiệt tương tác (Leaflet Map):**
   * Hiển thị 8,000 điểm cháy phủ dọc đất nước Việt Nam (đặc biệt dày đặc ở vùng núi Tây Bắc Điện Biên - Sơn La, Tây Nguyên Gia Lai - Đắk Lắk - Kon Tum, và vùng rừng ngập mặn Cà Mau).
   * Phân màu thông minh theo chỉ số bức xạ nhiệt FRP.
   * Click chuột vào bất kỳ điểm nào để xem cửa sổ Popup: Ngày xảy ra, Tọa độ, Chỉ số FRP, Độ tin cậy và Vệ tinh phát hiện.
3. **Cụm 3 Biểu đồ phân tích:**
   * **Biểu đồ 1 (Mùa vụ):** Thấy rõ ràng đỉnh điểm cháy rừng tại Việt Nam rơi vào các tháng mùa khô từ **Tháng 1 đến Tháng 5** (đặc biệt là tháng 2, 3, 4 với hàng chục nghìn vụ), và giảm mạnh ở các tháng mùa mưa bão (tháng 7 - tháng 10).
   * **Biểu đồ 2 (Xu hướng năm):** Thể hiện chu kỳ El Niño / La Niña qua các năm 2018–2025.
   * **Biểu đồ 3 (Phân loại khốc liệt FRP):** Cho thấy phần lớn các đám cháy có FRP dưới 25 MW, nhưng vẫn có khoảng $3-5\%$ các vụ cháy dữ dội trên 50 MW đe dọa nghiêm trọng thảm thực vật.
4. **Bảng xem trước dữ liệu sống:** Giúp bạn nhìn trực diện vào 20 dòng dữ liệu thực tế đang được lưu trữ.

