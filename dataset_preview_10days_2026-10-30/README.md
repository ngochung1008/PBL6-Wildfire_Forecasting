# Bộ dữ liệu thật 10 ngày và bản đồ khám phá

**Khoảng tải:** 20–29/10/2026, 10 ngày trọn vẹn theo UTC. Bản GFS theo ngày khởi tạo run; FIRMS theo ngày vệ tinh quan sát. Khoảng dự báo của run GFS cuối cùng kéo dài đến 30/10, không phải quan sát thời tiết ngày 30/10.

## Mở bản đồ

Nhấp đúp `index.html` để xem các lớp dữ liệu cục bộ. Để đọc pixel ảnh WorldCover và dùng đường dẫn tải tệp ổn định, mở terminal tại gốc repo rồi chạy:

```powershell
.\env\Scripts\python.exe .\dataset_preview_10days_2026-10-30\serve.py
```

Mở <http://127.0.0.1:8787/index.html>. Dừng server bằng Ctrl+C. Server chỉ lắng nghe loopback và chặn `.env`, `.deps`, các đường dẫn ẩn và danh sách thư mục.

## Các nút trên trang

- Mỗi nguồn có ô bật/tắt và nút **Chỉ xem**.
- GFS có lựa chọn nhiệt độ, độ ẩm, gió, mưa. Bấm một ô để đọc giá trị.
- S-NPP và NOAA-20 được vẽ riêng. Bấm điểm để đọc thời gian UTC/VN, FRP và confidence gốc.
- Thanh ngày đổi run GFS và ngày quan sát VIIRS; tùy chọn **cả 10 ngày** chỉ áp dụng điểm nhiệt.
- WorldCover là ảnh phân loại năm 2021, không đổi khi kéo ngày. Bấm ảnh đọc pixel xem trước khi chạy HTTP server.
- **Khám phá rừng** bật WorldCover cùng ranh giới có tên. Rê chuột làm nổi đa giác, hiện tên và tỉnh; bấm để phóng tới và giữ thông tin. Có ô tìm không dấu (ví dụ `cuc phuong`), lọc tỉnh/thành, hỗ trợ Enter và chạm trên điện thoại.
- Có thể bật **Rừng & khu bảo tồn** cùng **S-NPP**, **NOAA-20** hoặc cả hai. Bấm chấm để chọn quan sát điểm nhiệt; bấm phần vùng rừng để chọn rừng. Chọn rừng, tìm theo tên hoặc dùng **Khám phá rừng** giữ nguyên các lớp điểm nhiệt đang bật. Rê chuột lên rừng vẫn hiện tên và làm nổi ranh giới, nhưng giữ thông tin bản ghi đã bấm chọn cho đến khi bạn chọn bản ghi khác. Nút **Chỉ xem** vẫn chủ động ẩn các lớp khác.
- Lớp rừng có tên lấy từ các khu bảo tồn của Open Development Vietnam, mốc tham chiếu **28/07/2016**, không phải toàn bộ rừng Việt Nam hoặc bản kiểm kê hiện hành. Ranh giới khu bảo tồn có thể bao gồm phần không phải cây gỗ. Tên tỉnh/thành được suy ra bằng giao đa giác với snapshot tinhthanhpho.com phiên bản 2026.10.8; không dùng tên tỉnh cũ từ cơ quan quản lý trong nguồn 2016.
- Nền đường phố OpenStreetMap là tùy chọn cần internet. Các lớp dữ liệu và thư viện Leaflet đã lưu tại máy.

## Dữ liệu đã lưu

| Nguồn | Dữ liệu gốc | Dữ liệu hiển thị |
|---|---|---|
| NOAA GFS 0,25° | 90 tệp GRIB chứa các bản tin TMP/RH 2 m, UGRD/VGRD 10 m; APCP tích lũy ở +9/+33. Mỗi ngày một run 00 UTC và lead 9,12,…,33. Giữ chỉ mục và URL nguồn. | 616 ô lưới giao với Việt Nam, 10 ngày. Mean nhiệt độ/RH/gió lấy từ 9 mốc; mưa = APCP từ 0 tới +33 trừ APCP từ 0 tới +9, không cộng các khoảng trùng nhau. |
| FIRMS VIIRS S-NPP | Hai CSV theo cửa sổ 5 ngày và CSV lọc Việt Nam. | 1.054 quan sát trong 10 ngày, không loại confidence thấp khi khám phá dữ liệu thô. |
| FIRMS VIIRS NOAA-20 | Hai CSV theo cửa sổ 5 ngày và CSV lọc Việt Nam. | 1.050 quan sát trong 10 ngày. |
| ESA WorldCover 2021 v200 | 14 tile COG gốc 10 m phủ/giao Việt Nam. | Ảnh PNG và GeoTIFF xem trước, lấy mẫu gần nhất ở 0,005° (~550 m), cắt theo ranh giới. Chú giải giữ mã lớp của sản phẩm. |
| geoBoundaries VNM ADM0 | GeoJSON đầy đủ và metadata nguồn. | Đa giác đường bao quốc gia; không phải ranh giới tỉnh. |
| Open Development Vietnam / WDPA | GeoJSON tiếng Việt gồm 222 đối tượng, metadata nguồn và giấy phép. | Hợp các đối tượng trùng tên chính xác; loại khu được ghi ngoài biển, khu có dưới 5% mẫu cây gỗ/ngập mặn trong ảnh WorldCover xem trước hoặc không có dữ liệu. Giữ tên, loại, trạng thái và chỉ mục bản ghi gốc. Đa giác hiển thị giản lược 0,0003°; GeoJSON gốc được giữ nguyên. |
| tinhthanhpho.com | GeoJSON 34 tỉnh/thành, trang tài liệu và metadata bản tải. | Giao không gian để gắn tên tỉnh/thành cho từng khu, giữ phần giao trên 1% diện tích đa giác. Chưa xác định vị trí cấp xã; không dùng để xác định địa giới pháp lý. |

Các điểm VIIRS không bị lọc theo WorldCover trong bản khám phá này để quan sát bản chất dữ liệu. Không coi toàn bộ chúng là cháy rừng đã xác minh. Độ phân giải gốc VIIRS 375 m cũng không đồng nghĩa mỗi chấm là một đám cháy 375 m.

```text
raw/             # GRIB đã chọn bản tin, CSV, COG 10 m, GeoJSON, metadata nguồn
processed/       # Các bảng JSON, ảnh raster xem trước
assets/          # Leaflet cục bộ, ảnh lớp phủ
data.js          # Dữ liệu đóng gói cho HTML, không chứa khóa
manifest.json    # Danh sách tệp, kích thước, SHA-256
download_data.py # Bộ tải có checkpoint và giải mã thật
verify_data.py   # Kiểm tra độ phủ, giá trị và không lộ khóa
.env             # Khóa FIRMS cục bộ, bị Git bỏ qua
```

## Tải lại

Script đọc `.env` ở thư mục này với `FIRMS_MAP_KEY=...`. Không đặt khóa trong HTML hoặc gửi lên Git. `.env.example` chỉ là mẫu trống.

```powershell
.\env\Scripts\python.exe .\dataset_preview_10days_2026-10-30\download_data.py --only all
.\env\Scripts\python.exe .\dataset_preview_10days_2026-10-30\verify_data.py
```

Có thể thay `all` bằng `static`, `gfs`, `firms`, `assemble`. Script ưu tiên các thư viện cục bộ trong `.deps`; để cài lại dùng `pip install --target .deps -r requirements.txt` từ thư mục này bằng Python môi trường dự án.

Để xử lý lại riêng lớp rừng có tên, chạy `download_forests.py` bằng Python môi trường dự án. Script dùng lại raw đã lưu, tạo `processed/forests.json` rồi đóng gói lại `data.js` và manifest. Tên/diện tích/tỷ lệ lớp phủ đều là dữ liệu nguồn hoặc giá trị suy ra, chưa được kiểm chứng thực địa. Tỷ lệ cây gỗ tính trên các pixel xem trước **có giá trị** bên trong khu, không phải diện tích rừng được kiểm kê; pixel không có dữ liệu không được coi là không có rừng.

## Nguồn và ghi công

- [NOAA GFS / NODD](https://registry.opendata.aws/noaa-gfs-bdp-pds/): nguồn dự báo, qua S3 công khai và HTTP Range.
- [NASA FIRMS Area API](https://firms.modaps.eosdis.nasa.gov/api/area): VIIRS S-NPP và NOAA-20 NRT. Cập nhật hồi cứu có thể làm số liệu thay đổi.
- [ESA WorldCover](https://esa-worldcover.org/en/data-access): © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. CC BY 4.0.
- [geoBoundaries](https://www.geoboundaries.org/): ranh giới quốc gia gbOpen, metadata gốc lưu cùng dữ liệu. CC BY 4.0.
- [Khu bảo tồn quốc gia Việt Nam — Open Development Vietnam](https://data.vietnam.opendevelopmentmekong.net/vi/dataset/national-protected-areas-in-vietnam): nguồn dẫn Asian Development Bank / IUCN và UNEP-WCMC / WDPA; mốc tham chiếu 2016, metadata có đề cập dữ liệu công bố 2014. Metadata ghi CC-BY-4.0, đồng thời ghi hạn chế không dùng thương mại và các mục đích liên quan địa giới hành chính. Bản này dùng phục vụ đồ án và khám phá khu bảo tồn có cây gỗ.
- [tinhthanhpho.com / HVN Group](https://tinhthanhpho.com/en/api-docs): dữ liệu tỉnh/thành cấu trúc sau 1/7/2025, bản tài liệu 2026.10.8, CC BY 4.0; chỉ dùng để bổ sung địa điểm tham khảo.
- [Leaflet 1.9.4](https://leafletjs.com/) và OpenStreetMap contributors nếu bật nền đường phố.
