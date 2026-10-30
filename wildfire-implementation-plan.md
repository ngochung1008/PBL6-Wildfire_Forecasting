# Kế hoạch triển khai hệ thống dự báo nguy cơ cháy rừng có thể vận hành

**Ngày chốt phương án: 30/10/2026.** Tài liệu này thay phương án ERA5 để train và IFS để chạy. Quyết định chính: **dùng NOAA GFS 0,25° cho cả huấn luyện lẫn suy luận; NASA FIRMS làm nhãn và giám sát; ESA WorldCover 2021 làm lớp phủ cố định; geoBoundaries làm ranh giới.**

Mục tiêu sản phẩm: hằng ngày phát bản đồ nguy cơ xuất hiện điểm nhiệt vệ tinh trong vùng cây gỗ tại Việt Nam trong **24 giờ tiếp theo**, theo ô GFS 0,25°. Có API, WebGIS, lịch tự động cập nhật và nhật ký kiểm định. Dữ liệu đã có đường lấy cho hai giai đoạn; độ chính xác phải được đo trên tập kiểm thử.

## 1. Bộ dữ liệu đã chọn

| Dataset | Vai trò khi huấn luyện | Vai trò khi chạy thật | Cách lấy và cập nhật |
|---|---|---|---|
| **NOAA GFS 0,25° — forecast grids** | Đầu vào X: lấy bản dự báo thực sự được phát ở từng ngày quá khứ từ 2023. Giữ đúng run 00 UTC và các forecast lead đã chọn. | Đầu vào X: cùng sản phẩm GFS, cùng biến, run, lead, cách tổng hợp và ô lưới. | HTTP/S3 công khai [NOAA AWS](https://registry.opendata.aws/noaa-gfs-bdp-pds/); dự phòng lịch sử bằng [NCAR GDEX d084001](https://gdex.ucar.edu/datasets/d084001/), dữ liệu mới bằng [NOMADS](https://nomads.ncep.noaa.gov/). GFS có 4 run/ngày; bản đầu tiên chọn 1 run/ngày. |
| **NASA FIRMS VIIRS S-NPP + NOAA-20** | Nhãn y: có/không có điểm nhiệt hợp lệ trong ô cây gỗ và khoảng thời gian cần dự báo. Dùng hai cảm biến này nhất quán từ 2023; không trộn thêm NOAA-21 vào nhãn phiên bản này. | Hiển thị điểm mới và đối chiếu dự báo sau khi khoảng dự báo kết thúc. **Không phải X của model v1**, nên việc thiếu API FIRMS không chặn phép suy luận. | [Archive](https://firms.modaps.eosdis.nasa.gov/download/) cho lịch sử; [Area API](https://firms.modaps.eosdis.nasa.gov/api/area) cho NRT, cần MAP_KEY miễn phí. Đồng bộ NRT mỗi 3 giờ; sau đó đối chiếu lại bản standard processing khi có. |
| **ESA WorldCover 2021 v200, 10 m** | Lớp phủ tĩnh đã công bố trước 2023: xác định vùng cây gỗ/mangrove và tính tỷ lệ lớp phủ trong ô GFS. | Dùng đúng tệp/phiên bản đã dùng khi train. Đóng gói kết quả tổng hợp cùng model. | [Tải COG công khai từ AWS](https://esa-worldcover.org/en/data-access); chỉ tải các tile phủ Việt Nam. Không cần GEE để vận hành. Đây là bản đồ nền năm 2021, không phải lớp phủ hằng ngày. |
| **geoBoundaries gbOpen ADM0 Việt Nam** | Xác định miền nghiên cứu và ô thuộc Việt Nam; không phải biến thời tiết. | Cùng bản ranh giới lưu sẵn. Ranh giới tỉnh dùng để lọc/hiển thị, không làm đầu vào model. | [API chính thức](https://www.geoboundaries.org/api.html), tải một lần và ghim boundaryID/checksum. Kiểm tra metadata trước khi gắn tên tỉnh hiện hành. |
| **Hồ sơ vụ cháy rừng Việt Nam đã xác minh** | Bộ đối chiếu độc lập và nhãn chất lượng cao khi đủ tọa độ/thời gian. FIRMS là nhãn vệ tinh thay thế, không tự là xác nhận hiện trường. | Lưu vụ cháy được kiểm lâm/chủ rừng hoặc người được phân quyền xác minh; dùng để đánh giá và cải thiện mô hình. | Thu thập hồ sơ từ đơn vị quản lý và báo cáo chính thức có chứng cứ. [NFMS/FRMS](https://sis.kiemlam.gov.vn/vi_VN/g2.1.3.-national-forest-monitoring-system-nfms-) mô tả kiểm tra thực địa và truy cập có điều kiện. Chưa xác minh được bộ mở toàn quốc 2023–nay có thể tải hàng loạt; không coi nguồn này là đã có sẵn. |

**Lý do chọn lớp phủ cố định:** dữ liệu tĩnh có thể dùng cùng một phiên bản cho nhiều ngày. WorldCover 2021 giúp tránh dùng lớp phủ được tạo sau thời điểm huấn luyện 2023, đồng thời luôn có sẵn khi deploy. Phải hiển thị năm bản đồ nền và ghi giới hạn do thay đổi lớp phủ sau 2021; khi đổi lớp phủ, phát hành phiên bản dataset/model mới. Tree cover/mangrove là định nghĩa lớp phủ của sản phẩm, không thay thế hồ sơ rừng pháp lý.

**Các nguồn ra khỏi đường chạy chính:** ERA5, ECMWF IFS, MCD12Q1 và Dynamic World. Chúng không phải phụ thuộc bắt buộc của model/deployment này. Không tự động đổi GFS sang IFS nếu nguồn tải lỗi. SRTM/NDVI/FWI chỉ là thí nghiệm bổ sung sau khi hoàn tất phiên bản đã chọn.

## 2. Bằng chứng có thể lấy GFS lịch sử và dữ liệu mới

- Đã GET thành công HTTP 200 các chỉ mục GFS `f024` cho **01/01/2023, 01/01/2024, 01/01/2025, 29/10/2026**; tất cả chứa `TMP:2 m`, `RH:2 m`, `UGRD/VGRD:10 m`, `APCP:surface`.
- Đã kiểm tra thêm `f009` và `f033` ngày 01/01/2023: có đủ nhóm biến trên. Đã nhận HTTP 206 và chữ ký `GRIB` khi lấy 16 byte đầu tệp năm 2023.
- Bằng chứng máy đọc được: [dataset-source-verification-2026-10-30.json](docs/dataset-source-verification-2026-10-30.json). Đây là kiểm tra mẫu, chưa phải kiểm toán đầy đủ tất cả ngày 2023–2026.
- Tài liệu [NCEI](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast) còn mô tả cửa sổ NODD 30 ngày, trong khi endpoint AWS kiểm tra được dữ liệu 2023 và [GDEX](https://gdex.ucar.edu/datasets/d084001/) có archive lịch sử. Vì vậy crawler phải lập manifest kiểm tra từng run và có đường tải GDEX dự phòng, không giả định archive luôn đầy đủ.
- GDEX có dịch vụ cắt theo vùng/thời gian/biến [cần đăng nhập](https://gdex.ucar.edu/datasets/d084001/dataaccess/). NOAA AWS không yêu cầu tài khoản AWS. Dữ liệu FIRMS vẫn cần MAP_KEY/Earthdata tùy phương thức lấy.

## 3. Hợp đồng train và suy luận

Chọn lịch phát **16:00 giờ Việt Nam (09 UTC)**, dùng GFS run **00 UTC cùng ngày**. Khoảng cần dự báo là `[16:00 hôm nay, 16:00 ngày mai)`, tương ứng forecast lead `[+9h, +33h)`. Đây là dự báo 24 giờ kể từ lúc phát; giao diện phải hiển thị đúng khoảng này.

| Thành phần | Cách tạo ở cả train và deploy |
|---|---|
| Nhiệt độ | TMP ở 2 m, các lead 9, 12, ..., 33; tính mean/min/max, đổi K sang °C. |
| Độ ẩm | RH ở 2 m, cùng lead; tính mean/min, giữ đơn vị %. |
| Gió | UGRD/VGRD ở 10 m; tính độ lớn vector rồi mean/max, đơn vị m/s. |
| Mưa 24 giờ | APCP đúng khoảng +9 đến +33. Chọn trường tích lũy từ 0 và lấy hiệu cuối–đầu, hoặc ghép các khoảng không chồng lặp theo metadata GRIB. Không cộng mù tất cả bản tin APCP. |
| Địa lý và mùa | Tọa độ tâm ô, tỷ lệ cây gỗ/mangrove đã tổng hợp, sin/cos ngày trong năm. |
| Nhãn | Có ít nhất một điểm S-NPP/NOAA-20 hợp lệ thuộc vùng cây gỗ trong khoảng thời gian trên. Nhiều điểm/cảm biến cùng ô vẫn chỉ có nhãn 1. Không dùng FRP/nhiệt độ sáng tương lai làm X. |

Mọi giá trị thời tiết ở giờ tương lai trong X đều là **dự báo do run 00 UTC tạo ra**, đã được phát trước khi suy luận; không dùng thời tiết quan sát thực tế của tương lai. Chỉ khác ngày lấy mẫu giữa train và deploy. Cùng một hàm tạo đặc trưng phải được gọi ở hai đường chạy.

Lưu `run_time`, `forecast_step`, `valid_time`, `issued_at`, `downloaded_at`, `product_id`, checksum và phiên bản pipeline. Khi chạy thật chỉ phát nếu run đã có đủ dữ liệu trước giờ phát. Lịch sử cần kiểm tra ngày/run thiếu và ghi giả định về thời điểm công bố nếu archive không lưu thời điểm đó. Thay đổi phiên bản GFS được theo dõi như thay đổi nguồn đầu vào.

Nhãn 0 nghĩa là **không ghi nhận điểm nhiệt trong nguồn đã chọn**. Ngày lỗi/thiếu sản phẩm vệ tinh phải được đánh dấu unknown theo kiểm tra availability/missing-data, không biến lỗi tải thành nhãn 0. Bộ CSV điểm nhiệt không tự cung cấp đầy đủ mặt nạ mây/khả năng quan sát; đây là giới hạn của nhãn vệ tinh, không được gọi tất cả nhãn 0 là “chắc chắn không cháy”.

## 4. Pipeline triển khai và lưu trữ

```text
Lịch sử: GFS forecasts 2023–2025 + FIRMS labels + WorldCover/ranh giới cố định
        -> một feature builder -> train/validation/test -> model + schema + static grid

Mỗi ngày: GFS run 00 UTC mới -> cùng feature builder -> model -> lưu forecast 24h
          -> FastAPI đọc forecast đã lưu -> WebGIS

Mỗi 3 giờ: FIRMS NRT -> kho quan sát -> lớp điểm nhiệt + kiểm chứng forecast cũ
```

- Worker theo lịch chạy độc lập với FastAPI; người dùng mở trang chỉ đọc dự báo đã lưu, không kích hoạt tải dữ liệu toàn quốc.
- GFS: thử nguồn AWS rồi NOMADS cho cùng run/product. Nếu vẫn thiếu biến hoặc hỏng GRIB, đánh dấu lần chạy thất bại; web giữ bản dự báo trước với thời hạn rõ ràng, không gắn ngày mới lên kết quả cũ.
- Lưu các run mới vào kho riêng để không phụ thuộc thời gian giữ dữ liệu ở upstream. Giữ cửa sổ lịch sử đủ dùng cho debug và kiểm định, kết quả dự báo không ghi đè.
- Model, feature schema và static grid có version/checksum; server khởi động kiểm tra tương thích. FIRMS/API key để ở biến môi trường phía server.
- Khi deploy: một máy Linux có ổ lưu bền vững hoặc object storage; container worker + FastAPI; trình duyệt chỉ nhận JSON/GeoJSON. Ngân sách RAM/disk chốt sau chạy thử 7 ngày dữ liệu Việt Nam.

```text
storage/v2/
  raw/gfs/{run_date}/00/          # GRIB subset/record và chỉ mục gốc
  raw/firms/{sensor}/{year}/     # archive/NRT có phiên bản
  raw/worldcover/                # COG gốc hoặc checksum/manifest tile
  raw/boundaries/                # GeoJSON có boundaryID
  metadata/                     # nguồn, giấy phép, checksum, availability
  processed/static_grid.parquet
  processed/features/{run_date}.parquet
  processed/labels/{target_date}.parquet
  models/{model_version}/
  forecasts/{issued_at}/         # immutable, có valid_from/valid_to
```

Không tải mọi biến và mọi mức khí áp toàn cầu. Dùng `.idx` và HTTP Range lấy bản tin cần thiết, cắt vùng Việt Nam; hoặc yêu cầu GDEX subset khi backfill. Lấy một run/ngày và các lead đã quy định. Đo dung lượng mẫu rồi mới nhân ra toàn bộ năm.

## 5. Bảng kế hoạch thực hiện

| Bước | Công việc | Đầu ra / điều kiện hoàn thành |
|---|---|---|
| 1 | Chốt hợp đồng ở mục 3 và inventory nguồn; quét khả dụng GFS/FIRMS từ 2023. | `docs/data_contract.md`, manifest từng run/ngày và danh sách thiếu. |
| 2 | Viết bộ tải GFS lịch sử/mới, tải lớp tĩnh và FIRMS; ghi checksum/checkpoint. | Chạy thử 7 ngày; không có lỗi tải bị ghi thành dữ liệu thành công; download lại không tạo trùng. |
| 3 | Viết một feature builder cho GFS, ghép lớp tĩnh và tạo nhãn FIRMS. | Đổi nhãn không làm đổi X; không đưa dữ liệu thực tế tương lai vào X; xử lý APCP theo khoảng đúng. |
| 4 | Chuẩn bị split thời gian: train 2023, validation 2024, test khóa 2025; dữ liệu 2026 dùng replay và giám sát vận hành. | Giữ tỷ lệ lớp tự nhiên trong val/test; báo cáo theo tháng/vùng; mở rộng năm train sau khi đo lợi ích. |
| 5 | Huấn luyện baseline mùa/vùng, Logistic Regression, LightGBM; chọn ngưỡng và hiệu chuẩn trên validation. | PR-AUC/AP, precision, recall theo ngân sách cảnh báo/ngày, Brier, reliability plot, so sánh baseline; không hứa độ chính xác trước thí nghiệm. |
| 6 | Viết worker phát dự báo hằng ngày và lưu lịch sử; đóng gói model/schema/static grid. | Replay cùng run tạo cùng vector X và kết quả; thử lỗi nguồn và restart worker không trùng/ghi đè forecast. |
| 7 | Tích hợp FastAPI/WebGIS và container deploy. | Bản đồ dự báo 24h, lớp quan sát riêng, lọc vùng, popup, thời điểm phát/hết hạn và trạng thái nguồn; máy deploy đọc được cùng model. |
| 8 | Kiểm định cuối trên test khóa và chạy lịch thật, giám sát độ trễ/thiếu dữ liệu. | Bản web truy cập được, worker tự chạy, forecast mới lưu được, báo cáo chất lượng và các trường hợp lỗi tái tạo được. |

## 6. Tài liệu phương pháp và tiêu chí khoa học

- [Jain et al. (2020)](https://doi.org/10.1139/er-2020-0019): xác định đúng bài toán cháy rừng, dữ liệu và giới hạn mô hình.
- [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881): kiểm định có cấu trúc thời gian/không gian; tránh random split lạc quan.
- [Ke et al. (2017), LightGBM](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html): mô hình bảng dự kiến triển khai.
- [Tonini et al. (2020)](https://doi.org/10.3390/geosciences10030105): lớp địa lý và kiểm định susceptibility; không coi susceptibility là dự báo 24h.
- [VIIRS User Guide](https://www.earthdata.nasa.gov/s3fs-public/2024-07/VIIRS_C2_AF-375m_User_Guide_1.0.pdf): chất lượng và giới hạn nhãn điểm nhiệt.

Độ phân giải sản phẩm dự báo là 0,25° (cỡ vài chục km), dù WorldCover có pixel 10 m và VIIRS có pixel 375 m. Đầu ra là nguy cơ điểm nhiệt trong vùng cây gỗ theo định nghĩa đã chốt; chưa phải dự báo tọa độ phát lửa chính xác hay hướng lan. Khả năng deploy được thiết kế từ đầu; chất lượng cảnh báo được đo bằng kiểm định và theo dõi vận hành.

## 7. Ghi nhận cháy rừng thực tế và cơ chế cảnh báo

Phần này bổ sung yêu cầu xác minh tại Việt Nam. Đánh giá tốt trên FIRMS chỉ chứng minh khả năng dự báo nhãn điểm nhiệt; để báo cáo khả năng dự báo **vụ cháy rừng đã xác nhận**, cần thêm hồ sơ xác minh có vị trí và thời gian. Không đổi tên điểm nhiệt thành vụ cháy thật chỉ vì nó nằm trong lớp WorldCover.

| Trạng thái trên web | Căn cứ | Ý nghĩa |
|---|---|---|
| Nguy cơ cao trong 24 giờ tới | Score mô hình vượt ngưỡng đã chọn trên validation | Cảnh báo phòng ngừa, ưu tiên theo dõi; chưa kết luận đang cháy. |
| Điểm nghi cháy cần kiểm tra | FIRMS mới, đạt quy tắc chất lượng và giao với vùng cây gỗ | Có tín hiệu nhiệt cần xác minh. Vẫn hiển thị khi model trước đó đánh giá nguy cơ thấp. |
| Cháy rừng đã xác minh | Hồ sơ chính thức hoặc người có quyền xác minh cập nhật kết quả kiểm tra kèm bằng chứng | Ghi nhận sự kiện đã được xác nhận theo nguồn; lưu người xác minh, thời điểm và lịch sử thay đổi. |

Bổ sung bảng `fire_incidents`: `incident_id`, thời điểm bắt đầu/ước tính và độ chính xác thời gian, tọa độ/ranh giới và sai số vị trí, loại đất/rừng, diện tích nếu có, loại sự kiện (cháy rừng/đốt có kiểm soát/nguồn nhiệt khác/chưa rõ), trạng thái xác minh, nguồn hồ sơ, bằng chứng và người xác minh. Web có trang kiểm tra điểm nghi cháy, nhập kết quả và lưu lịch sử; không cho mọi người tự đổi điểm nghi cháy thành vụ đã xác nhận.

Ghép incident với ô và khoảng dự báo theo quy tắc sai số không gian/thời gian; nếu hồ sơ chỉ có tên tỉnh hoặc tổng số vụ theo năm thì chỉ dùng đối chiếu thống kê, không tự suy ra nhãn ô-ngày. Thiếu hồ sơ không đồng nghĩa không cháy. Các sự kiện chưa rõ không được gán nhãn âm xác nhận.

[Thông tin chính thức về FireWatch tại Tuyên Quang](https://sonnmt.tuyenquang.gov.vn/vi/tin-bai/chuan-bi-dien-tap-ung-pho-chay-rung-va-tim-kiem-cuu-nan-huyen-ham-yen-nam-2024?id=84451&type=NEWS) cho biết hệ thống dùng ảnh vệ tinh và thông tin chi tiết có phần dành cho tài khoản đăng ký. Danh sách điểm FireWatch chỉ dùng làm nhãn xác minh nếu bản ghi thực sự chứa kết quả kiểm tra hiện trường; không mặc nhiên coi nó độc lập với nguồn vệ tinh.

Điều kiện báo cáo kết quả: có thể triển khai bản đồ nguy cơ và điểm nghi cháy bằng các nguồn mở đã chọn; chỉ công bố độ chính xác trên **cháy rừng đã xác nhận** cho tập sự kiện đã xác minh, công khai phạm vi tỉnh/năm và độ bao phủ hồ sơ. Không báo cáo độ chính xác toàn quốc dựa trên vài vụ chọn từ tin bài.
