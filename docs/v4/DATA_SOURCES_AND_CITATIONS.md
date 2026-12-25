# Nguồn dữ liệu, căn cứ pháp lý và tài liệu tham khảo — VNFire v4

Tài liệu này liệt kê **mọi nguồn dữ liệu mô hình v4 sử dụng**, kèm cách dùng, độ phân giải, độ trễ, giấy phép và căn cứ khoa học/pháp lý cho từng nhóm đặc trưng (kể cả phong tục, tập quán). Mọi mốc thời gian trong hệ thống đều quy về **giờ Việt Nam (UTC+7, không có giờ mùa hè)**.

---

## 1. Dữ liệu quan trắc và mô hình (đầu vào trực tiếp)

| # | Nguồn | Dùng cho | Độ phân giải / tần suất | Độ trễ | Giấy phép |
|---|---|---|---|---|---|
| D1 | **NASA FIRMS – VIIRS 375 m Active Fire** (S-NPP 2012→02/11/2026; NOAA-20; NOAA-21) | Nhãn "có cháy rừng" theo ngày, lịch sử cháy, lịch đốt nông nghiệp | điểm 375 m, 2 lượt/ngày/vệ tinh | NRT ~3 giờ | NASA open data |
| D2 | **ECMWF ERA5-Land** (Copernicus CDS) | Thời tiết lịch sử 2000→nay: nhiệt, ẩm, gió, mưa, bức xạ, độ ẩm đất | 0,1° (~9 km), giờ | ~5–6 ngày | Copernicus licence |
| D3 | **Open-Meteo Forecast API** | Thời tiết các ngày chưa có ERA5 + dự báo 16 ngày (vận hành hằng ngày) | 0,1–0,25°, giờ | thời gian thực | Dữ liệu CC BY 4.0; API miễn phí chỉ cho phi thương mại. Thương mại: gói trả phí, đặt `OPEN_METEO_API_KEY` |
| D4 | **Open-Meteo Previous Runs API** | Đo sai số thực của dự báo thời tiết 1–7 ngày (2024 hiệu chỉnh, 2025–2026 kiểm định) | như D3 | — | CC BY 4.0 |
| D5 | **ESA WorldCover 10 m 2021 v200** | Phân loại điểm cháy (rừng / cây bụi / đất nông nghiệp…), lớp phủ 1 km | 10 m | tĩnh | CC BY 4.0 |
| D6 | **Hansen Global Forest Change v1.12** (UMD/GLAD) | Độ che phủ tán 2000, mất rừng 2001–2011 | 30 m | tĩnh | CC BY 4.0 |
| D7 | **Copernicus DEM GLO-90** | Độ cao, độ dốc, độ gồ ghề | 90 m | tĩnh | Copernicus DEM licence |
| D8 | **WorldPop 2020** (Việt Nam) | Mật độ dân cư → áp lực con người | 100 m | tĩnh | CC BY 4.0 |
| D9 | **OpenStreetMap** (Geofabrik) | Khoảng cách tới đường, khu dân cư | vector | tĩnh | ODbL |
| D10 | **GADM 4.1** cấp tỉnh | Tên 63 tỉnh cũ, **chỉ cho thống kê nghiên cứu** (bỏ khi `VNFIRE_COMMERCIAL=1`) | vector | tĩnh | GADM licence (phi thương mại) |
| D10b | **OpenStreetMap ranh giới tỉnh** (admin_level 4, Overpass API, tải 21/12/2026) | Gán 34 tỉnh/thành sau 01/07/2025 cho ô lưới; dùng cho mọi hiển thị | vector | tĩnh | ODbL (dùng thương mại được, ghi "© OpenStreetMap contributors") |
| D11 | **NOAA CPC – Oceanic Niño Index (ONI)** | ENSO: El Niño làm mùa khô khắc nghiệt hơn | tháng | ~10 ngày (mô hình dùng trễ 2 tháng để không rò rỉ) | Public domain |

Đường dẫn:
- D1: https://firms.modaps.eosdis.nasa.gov/ · API vùng: `https://firms.modaps.eosdis.nasa.gov/api/area/` · Thông báo dừng S-NPP: https://www.earthdata.nasa.gov/news/blog/transitioning-from-s-npp-viirs-omps-what-nasa-firms-users-need-know
- D2: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land
- D3/D4: https://open-meteo.com/en/docs · https://open-meteo.com/en/docs/previous-runs-api
- D5: https://esa-worldcover.org/ · D6: https://glad.earthengine.app/view/global-forest-change · D7: https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model
- D8: https://www.worldpop.org/ · D9: https://download.geofabrik.de/asia/vietnam.html · D10: https://gadm.org/ · D10b: https://wiki.openstreetmap.org/wiki/Tag:boundary%3Dadministrative · D11: https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php

### Ghi chú quan trọng về dữ liệu (đã xử lý trong code)
1. **Vệ tinh S-NPP ngừng cung cấp dữ liệu cháy từ 13:00 UTC 02/11/2026** (NASA FIRMS). Nhãn v4 dùng **một cảm biến mỗi ngày**: S-NPP; ngày nào S-NPP không có dữ liệu thì dùng NOAA-20 (cùng cảm biến VIIRS, quỹ đạo lệch ~50 phút; tỉ lệ số điểm S-NPP/NOAA-20 giai đoạn 2019–2025 đo được là **0,986**), sau cùng là NOAA-21. Không cộng dồn nhiều vệ tinh để tránh "trôi nhãn" (2018, 2023 số lượt bay tăng → số điểm tăng giả tạo).
2. **Ngày mất dữ liệu ≠ ngày không cháy.** Các ngày không vệ tinh nào có dữ liệu (ví dụ 53 ngày từ 01/08/2026, 15 ngày từ 27/07/2022) bị đánh dấu *không hợp lệ*, không đưa vào huấn luyện hay chấm điểm.
3. **Giờ Việt Nam.** FIRMS ghi giờ UTC → cộng 7 giờ trước khi lấy ngày (lượt bay đêm ~01:30 VN thuộc ngày VN kế tiếp). Mưa ngày theo quy ước khí tượng thủy văn VN 07h→07h; lượng mưa cho FWI tính 13h→13h, cho Nesterov 16h→16h.
4. **Lỗi dữ liệu cũ (v3) đã sửa:** file ERA5 cũ chỉ có bước 06 và 09 UTC nên "mưa ngày" chỉ là mưa 07h–16h, bỏ sót toàn bộ mưa chiều tối và đêm. v4 tải thêm bước 00 UTC để có mưa 24 giờ đúng.

---

## 2. Căn cứ pháp lý và phương pháp nghiệp vụ của Việt Nam

| # | Văn bản | Nội dung được dùng trong v4 |
|---|---|---|
| L1 | **Quyết định 127/2000/QĐ-BNN-KL** (Bộ NN&PTNT) về cấp dự báo, báo động và biện pháp PCCCR | Chỉ số **Nesterov cải tiến** P = Σ(T₁₃ × d₁₃), xoá về 0 khi mưa ≥ 5 mm; **5 cấp** với ngưỡng 1.000 / 2.500 / 5.000 / 10.000. v4 tính P liên tục từ 2000 cho mọi ô, dùng làm đặc trưng và làm **baseline "mô hình nhà nước"**. https://thuvienphapluat.vn/van-ban/Tai-nguyen-Moi-truong/Quyet-dinh-127-QD-BNN-KL-cap-du-bao-bao-dong-bien-phap-to-chuc-thuc-hien-phong-chay-chua-chay-rung-47569.aspx |
| L2 | **Nghị định 156/2018/NĐ-CP** hướng dẫn Luật Lâm nghiệp — Điều 46, 47 | Kiểm lâm công bố cấp dự báo hằng ngày khi đạt cấp IV–V; **không đốt thực bì vào ngày cấp IV, V**, nếu đốt thì trước 9 giờ và sau 16 giờ → cơ sở cho đặc trưng "mùa đốt" và khung giờ quan trắc 13h/16h. https://hethongphapluat.com/nghi-dinh-156-2018-nd-cp-huong-dan-luat-lam-nghiep/dieu-47 (lưu ý: NĐ 42/2026/NĐ-CP có sửa đổi một số điều trong lĩnh vực lâm nghiệp, cần đối chiếu bản hợp nhất mới nhất) |
| L3 | **Luật Lâm nghiệp 2017** | Khung pháp lý về phòng cháy chữa cháy rừng |
| L4 | Bảng tra cấp dự báo cấp tỉnh, ví dụ QĐ 150/2025/QĐ-UBND (Thanh Hoá), QĐ 07/2024/QĐ-UBND (Kiên Giang) | Các tỉnh tự hiệu chỉnh ngưỡng Nesterov → cho thấy ngưỡng cố định toàn quốc không tối ưu, là lý do v4 học ngưỡng theo dữ liệu. https://thuvienphapluat.vn/van-ban/Tai-nguyen-Moi-truong/Quyet-dinh-150-2025-QD-UBND-bang-tra-cap-du-bao-chay-rung-Thanh-Hoa-683823.aspx · https://thuvienphapluat.vn/van-ban/Tai-nguyen-Moi-truong/Quyet-dinh-07-2024-QD-UBND-cap-du-bao-chay-rung-bang-tra-cap-du-bao-chay-rung-Kien-Giang-601600.aspx |
| L5 | Cẩm nang PCCCR 2025 — Chi cục Kiểm lâm Tuyên Quang | Mô tả nguyên nhân cháy do đốt nương, đốt thực bì, thắp hương, đốt vàng mã. https://kiemlam.tuyenquang.gov.vn/uploads/news/2024_06/3-2025camnang_pcccr_nen.pdf |

---

## 3. Phong tục, tập quán và hoạt động con người → đặc trưng của mô hình

Phần lớn cháy rừng ở Việt Nam do con người gây ra. Vì vậy v4 mã hoá **lịch văn hoá – nông nghiệp của ngày mục tiêu**, là thông tin biết trước chắc chắn kể cả khi dự báo xa 90 ngày. Mọi ngày âm lịch được tính bằng **thuật toán âm lịch Việt Nam của Hồ Ngọc Đức theo múi giờ +7** (khác lịch Trung Quốc +8 ở một số năm). Đã kiểm thử khớp Tết 2007, 2020, 2023–2027.

| Đặc trưng (code) | Ý nghĩa | Căn cứ / nguồn minh chứng |
|---|---|---|
| `days_from_tet`, `tet_window` | Trước Tết đốt dọn nương rẫy, sau Tết vào vụ; cao điểm mùa khô Tây Bắc–Tây Nguyên | Trang et al. (2022), IJWF — khoảng cách tới đường/dân cư và hoạt động con người là động lực chính của cháy rừng miền Bắc: https://www.publish.csiro.au/WF/WF21078 |
| `thanh_minh_term` (tiết Thanh minh, kinh độ Mặt Trời 15–30°, ~5/4–20/4) | Tảo mộ, thắp hương, đốt vàng mã ở nghĩa trang ven rừng | Lao Động — "Cảnh báo cháy rừng trong dịp Thanh minh": https://news.laodong.vn/ldt/tin-tuc/canh-bao-chay-rung-trong-dip-thanh-minh-1484661.ldo · Nhân Dân — "Tảo mộ thắp hương, đừng lỡ tay đốt cả cánh rừng": https://nhandan.vn/tham-mo-thap-huong-dung-lo-tay-dot-ca-canh-rung-post897797.html |
| `ram_thang_bay_window` (Rằm tháng Bảy / Vu Lan) | Đốt vàng mã quy mô lớn | Lao Động — "Nhiều điểm cháy thực bì gần rừng liên quan đốt vàng mã dịp Vu Lan": https://news.laodong.vn/xa-hoi/nhieu-diem-chay-thuc-bi-gan-rung-lien-quan-dot-vang-ma-dip-vu-lan-1757809.ldo · Thanh tra — "Bình Định: cháy rừng dữ dội xuất phát từ việc đốt vàng mã": https://thanhtra.com.vn/an-ninh-trat-tu-D718A18CA/binh-dinh-chay-rung-du-doi-xuat-phat-tu-viec-dot-vang-ma-ABF9A2EC.html |
| `mung1_or_ram`, `lunar_day`, `lunar_month` | Thắp hương, đốt vàng mã ngày mùng 1, rằm | Nhân Dân — cháy ngày rằm tại Huế: https://nhandan.vn/ocop/hue-ngay-ram-11-vu-chay-o-phuong-an-cuu-post984661.html |
| `clim_agro_nb2`, `agro_7d`, `nb2_agro_30d` (lịch đốt đồng học từ dữ liệu) | Đốt rơm rạ sau thu hoạch (ĐB sông Hồng ~tháng 6 và tháng 10; ĐBSCL theo vụ) lan sang rừng | Lasko et al. (2017), *Environ. Res. Lett.* 12:085006, doi:10.1088/1748-9326/aa751d — https://pmc.ncbi.nlm.nih.gov/articles/PMC6350917/ |
| `wild_7d`, `nb1_wild_30d`, lớp phủ `wc_shrub/wc_grass` | Đốt nương làm rẫy, đốt thực bì | Nông nghiệp & Môi trường — "Đốt nương làm rẫy là nguyên nhân chính gây cháy rừng": https://nongnghiepmoitruong.vn/dot-nuong-lam-ray-la-nguyen-nhan-chinh-gay-chay-rung-d340670.html · Nhân Dân — Hà Giang tăng cường quản lý đốt dọn thực bì: https://nhandan.vn/ocop/ha-giang-tang-cuong-quan-ly-dot-don-thuc-bi-phong-chong-chay-rung-post867205.html |
| `is_weekend`, `is_public_holiday`, `holiday_bridge` (gồm Giỗ Tổ 10/3 âm lịch, 2/9 và ngày liền kề từ 2021) | Nhiều người vào rừng, du lịch, cắm trại; ít người trực | Lịch nghỉ lễ theo Bộ luật Lao động 2019 |
| `solar_term` (24 tiết khí) | Mùa vụ truyền thống | Thuật toán thiên văn (Meeus) |
| `population_*`, `dist_road_km`, `dist_settlement_km`, `forest_crop_edge` | Khả năng tiếp cận và mép rừng giáp nương | Trang et al. (2022) như trên |

**Kiểm chứng định lượng (sẽ có sau khi huấn luyện):** `reports/v4/EVALUATION_V4.md` và các file `*_importance.csv` trong `models/v4/` cho biết mức đóng góp thực tế của từng nhóm đặc trưng văn hoá. Chỉ nên trình bày với hội đồng các yếu tố mà mô hình thực sự dùng.

---

## 4. Tài liệu khoa học về phương pháp

1. Van Wagner, C.E. (1987). *Development and structure of the Canadian Forest Fire Weather Index System.* Canadian Forestry Service, Forestry Technical Report 35. — công thức FWI (FFMC, DMC, DC, ISI, BUI, FWI), đã kiểm thử khớp bảng chuẩn.
2. Wang, X., Wotton, B.M., Cantin, A.S., et al. (2017). *cffdrs: an R package for the Canadian Forest Fire Danger Rating System.* Ecological Processes 6:5. — hiệu chỉnh độ dài ngày theo vĩ độ cho vùng nhiệt đới.
3. Schroeder, W., Oliva, P., Giglio, L., Csiszar, I. (2014). *The New VIIRS 375 m active fire detection data product.* Remote Sensing of Environment 143:85–96.
4. Muñoz-Sabater, J., et al. (2021). *ERA5-Land: a state-of-the-art global reanalysis dataset for land applications.* Earth System Science Data 13:4349–4383.
5. Zanaga, D., et al. (2022). *ESA WorldCover 10 m 2021 v200.* doi:10.5281/zenodo.7254221.
6. Hansen, M.C., et al. (2013). *High-resolution global maps of 21st-century forest cover change.* Science 342:850–853.
7. Trang, P.T., et al. (2022). *Forest fire and its key drivers in the tropical forests of northern Vietnam.* International Journal of Wildland Fire 31(3):213. https://www.publish.csiro.au/WF/WF21078
8. Lasko, K., Vadrevu, K.P., Tran, V.T., et al. (2017). *Satellites may underestimate rice residue and associated burning emissions in Vietnam.* Environmental Research Letters 12:085006.
9. Lorenz, E.N. (1969); Zhang, F., et al. (2019). *What is the predictability limit of midlatitude weather?* J. Atmos. Sci. 76:1077–1091. — cơ sở cho kết luận **không thể dự báo tất định mưa/nắng quá ~10–15 ngày**; dự báo xa chỉ là xác suất có điều kiện.
10. Ke, G., et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.* NeurIPS 30.
11. Hồ Ngọc Đức. *Thuật toán tính âm lịch.* https://www.informatik.uni-leipzig.de/~duc/amlich/
12. Zippenfenig, P. (2023). *Open-Meteo.com Weather API.* Zenodo. doi:10.5281/zenodo.7970649.

## 5. Tin tức minh chứng bối cảnh cảnh báo hiện nay (dùng trong phần mở đầu báo cáo)
- Nhân Dân — "Hơn 700 xã có nguy cơ cháy rừng ở cấp cực kỳ nguy hiểm trong ngày 2/6": https://nhandan.vn/ocop/video-hon-700-xa-co-nguy-co-chay-rung-o-cap-cuc-ky-nguy-hiem-trong-ngay-26-post966505.html. Cảnh báo theo **xã/tỉnh**, độ phân giải thô; v4 xếp hạng tới ô ~10 km và điểm ảnh ~1 km.
- Nông nghiệp & Môi trường — "Nguy cơ cháy rừng nhiều nơi lên mức cao nhất": https://nongnghiepmoitruong.vn/nguy-co-chay-rung-nhieu-noi-len-muc-cao-nhat-d804962.html
- Thanh tra — "Lạng Sơn: từ đầu năm 2025 đã xảy ra 51 vụ cháy rừng": https://thanhtra.com.vn/an-sinh-AFA9C5670/tu-dau-nam-2025-den-nay-lang-son-da-xay-ra-51-vu-chay-rung-d8caa5c4a.html

---

## 6. Về cảm biến khói miễn phí tại Việt Nam
Không có mạng cảm biến khói/cháy rừng công cộng, miễn phí, phủ rừng ở Việt Nam. Các nguồn mở hiện có (trạm chất lượng không khí PM2.5 qua WAQI / Open-Meteo Air Quality) đặt chủ yếu ở đô thị, chỉ phù hợp làm **đặc trưng phụ** (khói lan tới thành phố) chứ không phát hiện được điểm cháy trong rừng. Vì vậy v4 dùng **vệ tinh VIIRS** làm nguồn phát hiện chính.
