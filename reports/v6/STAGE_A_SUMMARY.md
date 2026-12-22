# Chặng A (v6): extract vụ cháy báo chí + đối chiếu vệ tinh. Tóm tắt (22/12/2026, $0 Modal)

Không gửi job Modal, không commit. Bảng chi tiết tự sinh: `reports/v6/stage_a_tables.md`, `reports/v6/stage_a_coverage.json`.

## 1. Crawler nền
- Lúc 16:25, crawler cũ **đã chết** (dừng ở 16:06:21 với 197/1.680 truy vấn, gần như chắc chắn do HTTP 429: sau 5 lần thử script ném `RuntimeError`).
  PID 15700 báo ở lượt trước là Jedi language server của IDE, không phải crawler.
- 17:0x: khởi động lại **Phase B** (`crawl_press_fires.py --phase B`, tự bỏ qua truy vấn đã xong): **PID 3736**.
- 17:19: thêm supervisor **PID 8276** (`<scratchpad>/crawl_supervisor.ps1`). Nó chỉ *chờ* PID 3736 tự kết thúc, không tắt gì.
  Nếu một lần chạy thoát do lỗi, nó nghỉ 10 phút rồi chạy lại cùng lệnh, tối đa 30 lần. Chạy xong B rồi mới tới A.
  Log ở `<scratchpad>/crawl_supervisor.log*` (thư mục scratchpad của phiên này, có thể bị dọn).
- Tiến độ lúc 17:19: 393/1.680 truy vấn (A 197/720, B khoảng 196/960, đang ở năm 2014), 659 bài thô.
- **Tỉ lệ bài liên quan rất thấp**: chỉ 31/659 tiêu đề có "cháy" + "rừng". Google News RSS gần như không lập chỉ mục 2012–2015.
  Sau lọc có 17 bài liên quan → 4 vụ (đều chỉ biết ngày đăng, nên `approx_date`).

## 2. Dữ liệu 50 vụ của người dùng
- `data/v4/raw/press_news/wildfires_vn_2000_2026.csv`: ghi nguyên văn, UTF-8 không BOM, LF.
  Kiểm tra bằng `csv.DictReader`: **50 dòng, 12 cột, không vỡ ngoặc, 0 URL trùng, dấu tiếng Việt đúng**.
  Độ chính xác ngày: 43 exact, 4 month, 3 approx.
- **Link: 50/50 trả HTTP 200.** Lấy được tiêu đề trang cho 34/50; độ khớp tiêu đề trung bình 0,98, thấp nhất 0,40 (G50_29: báo đã đổi tiêu đề).
  16 trang còn lại không đọc được tiêu đề trong 400 KB đầu (trang render bằng JS), nên `title_match` để trống.
- Template rỗng `manual_seed_events.csv` (19 cột):
  `seed_id, fire_date, date_precision, end_date, province, province_2025, district, commune, place_text, lat, lon, area_ha, cause_if_known, title, source_url, source_name, pub_date, found_via, note`.
  Dòng không có `source_url` bị bỏ. `found_via=gemini` → `needs_review`.
- Ghi chú phụ: link báo chí trong **catalog cũ** có 25/43 trả 200; còn lại 7 lỗi 404, 4 lỗi 403, 2 lỗi 429, 4 lỗi mạng.
  Nhiều slug trông như tự chế (ví dụ `nhandan.vn/chay-rung-u-minh-ha-2002`). Nên coi các dòng này là chưa kiểm chứng.

## 3. `scripts/press_events_extract.py` (chạy ở máy, khoảng 25 giây)
- Chỉ đọc `gnews_raw.jsonl` / `done.txt` (bỏ qua dòng cuối đang ghi dở).
- Ghi `data/v4/interim/press_events_v6.parquet` và `.csv` (CSV có BOM để mở bằng Excel), cùng `url_check_cache.json`.
- **Geocode**: GADM 4.1 cấp 2/3 (ranh giới cũ, tải từ geodata.ucdavis.edu, 2,4 MB, không lỗi). Thứ tự thử:
  xã trong huyện gợi ý → xã trong tỉnh → huyện → tỉnh. Dùng điểm đại diện của polygon; `geo_err_km` = bán kính tương đương diện tích.
- Các fallback đã áp dụng (đều có cờ trong cột `flags`):
  - `province_from_note`: "(tỉnh Phú Yên cũ)" → tỉnh cũ Phú Yên. Vì vậy Sông Hinh và Ô Loan được gán vùng **Nam Trung Bộ**.
  - `district_from_note`: lấy tên huyện cũ ghi trong ghi chú (TX. Nghi Sơn → Tĩnh Gia, Hải Bình).
  - `alias_new_commune`: học từ chính seed, ví dụ "(xã Khánh Sơn cũ), xã Thiên Nhẫn" ⇒ Thiên Nhẫn ≈ Khánh Sơn (dùng cho cả G50_45 và G50_46).
  - `new_commune_approx`: xã mới chứa trọn tên một xã cũ duy nhất trong tỉnh ("Nam Cửa Việt" → Cửa Việt); sai số ×2.
  - Điểm khởi phát được ưu tiên ("Khởi phát xã Sơn Bình", "xã Công Thành").
  - **Không đoán**: Ô Loan (G50_50) chỉ geocode tới tỉnh.
- Cờ bắt buộc: `non_forest` (2015-03-02, 2025-02-10); `multi_site` (đúng 9 dòng người dùng nêu, cộng các dòng có ";" trong tỉnh/huyện);
  `approx_date`, `month_only`, `province_only_geo`.
- **Khử trùng** (ưu tiên giữ: seed > catalog > gnews):
  - Seed–seed: không gộp.
  - GFA–GFA: không gộp.
  - Hai vụ cùng có tọa độ tốt: gộp khi cách ≤ 15 km, hoặc cùng tỉnh ±3 ngày và trùng tên xã/huyện.
  - Còn lại: cùng tỉnh ±7 ngày, hoặc cách ≤ 30 km.
  - Kết quả: 18 dòng bị gộp, tức 17 dòng catalog trùng 50 vụ seed và 1 cặp trong catalog (Diễn An/Diễn Lợi).
    Bát Xát 20/02/2024 vẫn tách riêng khỏi Sa Pa.
- **Split** theo ngày cháy: `archive_2000_2011` / `train_le2023` / `val_2024` / `test_2025plus`.
  `train_label_candidate` chỉ bật khi đủ cả các điều kiện sau:
  - vụ báo chí, split train ≤ 2023, không trùng với vụ khác;
  - ngày chính xác tới ngày;
  - geocode tới xã, tọa độ catalog, hoặc huyện có bán kính ≤ 12 km;
  - nằm trong lưới 2.793 ô;
  - không có cờ `non_forest` / `multi_site`.

  Vụ 2024 không bao giờ là ứng viên train. Mọi seed vẫn phải được duyệt (`review_status`) trước khi dùng.
- **Đối chiếu vệ tinh**: đếm điểm VIIRS (2012→) và MODIS (2000-11→) trong 10 km ±1 ngày (`*_n_10km_pm1d`).
  Có thêm cửa sổ rộng ±3 ngày, hoặc cả tháng nếu chỉ biết tháng (`*_wide_n`, chỉ để tham khảo).
  Không đối chiếu với vụ chỉ geocode tới tỉnh.

## 4. Độ phủ (vụ báo chí sau khử trùng; 186 vụ GFA vệ tinh tính riêng)
| split | vụ báo chí | vệ tinh thấy (10 km ±1 ngày) | vệ tinh bỏ sót | không đối chiếu được | ứng viên nhãn train |
|---|---|---|---|---|---|
| archive_2000_2011 | 14 | 7 (chỉ MODIS) | 4 | 3 | – |
| train_le2023 | 28 | 17 | 9 | 2 | **16** |
| val_2024 | 16 | 12 | 4 | 0 | – (chỉ để chọn) |
| test_2025plus | 21 | 10 | 10 | 1 | – (chỉ báo cáo) |

- Ở train và val, vệ tinh thấy 69% vụ báo chí (29/42). Nghĩa là khoảng **1/3 vụ báo chí không có điểm cháy vệ tinh nào**.
  Đa số là vụ nhỏ (dưới 20 ha), cháy mùa hè ở Bắc Trung Bộ, hoặc cháy thực bì dưới tán.
- 16 ứng viên train chia theo vùng: Bắc Trung Bộ 6, Nam Trung Bộ 4, Tây Nguyên 3, Đông Bắc 1, ĐBSCL 1, ĐB sông Hồng 1.
  **Tây Bắc 0, Đông Nam Bộ 0.**
- Theo tháng (mọi split): T1 1, T2 9, T3 19, T4 20, T5 7, T6 15, T7 7, T8 3, T10 2; **T9, T11, T12 = 0**.
- Quy ước vùng: `vnfire/regions.py` xếp **Lào Cai, Yên Bái vào Đông Bắc**, trong khi ghi chú seed viết "Tây Bắc". Script theo quy ước của code để khớp v5.

## 5. Ghi nhận hindcast có sẵn (test, KHÔNG dùng để chọn gì)
- G50_46 Thiên Nhẫn (cháy 21/06/2026): ô của vụ đứng hạng 223/2.793 (top 8,0%) cho ngày 22/06, và 235 (top 8,4%) cho ngày 23/06.
  Ô tốt nhất trong vùng 3×3 đứng top 5,5–6,2%. Mô hình **không cảnh báo**, nhưng vụ nằm trong vùng top 10%.
- G50_47 Nghi Sơn (cháy 24/06/2026): không khớp ngày. File hindcast chỉ có ngày 22–23/06, và ô của vụ không có trong file (ô ven biển).
  Ô tốt nhất trong 3×3 chỉ ở top 36–38%.
- WEB_2025_DA_LAT_PRENN (15/03/2025): ô đứng top 14,3%; ô tốt nhất trong 3×3 đứng top 8,8%.

## 6. Khoảng trống còn lại
1. **Mùa khô tháng 11–1** (Nam Bộ, U Minh, Tây Nguyên, Đông Nam Bộ) gần như trống. Đây là ưu tiên cho `manual_seed_events.csv`.
2. Không có ứng viên train nào ở Tây Bắc và Đông Nam Bộ. Đông Bắc và ĐB sông Hồng mỗi vùng chỉ có 1.
3. Trong train có 2016–2017 (1 ứng viên) và 2022 (0).
4. Google News RSS cho kết quả rất ít trước 2016. Nếu Phase B các năm 2016–2023 cũng ít như vậy, seed thủ công và các nguồn khác sẽ quan trọng hơn crawler.

## 7. Phương án pha riêng cho 2000–2011 (chưa chạy; không đụng crawler)
- Giai đoạn này chỉ dùng cho **tra cứu và đo độ phủ, không làm nhãn train**, vì cube thời tiết của mô hình bắt đầu từ 2012.
- **Cụm MODIS** (`scripts/modis_archive_clusters.py`, ở máy, $0): lọc điểm MODIS 2000-11 → 2011 trong ô rừng.
  Gom cụm theo khoảng cách ≤ 3 km và ngày ±1, giữ cụm ≥ 5 điểm hoặc ≥ 2 ngày.
  Ra danh sách vụ ứng viên có ngày đỉnh, ô, vùng (`origin=modis_cluster`), rồi ghép với 77 vụ GFA và 14 vụ báo chí ≤ 2011.
- **Nguồn báo công khai**: dùng Wayback CDX API (`web.archive.org/cdx`, công khai, không cần khóa) để liệt kê URL 2000–2011
  có slug `chay-rung` trên VnExpress, Tuổi Trẻ, SGGP, Báo Chính phủ (slug chứa tiêu đề, kèm mốc thời gian).
  Ghi vào file riêng `data/v4/raw/press_news/archive_cdx.jsonl`, giãn 3–5 giây/truy vấn.
  Chỉ chạy **sau khi** crawler hiện tại xong, để không cùng bị chặn 429.
- Cộng thêm các vụ người dùng tự tìm và điền vào `manual_seed_events.csv`.

## 8. Chạy lại extract (sau khi crawler xong, hoặc khi đã bổ sung seed)
```
PYTHONIOENCODING=utf-8 python -X utf8 scripts/press_events_extract.py
```
Mặc định chỉ kiểm tra link mới (có cache). Thêm `--no-urls` để chạy không cần mạng, `--recheck-urls` để kiểm tra lại toàn bộ.
