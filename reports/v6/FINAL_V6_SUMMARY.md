# VNFire v6: tổng kết bàn giao (22/12/2026)

## 1. Crawler báo chí và danh mục vụ cháy

- Crawler Google News (PID 3736) đã chạy xong phase B (960/960 truy vấn) và tự thoát lúc 18:13. `done.txt` = 1.157/1.680 truy vấn, `gnews_raw.jsonl` = 7.969 bài. Không bị tắt, không bị ghi đè.
- Supervisor (PID 8276) vẫn chạy. Script dùng `Start-Process -PassThru` nên trong PowerShell 5.1 `ExitCode` trả về rỗng; supervisor vì thế không nhận ra phase B đã xong. Nó chạy lại phase B mỗi 10 phút, mỗi lần thoát ngay với "còn 0" và không ghi thêm gì. Sau 30 lần (khoảng 23:20) nó sẽ sang phase A (197/720 truy vấn). Tôi không can thiệp.
- Đã nạp 23 vụ gap-fill vào `manual_seed_events.csv` (19 cột, UTF-8 không BOM, LF, không trùng URL).
  - Tỉnh mới: gap_05 và gap_19 Bắc Ninh, gap_11 TP. Hồ Chí Minh, gap_14 Quảng Ngãi, gap_16 An Giang, gap_22 Hải Phòng.
  - gap_23: huyện Phú Vang theo ghi chú. Đã thêm luật "huyện X cũ" nên không còn bị gán nhầm sang A Lưới.
  - gap_08, gap_12, gap_15 được đánh dấu `multi_site`.
  - gap_17: đã kiểm tra trong thân bài, có Điện Biên và Nà Nhạn.
- Danh mục sau gap-fill: 353 dòng, 328 vụ sau khử trùng. Theo tập:

  | tập | số vụ | vệ tinh thấy | vệ tinh bỏ sót | ghi chú |
  |---|---|---|---|---|
  | train | 76 | 30 | 25 | 28 vụ ứng viên |
  | val | 21 | 16 | 5 | |
  | test | 25 | 13 | 11 | |

  Nguồn: manual 73, gnews 38, catalog cũ 25. Chi tiết: `stage_a_coverage_gapfill.json`, `stage_a_tables_gapfill.md`.

## 2. Chi phí Modal (profile ngocthaodn0109, ngưỡng tự dừng $18 trên hạn mức $20)

Đã tiêu **$0,633**, theo sổ `reports/v6/modal_cost_ledger.json`. Credit còn khoảng $25,09; phần $5,72 dự trữ không bị đụng.

| hạng mục | chi phí | ghi chú |
|---|---|---|
| Smoke test | $0,010 | |
| 8 thí nghiệm + X6 + seed7 | $0,244 | |
| Lookup lần 1 | $0,24 | treo do deadlock libgomp sau fork; đã tự dừng và sửa |
| Lookup smoke | $0,02 | |
| Lookup đầy đủ | $0,119 | 339 giây |

Không chạy job phát hành $1,90. Không dùng `nonpreemptible`.

## 3. Kết quả v4.2 → v5.0 → v6 (lead 1)

| | R̄ val | R̄ test | top5 test | cháy mới top5 test | Tây Nguyên top5 test | 0,05° top5 test (Tây Nguyên) | báo chí test: trung vị ô / 3×3 |
|---|---|---|---|---|---|---|---|
| v4.2 | 31,24 | 31,38 | 37,7 | 26,8 | 46,9 | 44,65 (54,9) | 35,7 / 15,65 |
| v5.0 | 30,92 | 31,26 | 37,6 | 26,6 | 43,5 | 44,63 (51,1) | 30,1 / 10,1 |
| v6 tốt nhất (S2, không đạt val) | 31,60 | 31,93 | 38,5 | 26,8 | 45,3 | 45,50 (52,9) | 33,9 / 13,25 |

Mốc ngẫu nhiên cho vụ báo chí: ô chính xác 50; ô tốt nhất 3×3 7,4 (37 % khả năng vào top 5 %).

**Kết luận: giữ v5.0; không phát hành v6; không rollback về v4.2.** Chi tiết ở `RELEASE_V6.md`.
- Mọi ứng viên v6 trượt luật "không vùng nào tụt quá 2 điểm" (ĐB sông Hồng tụt 13–20 điểm, ĐBSCL tụt 7–13 điểm). Phần lớn cũng trượt luật "cháy mới +1 điểm".
- v5.0 hoà v4.2 ở cấp toàn quốc, nhưng tốt hơn hẳn ở miền Bắc và ĐBSCL. Tây Nguyên test của v5.0 đạt 43,5 % (≥ 40,9).

## 4. Chặng D: trang "Tra cứu vụ cháy"

- **Precompute** (ở máy, chưa upload): `data/v4/lookup/`, tổng 494 MB.
  - `p_{v42,v50}_l{1,2,3}.npy`: 6 file × 30,2 MB, float16, 5.398 ngày × 2.793 ô, từ 01/03/2012 đến 10/12/2026.
  - `w_*.npy`: 11 file × 30,2 MB.
  - `clim_ff.npy` 4,1 MB, `gazetteer.parquet` 0,4 MB (11.936 địa danh), `meta.json` 0,4 MB.
  - Chỉ có v4.2 và v5.0 vì không có v6.
  - Trước 2012, trang báo "Không có hindcast trước năm 2012 (dữ liệu bắt đầu 01/03/2012)".
  - Precompute dùng mô hình lõi (`fire_core`) theo hindcast strict, đã kiểm thử trùng với `hindcast(strict=True)` (`tests/unit/test_lookup_v6.py`).
  - Kiểm tra lại 3 ngày bằng cách tính lại ở máy: khớp 0,0, trừ lead 3 ngày 12/04/2025 có 13/2.793 ô lệch ≤ 0,005. Nguyên nhân là cube tháng 4/2025 trên volume huấn luyện và ở máy chênh nhau rất nhẹ.
- **Backend** `services/api/routers/lookup_routes.py`, 4 endpoint `/api/v4/lookup/{meta,events,places,query}`:
  - Hạng cả nước và hạng trong tỉnh (tỉnh mới năm 2025).
  - Tầng: cảnh báo (ngưỡng theo ô), top 5 % (140 ô), top 10 % (279 ô).
  - Ô tốt nhất 3×3, lớp 0,05° (ghi rõ là tham khảo, không strict), mốc ngẫu nhiên.
  - FWI/Nesterov/khô hạn tại ngày as-of, lý do ngắn, điểm VIIRS/MODIS trong 10 km ± 1 ngày, các vụ lân cận.
  - Link catalog cũ chưa kiểm chứng bị ẩn và có nhãn. Khi không có tin: "Chưa có tin báo trong catalog nội bộ".
- **Frontend** `apps/web/src/v4/pagesLookup.tsx`: chế độ "Vụ trong danh mục" và "Nhập tự do"; theme sáng.
- **Kiểm thử:**
  - `npm run build` thành công (`tsc` + vite).
  - pytest `tests/unit`: 77 đạt, trong đó có `test_lookup_routes.py` (4) và `test_v6_leakage.py` (7).
  - Ảnh chụp 1366×607, 0 lỗi console, trang không cuộn (cột giữa tự cuộn tới thẻ thời tiết): `reports/v6/lookup_1366x607_catalog.png`, `reports/v6/lookup_1366x607_free.png`.
- `modal_apps/web_app.py` đã bỏ `reports/v6/exp/**` (122 MB booster/npz) khỏi image.

## 5. Lệnh deploy chờ duyệt (CHƯA chạy)

Dùng profile mặc định `phamngochung02122005`, Git Bash với `MSYS_NO_PATHCONV=1`. Đã đọc thử volume `vnfire-v4`: chưa có `data/v4/lookup` và `press_events_v6.parquet`, nên hai lệnh `put` chỉ thêm file mới, không đè file cũ.

```bash
modal volume put vnfire-v4 data/v4/lookup /data/v4/lookup                                               # 494 MB
modal volume put vnfire-v4 data/v4/interim/press_events_v6.parquet /data/v4/interim/press_events_v6.parquet
modal deploy modal_apps/web_app.py                                                                    # dist mới + router tra cứu
```

Chưa `git commit` hay `git push`. `models/v4_2` và `models/v5` giữ nguyên.

## 6. Cập nhật 23/12 (sau khi được duyệt)

- Crawler: phase A xong lúc 23:59 22/12. `done.txt` 1.680/1.680 truy vấn, `gnews_raw.jsonl` 9.553 dòng. Supervisor 8276 lặp rỗng nên đã dừng lúc 00:25 23/12; không còn tiến trình crawler nào. Chưa chạy lại `press_events_extract.py` trên 1.584 bài mới.
- Deploy (profile phamngochung02122005):
  - Upload `data/v4/lookup`: 21 file, 517,7 MB, kích thước khớp với bản ở máy. Lần `put` cả thư mục bị mất kết nối, nên tải lại từng file.
  - Upload `press_events_v6.parquet`.
  - `modal deploy modal_apps/web_app.py` mất 193 giây.
- URL công khai: https://phamngochung02122005--vnfire.us-east.modal.run.
  - `/api/v4/status` vẫn báo v5.0.
  - Tra cứu vụ gap_05 trả dữ liệu thật. Ngày 2011-06-01 trả "Không có hindcast trước năm 2012".
  - 0 link chưa kiểm chứng còn hiện URL.
  - Chỉ có một container, là bản mới.
- Danh mục chạy lại với 1.584 bài phase A và bộ lọc tiêu đề siết thêm: từ 353 dòng / 328 vụ lên 434 dòng / 392 vụ (206 vụ báo chí; test 87). Đã `put --force` file mới lên volume và dừng container cũ.
  - Bản live báo `n_press` = 206, vẫn phục vụ v5.0.
  - Các kết quả chấm báo chí trong `TEST_ONCE.md` vẫn dùng 18 vụ sạch cũ; các vụ test mới chưa được chấm.
