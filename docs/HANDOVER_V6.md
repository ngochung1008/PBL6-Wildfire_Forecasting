# Bàn giao sang phiên mới: VNFire v5.0 → v6 (ghi 22/12/2026)

Repo: `d:\Project\ngochung04\PBL6-Wildfire_Forecasting`, nhánh `checkpoint/pre-v6-long-prompt` (cập nhật 23/12, xem mục 0).
Windows + Git Bash: dùng `PYTHONIOENCODING=utf-8`, `python -X utf8`; lệnh `modal volume ls/get` cần `MSYS_NO_PATHCONV=1`.

## 0. Trạng thái mới nhất (đã kiểm chứng 23/12/2026, đọc mục này trước)
- **Mô hình: giữ `v5.0`.** Không phát hành v6, không rollback v4.2. Lý do và số liệu ở `reports/v6/RELEASE_V6.md`.
  - Mọi ứng viên v6 trượt luật vùng trên val 2024: ĐB sông Hồng tụt 13–20 điểm (n = 74 ô-ngày), ĐBSCL tụt 7–13 điểm (n = 643).
  - Test 2025–2026 đã mở một lần. Không dùng tập test này để chọn lại mô hình.
  - Tây Nguyên (test, v5.0): **41,0 %** recall ở mức cảnh báo chính (~52 ô/ngày); **43,5 %** ở top 5 % (140 ô/ngày).
- **Chi phí Modal `ngocthaodn0109`: $0,633 / $20** (tự dừng ở $18; $5,72 dự trữ còn nguyên). Sổ chi phí: `reports/v6/modal_cost_ledger.json`.
- **Crawler báo chí đã xong** 1.680/1.680 truy vấn; `gnews_raw.jsonl` có 9.553 dòng. Supervisor PID 8276 đã dừng lúc 00:25 23/12.
- **Danh mục `data/v4/interim/press_events_v6.parquet`** (chạy lại 23/12): 434 dòng, **392 vụ sau khử trùng**, gồm 206 vụ báo chí và 186 vụ vệ tinh GFA.
  - Vụ báo chí theo tập: train 68, val 37, test 87, archive 14.
  - Bộ lọc tiêu đề Google News đã siết thêm: loại bài phòng cháy/hành chính, cháy đô thị, tin thống kê, tin xét xử/giám định. Tên tỉnh đã có dấu cách.
  - Vụ `G50_50` (Đắk Lắk, 25/08/2026) chỉ định vị được cấp tỉnh (±40 km): không xét vệ tinh thấy/bỏ sót, và nằm ngoài 18 vụ test dùng để chấm.
  - 18 link catalog cũ lỗi HTTP và 1 link chung (`EV_2024_PHU_QUOC`) được gắn nhãn "link chưa kiểm" và ẩn URL.
- **Trang "Tra cứu vụ cháy" đang chạy** tại https://phamngochung02122005--vnfire.us-east.modal.run (deploy 23/12 00:40).
  - Dữ liệu trên volume `vnfire-v4`: `/data/v4/lookup/` (21 file, 494 MB; hindcast strict lead 1–3 của v4.2/v5.0 từ 01/03/2012 đến 10/12/2026, thời tiết, gazetteer) và `/data/v4/interim/press_events_v6.parquet`.
  - Code: `vnfire/eval/lookup_v6.py`, `services/api/routers/lookup_routes.py`, `apps/web/src/v4/pagesLookup.tsx`. Tính lại hindcast: `modal run modal_apps/train_v6.py::lookup` (~$0,12, profile `ngocthaodn0109`).
- **Không có trong Git (file nặng):** `data/v4/lookup/`, `reports/v6/exp/` (booster và dự đoán thí nghiệm, 122 MB), `data/v4/raw/press_news/gnews_raw.jsonl`, `data/v4/diag/`, `data/v4/raw/gadm/`.
  - Đồng đội lấy dữ liệu tra cứu từ volume (tải từng file): `MSYS_NO_PATHCONV=1 modal volume get vnfire-v4 /data/v4/lookup/<file> data/v4/lookup/`. Các file còn lại xin copy riêng.
- Commit checkpoint trên nhánh `checkpoint/pre-v6-long-prompt`, tag cục bộ `v5.0-lookup-live`. Chưa push.

## 1. Ràng buộc cứng
- **Huấn luyện**: Modal profile `ngocthaodn0109` (gọi từng lệnh bằng `MODAL_PROFILE=ngocthaodn0109`, KHÔNG đổi profile mặc định).
  - Credit lúc 15:29 22/12: **$25,72**. Được dùng tối đa **$20**; **$5,72 còn lại tuyệt đối không đụng** (người dùng cần cho việc khác).
  - Tự dừng khi chi phí cộng dồn (theo công thức `cost()` trong `modal_apps/train_v5.py`) chạm **$18** (chừa $2 vì Modal trừ tiền trễ).
  - Trước mỗi lần gửi: cộng chi phí tối đa (timeout × giá máy) của mọi việc định chạy; chỉ gửi nếu tổng vẫn dưới mức trên. In con số này cho người dùng.
  - Giá: `RATE_CORE_S = 0.0000131`, `RATE_GIB_S = 0.00000222` → 16 nhân/64 GB ≈ $1,27/giờ; 8 nhân/32 GB ≈ $0,63/giờ.
  - Không dùng `nonpreemptible` (đắt gấp 3). Có sẵn app `xldl-video-memory` (của chủ tài khoản, có GPU): không đụng.
- **Sản phẩm/deploy**: profile mặc định `phamngochung02122005`, còn khoảng $7. Volume `vnfire-v4` (loại V1: không có `cp -r`; `volume get` một thư mục sẽ ghi thành 1 file, phải tải từng file).
  - App `vnfire-web` (https://phamngochung02122005--vnfire.us-east.modal.run), `vnfire-v4-daily` (18:30 bản tin, 07:15 chấm, 03:00 ERA5). Bản tin tốn khoảng $0,1/lần.
  - Trên tài khoản này có app lạ `colorpop-dataset-studio` (tạo 09:49 22/12): đã báo người dùng, không đụng.
- Máy người dùng yếu (i5-4310U 2 nhân, 16 GB RAM, D: còn khoảng 17,5 GB): không train/thí nghiệm ở máy, chỉ xử lý nhẹ.
- Giao diện: phải trung thực, tự giải thích, vừa màn hình **1366×607** (chụp kiểm tra bằng skill browser-automation).

## 2. Quyết định kỹ thuật đã chốt
- **Chia dữ liệu**: train đến 2023; **val = 2024, chỉ dùng để CHỌN** mô hình/ngưỡng; **test = 2025-01-01 → 2026-12-10, chỉ BÁO CÁO**. Vụ cháy 2025 trở đi không được đưa vào train.
- **Không train riêng ở 0,05°**: thời tiết đầu vào là ERA5 0,25°, chia nhỏ ô không thêm thông tin thời tiết. Phải viết lại toàn bộ pipeline (code hiện viết cho 2.793 ô; 0,05° = 11.172 ô, cube khoảng 21 GB). Ước tính tốn $4–5, rủi ro cao. Lớp 0,05° hiện = P(ô 0,1°) × g(độ nhạy 1 km) (`vnfire/models/grid005.py`); top 5% diện tích bắt 43% (0,1°: 36%).
- **Nhãn báo chí không thay nhãn vệ tinh**: chỉ dùng làm bộ kiểm tra độc lập và nhãn bổ sung có trọng số (miền Bắc mùa xuân). Lý do: thí nghiệm E4 (mở rộng nhãn) làm PR-AUC test giảm từ 0,193 xuống 0,174.
- Stage `select` mặc định chỉ so PR-AUC: với v5 phải đặt `VNFIRE_SELECT_MODELS=rain_core`. `final --no-snap` để không chụp đè `v4_prev`.
- Phát hành chỉ khi không kém bản đang chạy trên các chỉ số chính (tiêu chí trong `docs/v4/HANDOFF_MODEL_V5.md` mục 4).

## 3. Trạng thái mô hình (v5.0 đang chạy trên sản phẩm từ 22/12 10:42)
- v5.0 = v4 + 10 đặc trưng cháy cấp vùng (`r_*`, `vnfire/regions.py`, `V5_FEATURES`) + trọng số mẫu dương theo vùng alpha 0,5. `rain_core` giữ của v4.2.
- Kết quả test (lead 1, `fire_nwp` đang phục vụ, `reports/v5/release/nwp_by_region.json`), v4.2 → v5.0:
  - Cả nước: recall 28,2% → 28,4%; precision 0,266 → 0,266; 52 cảnh báo/ngày.
  - Đông Bắc 10,7% → 18,7%; Bắc Trung Bộ 14,3% → 19,9%; **Tây Nguyên 45,0% → 40,9%**.
  - PR-AUC lead 1 có NWP 0,2069 → 0,2057 (trượt tiêu chí ≥ 0,207, chênh −0,6%).
  - Vụ báo chí test: **0/14 trong top 5%** (chưa cải thiện). Cháy mới bùng: recall 11,3% → 12,7%.
  - Tầm 10–90 ngày (`fire_core_l`) kém v4.2 2–4% PR-AUC (không hiển thị trên sản phẩm).
- Chi tiết: `reports/v5/RELEASE_V5.md`, `reports/v5/EXPERIMENTS.md` (6 thí nghiệm E0–E5 + 2 stacking), `reports/v5/DIAGNOSIS.md`.
- Người dùng tự thử hindcast 5 vụ: **trượt cả 5**. Cơ chế che dữ liệu đã đúng (`strict=True`, cắt mọi dữ liệu sau as-of); lỗi là do mô hình chưa đủ giỏi.

## 4. Vị trí mô hình/dữ liệu
- Máy: `models/v4` = v5.0 (bằng `models/v5`); `models/v4_2` = v4.2 đầy đủ; `models/v4_2_old` = bản chụp v4.2 cũ (thiếu `grid005.json`). `reports/v4` = báo cáo v5.0; `reports/v4_2` = báo cáo v4.2; `reports/v4_2_old`.
- Volume deploy `vnfire-v4`: `/models/v4` = v5.0, `/models/v4_2` = v4.2 (đã đối chiếu từng file).
  - Quay lại v4.2: `modal volume put --force vnfire-v4 models/v4_2/ /models/v4/`, rồi deploy lại `daily_v4.py` và `web_app.py`. Ở máy: đổi lại thư mục.
- Volume huấn luyện `vnfire-v5` (ngocthaodn0109): `models/v4` = v5.0, `models/v4_prev` = v4.2.
- Gói dữ liệu 0,1° gửi bạn (đã xong, đã kiểm tra zip): `export/vnfire_grid010_cube.zip` (2,58 GB), `export/vnfire_grid010_core.zip` (51 MB, mô hình v5.0).
- Dữ liệu nhãn: VIIRS `data/v4/interim/firms_points.parquet` liên tục 2012 → S-NPP 2026-11-02, NOAA-20 2026-11-20. MODIS `modis_points.parquet` 2000-11 → 2026-11-19. Sau đó dùng NRT (job hằng ngày). Sáng 22/12, S-NPP NRT trả 0 điểm (tự lùi sang NOAA-20/21).
- Danh mục vụ cháy: `data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.parquet`, 229 vụ (khoảng 180 GFA vệ tinh, khoảng 49 báo chí).

## 5. File đã tạo/sửa trong phiên 22/12 (chưa commit)
- `scripts/v5_diagnosis.py`: `importance()` đọc `MODELS_V4` (trước đây cứng `models/v4`); nhóm mới "đặc trưng cấp vùng (v5)" cho `r_*`. Đã tính lại `importance` trong `reports/v5/release/diagnosis.json` (đã chép sang `reports/v4`).
- `services/api/routers/v4_routes.py`: `/api/v4/status` thêm `model_release`, `model_trained_at_vn` (từ `models/v4/meta.json`); `/api/v4/limits` đọc `REPORTS_V4/diagnosis.json` trước, thêm `release`, `by_region_compare` (từ `nwp_by_region.json`), `by_region_compare_lead`.
- `apps/web/src/components/Sidebar.tsx` (`versionLabel`, prop `release`), `App.tsx`, `lib/apiV4.ts` (kiểu mới), `v4/pagesEval.tsx` (`LimitsPage`: bảng v4.2 → v5.0 theo vùng, khung "v5.0 đã sửa / đổi lại / chưa sửa được"), `v4/guide.tsx` (v5.0; 1,8% diện tích bắt khoảng 1/4).
- `scripts/export_grid010_package.py`: thêm `--only core|cube`, `--release`.
- `scripts/crawl_press_fires.py` (MỚI): quét Google News RSS, xem mục 6.
- Tài liệu: `docs/v4/HANDOFF_MODEL_V5.md` (mục 1, 5), `docs/v4/NEXT_STEPS_V5.md` (bước 1–5 xong).
- Đã build web, deploy cả 2 app, phát bản tin v5 (as-of 2026-12-21, phát 10:42), kiểm tra trang công khai trả `model_release = v5.0`.
  - Lưu ý: container web không tự đọc lại volume. Sau khi phát bản tin thủ công phải `modal container stop -y <id>` (`modal container list --json`).

## 6. Tác vụ nền: quét báo chí (ĐÃ XONG 23/12, xem mục 0)
- Lệnh: `PYTHONIOENCODING=utf-8 python -X utf8 scripts/crawl_press_fires.py --phase AB` (chạy từ gốc repo).
- 1.680 truy vấn = A: toàn quốc × từng tháng 2012–2026 × 4 cách viết; B: từng tỉnh (63 cũ + tên mới) × từng năm. Giãn 2–4 giây/truy vấn.
- Lúc ghi: **107/1.680 truy vấn xong, 217 bài** (đang ở các tháng 2014). Còn khoảng 1,5–2 giờ.
- Output: `data/v4/raw/press_news/gnews_raw.jsonl` (title, link, pub_date, source, query, window), `data/v4/raw/press_news/done.txt` (truy vấn đã chạy).
  - **Chạy lại cùng lệnh sẽ tự bỏ qua truy vấn đã xong** (nếu tiến trình bị tắt khi tắt máy).
  - Log tạm: thư mục scratchpad của phiên cũ (có thể mất), không cần.
- Đã thử các nguồn khác: GDELT không phản hồi; ReliefWeb đòi đăng ký `appname`; GWIS không truy cập được; NASA FIRMS dùng được (đã có dữ liệu).

## 7. Bước tiếp theo (kế hoạch v6 đã trình, người dùng đồng ý hướng và ngân sách $20)
1. Chờ quét xong. Viết `scripts/press_events_extract.py`: lọc bài đúng là vụ cháy rừng; rút ngày cháy, xã/huyện/tỉnh; geocode → ô 0,1°; khử trùng với catalog cũ; ghi catalog mới (giữ `source_url`).
2. Đối chiếu ở máy: mỗi vụ có điểm VIIRS/MODIS trong 10 km ±1 ngày không → đo phần nhãn đang thiếu.
3. Nhãn v6 = VIIRS + vụ báo chí ≤ 2024 (trọng số cao, ưu tiên miền Bắc tháng 1–4). Đặc trưng mới: lịch âm (Tết, Thanh minh, rằm tháng 7), mùa đốt nương.
4. Khoảng 10 thí nghiệm trên Modal (≤ $3), chọn bằng val 2024. Train phát hành v6 (≤ $2) chỉ khi tốt hơn v5.0.
5. Web: trang mới **"Tra cứu vụ cháy"** (nhập địa phương/ngày → tin báo + link, điểm vệ tinh quanh đó, dự báo của mô hình trước 1–3 ngày và hạng cả nước/trong tỉnh, cấp Nesterov; ghi rõ khi vệ tinh không thấy). Lý do: hội đồng có thể tra một vụ cháy mà web không có.
6. Có thể thêm: nút chọn mô hình v4.2/v5.0 trên web (chỉ sửa code; bản tin chạy 2 mô hình, tốn thêm khoảng $0,03/ngày ở tài khoản deploy).

## 8. Đầu vào còn thiếu (đang chờ người dùng)
- **Danh sách 5 vụ cháy người dùng đã thử hindcast và trượt** (tên, hoặc ngày + địa điểm). Dùng làm bài kiểm tra chính cho v6.
- Quyết định commit: có đưa `models/v5` lên LFS không; không commit `export/`, `data/v4/diag/`.
