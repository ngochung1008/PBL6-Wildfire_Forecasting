# Việc còn lại để đưa v5.0 lên sản phẩm (ghi lúc 00:40 ngày 22/12/2026)

Đã xong: chẩn đoán (Bước 0) → 6 thí nghiệm + 2 mô hình trộn → chọn E5 → huấn luyện bản v5.0 → kiểm tra chấp nhận.
Kết quả và quyết định: `reports/v5/RELEASE_V5.md`, `reports/v5/EXPERIMENTS.md`, `reports/v5/DIAGNOSIS.md`.

> **Cập nhật 22/12/2026 sáng: đã làm xong bước 1–5**, trừ commit (bước 6). Xem `docs/v4/HANDOFF_MODEL_V5.md` mục 1.
> - Bước 2: `models/v4_2`, `reports/v4_2` đã có sẵn từ trước (bản chụp cũ, thiếu file) nên được đổi tên thành `*_v4_2_old`, rồi mới chuyển `models/v4` → `models/v4_2`.
> - Bước 4: volume `vnfire-v4` là V1, **không có `modal volume cp -r`**. Đã sao lưu bằng `modal volume put vnfire-v4 models/v4_2/ /models/v4_2/` (đã đối chiếu từng file với bản trên volume). Trong Git Bash cần `MSYS_NO_PATHCONV=1` cho `modal volume ls/get`.
> - Bước 5: `export/vnfire_grid010_cube.zip` (2,58 GB) và `export/vnfire_grid010_core.zip` (51 MB, mô hình v5.0). Script có thêm `--only core|cube`.

**Trạng thái (lúc 00:40, đã cũ):**
- Sản phẩm (tài khoản deploy `phamngochung02122005`) vẫn chạy v4.2, chưa động vào.
- Mô hình mới nằm ở `models/v5/`, báo cáo ở `reports/v5/release/`.
- Trên Modal `ngocthaodn0109`, volume `vnfire-v5`: `models/v4` = v5.0, `models/v4_prev` = v4.2. Không còn app nào đang chạy.

Chạy trong **Git Bash** ở thư mục gốc repo. Mỗi bước đều chạy lại được.

## 1. Hiệu chỉnh lại lớp ô 0,05° cho v5 (máy, ~30 phút, không tốn credit)
`models/v5/grid005.json` hiện vẫn là bản hiệu chỉnh trên v4.2. Đêm qua đã dừng giữa chừng.
```bash
VNFIRE_MODELS=models/v5 VNFIRE_REPORTS=reports/v5/release PYTHONPATH=. PYTHONIOENCODING=utf-8 python -X utf8 -m vnfire.models.grid005
VNFIRE_MODELS=models/v5 VNFIRE_REPORTS=reports/v5/release PYTHONPATH=. PYTHONIOENCODING=utf-8 python -X utf8 scripts/f1_explain.py
```

## 2. Đổi mô hình ở máy (v4.2 được giữ làm bản sao lưu)
```bash
mv models/v4 models/v4_2 && cp -r models/v5 models/v4
cp -r reports/v4 reports/v4_2 && cp -r reports/v5/release/. reports/v4/
```
Kiểm tra: `npm --prefix apps/web run build` rồi `python -m uvicorn services.api.main:app --port 8000`, mở http://127.0.0.1:8000.
Thanh bên phải hiện "v5.0"; trang "Giới hạn của mô hình" và "Kiểm chứng số liệu" phải ra số mới.
Quay lại v4.2: `rm -r models/v4 && mv models/v4_2 models/v4` (tương tự cho reports).

## 3. Sửa giao diện cho v5 (code, chưa làm)
- `apps/web/src/components/Sidebar.tsx:34`: nhãn cứng `'v4.2'`. Nên lấy `release` từ `/api/v4/status` (meta.json).
- `services/api/routers/v4_routes.py`, hàm `limits()`:
  - Đọc `REPORTS_V4 / "diagnosis.json"` trước (bản v5 nằm ở `reports/v5/release/diagnosis.json`, đã chép sang `reports/v4` ở bước 2), không có thì mới đọc `reports/v5/diagnosis.json`.
  - Thêm `nwp_by_region.json` để trả về bảng so sánh v4.2 → v5.
- `apps/web/src/v4/pagesEval.tsx`, `LimitsPage`:
  - Ô "Đang làm (v5)" đổi thành "v5.0 đã sửa được gì": Đông Bắc 10,7% → 18,7%, Bắc Trung Bộ 14,3% → 19,9%, Tây Nguyên 45% → 41%, precision giữ nguyên. Vụ báo chí vẫn 0/14 trong top 5%.
  - Câu "Ngưỡng chung cả nước dồn cảnh báo…" sửa thành "trước v5".
- `apps/web/src/v4/guide.tsx` dòng 176/185/191: "v4.2" → "v5.0". Kiểm tra lại các con số 1,5% / 22% / 37% / 81% (giờ là ~1,8% / 25% / 37% / 81%; bảng trên bản đồ tự đọc từ báo cáo).
- Chụp màn hình kiểm tra ở cỡ 1366×607.

## 4. Đưa lên tài khoản deploy `phamngochung02122005` (profile mặc định, KHÔNG đặt MODAL_PROFILE)
Credit còn khoảng $8. Các bước dưới đây tốn dưới $0,5.
```bash
modal profile current                                   # phải là phamngochung02122005
modal volume put vnfire-v4 models/v4_2/ /models/v4_2/   # sao lưu v4.2 (volume V1 không có cp -r)
modal volume put --force vnfire-v4 models/v4/ /models/v4/
PYTHONIOENCODING=utf-8 modal deploy modal_apps/daily_v4.py      # job hằng ngày (đóng gói code vnfire mới có đặc trưng v5)
PYTHONIOENCODING=utf-8 modal run modal_apps/daily_v4.py::run_now  # phát bản tin ngay bằng v5 (tùy chọn)
npm --prefix apps/web run build && PYTHONIOENCODING=utf-8 modal deploy modal_apps/web_app.py
```
Quay lại v4.2 nếu có sự cố: `modal volume put --force vnfire-v4 models/v4_2/ /models/v4/`, rồi deploy lại 2 app.

## 5. Đóng gói dữ liệu 0,1° cho bạn (máy, ~15 phút, cần ~6 GB trống ở D:)
Chạy sau bước 2 để gói có mô hình v5.0 và báo cáo mới.
```bash
PYTHONPATH=. PYTHONIOENCODING=utf-8 python -X utf8 scripts/export_grid010_package.py
```
Ra 2 file ở `export/`: `vnfire_grid010_core.zip` (code, lưới, tĩnh, điểm nhiệt, mô hình, báo cáo) và `vnfire_grid010_cube.zip` (cube 5,2 GB, nén nhẹ).
Nếu muốn gửi kèm v4.2 để so sánh: thêm `"models/v4_2"` vào danh sách `CORE` trong script.

## 6. Tài liệu và commit
- Cập nhật mục 1 và 5 của `docs/v4/HANDOFF_MODEL_V5.md` (trạng thái v5.0, các con số mới).
- Chưa commit gì. Nhánh `report-candidate`.
  - Code mới: `vnfire/regions.py`, `vnfire/models/experiments_v5.py`, `modal_apps/train_v5.py`, `scripts/v5_*.py`, `scripts/export_grid010_package.py`.
  - Code sửa: train/forecaster/release/evaluate/events/hindcast/daily, web, API.
  - Không commit `export/`, `data/v4/diag/` (đã có trong .gitignore). `models/v5`, `reports/v5/exp/*.txt` khá nặng, cân nhắc LFS hoặc bỏ qua.

## Ghi chú kỹ thuật đêm qua
- Modal thu hồi máy (preemption) 2 lần khi huấn luyện, tự chạy lại, mất thêm ~15 phút. Tùy chọn `nonpreemptible` đắt gấp 3, nên không dùng.
- Stage `select` mặc định chỉ so PR-AUC. Với v5 phải đặt `VNFIRE_SELECT_MODELS=rain_core`, nếu không nó trả mô hình cháy về v4.2.
- `final --no-snap` để không chụp đè `v4_prev` khi `models/v4` trên volume đang dở dang.
- `data/v4/interim/nwp/error_pools_2024.parquet` đã dựng lại ở máy (cần cho `scripts/v5_nwp_by_region.py`).
