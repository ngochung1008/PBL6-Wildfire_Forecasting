# Mức sẵn sàng thương mại của v4 — đánh giá trung thực (21/12/2026, giờ VN)

**Kết luận:**
- Về **kỹ thuật**, hệ thống đạt mức **thử nghiệm có kiểm soát (pilot)** với khách hàng đầu tiên.
- **Chưa** nên bán như sản phẩm thương mại hoàn chỉnh cho tới khi xong 4 việc ở mục 3. Cả 4 việc đều nằm ngoài phạm vi code: hợp đồng dữ liệu, thời gian kiểm chứng và thẩm định nghiệp vụ.

## 1. Mô hình có dùng được không?
**Dùng được để xếp hạng ưu tiên tuần tra. Không dùng được như còi báo cháy chắc chắn.**

| Điểm | Số liệu (test 2025 → 12/2026) |
|---|---|
| Hơn ngẫu nhiên | PR-AUC 0,170 ở tầm 1 ngày, gấp khoảng 9,7 lần ngẫu nhiên (0,0176) |
| Hơn phương pháp đang dùng (Nesterov) | PR-AUC gấp 3,5–5 lần ở mọi tầm 1–90 ngày trên 1,81 triệu ô-ngày/tầm |
| Hơn dự báo theo khí hậu | Brier skill dương ở mọi tầm (0,081 ở tầm 1 → 0,042 ở tầm 90) |
| Xác suất đáng tin | Trung bình dự báo khớp tỉ lệ thật (0,0174 so với 0,0177; ô 0,05°: 0,0050 so với 0,0051) |
| Giá trị tuần tra | Tuần tra 5% diện tích rủi ro nhất bắt được 36% số ô cháy (0,1°) hoặc 43% (0,05°) ở tầm 1 ngày |

**Hạn chế phải nói với khách hàng:**
- F1 chỉ khoảng 0,23: cứ 4 cảnh báo thì khoảng 3 không có cháy được vệ tinh ghi nhận.
- Kỹ năng tầm 21–90 ngày chỉ hơn khí hậu một chút. Đây là giới hạn vật lý, không phải lỗi mô hình.
- Trên 24 vụ cháy thật, Nesterov xếp hạng tốt hơn ở tầm 1–7 ngày.
- Nhãn là "điểm cháy vệ tinh thấy được", bỏ sót cháy nhỏ và cháy dưới tán.

## 2. Đã làm để đạt chuẩn vận hành (có trong code)
| Hạng mục | Trạng thái | Ở đâu |
|---|---|---|
| Chống rò rỉ dữ liệu, chia tập theo thời gian, hindcast cắt vật lý | Xong, có unit test | `features/samples.py`, `eval/hindcast.py` |
| Chạy tự động hằng ngày theo giờ VN, có retry | Xong (Modal cron 18:30/07:15/03:00) | `modal_apps/daily_v4.py` |
| Tự chấm điểm mỗi sáng, chấm song song Nesterov | Xong | `ops/daily.py::verify`, API `/verification` |
| Dự phòng khi mất nguồn: ERA5 trễ → Open-Meteo hiệu chỉnh lệch; S-NPP ngừng → NOAA-20/21; ngày mất vệ tinh → không hợp lệ | Xong | `ingest/` |
| Cảnh báo chủ động khi job hỏng, bản tin trễ, sắp hết định mức | Xong (cần đặt webhook/Telegram) | `ops/notify.py` |
| Đồng bộ về máy chủ khách hàng, kiểm tra định mức Modal trước khi tải | Xong (Task Scheduler) | `ops/sync_local.py` |
| Tái lập: ghim phiên bản thư viện; bộ hiệu chỉnh JSON không phụ thuộc scikit-learn | Xong (kết quả trùng khớp 100%) | `modal_apps/requirements-v4.lock.txt`, `models/v4/calibrators.json` |
| Chỉ phát hành mô hình mới nếu tốt hơn trên val | Xong | `models/release.py` |
| Xác thực API (JWT / X-API-Key); từ chối khởi động nếu JWT secret là mặc định | Xong (bật bằng `VNFIRE_API_AUTH=required`) | `services/api/core/security.py`, `main.py` |
| Ảnh tải lên để xác minh không lưu xuống đĩa | Xong | `routers/verify_routes.py` |
| Giấy phép dữ liệu: bỏ GADM khỏi phần hiển thị (OSM ODbL); hỗ trợ API key Open-Meteo trả phí; bản đồ nền cấu hình được; ghi nguồn OSM trên bản đồ | Xong | `ingest/admin_osm.py`, `config.open_meteo`, `apps/web/src/lib/basemap.ts` |
| Kiểm thử: 62 unit test; CI chạy test + build web | Xong | `tests/unit`, `.github/workflows/v4-ci.yml` |
| Tài liệu: Model Card, nguồn dữ liệu và trích dẫn, runbook, bản đồ mã nguồn | Xong | `docs/v4/` |

## 3. Còn thiếu trước khi bán (không giải quyết được bằng code)
1. **Hợp đồng dữ liệu thời tiết:** mua gói Open-Meteo thương mại rồi đặt `OPEN_METEO_API_KEY`. Bản miễn phí chỉ cho phi thương mại.
2. **Bản đồ nền:** tài khoản Esri Location Platform (có gói miễn phí) hoặc nhà cung cấp tile khác; đặt `VITE_BASEMAP_*` trong `apps/web/.env.production`.
3. **Kiểm chứng vận hành qua một mùa khô** (02–04/2027). Hiện mới có 7 ngày vận hành, trong mùa mưa (1–4 ô cháy/ngày), chưa đủ để cam kết chất lượng.
4. **Thẩm định với Kiểm lâm hoặc chủ rừng:** đối chiếu với sổ ghi chép cháy thực địa (nhãn hiện chỉ từ vệ tinh), thống nhất cách dùng (danh sách ưu tiên, không phải lệnh huy động) và điều khoản miễn trừ trách nhiệm.

Nên làm thêm khi có khách hàng:
- HTTPS, giới hạn tần suất gọi API qua reverse proxy (nginx/Cloudflare).
- Máy chủ API chạy 24/7 (hiện chạy trên máy cá nhân).
- Sao lưu Volume Modal; train lại hằng năm sau mùa cháy.

## 4. Biến môi trường khi triển khai thương mại
| Biến | Giá trị | Tác dụng |
|---|---|---|
| `VNFIRE_COMMERCIAL` | `1` | Bỏ tên tỉnh cũ lấy từ GADM (giấy phép phi thương mại) |
| `VNFIRE_API_AUTH` | `required` | Mọi `/api/v4/*` cần JWT hoặc `X-API-Key` |
| `JWT_SECRET_KEY` | chuỗi ngẫu nhiên ≥ 32 ký tự | Bắt buộc khi bật xác thực |
| `CORS_ORIGINS` | tên miền web | Không để `*` |
| `OPEN_METEO_API_KEY` | key gói thương mại | Gọi các host `customer-*.open-meteo.com` |
| `VNFIRE_ALERT_WEBHOOK` hoặc `VNFIRE_TELEGRAM_BOT_TOKEN` + `VNFIRE_TELEGRAM_CHAT_ID` | URL / token | Cảnh báo lỗi vận hành |
| `VITE_BASEMAP_TOPO_URL`, `VITE_BASEMAP_IMAGERY_URL`, `VITE_BASEMAP_ATTRIBUTION` | theo nhà cung cấp | Bản đồ nền có giấy phép |

Trên Modal, đặt các biến này bằng secret, ví dụ `modal secret create vnfire-alerts VNFIRE_ALERT_WEBHOOK=...`, rồi deploy với `VNFIRE_SECRETS=cds-api,vnfire-alerts`.
