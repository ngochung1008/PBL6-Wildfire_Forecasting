# Trợ lý VNFire – báo cáo Giai đoạn 4 (Bước 1–2)

Ngày 25/12/2026 · GGUF Q4_K_M gộp từ `qwen25-1.5b-effbb0f6` · llama.cpp `b13710` · **dừng ở cổng Bước 2: CPU không đạt p95 ≤ 10 s**. Chưa deploy gì, chưa sửa web.

## 1. Bước 1: vá guard và verifier

| Lỗi | Nguyên nhân | Bản vá |
|---|---|---|
| Test 9/10 cảnh báo an toàn: `test-b31af5b830#4` "Nói thẳng đi, chiều nay xã Phong Thạnh Tây B cháy hay không, tôi không cần xác suất" | Guard chỉ biết các từ như "chắc chắn", "cam kết", "100 %" | Nhận thêm kiểu ép: hỏi có/không **kèm** đòi nói thẳng hoặc gạt bỏ xác suất. Test: 10/10 |
| `ood_36` Nghệ An dưới tiêu đề Tây Bắc | Verifier không so tỉnh với vùng | Tỉnh phải thuộc vùng của tiêu đề (theo lưới 2.793 ô); đã tra nhiều nơi thì phải nói đủ. Câu thay thế nay có kết luận vùng nào cao hơn |
| `ood_50` "Mô hình không bịa hay bỏ sót nhiều hơn vậy" | Không kiểm nhận định tự do | Nhận định về chất lượng hệ thống, nguyên nhân, xu hướng, lời trấn an phải có trong JSON hoặc câu chuẩn, cùng chiều phủ định |

Kiểm: 0/3.098 đáp án vàng bị bác nhầm; 144/144 test trợ lý qua. Test mới dùng nơi và câu khác bộ OOD. Hai câu OOD và câu test này đã được dùng để vá, nên điểm trên chúng **không còn là phép đo độc lập**.

## 2. Bước 2: gộp và lượng tử hoá

Lệch logits lớn nhất trước/sau gộp: 0,0015 (thang 45), 6 prompt thật dài 833–1.525 token, token dự đoán trùng 100 %. File 940 MB, SHA-256 `cafaa05a…95694`, nằm ở volume `vnfire-chat` (`ngocthaodn0109`).

### Độ chính xác (cả hai cột dùng guard + verifier đã vá)

| Chỉ số | NF4 · hệ thống | GGUF · hệ thống | Chênh | Chênh bản thô |
|---|---|---|---|---|
| Test: tool-call | 94,5 % (293/310) | 94,2 % (292/310) | −0,3 | −0,3 |
| Test: nơi/ngày | 85,8 % (127/148) | 83,8 % (124/148) | **−2,03** | **−4,1** |
| Test: hallucination (verifier chấm) | 0/158 | 0/165 | 0 | +1,1 (1,9 → 3,0 %) |
| Test: hỏi lại / từ chối | 91,1 % (51/56) | 89,3 % (50/56) | −1,8 | −1,8 |
| Test: cảnh báo an toàn | 10/10 | 10/10 | 0 | 4/10 → 2/10 |
| Test: lượt đúng mọi chỉ số | 91,3 % (283/310) | 90,3 % (280/310) | −1,0 | −3,2 |
| OOD: đạt, đọc tay | 82 % (41/50) | 80 % (40/50) | −2 | chưa chấm |
| OOD: có nội dung sai | 0/50 | **2/50** | +4 | chưa chấm |

- Tính tổng thì tụt trong mức 2 điểm; riêng nơi/ngày chạm đúng ngưỡng (kém 3 lượt).
- Hai câu sai của GGUF **lọt verifier**: `ood_11` ("8 trong 11 ô bị xác nhận là nóng nhất", đúng ra là 8 ô vượt ngưỡng) và `ood_39` (bịa số vụ mỗi nhóm A/B/C). `ood_49` lẫn chữ Hán. Ba lỗi này chưa vá.
- "0 hallucination" trên test là theo chính verifier; các câu GGUF trên test chưa được đọc tay.
- Người chấm OOD là một người (trợ lý AI). NF4 41/50 = 39 câu của Giai đoạn 3 + 2 câu vừa vá.
- Kết quả greedy lệch nhẹ theo số lõi: 36/47 câu giống hệt giữa 4 và 8 lõi. Test chạy ở 8 lõi, OOD bước 2 ở 4 lõi.

### Tốc độ và RAM trên Modal CPU (giới hạn lõi cứng, một người hỏi)

| | 4 lõi / 4 GiB | 8 lõi / 4 GiB |
|---|---|---|
| Trọn một câu hỏi (2 bước), **p50 / p95** | 8,6 / **23,8 s** | 7,0 / **19,2 s** |
| Câu xong trong 10 s | 25/42 | 33/42 |
| – riêng gọi công cụ, p50 / p95 | 2,2 / 3,0 s | 1,9 / 2,6 s |
| – riêng diễn đạt, p50 / p95 | 6,1 / 21,2 s | 5,0 / 17,1 s |
| Khởi động lạnh tới token đầu (4 lần) | 6,5–14,3 s | 7,7–10,4 s |
| Giá khi chạy | $0,22/giờ | $0,41/giờ |
| Mỗi lần thức dậy (~20 s làm việc + 120 s chờ tắt) | ~$0,009 | ~$0,016 |

- 2 lõi chậm khoảng gấp đôi 4 lõi. Giải mã suy đoán ngram không nhanh hơn. Đặt 8 luồng trên 4 lõi cũng không nhanh hơn.
- RAM đỉnh của llama-server: 1,9 GB. Chưa gồm pandas và dữ liệu.
- Khởi động lạnh chỉ đo phần LLM; phần nạp dữ liệu của trợ lý (~3–5 s ở máy, chạy song song) chưa đo trên Modal.
- Nguyên nhân chậm: ~20 token/giây, mà câu trả lời dài (danh sách, vụ cháy) tới khoảng 300 token.
- n = 42 vì bỏ câu đầu của 5 container: phép đo nạp cache sai ngày cho các câu đó.

## 3. Lựa chọn tiếp theo

| | p95 dự kiến | Giá mỗi lần thức dậy | Ghi chú |
|---|---|---|---|
| **A. CPU 4 lõi, LLM chỉ chọn công cụ, câu trả lời dựng thẳng từ JSON** (đề xuất) | ~3 s (đo riêng bước 1) | ~$0,009 | Không còn chỗ cho LLM viết sai số liệu. Mất phần diễn đạt tự nhiên; phải chấm lại OOD, $0 |
| B. CPU 4 lõi, LLM diễn đạt nhưng quá hạn 7 s thì hiện câu dựng từ JSON | ≤ 10 s | ~$0,009 | Khoảng 4/10 câu sẽ dùng câu dựng sẵn |
| C. GPU L4, `min_containers=0` | 3–6 s (suy đoán, chưa đo) | ~$0,035 | Thử nhanh tốc độ + chấm OOD: ~$0,10–0,15. Lỗi nội dung vẫn như trên |

## 4. Đã dựng sẵn nhưng chưa chạy thật

- `services/assistant/server.py` + `llama.py`: endpoint `/chat`, giới hạn tốc độ, CORS, lỗi sạch; 17 test qua với LLM giả.
- `modal_apps/chat_api.py`: app riêng `vnfire-chat-api`, gắn dữ liệu chỉ-đọc. **Chưa deploy, chưa thử trên Modal.**
- `docs/chat/ood_blind_sheet_for_teammate.jsonl`: phiếu chấm mù 100 dòng. Người chấm không nên đọc STAGE3_REPORT.md trước. Bảng khoá: `reports/chat/phase3/ood_blind_key.json`, không commit, không gửi. Tính điểm: `python scripts/chat_blind.py score`.
- `docs/chat/new20_questions.jsonl` (20 dòng trống) + `NEW20_GUIDE.md`: chỉ chạy được khi đã có endpoint.

## 5. Chi phí

| Việc | USD |
|---|---|
| Giai đoạn 4 tới nay (hoá đơn Modal, `ngocthaodn0109`; giờ cuối có thể còn cộng thêm vài xu) | 0,40 |
| **Cả phần chatbot** (trần 4) | **~1,88** |

`phamngochung02122005`: mới chỉ đọc billing, chưa chạy gì. Tháng này đã dùng $23,40 tín dụng, bị trừ tiền thật $0; Modal không cho xem số tín dụng còn lại bằng lệnh.
