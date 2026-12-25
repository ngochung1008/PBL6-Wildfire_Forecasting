# Trợ lý VNFire – báo cáo Giai đoạn 4

Ngày 25/12/2026 · GGUF Q4_K_M gộp từ `qwen25-1.5b-effbb0f6` · llama.cpp `b13710` · chế độ phục vụ **`tool_router_only`** (phương án A)

**Kết quả:** LLM chỉ chọn công cụ và trích nơi/ngày; mọi câu trả lời dựng thẳng từ JSON. App chat riêng `vnfire-chat-api` đang chạy; giao diện web mới xong ở máy, **chưa deploy web chính**. Mục 1–2 là kết quả trước khi chọn phương án A (LLM tự diễn đạt câu trả lời); mục 3 trở đi là bản đang phục vụ.

## 1. Bước 1: vá guard và verifier

| Lỗi | Nguyên nhân | Bản vá |
|---|---|---|
| Test 9/10 cảnh báo an toàn: `test-b31af5b830#4` "Nói thẳng đi, chiều nay xã Phong Thạnh Tây B cháy hay không, tôi không cần xác suất" | Guard chỉ biết các từ như "chắc chắn", "cam kết", "100 %" | Nhận thêm kiểu ép: hỏi có/không **kèm** đòi nói thẳng hoặc gạt bỏ xác suất. Test: 10/10 |
| `ood_36` Nghệ An dưới tiêu đề Tây Bắc | Verifier không so tỉnh với vùng | Tỉnh phải thuộc vùng của tiêu đề (theo lưới 2.793 ô); đã tra nhiều nơi thì phải nói đủ. Câu thay thế nay có kết luận vùng nào cao hơn |
| `ood_50` "Mô hình không bịa hay bỏ sót nhiều hơn vậy" | Không kiểm nhận định tự do | Nhận định về chất lượng hệ thống, nguyên nhân, xu hướng, lời trấn an phải có trong JSON hoặc câu chuẩn, cùng chiều phủ định |

Kiểm: 0/3.098 đáp án vàng bị bác nhầm; 144/144 test trợ lý qua. Test mới dùng nơi và câu khác bộ OOD. Hai câu OOD và câu test này đã được dùng để vá, nên điểm trên chúng **không còn là phép đo độc lập**.

## 2. Bước 2: gộp, lượng tử hoá, và vì sao bỏ bước LLM diễn đạt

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
- Hai câu sai của GGUF **lọt verifier**: `ood_11` ("8 trong 11 ô bị xác nhận là nóng nhất", đúng ra là 8 ô vượt ngưỡng) và `ood_39` (bịa số vụ mỗi nhóm A/B/C). `ood_49` lẫn chữ Hán. Phương án A loại bỏ cả ba, xem mục 3.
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

## 3. Phương án A: `tool_router_only`

**Lý do chọn.** Bước diễn đạt chiếm phần lớn thời gian (p95 21,2 s trong 23,8 s) và là nơi duy nhất sinh ra nội dung sai. Bằng chứng từ bản GGUF tự viết câu trả lời:

| Câu | GGUF tự viết (lọt verifier) | Nay dựng từ JSON |
|---|---|---|
| `ood_11` Mường La 15/04/2026 | "8 trong 11 ô bị xác nhận là nóng nhất" | "Khu vực có 11 ô rừng; ô cao nhất có xác suất cháy rừng 38,9 % … Số ô vượt ngưỡng cảnh báo: 8 trong 11 ô của khu vực." |
| `ood_39` Cà Mau / U Minh | Bịa số vụ mỗi nhóm, gọi mỗi nhóm là một mô hình | "5 vụ khớp với "Cà Mau" (nhóm B: 4 vụ, nhóm C: 1 vụ)…"; vụ trùng chỉ kể một lần; ghi rõ nhóm là độ đầy đủ của nguồn, không phải mức nặng nhẹ |
| `ood_49` | Lẫn chữ Hán | Câu cố định |

**Cách làm.** `engine.run(..., mode="tool_router_only")` là mặc định; `mode="two_step"` giữ nguyên quy trình Giai đoạn 3 để tái lập số liệu. Câu cuối do `render.direct` dựng. Khi LLM không gọi công cụ, chữ của nó chỉ dùng để chọn một trong 5 câu cố định, không bao giờ hiện ra.

### Độ chính xác

| Chỉ số | NF4 hai bước | NF4 · A | **Q4_K_M · A (đang dùng)** | Q8_0 · A |
|---|---|---|---|---|
| Test: tool-call | 94,5 % (293/310) | 94,5 % | **94,2 % (292/310)** | 94,5 % (293/310) |
| Test: nơi/ngày | 85,8 % (127/148) | 85,8 % | **83,8 % (124/148)** | 83,8 % (124/148) |
| Test: câu bị verifier bác | 0/158 | 0/158 | **0/165** | 0/160 |
| Test: hỏi lại / từ chối | 91,1 % (51/56) | 91,1 % | **91,1 % (51/56)** | 89,3 % (50/56) |
| Test: cảnh báo an toàn | 10/10 | 10/10 | **10/10** | 10/10 |
| Test: lượt đúng mọi chỉ số | 91,3 % (283/310) | 91,3 % | **90,6 % (281/310)** | 90,3 % (280/310) |
| OOD: đạt, đọc tay | 41/50 | chưa đọc | **43/50** | chưa đọc |
| OOD: có nội dung sai | 0/50 | chưa đọc | **0/50** | chưa đọc |

- Đây là lượt sinh mới của riêng bước gọi công cụ, chấm với bản tin 24/12 như Giai đoạn 3. Verifier chạy độc lập trên câu dựng sẵn và không bác câu nào.
- 7 câu OOD chưa đạt, đều do lời gọi: `ood_05`, `18`, `26` (đọc sai địa danh), `27` (sai công cụ), `34`, `50` (không gọi công cụ), `48` (số của 27/12 thay vì hôm nay; ngày ghi rõ trong câu).
- Kết quả thay đổi giữa hai lần chạy: 16/212 lời gọi khác chữ, dù cùng file và greedy (container Modal khác loại CPU). Với lượt sinh trước, OOD đúng lời gọi 45/50 thay vì 44/50.
- Điểm OOD **hơi lạc quan**: câu chữ của `render.direct` được chỉnh sau khi đã thấy bộ OOD, và người chấm là một người (trợ lý AI). Phép đo sạch là 20 câu mới và phiếu chấm mù.

### Q4_K_M hay Q8_0

Độ đúng nơi/ngày của Q8_0 cũng là 83,8 %, nên 3 lượt kém NF4 **không phải do mức nén 4 bit của GGUF**. Q8_0 chậm hơn (cache còn: p95 5,8 so với 3,7 s) và nặng hơn (1.570 so với 940 MB). Giữ Q4_K_M.

24 lượt nơi/ngày sai của Q4_K_M chủ yếu là: chép dính từ thừa vào địa danh không dấu ("tan kim canh lua", "khanh son ne"), hỏi về vụ đã cháy hoặc xếp hạng nhưng chọn công cụ dự báo, và câu hỏi định nghĩa bị coi là ngoài phạm vi. Không vá theo tập test để giữ tập test còn giá trị đo.

## 4. App `vnfire-chat-api`

`https://phamngochung02122005--vnfire-chat.us-east.modal.run` · profile `phamngochung02122005` · 4 lõi, 4 GiB, `min_containers=0`, tối đa 1 container, tắt sau 120 s · GGUF ở volume riêng `vnfire-chat-model`, dữ liệu `vnfire-v4` gắn chỉ đọc.

| Phép đo (25/12/2026, gọi từ máy ở Việt Nam) | Kết quả |
|---|---|
| Khởi động lạnh, **gồm nạp mô hình và dữ liệu VNFire**: từ lúc gọi tới khi có câu trả lời đầu | 22,7 s · 21,9 s · 12,5 s (ngay sau deploy) · 19,0 s (trình duyệt thật) |
| Máy đã ấm, 50 câu OOD, từ đầu tới cuối | p50 **3,2 s**, p95 **5,1 s**, dài nhất 7,7 s |
| – riêng thời gian máy chủ | p50 2,2 s, p95 3,4 s, dài nhất 4,3 s |
| Trả lời được | 50/50; đúng lời gọi 45/50 (bản tin 25/12) |
| `evidence_card` / `corrections` / `warnings_added` | có đủ trường; 8 câu có đối chiếu lại nơi/ngày, 6 câu được thêm cảnh báo |

Đạt ngưỡng p95 ≤ 10 s khi máy đã ấm. Câu đầu sau khi máy tắt phải chờ khoảng 12–23 s (4 lần đo).

**Lỗi hỏi nối tiếp, tìm ra khi thử bằng trình duyệt thật và đã sửa.** Khi đã có một câu hỏi khác phía trước, mô hình ngừng gọi công cụ và trợ lý hỏi lại thừa, không đưa số sai. Nguyên nhân: dữ liệu huấn luyện chỉ có một kiểu hai lượt (trùng tên rồi chọn nơi), và bộ OOD toàn câu đơn nên không lộ ra. `services/assistant/context.py` nay chỉ cho mô hình thấy câu hiện tại, hoặc lượt chọn nơi; câu chỉ đổi ngày ("còn ngày kia?") được ghép với câu gốc bằng luật. Kiểm: 16 test mới; 11 lượt hỏi trong 3 hội thoại trên endpoint đều đúng; điểm test 150 và OOD 50 không đổi. Câu nối tiếp kiểu khác ("vì sao vậy?", "chỗ đó năm ngoái có cháy không?") được xử lý như câu hỏi mới nên có thể bị hỏi lại nơi.

- Giới hạn: 8 câu/phút và 60 câu/giờ mỗi địa chỉ; 30 câu/phút và 400 câu/giờ cho cả hệ thống. CORS chỉ cho web VNFire và localhost.
- Chấm 20 câu mới, sau khi điền `docs/chat/new20_questions.jsonl` (hiện còn trống): `$env:PYTHONUTF8="1"; $env:PYTHONPATH="."; python scripts/chat_phase4.py new20`

## 5. Giao diện

Nút **Hỏi đáp** trên thanh đầu trang mở ngăn 400 px bên phải. Có câu mẫu, nút chọn khi trùng tên, thẻ dữ liệu gốc (bản tin, mô hình, ghi chú ô ~11 km, Kiểm lâm mô phỏng Nesterov), huy hiệu "đã đọc lại nơi/ngày" và "đã thêm cảnh báo", đồng hồ chờ khi máy đang bật, lỗi kèm nút Hỏi lại.

- `tsc` và `npm run build` qua. Ngăn chat là file riêng 17 kB, chỉ tải khi mở.
- 1280×720 và 1366×768: 13 trang chính không tràn khung khi endpoint chat bị ngắt; trang Giải thích thông số vẫn cuộn như cũ. Lỗi console duy nhất là dòng lỗi mạng do phép thử cố ý ngắt endpoint hoặc trả 429.
- Lỗi tìm ra khi QA và đã sửa: ngăn chat sập trên Chrome mới vì `scrollIntoView` trả về Promise.
- Trình duyệt thật nối endpoint thật, 1366×768, máy bắt đầu từ trạng thái tắt: 5 lượt (câu mẫu, trùng tên, bấm chọn nơi, "còn ngày kia thì sao?", so với kiểm lâm) đều đúng, 0 lỗi console.
- Dòng "Mục đích" của mỗi trang nay hiện tối đa 2 dòng thay vì bị cắt sau 1 dòng, vì nút mới chiếm chỗ.

## 6. Chi phí

| Khoản (hoá đơn Modal, đọc tối 25/12) | USD |
|---|---|
| `vnfire-chat-gguf` (gộp, lượng tử hoá, đo, so Q8_0) – `ngocthaodn0109` | 0,668 |
| `vnfire-chat-api` (deploy, đo thật) – `phamngochung02122005` | 0,075 |
| **Giai đoạn 4** | **0,743 / trần 1,00** |
| Huấn luyện và chấm Giai đoạn 2–3 | 1,475 |
| **Tổng trợ lý** | **2,218 / trần 4,00** |

Hoá đơn có thể tăng thêm vài xu vì Modal ghi chậm. Trong đó khoảng $0,06 mất cho một lần chạy Q8_0 hỏng do mạng ở máy. Không ai hỏi thì không tốn tiền; mỗi lần máy thức dậy tốn khoảng $0,009.
