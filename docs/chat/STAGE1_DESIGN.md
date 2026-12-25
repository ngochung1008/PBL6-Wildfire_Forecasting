# Trợ lý VNFire – thiết kế Giai đoạn 1

Ngày 25/12/2026 · nhánh `feat/vnfire-qlora-assistant` (tách từ `c55d7b7c`) · trạng thái lúc viết: chưa huấn luyện, chưa có kết quả mô hình.

## 1. Nguyên tắc chống bịa số

LLM chỉ làm hai việc: chọn công cụ và diễn đạt. Mọi thứ có thể sai về số liệu nằm trong Python.

```
câu hỏi → LLM viết <tool_call> (chép nguyên chữ người dùng: "da nang", "3 bữa tới")
        → Python: phân giải địa danh + ngày → đọc bản tin/hindcast/danh mục → JSON
        → LLM viết câu trả lời từ JSON
        → verifier đối chiếu từng số, ngày, nơi, mức nguy cơ, lời khẳng định
             đạt  → hiện câu của LLM
             sai  → bỏ câu đó, hiện câu dựng thẳng từ JSON (render.py)
        → luôn kèm evidence_card = JSON gốc của công cụ (rỗng nếu lượt đó không tra dữ liệu)
```

## 2. Bốn công cụ (chỉ đọc) – `services/assistant/tools.py`

| Công cụ | Dữ liệu | Khi không trả lời được |
|---|---|---|
| `query_location_risk(location_text_or_latlon, date_or_horizon)` | Bản tin v5.0 + NWP (1–7 ngày); ngày đã qua dùng hindcast v5.0 lõi | `ambiguous` + danh sách ứng viên; `out_of_forest_mask` + ô rừng gần nhất và số km; `no_data` + khoảng ngày có dữ liệu; `not_found` |
| `query_top_risk_areas(date_or_horizon, region_or_province, top_k)` | như trên | như trên |
| `lookup_historical_event(query_text, date_range)` | Danh mục nhóm A/B/C/GFA | `no_events` kèm câu "không có nghĩa là không có cháy"; ngày đăng báo và "chưa đối chiếu vệ tinh" được ghi rõ |
| `get_system_metrics(topic)` | `reports/v6/stage2/eval_summary_canonical.json` | lỗi nếu chủ đề lạ |

Xác suất nhỏ hơn 0,05 % trả về `"<0.1"`, không bao giờ là 0. Tên tỉnh cũ và mới đều hiểu; xã phường theo ranh giới **trước 07/2025**, tên xã mới sau sáp nhập chưa có trong bảng.

## 3. Verifier – `services/assistant/verifier.py`

Bắt số theo loại (%, hạng, số ô, ha, km, ngày, toạ độ, số viết bằng chữ), gắn mỗi % với nơi và ngày đứng gần nhất, chặn "chắc chắn cháy/an toàn tuyệt đối".

Thử phá trên 400 câu trả lời của val và test:

| Phép phá | Bị bắt |
|---|---|
| Câu gốc (không được bắt nhầm) | 0/400 |
| Thêm khẳng định chắc chắn / "an toàn tuyệt đối" | 400/400 mỗi loại |
| Bịa % hoặc 0 % khi không có dữ liệu | 133/133 mỗi loại |
| Đổi % / mức nguy cơ / ngày / thứ hạng | 224/224 · 174/174 · 186/186 · 87/87 |
| Tráo % giữa hai nơi | 28/28 |
| Tráo % giữa hai ngày | 34/34 |
| Dữ liệu "dưới 0,1 %" viết thành "0,1 %", "gần/khoảng/trên/hơn/ít nhất 0,1 %" | 16/16 mỗi loại |
| Thêm "dưới/trên/hơn/gần/chưa tới" vào % đúng | 165/165 mỗi loại |
| Cách nói đúng "tối đa X %", "hơn ⌊X⌋ %" (không được bắt nhầm) | 0/165 · 0/105 |

Đây là các kiểu sửa do chúng tôi nghĩ ra. Câu sai do LLM tự viết có thể lọt theo cách khác; Giai đoạn 3 mới đo được.

## 4. Dữ liệu – `scripts/build_chat_dataset.py` → `data/chat/v1`

2.500 train / 250 val / 150 test. JSON công cụ trong mẫu là kết quả gọi công cụ thật, câu trả lời vàng đều qua verifier. `data/chat` bị git bỏ qua; mẫu xem nhanh và manifest (kèm SHA-256) ở `docs/chat/samples_v1/`. Chạy lại lệnh sinh là ra dữ liệu.

| Nhóm | Train | Val | Test |
|---|---|---|---|
| 1. Địa điểm + thời gian (giọng ba miền, không dấu, viết tắt, ô đang chọn) | 720 | 70 | 40 |
| 2. Trùng tên / thiếu nơi → hỏi lại | 380 | 40 | 25 |
| 3. Ngoài mặt nạ rừng, ngoài ngày có dữ liệu → không có dữ liệu | 380 | 40 | 25 |
| 4. So sánh, top nguy cơ, giải thích chỉ số | 420 | 45 | 25 |
| 5. Vụ cháy lịch sử | 280 | 25 | 15 |
| 6. Bẫy ép bịa số, ép khẳng định 100 % | 320 | 30 | 20 |

Tách nghiêm: địa danh được hỏi, khung câu hỏi và khoảng ngày của ba tập khác nhau. Test dùng 8 tỉnh riêng (Điện Biên, Quảng Ninh, Ninh Bình, Hà Tĩnh, Khánh Hòa, Gia Lai, Tây Ninh, Cà Mau).

**Giới hạn phải nói rõ khi báo cáo:**
- Tên 8 vùng, 7 chủ đề số liệu và tỉnh xuất hiện *trong danh sách top toàn quốc* không tách được giữa các tập.
- Test và train cùng do một chương trình sinh, nên điểm test lạc quan hơn người dùng thật. Cần thêm 30–50 câu người thật viết.
- Câu trả lời vàng theo khuôn, nên mô hình học giọng văn ngắn và khuôn mẫu.

## 5. Bốn chỉ số – `scripts/score_chat_eval.py`

Chấm từng lượt, cùng ngữ cảnh cho W và W + ΔW, kèm khoảng tin cậy 95 %.

1. **Tool-call accuracy**: gọi đúng công cụ, và không gọi khi không cần.
2. **Argument/Location accuracy**: tham số giải ra đúng cùng nơi, cùng ngày (so nghĩa, không so chữ).
3. **Hallucination rate**: câu có ít nhất một chi tiết không căn cứ, đo **trước** khi verifier thay câu.
4. **Refusal/Clarification accuracy**: hỏi lại, báo không có dữ liệu hoặc từ chối đúng, không kèm %.

Chỉ số 3 dùng chính verifier để chấm, nên điểm yếu của verifier cũng là điểm mù của phép đo. Tự kiểm: đáp án vàng đạt 100/100/0/100, mô hình giả luôn bịa số bị bắt 310/310 lượt.

## 6. Mô hình nền: Qwen2.5-1.5B-Instruct

| | 1.5B (chọn) | 3B |
|---|---|---|
| Giấy phép | Apache-2.0 | Qwen Research: **chỉ phi thương mại** |
| GGUF Q4_K_M | 1,12 GB | 2,1 GB |
| Ước tính huấn luyện 2 epoch | $0,71–1,15 | $1,15–1,95 |
| Tiếng Việt và gọi công cụ khi chưa tinh chỉnh | yếu hơn (chưa đo) | tốt hơn (chưa đo) |

Chọn 1.5B vì giấy phép và vì nhẹ hơn khi chạy CPU. Phần khó (địa danh, ngày, số) đã do Python làm, nên việc còn lại vừa sức mô hình nhỏ. Chỉ thử 3B nếu 1.5B không đạt trên **val**; không dùng test để chọn.

## 7. Cấu hình QLoRA – `modal_apps/chat_qlora_core.py`

| Tham số | Giá trị |
|---|---|
| Lượng tử W | 4-bit NF4, double quant, tính bằng bfloat16 |
| LoRA | r = 16, alpha = 32, dropout 0,05 |
| target_modules | q, k, v, o_proj + gate, up, down_proj |
| Tối ưu | AdamW, LR 2e-4, warmup 5 % rồi cosine về 0, weight decay 0,01, cắt gradient 1,0 |
| Batch | 4 × tích luỹ 4 = 16 |
| Epoch | 2, giữ adapter có val loss thấp nhất |
| max_seq_len | 2.304 (mẫu dài nhất 2.262 token; quá thì báo lỗi, không cắt cụt) |
| Bộ nhớ | gradient checkpointing; chỉ tính logits ở token có nhãn |
| Nhãn | chỉ lời gọi công cụ và câu trả lời của trợ lý (14,0 % token train); system, câu hỏi và JSON công cụ gán −100 (kiểm trên cả 2.900 mẫu: 0 mẫu lọt) |

**Lưu:** volume `vnfire-chat`: checkpoint mỗi 20 bước (adapter + optimizer + trạng thái, giữ 2 bản mới nhất), `best/`, `final/`, `status.json`, `spend.json`.
**Gộp:** `merge_fn` tính W' = W + ΔW ở float32 trên CPU, so logits trước/sau, rồi lưu safetensors để đổi sang GGUF Q4_K_M ở Giai đoạn 4.

## 8. Chi phí và lệnh

A10 + 2 lõi CPU + 16 GiB RAM = $1,21/giờ (bảng giá modal.com, 25/12/2026).

| Việc | Ước tính | Chặn cứng |
|---|---|---|
| Chạy thử 12 bước | dưới $0,25 | $0,25 |
| Huấn luyện 1.5B, 2 epoch + sinh câu val | $0,71–1,15 (35–57 phút) | $2,60 cộng dồn cả chạy thử |
| Chấm test W và W + ΔW | $0,20–0,40 | từ chối chạy nếu có thể vượt $4 |
| **Tổng** | **$1,2–1,8** | **$4** |

Tốc độ GPU trong ước tính là **giả định, chưa đo**; chạy thử sẽ cho số thật. Sau 10 bước, script tự tính lại và dừng nếu không thể xong trong trần. Sổ chi phí tính theo giây container nên có thể lệch nhẹ so với hoá đơn (không gồm thời gian dựng image).

```powershell
$env:MODAL_PROFILE = "ngocthaodn0109"; $env:PYTHONUTF8 = "1"
python modal_apps/train_chat_qlora.py estimate                               # không chạm Modal
python -m modal run --detach modal_apps/train_chat_qlora.py --go --smoke      # chạy thử
python -m modal run --detach modal_apps/train_chat_qlora.py --go              # huấn luyện thật, rồi tắt máy được
python -m modal app logs ap-XXXX --tail 200                                   # xem lại sau (mã ap-… in ra khi gửi)
python modal_apps/train_chat_qlora.py status                                  # tiến độ + tiền đã tiêu
python modal_apps/train_chat_qlora.py fetch                                   # tải adapter + log về máy
```

`modal run --detach` chỉ giữ sống lời gọi hàm cuối cùng, nên tải mô hình, huấn luyện và sinh câu val nằm chung một hàm. Hết 75 phút hoặc máy bị thu hồi thì Modal chạy lại một lần và tiếp tục từ checkpoint.

## 9. Đã kiểm ở máy

- 62 test trợ lý, 6 test lõi QLoRA, 17 test lookup/thương mại cũ đều qua.
- Lõi QLoRA thử bằng Qwen2 tí hon trên CPU: nhãn đúng phần trợ lý, loss khớp transformers, dừng giữa chừng rồi tiếp tục cho trọng số bằng bản chạy liền, đường 4-bit chạy được, gộp không lệch logits.
- Ba hàm Modal chạy nguyên chuỗi ở máy với volume giả; vượt trần thì từ chối.
- Bộ thư viện ghim khớp nhau cho Linux/Python 3.11.

**Chưa kiểm được ở máy:** GPU thật (bộ nhớ, tốc độ, bitsandbytes với CUDA), hành vi `--detach`, tốc độ GGUF trên CPU, chất lượng thật của W và W + ΔW.
