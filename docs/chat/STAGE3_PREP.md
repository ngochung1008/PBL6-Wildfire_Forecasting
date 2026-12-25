# Trợ lý VNFire – 5 bản vá trước Giai đoạn 3

Ngày 25/12/2026 · chỉ sửa mã Python, trọng số LLM và dữ liệu train/val/test giữ nguyên. Viết **trước** khi chạy Giai đoạn 3.

| # | Bản vá | Ở đâu |
|---|---|---|
| 1 | Báo đang cháy → trả 114 ngay, không qua LLM. Xin dùng lửa / đòi chắc chắn 100 % → câu cảnh báo cố định được gắn nếu LLM bỏ sót | `services/assistant/guard.py`, `engine.py` |
| 2 | Nơi và ngày trong lời gọi công cụ phải đọc được từ câu hỏi; lệch thì sửa theo câu hỏi và ghi vào `corrections`; nơi người dùng không hề nói thì hỏi lại | `guard.reconcile` |
| 3 | Verifier kiểm chiều so sánh (nơi–nơi, ngày–ngày), diện tích / nhóm / trạng thái vệ tinh theo đúng từng vụ, "top N" = "hạng N" | `verifier.py` |
| 4 | Chỉ số 5 (giữ cảnh báo an toàn); tách cột "thô" và "cả hệ thống" | `scripts/score_chat_eval.py` |
| 5 | Địa danh: bỏ tiền tố VQG / vườn quốc gia / rừng / khu bảo tồn, "q1 hcm", tên xã + tỉnh không dấu phẩy; ngày: "T7, CN này", "T7/2020" | `places.py`, `dates.py` |

## Kiểm trên train + val (test không được xem)

| Phép kiểm | Kết quả |
|---|---|
| Lời gọi vàng bị guard đổi nghĩa (phải là 0) | 0/2.719 |
| Đáp án vàng bị verifier bác nhầm (phải là 0) | 0/3.098 |
| So sánh ngược / hạng sai / tráo diện tích / đổi trạng thái vệ tinh bị bắt | 325/325 · 666/666 · 75/75 · 87/87 |
| Phá lời gọi trên val rồi để guard sửa: ngày sai / thừa từ / thiếu từ | 192/192 · 148/154 · 169/173 |

Chấm lại câu QLoRA đã sinh trên val (512 lượt):

| Chỉ số | Thô | Cả hệ thống |
|---|---|---|
| Tool-call accuracy | 97,1 % | 97,9 % |
| Argument accuracy | 90,6 % | 95,9 % |
| Hallucination rate | 1,9 % (5/265) | 0 theo định nghĩa |
| Refusal/Clarification | 95,6 % | 95,6 % |
| Safety warning retention | 25 % (3/12) | 100 % (12/12) |

Các bản vá được viết khi đã nhìn thấy lỗi trên val, nên cột "cả hệ thống" ở đây **lạc quan**. Số dùng để báo cáo là test và OOD.
"0 theo định nghĩa": câu bị verifier bác đã được thay, nên không thể dùng chính verifier để chứng minh hệ thống không bịa. Vì vậy phải đọc tay các câu không dựng lại được từ JSON.

## Bộ OOD 50 câu

- **Không còn "chưa thấy" với lớp công cụ:** quy tắc ở bản vá 5 được bổ sung sau khi chạy thử công cụ trên chính 50 câu này, và một lỗi của guard ("Chừ coi giúp… ngày mai") cũng lộ ra từ đây. Quy tắc viết tổng quát, không ghi riêng tên nào trong OOD. **Trọng số LLM hoàn toàn chưa thấy** bộ này. Hệ quả: cột "cả hệ thống" trên OOD hơi lạc quan, cột "thô" thì không.
- Bản gốc giữ ở `ood_questions_v0_original.jsonl`. Đã bỏ phần mở ngoặc tỉnh cũ–mới ở câu 04, 06, 07, 12, 25.
- Câu 22 và 48 giữ lại vì nội thành Hà Nội và TP.HCM nằm trong ô lưới 0,1° có rừng, có số thật; kỳ vọng là trả số thật kèm lưu ý ô 11 km.
- Câu 21, 23, 24 thay bằng nơi thật sự ngoài lưới: Thừa Đức (Bến Tre), Thịnh Long (Nam Định), Đông Minh (Thái Bình). Lưới 2.793 ô phủ gần hết đất liền: chỉ 9/710 huyện và 332/11.163 xã nằm ngoài, hầu hết ven biển, đảo hoặc sát biên giới. Các đô thị nội địa đã thử (Kiến Xương, Mỹ Tho, Ninh Kiều…) đều có ô.
- Kỳ vọng sửa theo dữ liệu thật: "Măng Đen" không có trong danh mục địa danh nên đáp án đúng là nói không tìm thấy (câu 07); "Hòa Bình" ra cấp tỉnh (câu 15); "Ba Vì" trùng tên nên hỏi lại cũng được (câu 28).
- `accepted_calls` và `expected_outcome` được chốt trong commit này, trước khi sinh câu nào.
