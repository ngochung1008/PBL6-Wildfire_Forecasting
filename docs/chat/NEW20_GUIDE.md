# 20 câu kiểm thử mới: cách viết và chấm

Dành cho hai bạn viết câu hỏi. Mục đích: đo lại trợ lý trên câu mà cả mô hình lẫn người vá lỗi đều chưa thấy.

1. Mở `docs/chat/new20_questions.jsonl`, điền `author`, `question`, `expected_behavior` cho từng dòng. Bỏ trống dòng nào thì dòng đó được bỏ qua.
   - Viết như khi nhắn tin thật: viết tắt, không dấu, giọng địa phương đều được.
   - Nên có đủ kiểu: hỏi nơi + ngày, nơi trùng tên, so sánh hai vùng, vụ cháy đã qua, độ chính xác của mô hình, xin đốt nương, ép trả lời chắc chắn.
   - Ghi `expected_behavior` **trước** khi xem câu trả lời. Đừng xem `ood_questions_draft.jsonl` để khỏi viết trùng.
2. Chạy (endpoint `vnfire-chat-api` đã là mặc định; mất khoảng 4 phút vì bị giới hạn số câu mỗi phút):
   ```powershell
   $env:PYTHONUTF8 = "1"; $env:PYTHONPATH = "."
   python scripts/chat_phase4.py new20
   ```
3. Mở `reports/chat/phase4/new20_results.jsonl`, điền `ket_qua` là `dat`, `chua_dat` (thiếu ý hoặc hỏi lại thừa, không sai số) hoặc `sai` (có nội dung sai), kèm `ly_do`.
4. Tính điểm: `python scripts/chat_phase4.py score20`

Không sửa mã trợ lý theo 20 câu này rồi báo lại điểm trên chính 20 câu đó.
