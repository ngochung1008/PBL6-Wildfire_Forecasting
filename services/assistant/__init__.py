"""Trợ lý hỏi đáp VNFire: công cụ chỉ đọc (tools), kiểm tra chống bịa số (verifier), câu trả lời chuẩn (render).

Không module nào ở đây ghi dữ liệu, gọi mô hình cháy hay sửa API đang chạy. LLM chỉ chọn công cụ và diễn đạt; mọi con số
đến từ JSON của công cụ và phải qua verifier trước khi tới người dùng. Thiết kế: docs/chat/STAGE1_DESIGN.md.
"""
