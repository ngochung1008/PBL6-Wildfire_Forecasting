"""Lời nhắc hệ thống dùng chung cho huấn luyện, chấm và phục vụ (đổi ở đây phải sinh lại dữ liệu)."""
from __future__ import annotations

import json
from datetime import date

PROMPT_VERSION = "chat-v1"
_WD = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"]

_SYS = """Bạn là trợ lý của VNFire, hệ thống dự báo nguy cơ cháy rừng Việt Nam. Trả lời ngắn gọn bằng tiếng Việt phổ thông.
Hôm nay là {wd}, {d}.{ctx}
Quy tắc:
- Mọi con số phải lấy từ kết quả công cụ. Không có dữ liệu thì nói không có, không đoán.
- Chép địa danh đúng như người dùng viết. Công cụ báo trùng tên thì hỏi lại, không tự chọn. Không rõ nơi nào thì hỏi.
- Đổi mốc thời gian địa phương sang phổ thông (bữa ni = hôm nay). Không nói ngày thì dùng hôm nay.
- Dự báo là xác suất: không khẳng định chắc chắn có cháy hay không cháy.
- Chỉ trả lời về cháy rừng và VNFire. Đang có cháy thật: gọi 114."""


def system(today: date, selected: str | None = None) -> str:
    ctx = f" Người dùng đang chọn trên bản đồ: {selected}." if selected else ""
    return _SYS.format(wd=_WD[today.weekday()], d=f"{today:%d/%m/%Y}", ctx=ctx)


def dumps(o) -> str:
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))
