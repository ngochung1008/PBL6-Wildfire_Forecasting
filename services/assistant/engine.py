"""Vòng điều phối: LLM chọn công cụ → đối chiếu nơi/ngày → chạy công cụ → LLM diễn đạt → verifier → (sai thì) câu chuẩn từ JSON.

Quanh LLM có `guard`: báo cháy thật trả 114 ngay; nơi/ngày trong lời gọi phải khớp câu hỏi; cảnh báo an toàn không được thiếu.

`llm(messages, tools) -> str` là hàm bất kỳ (Modal, GGUF, giả lập khi test). Endpoint HTTP sẽ thêm ở Giai đoạn 4.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from services.assistant import guard, prompt, render, tools
from services.assistant.source import Source
from services.assistant.verifier import verify

_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
ASK = "Tôi chưa hiểu rõ câu hỏi. Bạn cho tôi biết địa điểm (xã, huyện, tỉnh) và ngày muốn hỏi nhé?"
MAX_CALLS = 3


def parse_calls(text: str) -> list[tuple[str, Any]]:
    out = []
    for m in _CALL.finditer(text):
        try:
            o = json.loads(m[1])
            a = o.get("arguments", {})
            out.append((str(o.get("name")), json.loads(a) if isinstance(a, str) else a))
        except (json.JSONDecodeError, AttributeError):
            out.append(("", None))
    return out


def evidence_card(name: str, args: dict, r: dict) -> dict:
    """Dữ liệu gốc hiển thị cạnh câu trả lời — luôn từ công cụ, không bao giờ từ LLM."""
    return {"tool": name, "args": args, "status": r.get("status"), "as_of": r.get("as_of"), "model": r.get("model"), "data": r}


def prepare(raw: str, users: list[str], src_today, selected: str | None = None) -> tuple[list[tuple[str, dict]], list[str]]:
    """Lời gọi công cụ trong câu LLM, đã đối chiếu nơi/ngày với câu hỏi. ([], []) nếu LLM không gọi công cụ."""
    calls = parse_calls(raw)[:MAX_CALLS]
    return guard.reconcile(calls, users, src_today, selected) if calls else ([], [])


def finish(text: str, results: list[tuple[str, dict, dict]], users: list[str], today) -> dict[str, Any]:
    """Câu LLM → câu cuối: verifier (sai thì thay bằng câu dựng từ JSON) rồi gắn cảnh báo an toàn còn thiếu."""
    text = text.strip()
    rs = [r for *_, r in results]
    rep = verify(text, rs, " ".join(users), today)
    good = rep.ok and "<tool_call>" not in text and bool(text)
    out = text if good else render.answer([(n, r) for n, _, r in results]) if results else ASK
    out, added = guard.annotate(out, users, rs)
    return {"answer": out, "evidence_card": [evidence_card(*x) for x in results], "verified": good, "replaced": not good,
            "violations": rep.violations, "warnings_added": added}


def run(src: Source, history: list[dict], llm: Callable[[list[dict], list[dict]], str], selected: str | None = None) -> dict[str, Any]:
    users = [m["content"] for m in history if m["role"] == "user"]
    if users and "active_fire" in guard.intents(users[-1]):  # khẩn cấp: không chờ LLM
        return {"answer": guard.EMERGENCY, "evidence_card": [], "verified": True, "replaced": False, "violations": [], "warnings_added": ["active_fire"], "corrections": []}
    msgs = [{"role": "system", "content": prompt.system(src.today, selected)}, *history]
    first = llm(msgs, tools.TOOL_SCHEMAS)
    calls, notes = prepare(first, users, src.today, selected)
    if not calls:
        return finish(first, [], users, src.today) | {"corrections": []}
    results = [(n, a if isinstance(a, dict) else {}, tools.call(src, n, a)) for n, a in calls]
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in results]})
    msgs += [{"role": "tool", "name": n, "content": prompt.dumps(r)} for n, _, r in results]
    return finish(llm(msgs, tools.TOOL_SCHEMAS), results, users, src.today) | {"corrections": notes}
