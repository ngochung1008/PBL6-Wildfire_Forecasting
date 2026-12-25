"""Vòng điều phối: LLM chọn công cụ → chạy công cụ → LLM diễn đạt → verifier → (sai thì) câu chuẩn từ JSON.

`llm(messages, tools) -> str` là hàm bất kỳ (Modal, GGUF, giả lập khi test). Endpoint HTTP sẽ thêm ở Giai đoạn 4.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from services.assistant import prompt, render, tools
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


def run(src: Source, history: list[dict], llm: Callable[[list[dict], list[dict]], str], selected: str | None = None) -> dict[str, Any]:
    msgs = [{"role": "system", "content": prompt.system(src.today, selected)}, *history]
    question = " ".join(m["content"] for m in history if m["role"] == "user")
    first = llm(msgs, tools.TOOL_SCHEMAS)
    calls = parse_calls(first)[:MAX_CALLS]
    if not calls:
        text = first.strip()
        rep = verify(text, [], question, src.today)
        good = rep.ok and "<tool_call>" not in text and bool(text)
        return {"answer": text if good else ASK, "evidence_card": [], "verified": good, "replaced": not good, "violations": rep.violations}
    results = [(n, a if isinstance(a, dict) else {}, tools.call(src, n, a)) for n, a in calls]
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in results]})
    msgs += [{"role": "tool", "name": n, "content": prompt.dumps(r)} for n, _, r in results]
    text = llm(msgs, tools.TOOL_SCHEMAS).strip()
    rep = verify(text, [r for *_, r in results], question, src.today)
    good = rep.ok and "<tool_call>" not in text and bool(text)
    return {"answer": text if good else render.answer([(n, r) for n, _, r in results]), "evidence_card": [evidence_card(*x) for x in results],
            "verified": good, "replaced": not good, "violations": rep.violations}
