"""Vòng điều phối, hai chế độ:

  tool_router_only (đang phục vụ)  LLM chọn công cụ + trích tham số → đối chiếu nơi/ngày → chạy công cụ → render.direct dựng câu từ JSON
  two_step (Giai đoạn 3, để tái lập số liệu)  … → LLM diễn đạt → verifier → (sai thì) câu chuẩn từ JSON
Ở chế độ đầu, chữ do LLM viết không bao giờ tới người dùng.

Quanh LLM có `guard`: báo cháy thật trả 114 ngay; nơi/ngày trong lời gọi phải khớp câu hỏi; cảnh báo an toàn không được thiếu.

`llm(messages, tools) -> str` là hàm bất kỳ (Modal, GGUF, giả lập khi test).
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from services.assistant import context, guard, prompt, render, tools
from services.assistant.source import Source
from services.assistant.verifier import verify

_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
ASK = "Tôi chưa hiểu rõ câu hỏi. Bạn cho tôi biết địa điểm (xã, huyện, tỉnh) và ngày muốn hỏi nhé?"
MAX_CALLS = 3
ROUTER, TWO_STEP = "tool_router_only", "two_step"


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


def compose(raw: str, results: list[tuple[str, dict, dict]], users: list[str]) -> dict[str, Any]:
    """Câu cuối của tool_router_only: chỉ từ JSON (hoặc câu cố định khi không có công cụ) + cảnh báo an toàn."""
    q = users[-1] if users else ""
    text = render.direct([(n, r) for n, _, r in results], q) if results else render.no_tool(raw, q)
    out, added = guard.annotate("\n\n" + text, users, [r for *_, r in results])  # cảnh báo đứng riêng một đoạn, trước số liệu
    return {"answer": out.replace(" \n", "\n").strip(), "evidence_card": [evidence_card(*x) for x in results], "verified": True, "replaced": False, "violations": [], "warnings_added": added}


def run(src: Source, history: list[dict], llm: Callable[[list[dict], list[dict]], str], selected: str | None = None, mode: str = ROUTER) -> dict[str, Any]:
    return _run(src, history, llm, selected, mode) | {"mode": mode}


def _run(src: Source, history: list[dict], llm: Callable[[list[dict], list[dict]], str], selected: str | None, mode: str) -> dict[str, Any]:
    users = [m["content"] for m in history if m["role"] == "user"]
    if users and "active_fire" in guard.intents(users[-1]):  # khẩn cấp: không chờ LLM
        return {"answer": guard.EMERGENCY, "evidence_card": [], "verified": True, "replaced": False, "violations": [], "warnings_added": ["active_fire"], "corrections": []}
    seen, said = context.view(history) if mode == ROUTER else (history, users)
    msgs = [{"role": "system", "content": prompt.system(src.today, selected)}, *seen]
    first = llm(msgs, tools.TOOL_SCHEMAS)
    calls, notes = prepare(first, said, src.today, selected)
    if not calls and mode == ROUTER:
        return compose(first, [], users) | {"corrections": []}
    if not calls:
        return finish(first, [], users, src.today) | {"corrections": []}
    results = [(n, a if isinstance(a, dict) else {}, tools.call(src, n, a)) for n, a in calls]
    if mode == ROUTER:
        return compose(first, results, users) | {"corrections": notes}
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in results]})
    msgs += [{"role": "tool", "name": n, "content": prompt.dumps(r)} for n, _, r in results]
    return finish(llm(msgs, tools.TOOL_SCHEMAS), results, users, src.today) | {"corrections": notes}
