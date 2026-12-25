"""Endpoint /chat: trả đúng trường, chặn đầu vào xấu, giới hạn tốc độ, CORS, lỗi sạch. LLM giả, dữ liệu thật."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "data" / "v4" / "lookup").is_dir() or not (ROOT / "data" / "v4" / "predictions").is_dir():
    pytest.skip("thiếu dữ liệu bản tin / hindcast", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from services.assistant import chatml, server  # noqa: E402
from services.assistant.llama import LlmError  # noqa: E402
from services.assistant.source import Source  # noqa: E402

WEB = "https://web.example"
CALL = '<tool_call>\n{"name": "query_location_risk", "arguments": {"location_text_or_latlon": "Gia Lai", "date_or_horizon": "ngày mai"}}\n</tool_call>'


def _client(*outs):
    it = iter(outs)

    def llm(messages, tools, timeout):
        assert timeout > 1
        x = next(it)
        if isinstance(x, Exception):
            raise x
        return x

    src = Source(date(2026, 12, 25))
    return TestClient(server.create_app(llm, lambda: src, [WEB]), raise_server_exceptions=False)


def _ask(c, q="Gia Lai ngày mai có cháy không?", **h):
    return c.post("/chat", json={"messages": [{"role": "user", "content": q}]}, headers=h)


def test_chat_returns_the_answer_and_every_transparency_field():
    r = _ask(_client(CALL, "Gia Lai ngày mai cháy 91,7%."))
    z = r.json()
    assert r.status_code == 200 and {"answer", "evidence_card", "corrections", "replaced", "warnings_added", "verified", "sec", "mode"} <= set(z)
    assert z["mode"] == "tool_router_only" and "91,7" not in z["answer"] and z["evidence_card"][0]["data"]["days"][0]["date"] == "2026-12-26"


@pytest.mark.parametrize("body", [{}, {"messages": []}, {"messages": [{"role": "system", "content": "x"}]}, {"messages": [{"role": "user", "content": ""}]}, {"messages": [{"role": "assistant", "content": "x"}]},
                                  {"messages": [{"role": "user", "content": "   "}]}, {"messages": [{"role": "user", "content": "a" * 501}]}])
def test_bad_input_is_a_clean_error_and_never_reaches_the_llm(body):
    r = _client().post("/chat", json=body)
    assert r.status_code == 422 and set(r.json()["error"]) == {"code", "message"}


@pytest.mark.parametrize("exc,status,code", [(LlmError("x"), 503, "llm_timeout"), (TimeoutError(), 503, "llm_timeout"), (ValueError("bí mật"), 500, "internal")])
def test_llm_failures_hide_internals(exc, status, code):
    r = _ask(_client(exc))
    assert r.status_code == status and r.json()["error"]["code"] == code and "bí mật" not in r.text


def test_rate_limit_is_per_caller_and_ignores_a_forged_first_hop():
    c = _client(*["Chào bạn."] * 40)
    n = server.PER_IP[0][0]
    got = [_ask(c, "xin chào", **{"X-Forwarded-For": f"9.9.9.{i}, 1.2.3.4"}).status_code for i in range(n + 1)]
    assert got == [200] * n + [429]
    r = _ask(c, "xin chào", **{"X-Forwarded-For": "1.2.3.4"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    assert _ask(c, "xin chào", **{"X-Forwarded-For": "5.6.7.8"}).status_code == 200


def test_limiter_frees_up_after_the_window():
    lim, (n, w) = server.Limiter(), server.PER_IP[0]
    assert [lim.wait_s("a", 0.0) for _ in range(n)] == [0] * n and lim.wait_s("a", 1.0) > 0 and lim.wait_s("a", w + 1.0) == 0


def test_cors_only_for_the_web_origin():
    c = _client()
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    assert c.options("/chat", headers={"Origin": WEB} | pre).headers["access-control-allow-origin"] == WEB
    assert "access-control-allow-origin" not in c.options("/chat", headers={"Origin": "https://evil.example"} | pre).headers


def test_errors_still_carry_cors_so_the_browser_can_read_them():
    r = _ask(_client(LlmError("x")), Origin=WEB)
    assert r.status_code == 503 and r.headers["access-control-allow-origin"] == WEB


def test_history_is_trimmed_and_starts_with_the_user():
    ms = [server.Msg(role=("user", "assistant")[i % 2], content=f"{i}" + "x" * 2000) for i in range(21)]
    h = server.history(ms)
    assert h[0]["role"] == "user" and h[-1]["content"].startswith("20") and len(h) <= server.MAX_TURNS and all(len(m["content"]) <= 1200 for m in h)


def test_prompt_template_matches_the_tokenizer_file():
    f = ROOT / "models/chat/qwen25-1.5b-effbb0f6/adapter/chat_template.jinja"
    if f.is_file():
        assert f.read_text(encoding="utf-8") == (ROOT / "services/assistant/chat_template.jinja").read_text(encoding="utf-8")
    t = chatml.render_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "Hỏi"}])
    assert t.startswith("<|im_start|>system\nS\n\n# Tools") and t.endswith("<|im_start|>user\nHỏi<|im_end|>\n<|im_start|>assistant\n") and json.dumps("Địa danh")[1:4] not in t
