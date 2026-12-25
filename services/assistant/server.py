"""Endpoint HTTP của trợ lý. Không biết LLM chạy ở đâu: nhận `llm(messages, tools, timeout) -> str` và hàm mở `Source`.

  GET  /health  → {"status": "ready" | "starting", "as_of", ...}; web gọi khi mở khung chat để đánh thức máy
  POST /chat    {"messages": [{"role", "content"}, …]} → answer + evidence_card, corrections, replaced, warnings_added, verified, sec
Lỗi luôn là {"error": {"code", "message"}} với câu tiếng Việt hiển thị được; không lộ chi tiết nội bộ.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from typing import Any, Callable, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from services.assistant import engine
from services.assistant.llama import LlmError

log = logging.getLogger("vnfire.chat")
MAX_TURNS, MAX_CHARS = 7, 500
PER_IP, PER_ALL = ((8, 60), (60, 3600)), ((30, 60), (400, 3600))  # (số câu, giây)
BUDGET_S, MAX_WAITING = 60.0, 3


class Msg(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class Ask(BaseModel):
    messages: list[Msg] = Field(min_length=1, max_length=40)


class Limiter:
    """Cửa sổ trượt trong bộ nhớ. Đúng vì app chỉ có một container; máy tắt thì đếm lại từ đầu."""

    def __init__(self) -> None:
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def wait_s(self, ip: str, now: float | None = None) -> int:
        """0 = được hỏi (và đã tính lượt); > 0 = số giây phải đợi."""
        now = time.monotonic() if now is None else now
        with self.lock:
            for key, rules in ((ip, PER_IP), ("*", PER_ALL)):
                d = self.hits[key]
                while d and now - d[0] > max(w for _, w in rules):
                    d.popleft()
                for n, w in rules:
                    recent = [t for t in d if now - t <= w]
                    if len(recent) >= n:
                        return int(w - (now - recent[-n])) + 1
            for key in (ip, "*"):
                self.hits[key].append(now)
            if len(self.hits) > 5000:
                self.hits = defaultdict(deque, {k: v for k, v in self.hits.items() if v and now - v[-1] < 3600})
        return 0


def _err(code: str, message: str, status: int, **headers: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status, headers=headers)


def _ip(req: Request) -> str:
    """Proxy nối địa chỉ thật vào CUỐI X-Forwarded-For; phần đầu do người gọi tự ghi nên không tin."""
    x = req.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return x or (req.client.host if req.client else "?")


def history(ms: list[Msg]) -> list[dict]:
    """Vài lượt gần nhất, bắt đầu bằng câu người dùng; câu trợ lý cũ do trình duyệt gửi lại nên cắt ngắn."""
    out = [{"role": m.role, "content": m.content.strip()[: MAX_CHARS if m.role == "user" else 1200]} for m in ms[-MAX_TURNS:]]
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def create_app(llm: Callable[..., str], source: Callable[[], Any], origins: list[str], ready: Callable[[], bool] = lambda: True) -> FastAPI:
    app = FastAPI(title="VNFire chat", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"], expose_headers=["Retry-After"], max_age=600)
    lim, turn, waiting = Limiter(), threading.Lock(), threading.Semaphore(MAX_WAITING)

    @app.exception_handler(RequestValidationError)
    async def _bad(_: Request, __: RequestValidationError) -> JSONResponse:
        return _err("bad_request", "Câu hỏi không hợp lệ.", 422)

    @app.get("/health")
    def health() -> dict[str, Any]:
        s = source()
        return {"status": "ready" if ready() else "starting", "as_of": str(s.as_of), "forecast_to": str(s.horizon_end), "today": str(s.today)}

    @app.post("/chat")
    def chat(a: Ask, req: Request):
        if a.messages[-1].role != "user" or not a.messages[-1].content.strip():
            return _err("bad_request", "Câu cuối phải là câu hỏi của bạn.", 422)
        if len(a.messages[-1].content.strip()) > MAX_CHARS:
            return _err("too_long", f"Câu hỏi dài quá {MAX_CHARS} ký tự, bạn viết ngắn lại giúp nhé.", 422)
        if w := lim.wait_s(_ip(req)):
            return _err("rate_limited", f"Bạn hỏi hơi nhanh, vui lòng đợi {w} giây rồi hỏi tiếp.", 429, **{"Retry-After": str(w)})
        if not waiting.acquire(blocking=False):
            return _err("busy", "Trợ lý đang trả lời nhiều người, bạn thử lại sau vài giây nhé.", 503, **{"Retry-After": "10"})
        t0 = time.monotonic()
        try:
            def ask(messages: list[dict], tools: list[dict]) -> str:
                left = BUDGET_S - (time.monotonic() - t0)
                if left <= 1:
                    raise TimeoutError
                return llm(messages, tools, timeout=left)

            if not turn.acquire(timeout=BUDGET_S / 2):
                raise TimeoutError
            try:
                r = engine.run(source(), history(a.messages), ask)
            finally:
                turn.release()
            return r | {"sec": round(time.monotonic() - t0, 1)}
        except (TimeoutError, LlmError) as e:
            log.warning("LLM lỗi: %s", e)
            return _err("llm_timeout", "Trợ lý trả lời quá chậm hoặc đang khởi động lại. Bạn thử lại sau ít giây nhé.", 503, **{"Retry-After": "10"})
        except Exception:  # noqa: BLE001 — người dùng chỉ thấy câu chung, chi tiết nằm trong log
            log.exception("lỗi ngoài dự kiến")
            return _err("internal", "Trợ lý gặp lỗi. Các trang khác của VNFire vẫn dùng bình thường.", 500)
        finally:
            waiting.release()

    return app
