"""messages + 4 công cụ → chuỗi prompt cho Qwen2.5, chỉ cần jinja2 (không cần transformers khi phục vụ).

`chat_template.jinja` chép nguyên từ tokenizer đi kèm adapter; đổi khuôn này là đổi điều mô hình đã học.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

from services.assistant.tools import TOOL_SCHEMAS


@lru_cache(maxsize=1)
def _template():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **_: json.dumps(x, ensure_ascii=False)
    return env.from_string((Path(__file__).parent / "chat_template.jinja").read_text(encoding="utf-8"))


def render_prompt(messages: list[dict], tools: list[dict] | None = None) -> str:
    return _template().render(messages=messages, tools=TOOL_SCHEMAS if tools is None else tools, add_generation_prompt=True)
