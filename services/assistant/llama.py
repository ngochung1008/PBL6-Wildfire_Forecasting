"""Chạy llama-server (GGUF) như tiến trình con và gọi qua HTTP nội bộ. Một luồng hỏi, greedy, giống lúc chấm."""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from services.assistant.chatml import render_prompt


class LlmError(RuntimeError):
    """LLM không trả lời được (chưa sẵn sàng, quá giờ, tiến trình chết)."""


class Llama:
    def __init__(self, binary: str, gguf: str, threads: int, port: int = 8081, extra: tuple[str, ...] = (), max_new: int = 640) -> None:
        self.url, self.max_new = f"http://127.0.0.1:{port}", max_new
        self.log = Path(tempfile.gettempdir()) / "llama.log"
        self.p = subprocess.Popen([binary, "-m", gguf, "-c", "4096", "-np", "1", "-t", str(threads), "-tb", str(threads), "--host", "127.0.0.1", "--port", str(port), "--no-webui", *extra],
                                  stdout=subprocess.DEVNULL, stderr=self.log.open("w"))

    def alive(self) -> bool:
        return self.p.poll() is None

    def wait(self, timeout: float = 90.0) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if not self.alive():
                raise LlmError("llama-server đã dừng: " + self.log.read_text(errors="replace")[-800:])
            try:
                if urllib.request.urlopen(self.url + "/health", timeout=1).status == 200:
                    return
            except (urllib.error.URLError, OSError):
                time.sleep(0.05)
        raise LlmError("llama-server không sẵn sàng kịp")

    def complete(self, prompt: str, n: int | None = None, timeout: float = 60.0) -> dict:
        b = json.dumps({"prompt": prompt, "n_predict": n or self.max_new, "temperature": 0, "cache_prompt": True}).encode()
        try:
            r = urllib.request.urlopen(urllib.request.Request(self.url + "/completion", b, {"Content-Type": "application/json"}), timeout=timeout)
            return json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError) as e:  # HTTPError và timeout đều nằm trong đây
            raise LlmError(f"{type(e).__name__}: {e}") from e

    def warm(self, system: str) -> None:
        """Nạp sẵn phần đầu chung (system + 4 công cụ, ~810 token) để câu đầu không phải đọc lại."""
        self.complete(render_prompt([{"role": "system", "content": system}]).rsplit("<|im_start|>assistant", 1)[0], 1)

    def __call__(self, messages: list[dict], tools: list[dict], timeout: float = 60.0) -> str:
        return self.complete(render_prompt(messages, tools), timeout=timeout)["content"].strip()

    def close(self) -> None:
        if self.alive():
            self.p.kill()
