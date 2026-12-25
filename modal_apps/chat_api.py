"""App Modal RIÊNG cho trợ lý hỏi đáp: `vnfire-chat-api`. Không đụng app web `vnfire-web` và app bản tin `vnfire-v4-daily`.

    $env:MODAL_PROFILE = "phamngochung02122005"; $env:PYTHONUTF8 = "1"
    python modal_apps/chat_api.py upload <file.gguf>       # đưa GGUF lên volume riêng `vnfire-chat-model` (một lần)
    python -m modal deploy modal_apps/chat_api.py          # in ra địa chỉ; web dùng địa chỉ này theo mặc định, đổi bằng VITE_CHAT_API_URL khi build

Chế độ tool_router_only: LLM chỉ chọn công cụ, câu trả lời dựng từ JSON (xem services/assistant/engine.py).
Không ai hỏi thì không có container nào (min_containers=0) và không tốn tiền; sau câu cuối 120 s thì tắt.
Volume dữ liệu `vnfire-v4` được gắn CHỈ ĐỌC. Tối đa 1 container, nên giới hạn tốc độ trong bộ nhớ là đúng và chi phí có trần.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP_ROOT, PROFILE = "/root/app", "phamngochung02122005"
MODEL = "qwen25-1.5b-effbb0f6-Q4_K_M.gguf"
CPU, MEM = float(os.environ.get("CHAT_CPU", "4")), int(os.environ.get("CHAT_MEM", "4096"))
WEB_ORIGINS = ["https://phamngochung02122005--vnfire.us-east.modal.run", "https://phamngochung02122005--vnfire.modal.run", *(f"http://{h}:{p}" for h in ("localhost", "127.0.0.1") for p in (5173, 4173, 8000))]  # cổng QA ở máy: vite dev, vite preview, API kèm web
TAG, BIN_SHA = "b13710", "6ba5cdcfdaba4168a839c376a87619314eaa0fa2722d8e2653572556d8387c1c"

app = modal.App("vnfire-chat-api")
data = modal.Volume.from_name("vnfire-v4").read_only()
model = modal.Volume.from_name("vnfire-chat-model", create_if_missing=True)
_no = ["**/__pycache__/**", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("curl", "libgomp1")
    .run_commands(f"curl -sSfL -o /tmp/l.tgz https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/llama-{TAG}-bin-ubuntu-x64.tar.gz", f"echo '{BIN_SHA}  /tmp/l.tgz' | sha256sum -c -",
                  f"tar xzf /tmp/l.tgz -C /opt && mv /opt/llama-{TAG} /opt/llama && rm /tmp/l.tgz")
    .pip_install("numpy==2.4.6", "pandas==2.3.3", "pyarrow==23.0.1", "fastapi==0.136.1", "starlette==1.6.0", "pydantic==2.12.5", "pydantic-settings==2.13.1", "SQLAlchemy==2.0.49", "bcrypt==5.0.0",
                 "PyYAML==6.0.2", "Jinja2==3.1.6", "python-multipart==0.0.32")
    .env({"PYTHONUNBUFFERED": "1", "TZ": "Asia/Ho_Chi_Minh", "VNFIRE_ROOT": APP_ROOT, "VNFIRE_DATA": f"{APP_ROOT}/data", "PYTHONPATH": APP_ROOT, "CHAT_CPU": f"{CPU:g}", "CHAT_MEM": str(MEM)})
    .add_local_dir(str(ROOT / "services"), f"{APP_ROOT}/services", ignore=_no)
    .add_local_dir(str(ROOT / "vnfire"), f"{APP_ROOT}/vnfire", ignore=_no)
    .add_local_dir(str(ROOT / "ml_pipeline" / "core"), f"{APP_ROOT}/ml_pipeline/core", ignore=_no)
    .add_local_file(str(ROOT / "ml_pipeline" / "__init__.py"), f"{APP_ROOT}/ml_pipeline/__init__.py")
    .add_local_dir(str(ROOT / "configs"), f"{APP_ROOT}/configs")
    .add_local_file(str(ROOT / "reports/v6/stage2/eval_summary_canonical.json"), f"{APP_ROOT}/reports/v6/stage2/eval_summary_canonical.json")
    .add_local_file(str(ROOT / "data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet"), f"{APP_ROOT}/data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet")
)


@app.function(image=image, volumes={"/vol": data, "/model": model}, cpu=(CPU, CPU), memory=MEM, timeout=150, min_containers=0, max_containers=1, scaledown_window=120)
@modal.concurrent(max_inputs=16)
@modal.asgi_app(label="vnfire-chat")
def api():
    import threading

    from services.assistant.llama import Llama

    llm = Llama("/opt/llama/llama-server", f"/model/{MODEL}", threads=int(CPU), max_new=256)  # chỉ sinh lời gọi công cụ (dài nhất đo được: 82 token); nạp mô hình song song với pandas
    link = Path(APP_ROOT) / "data" / "v4"
    if not link.exists():
        link.symlink_to("/vol/data/v4", target_is_directory=True)
    os.chdir(APP_ROOT)
    from services.assistant import prompt, tools
    from services.assistant.server import create_app
    from services.assistant.source import Source
    from vnfire.config import today_vn

    warm = threading.Event()

    def heat() -> None:
        s = Source(today_vn())
        try:
            llm.wait()
            llm.warm(prompt.system(s.today))
        finally:
            warm.set()  # nạp cache hỏng thì vẫn phục vụ, chỉ chậm hơn ở câu đầu
        tools.call(s, "query_top_risk_areas", {"date_or_horizon": "ngày mai", "region_or_province": "cả nước"})
        tools.call(s, "lookup_historical_event", {"query_text": "Gia Lai"})

    threading.Thread(target=heat, daemon=True).start()

    def ask(messages, schemas, timeout=60.0):
        if not warm.wait(timeout):
            raise TimeoutError
        return llm(messages, schemas, timeout)

    return create_app(ask, lambda: Source(today_vn()), WEB_ORIGINS, warm.is_set)


if __name__ == "__main__":
    assert sys.argv[1:2] == ["upload"] and len(sys.argv) == 3, __doc__
    assert os.environ.get("MODAL_PROFILE") == PROFILE, f"Phải chạy với MODAL_PROFILE={PROFILE}"
    with model.batch_upload(force=True) as b:
        b.put_file(sys.argv[2], f"/{MODEL}")
    print("Đã tải lên", MODEL)
