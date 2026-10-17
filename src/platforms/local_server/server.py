"""
src/platforms/local_server/server.py
------------------------------------
[Cụm Platforms > Local Server: Máy chủ web cục bộ]
Phục vụ ứng dụng Bản đồ Vệ tinh phong cách Windy.com trên máy cá nhân
hoặc triển khai lên hạ tầng máy chủ qua Uvicorn / FastAPI.
"""

from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
import json

from src.core.config.settings import WINDY_OUTPUT_DIR, CHECKPOINTS_DIR, RAW_DATA_DIR

app = FastAPI(
    title="Vietnam Wildfire Satellite Radar",
    description="Nền tảng Giám sát & Dự báo Cháy rừng Vệ tinh Viễn thám Việt Nam (Phong cách Windy.com)"
)


@app.get("/api/health")
def health():
    return {"status": "healthy", "service": "wildfire-satellite-radar"}


@app.get("/api/stats")
def get_stats():
    ckpt_file = CHECKPOINTS_DIR / "crawler_checkpoint_vietnam.json"
    if ckpt_file.exists():
        with open(ckpt_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "checkpoint_not_found"}


@app.get("/", response_class=HTMLResponse)
def index():
    map_file = WINDY_OUTPUT_DIR / "windy_satellite_vietnam.html"
    if map_file.exists():
        return map_file.read_text(encoding="utf-8")

    return """
    <!DOCTYPE html>
    <html>
    <head><title>Vietnam Wildfire Radar</title></head>
    <body style="background: #0b0f19; color: white; font-family: sans-serif; padding: 40px; text-align: center;">
        <h1>🔥 Vietnam Wildfire Satellite Radar</h1>
        <p>Bản đồ đang được chuẩn bị. Hãy chạy lệnh: <code>python apps/cli/run_visualize.py</code> để tạo bản đồ.</p>
    </body>
    </html>
    """
