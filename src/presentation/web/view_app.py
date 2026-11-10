"""
apps/web/view_app.py
--------------------
[Apps > Web: Trình chạy và xem trực tiếp bản đồ vệ tinh]
Khởi chạy máy chủ web cục bộ và tự động mở trình duyệt xem Bản đồ Vệ tinh Windy.

Cách chạy nhanh:
    python apps/web/view_app.py
"""

import sys
import os
import time
import webbrowser
import threading
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, HTTPServer

from src.core.config import PROJECT_ROOT
ROOT = PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import WINDY_OUTPUT_DIR


class CustomHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WINDY_OUTPUT_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()


def start_server(port=8000):
    map_file = WINDY_OUTPUT_DIR / "windy_satellite_vietnam.html"
    if not map_file.exists():
        print("[!] Chưa tìm thấy file bản đồ. Đang tự động biên dịch dữ liệu...")
        from src.presentation.cli.run_visualize import main as run_viz
        run_viz()

    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, CustomHandler)
    url = f"http://localhost:{port}/windy_satellite_vietnam.html"

    print("=" * 75)
    print("🔥 VIETNAM WILDFIRE SATELLITE RADAR (WINDY STYLE) ĐANG CHẠY!")
    print(f"👉 Địa chỉ truy cập: {url}")
    print("👉 Trình duyệt mặc định sẽ tự động mở trong giây lát...")
    print("👉 Nhấn Ctrl+C trong terminal này để dừng máy chủ.")
    print("=" * 75)

    # Tự động mở trình duyệt sau 1 giây
    def open_browser():
        time.sleep(1.2)
        webbrowser.open(url)

    threading.Thread(target=open_browser, daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Đã đóng máy chủ. Chúc bạn một ngày làm việc hiệu quả!")
        httpd.server_close()


if __name__ == "__main__":
    start_server(port=8000)
