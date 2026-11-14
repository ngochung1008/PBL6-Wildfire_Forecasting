"""src/backend/main.py
-------------------
Điểm khởi chạy ứng dụng FastAPI doanh nghiệp cho hệ thống Dự báo Cháy rừng B2B.

Thành phần tích hợp:
- Lifespan startup warm-up: xác thực SHA-256 manifest, nạp GeoJSON 460 ô và `dataset.parquet`.
- Middleware: CORS cho client web và GZip cho phản hồi bản đồ 460 ô lưới.
- Routers: `/api/v1/forecast/*`, `/api/v1/assets/intersect`, `/api/v1/system/*`.
- Static serving an toàn cho `src/frontend/` nếu thư mục giao diện đã được tạo.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from src.backend.api.forecast_routes import router as forecast_router
from src.backend.api.system_routes import router as system_router
from src.backend.core.model_registry import get_model_bundle
from src.backend.services.forecast.data_loader import get_base_dataset
from src.backend.services.forecast.geo_utils import get_grid_spatial_index
from src.core.config.settings import PROJECT_ROOT

FRONTEND_DIR = PROJECT_ROOT / "src" / "frontend"


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Nạp trước và xác thực mô hình + dữ liệu khi máy chủ khởi động."""
    get_model_bundle()
    get_grid_spatial_index()
    get_base_dataset()
    yield


def create_app() -> FastAPI:
    """Khởi tạo và cấu hình thực thể FastAPI hoàn chỉnh."""
    app = FastAPI(
        title="PBL6 Vietnam Wildfire Forecasting B2B API",
        description=(
            "API dự báo nguy cơ cháy rừng ngày mai (1-day horizon) trên 460 ô lưới 0.25° Việt Nam, "
            "tích hợp giải thích TreeSHAP, cảnh báo lân cận 30km và giao cắt tài sản GeoJSON."
        ),
        version="1.0.0",
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    app.include_router(forecast_router)
    app.include_router(system_router)

    if FRONTEND_DIR.is_dir() and (FRONTEND_DIR / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
    else:

        @app.get("/", tags=["Root"])
        def read_root() -> Dict[str, object]:
            """Thông tin dịch vụ khi chưa có tệp tĩnh tại `src/frontend/`."""
            return {
                "service": "PBL6 Vietnam Wildfire Forecasting B2B API",
                "status": "running",
                "docs_url": "/docs",
                "endpoints": {
                    "daily_forecast": "/api/v1/forecast/daily?date=YYYY-MM-DD",
                    "cell_detail": "/api/v1/forecast/cell/{grid_id}?date=YYYY-MM-DD",
                    "asset_intersect": "/api/v1/assets/intersect",
                    "system_audit": "/api/v1/system/audit",
                    "system_health": "/api/v1/system/health",
                },
            }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.backend.main:app", host="0.0.0.0", port=8000, reload=False)

