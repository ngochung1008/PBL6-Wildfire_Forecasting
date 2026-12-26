"""services/api/main.py
--------------------
Điểm khởi chạy ứng dụng FastAPI doanh nghiệp cho hệ thống Dự báo Cháy rừng B2B.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from ml_pipeline.core.config.settings import PROJECT_ROOT
from services.api.core.config import allowed_origins, get_api_settings, is_production, jwt_secret
from services.api.core.database import init_db
from services.api.core.model_registry import get_model_bundle
from services.api.core.security import CLIENT_HEADER
from services.api.routers.account_routes import admin_router, bookmarks_router
from services.api.routers.assets import router as assets_router
from services.api.routers.auth import router as auth_router
from services.api.routers.forecast_routes import router as forecast_router
from services.api.routers.iot_routes import router as iot_router
from services.api.routers.shared2_routes import router as shared2_router
from services.api.routers.system_routes import router as system_router
from services.api.routers.lookup_routes import router as lookup_router
from services.api.routers.v4_routes import router as v4_router
from services.api.routers.verify_routes import router as verify_router
from services.api.services.forecast.data_loader import get_dataset_date_bounds
from services.api.services.forecast.geo_utils import get_grid_spatial_index

FRONTEND_DIST_DIR = PROJECT_ROOT / "apps" / "web" / "dist"
FRONTEND_DIR = FRONTEND_DIST_DIR if (FRONTEND_DIST_DIR / "index.html").is_file() else (PROJECT_ROOT / "apps" / "web")


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Khởi tạo DB, nạp và xác thực bộ mô hình Multi-Modal 0.10° + metadata dữ liệu khi máy chủ khởi động."""
    await run_in_threadpool(init_db)  # có thể lưu Volume (lệnh chặn), không chạy trên vòng lặp sự kiện
    get_model_bundle()
    get_grid_spatial_index()
    get_dataset_date_bounds()
    yield


def create_app() -> FastAPI:
    """Khởi tạo và cấu hình thực thể FastAPI hoàn chỉnh."""
    jwt_secret()  # production thiếu khoá đủ mạnh thì dừng ngay ở đây

    app = FastAPI(
        title="PBL6 Vietnam Wildfire Forecasting B2B API",
        description=(
            "API dự báo nguy cơ cháy rừng Multi-Modal AI Fusion trên 460 ô lưới 0.25° Việt Nam, "
            "tích hợp giải thích TreeSHAP, cảnh báo lân cận 30km và giao cắt tài sản GeoJSON."
        ),
        version="2.0.0",
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key", CLIENT_HEADER],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if is_production():
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        if request.url.path.startswith(("/api/v1/auth", "/api/v1/admin", "/api/v1/bookmarks")):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.include_router(auth_router)
    app.include_router(bookmarks_router)
    app.include_router(admin_router)
    app.include_router(assets_router)
    app.include_router(forecast_router)
    app.include_router(iot_router)
    app.include_router(system_router)
    app.include_router(v4_router)
    app.include_router(lookup_router)
    app.include_router(shared2_router)
    app.include_router(verify_router)

    if FRONTEND_DIR.is_dir() and (FRONTEND_DIR / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
    else:

        @app.get("/", tags=["Root"])
        def read_root() -> Dict[str, object]:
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

    cfg = get_api_settings()
    uvicorn.run("services.api.main:app", host=cfg.api_host, port=cfg.api_port, reload=False)
