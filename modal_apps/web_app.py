"""VNFire web (API FastAPI + giao diện React đã build) chạy trên Modal.

    modal deploy modal_apps/web_app.py     # deploy (in ra URL công khai *.modal.run)
    modal serve  modal_apps/web_app.py     # chạy thử, tự nạp lại khi sửa code

Trước khi deploy phải build web: `npm --prefix apps/web run build` (API phục vụ apps/web/dist).

Dữ liệu:
- v4 (bản tin hằng ngày, cube đặc trưng, điểm cháy, mô hình v4) đọc thẳng từ volume `vnfire-v4` mà app
  `vnfire-v4-daily` ghi mỗi ngày, nên web luôn có bản tin mới nhất, không cần đồng bộ từ máy.
- v3 và mô hình xác minh (khói, cảm biến, fusion) là các file nhỏ đóng vào image (~650 MB), đúng danh sách
  file API thực sự đọc (đo bằng audit hook khi bấm qua toàn bộ trang).
- Báo cáo `reports/` đóng vào image (bản ở máy là bản chuẩn dùng trong báo cáo).

Secret:
- `vnfire-web`: FIRMS_MAP_KEY (chế độ LIVE của trang v3).
- `vnfire-auth`: JWT_SECRET_KEY, VNFIRE_ADMIN_USERNAME, VNFIRE_ADMIN_EMAIL, VNFIRE_ADMIN_PASSWORD, VNFIRE_ADMIN_GATE.

Tài khoản và điểm quan tâm: SQLite ở volume riêng `vnfire-auth-db` (/data/auth). Chỉ chạy một container để không có hai bản ghi đè nhau.

Mở/khoá khu Kiểm định: gạt công tắc ở trang Quản trị tài khoản, có hiệu lực ngay và được ưu tiên hơn biến môi trường.
Chỉ khi chưa ai gạt công tắc đó thì biến dưới đây mới có tác dụng (PowerShell):
    $env:VNFIRE_ADMIN_GATE='off'; modal deploy modal_apps/web_app.py; Remove-Item Env:VNFIRE_ADMIN_GATE
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = "/root/app"
app = modal.App("vnfire-web")
vol = modal.Volume.from_name("vnfire-v4")
auth_vol = modal.Volume.from_name("vnfire-auth-db", create_if_missing=True)
AUTH_DIR = "/data/auth"

# File v3/xác minh mà API đọc (ngoài data/v4, models/v4 lấy từ volume).
BAKED_FILES = [
    "configs/model_registry.yaml",
    "data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet",
    "data/01_forest_segmentation/processed/subgrid_0025_forest_fuel.parquet",
    "data/02a_smoke_detection/processed/fasdd_unified/images/test/syn_test_000_smoke.jpg",
    "data/02a_smoke_detection/processed/fasdd_unified/images/test/syn_test_001_fire.jpg",
    "data/02a_smoke_detection/processed/fasdd_unified/images/train/hardneg_train_001_mountain_fog.jpg",
    "data/02b_smoke_sensor_aerosol/processed/cams_aerosol_daily_010.parquet",
    "data/04_weather_risk_forecasting/processed/_cache_climatology_010_pre2023.parquet",
    "data/04_weather_risk_forecasting/processed/static_human_grid_010.parquet",
    "data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.json",
    "data/05_multimodal_fusion/processed/vietnam_2793_commercial_alerts.parquet",
    "data/processed/vietnam_grid_010_land.geojson",
    "models/forest_seg/forest_segformer_prod.pt",
    "models/fusion/metrics_fusion_010_prod.json",
    "models/fusion/metrics_fusion_prod.json",
    "models/fusion/multimodal_fusion_010_prod.joblib",
    "models/smoke_det/metrics_smoke_prod.json",
    "models/smoke_det/smoke_convnext_prod.pt",
    "models/smoke_det/smoke_yolo_prod.pt",
    "models/smoke_sensor/smoke_sensor_prod.joblib",
    "models/thermal_fire/metrics_thermal_010_prod.json",
    "models/thermal_fire/thermal_detector_010_prod.joblib",
    "models/weather_risk/metrics_weather_010_prod.json",
    "models/weather_risk/weather_forecaster_010_prod.joblib",
    "models/weather_risk/weather_temporal_dl_010.pt",
]

_IGNORE = ["**/__pycache__/**", "**/*.pyc"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.12.0", "torchvision==0.27.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        # cùng phiên bản với máy phát triển: mô hình joblib/pickle cần đúng scikit-learn/lightgbm
        "numpy==2.4.6", "pandas==2.3.3", "pyarrow==23.0.1", "scipy==1.16.2", "scikit-learn==1.7.2",
        "lightgbm==4.6.0", "catboost==1.2.10", "xgboost==3.2.0", "joblib==1.5.0",
        "fastapi==0.136.1", "uvicorn==0.42.0", "starlette==1.6.0", "pydantic==2.12.5", "pydantic-settings==2.13.1",
        "python-multipart==0.0.32", "SQLAlchemy==2.0.49", "bcrypt==5.0.0", "PyYAML==6.0.2", "requests==2.31.0",
        "httpx==0.28.1", "shapely==2.1.2", "geopandas==1.1.4", "rasterio==1.4.4", "xarray==2026.7.0",
        "pillow==11.3.0", "opencv-python-headless==4.14.0.94", "timm==1.0.27", "ultralytics==8.4.191",
    )
    .env({
        "APP_ENV": "production",
        "DATABASE_URL": f"sqlite:///{AUTH_DIR}/vnfire_auth.db",
        "PYTHONUNBUFFERED": "1",
        "TZ": "Asia/Ho_Chi_Minh",
        "VNFIRE_ROOT": APP_ROOT,
        "VNFIRE_DATA": f"{APP_ROOT}/data",
        "VNFIRE_MODELS": "/vol/models/v4",
        "VNFIRE_REPORTS": f"{APP_ROOT}/reports/v4",
        "YOLO_CONFIG_DIR": "/tmp/ultralytics",
    })
    .add_local_dir(str(ROOT / "services"), f"{APP_ROOT}/services", ignore=_IGNORE, copy=True)
    .add_local_dir(str(ROOT / "vnfire"), f"{APP_ROOT}/vnfire", ignore=_IGNORE, copy=True)
    .add_local_dir(str(ROOT / "ml_pipeline"), f"{APP_ROOT}/ml_pipeline", ignore=_IGNORE, copy=True)
    .add_local_dir(str(ROOT / "configs"), f"{APP_ROOT}/configs", copy=True)
    .add_local_dir(str(ROOT / "reports"), f"{APP_ROOT}/reports", ignore=["**/*.png", "v6/exp/**", "v6/lookup*/**", "v6/compare_friend/**"], copy=True)
)
for rel in BAKED_FILES:
    image = image.add_local_file(str(ROOT / rel), f"{APP_ROOT}/{rel}", copy=True)
# Giao diện để cuối: sửa web chỉ build lại lớp nhỏ này.
image = image.add_local_dir(str(ROOT / "apps" / "web" / "dist"), f"{APP_ROOT}/apps/web/dist")

_secret_names = [s for s in os.environ.get("VNFIRE_WEB_SECRETS", "vnfire-web,vnfire-auth").split(",") if s.strip()]
SECRETS = [modal.Secret.from_name(n.strip()) for n in _secret_names]
# Đặt VNFIRE_ADMIN_GATE ở máy lúc deploy thì ghi đè giá trị trong secret (secret đứng sau thắng), không phải sửa secret.
_gate = os.environ.get("VNFIRE_ADMIN_GATE", "").strip().lower()
if modal.is_local() and _gate:
    if _gate not in ("required", "off"):
        raise SystemExit("VNFIRE_ADMIN_GATE chỉ nhận required hoặc off")
    SECRETS.append(modal.Secret.from_dict({"VNFIRE_ADMIN_GATE": _gate}))


def _link_volume() -> None:
    """data/v4 trong app -> /vol/data/v4 (bản tin, cube, điểm cháy mới nhất của pipeline hằng ngày)."""
    import sys

    link = Path(APP_ROOT) / "data" / "v4"
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to("/vol/data/v4", target_is_directory=True)
    (Path(APP_ROOT) / "storage" / "cache").mkdir(parents=True, exist_ok=True)
    os.chdir(APP_ROOT)
    if APP_ROOT not in sys.path:
        sys.path.insert(0, APP_ROOT)


@app.function(
    image=image,
    volumes={"/vol": vol, AUTH_DIR: auth_vol},
    secrets=SECRETS,
    cpu=2.0,
    memory=8192,
    timeout=600,
    max_containers=1,  # SQLite chỉ được có một nơi ghi
    scaledown_window=600,  # tắt sau 10 phút không có ai: lần mở sau đọc bản tin mới nhất của volume
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(label="vnfire")
def web():
    _link_volume()
    from services.api.core.database import set_persist_hook
    from services.api.main import app as fastapi_app

    set_persist_hook(auth_vol.commit)

    return fastapi_app
