"""v5: thí nghiệm + huấn luyện trên tài khoản Modal HUẤN LUYỆN (không phải tài khoản chạy web/bản tin).

Luôn chỉ định profile bằng biến môi trường, KHÔNG đổi profile mặc định (profile mặc định = tài khoản deploy):
    $env:MODAL_PROFILE="ngocthaodn0109"            # PowerShell;  Git Bash: MODAL_PROFILE=ngocthaodn0109 modal ...
    modal run modal_apps/train_v5.py::upload                         # 1 lần: đưa cube đặc trưng (~5,5 GB) từ máy lên
    modal run modal_apps/train_v5.py::experiments --quick            # chạy thử rẻ (~$0,05)
    modal run --detach modal_apps/train_v5.py::experiments           # 6 thí nghiệm song song + trộn
    modal run modal_apps/train_v5.py::fetch_experiments              # tải kết quả về reports/v5/exp
    modal run --detach modal_apps/train_v5.py::final                 # huấn luyện bản phát hành + đánh giá
    modal run modal_apps/train_v5.py::download                       # tải mô hình + báo cáo về models/v5, reports/v5/release

Giá (modal.com/pricing, 12/2026): CPU $0.0000131/nhân/giây, RAM $0.00000222/GiB/giây.
  8 nhân + 32 GiB ≈ $0.63/giờ · 16 nhân + 64 GiB ≈ $1.27/giờ. Mọi hàm có timeout cứng để chặn chi phí tối đa.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOL_NAME = "vnfire-v5"
TZ = "Asia/Ho_Chi_Minh"
app = modal.App("vnfire-v5-train")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

RATE_CORE_S = 0.0000131
RATE_GIB_S = 0.00000222

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==2.4.6", "pandas==3.1.2", "pyarrow==26.0.1", "scipy==1.17.1", "scikit-learn==1.9.1", "lightgbm==4.7.0",
        "joblib==1.6.0", "matplotlib>=3.8", "pyyaml==6.0.5", "requests==2.34.2",
    )
    .env({
        "VNFIRE_ROOT": "/root",
        "VNFIRE_DATA": "/vol/data",
        "VNFIRE_MODELS": "/vol/models/v4",
        "VNFIRE_REPORTS": "/vol/reports/v4",
        "PYTHONUNBUFFERED": "1",
        "TZ": TZ,
    })
    .add_local_dir(str(ROOT / "configs"), "/root/configs")
    .add_local_python_source("vnfire")
)

# chỉ những gì huấn luyện / đánh giá cần (cube đã dựng sẵn ở máy -> không phải tải lại ERA5, không cần secret CDS)
UPLOADS: list[str] = [
    "data/v4/cube/feat",
    "data/v4/cube/labels",
    "data/v4/interim/firms_points.parquet",
    "data/v4/interim/modis_points.parquet",
    "data/v4/interim/legacy_v3_weather_risk.parquet",
    "data/v4/interim/nwp/openmeteo_prevruns_calib_2024.parquet",
    "data/v4/interim/nwp/openmeteo_prevruns_valid_2025_2026.parquet",
    "data/v4/static/static_010_from_1km.parquet",
    "data/v4/static/cell_province.parquet",
    "data/v4/static/cell_province_osm.parquet",
    "data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet",
    "data/04_weather_risk_forecasting/processed/static_human_grid_010.parquet",
    "data/04_weather_risk_forecasting/processed/_cache_climatology_010_pre2023.parquet",
    "data/04_weather_risk_forecasting/raw/climate/oni.data",
    "data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.parquet",
    "models/v4",    # bản v4.2 đang chạy: để so sánh (select) và làm v4_prev
    "reports/v4",
]
SKIP_SUFFIX = (".lock", ".part")
SKIP_NAMES = {"feat_meta_only_bak"}


def _tz() -> None:
    os.environ["TZ"] = TZ
    time.tzset()


def cost(cores: float, gib: float, seconds: float) -> float:
    return seconds * (cores * RATE_CORE_S + gib * RATE_GIB_S)


@app.function(image=image, volumes={"/vol": vol}, cpu=8.0, memory=32768, timeout=2 * 3600)
def experiment(name: str, quick: bool = False) -> dict:
    _tz()
    vol.reload()
    t = time.time()
    from vnfire.models import experiments_v5 as e

    res = e.run_one(name, Path("/vol/reports/v5/exp" + ("_quick" if quick else "")), quick=quick)
    vol.commit()
    res["_cost_usd"] = round(cost(8, 32, time.time() - t), 3)
    return {k: res[k] for k in ("name", "elapsed_s", "_cost_usd")} | {"test_pr_auc": res["test"]["ranking"]["pr_auc"],
                                                                      "val_pr_auc": res["val"]["ranking"]["pr_auc"]}


@app.function(image=image, volumes={"/vol": vol}, cpu=4.0, memory=24576, timeout=3600)
def stack_fn(base: str, quick: bool = False) -> dict:
    _tz()
    vol.reload()
    t = time.time()
    from vnfire.models import experiments_v5 as e

    res = e.stack(Path("/vol/reports/v5/exp" + ("_quick" if quick else "")), base)
    vol.commit()
    return {"name": res["name"], "test_pr_auc": res["test"]["ranking"]["pr_auc"], "_cost_usd": round(cost(4, 24, time.time() - t), 3)}


@app.function(image=image, volumes={"/vol": vol}, cpu=16.0, memory=65536, timeout=4 * 3600)
def pipeline(stages: str, env: dict | None = None) -> dict:
    """Bản phát hành: các stage của vnfire.pipeline (pools, train, select, evaluate, events…) với cấu hình v5."""
    _tz()
    for k, v in (env or {}).items():
        os.environ[k] = str(v)
    vol.reload()
    t = time.time()
    from vnfire import pipeline as pl

    done = []
    for st in [s.strip() for s in stages.split(",") if s.strip()]:
        pl.run([st])
        vol.commit()
        done.append(st)
    return {"stages": done, "elapsed_s": round(time.time() - t), "_cost_usd": round(cost(16, 64, time.time() - t), 3)}


@app.function(image=image, volumes={"/vol": vol}, cpu=1.0, memory=2048, timeout=1800)
def snapshot(tag: str) -> str:
    import shutil

    vol.reload()
    done = []
    for kind in ("models", "reports"):
        src, prev = Path(f"/vol/{kind}/v4"), Path(f"/vol/{kind}/v4_prev")
        if prev.exists():
            shutil.rmtree(prev)
        shutil.copytree(src, prev)
        done.append(f"{src}->{prev}")
        if tag and not Path(f"/vol/{kind}/{tag}").exists():
            shutil.copytree(src, f"/vol/{kind}/{tag}")
    vol.commit()
    return "; ".join(done)


# ------------------------------------------------------------------------------------------------ máy cục bộ
def _remote_sizes(prefix: str) -> dict[str, int]:
    try:
        return {e.path.lstrip("/"): e.size for e in vol.listdir(f"/{prefix}", recursive=True)
                if e.type == modal.volume.FileEntryType.FILE}
    except Exception:  # noqa: BLE001
        return {}


@app.local_entrypoint()
def upload() -> None:
    todo: list[tuple[Path, str]] = []
    for rel in UPLOADS:
        p = ROOT / rel
        if not p.exists():
            print(f"  (bỏ qua, không có ở máy) {rel}")
            continue
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file() and x.suffix not in SKIP_SUFFIX
                                               and not (set(x.relative_to(ROOT).parts) & SKIP_NAMES)
                                               and "__pycache__" not in x.parts)
        have = _remote_sizes(rel if p.is_dir() else str(Path(rel).parent).replace("\\", "/"))
        for f in files:
            r = f.relative_to(ROOT).as_posix()
            if have.get(r) != f.stat().st_size:
                todo.append((f, r))
    total = sum(f.stat().st_size for f, _ in todo) / 1e6
    print(f"Tải lên {len(todo)} file, {total:,.0f} MB vào volume {VOL_NAME}", flush=True)
    failed = []
    for i, (f, r) in enumerate(todo, 1):
        for attempt in range(6):
            try:
                with vol.batch_upload(force=True) as b:
                    b.put_file(str(f), f"/{r}")
                print(f"  [{i}/{len(todo)}] {r} ({f.stat().st_size / 1e6:,.1f} MB)", flush=True)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  thử lại {attempt + 1} {r}: {str(exc)[:100]}", flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            failed.append(r)
    if failed:
        raise SystemExit(f"lỗi {len(failed)} file: {failed[:5]} -> chạy lại đúng lệnh này (file đã xong sẽ bỏ qua)")
    print("xong")


@app.local_entrypoint()
def experiments(names: str = "", quick: bool = False, stacks: str = "E0_base,E2_regfeat") -> None:
    from vnfire.models.experiments_v5 import EXPERIMENTS

    todo = [n for n in (names.split(",") if names else EXPERIMENTS) if n]
    limit = len(todo) * cost(8, 32, 2 * 3600)
    print(f"{len(todo)} thí nghiệm song song (8 nhân/32 GiB). Trần chi phí theo timeout: ${limit:.2f}", flush=True)
    spent = 0.0
    for r in experiment.map(todo, kwargs={"quick": quick}, return_exceptions=True):
        if isinstance(r, Exception):
            print(f"  LỖI: {r}", flush=True)
            continue
        spent += r["_cost_usd"]
        print(f"  {r}", flush=True)
    if "E3_cond" in todo:
        for b in [s for s in stacks.split(",") if s in todo]:
            r = stack_fn.remote(b, quick)
            spent += r["_cost_usd"]
            print(f"  {r}", flush=True)
    print(f"Chi phí ước tính lần chạy này: ${spent:.2f}")


@app.local_entrypoint()
def fetch_experiments(quick: bool = False) -> None:
    sub = "reports/v5/exp" + ("_quick" if quick else "")
    dst = ROOT / sub
    dst.mkdir(parents=True, exist_ok=True)
    for rel, size in _remote_sizes(sub).items():
        if rel.endswith(".json") or rel.endswith(".txt"):
            with open(ROOT / rel, "wb") as f:
                for chunk in vol.read_file(rel):
                    f.write(chunk)
            print(f"  {rel} ({size / 1e3:,.0f} kB)")


@app.local_entrypoint()
def final(stages: str = "pools,train,select,evaluate,events", tag: str = "v4_2", env_json: str = "{}", snap: bool = True) -> None:
    """Huấn luyện bản phát hành trên volume của tài khoản huấn luyện. env_json: cấu hình v5 (xem vnfire/models/train.py)."""
    env = json.loads(env_json)
    limit = cost(16, 64, 4 * 3600)
    print(f"stage: {stages} · cấu hình {env} · trần chi phí theo timeout ${limit:.2f}", flush=True)
    if "select" in stages and snap:  # --no-snap khi models/v4 trên volume đang dở dang (giữ nguyên v4_prev)
        print(snapshot.remote(tag), flush=True)
    r = pipeline.remote(stages, env)
    print(r)


@app.local_entrypoint()
def download(dst_models: str = "models/v5", dst_reports: str = "reports/v5/release") -> None:
    for remote, local in (("models/v4", dst_models), ("reports/v4", dst_reports)):
        for rel in _remote_sizes(remote):
            out = ROOT / local / Path(rel).relative_to(remote)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "wb") as f:
                for chunk in vol.read_file(rel):
                    f.write(chunk)
            print(f"  {rel} -> {out.relative_to(ROOT)}")
