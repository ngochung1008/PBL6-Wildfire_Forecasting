"""Build data + train + evaluate v4 on Modal (CPU 16 cores, 64 GB RAM). Safe to run with --detach.

From the project root:
    # full run: upload inputs, download ERA5-Land 00 UTC from CDS *inside Modal* (fast network), build the cube,
    # labels, features, NWP error pools, train and evaluate. Keeps running if you close the laptop.
    modal run --detach modal_apps/train_v4.py::main
    # only some stages (e.g. retrain after a code change). snapshot copies the current release to models/v4_prev
    # (+ models/<tag>), select keeps, per model, whichever release is better on the validation year (2024):
    modal run --detach modal_apps/train_v4.py::main --stages snapshot,train,select,evaluate,events --snapshot-tag v4_1
    modal run modal_apps/train_v4.py::main --stages train --quick            # smoke test
    # when it is finished, pull models + reports back into the repo:
    modal run modal_apps/train_v4.py::download

CDS credentials: uses your existing Modal secret ``cds-api`` (variables CDS_URL / CDS_KEY); nothing is copied.
Logs: Modal dashboard -> Apps -> vnfire-v4-train (times printed in Vietnam time).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOL_NAME = "vnfire-v4"
TZ = "Asia/Ho_Chi_Minh"
app = modal.App("vnfire-v4-train")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
CDS_SECRET = os.environ.get("VNFIRE_CDS_SECRET", "cds-api")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==2.4.6", "pandas==3.1.2", "pyarrow==26.0.1", "scipy==1.17.1", "scikit-learn==1.9.1", "lightgbm==4.7.0",
        "joblib==1.6.0", "matplotlib>=3.8", "pyyaml==6.0.5", "requests==2.34.2", "rasterio==1.4.4",
        "xarray==2026.9.0", "netCDF4==1.7.5.1.post1", "h5netcdf==1.9.0", "cdsapi==0.7.7",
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

# local path (relative to repo) -> path inside the volume. Files already present with the same size are skipped.
UPLOADS: list[tuple[str, str]] = [
    # legacy ERA5-Land 06/09 UTC yearly files (2.6 GB, uploaded once)
    ("data/04_weather_risk_forecasting/raw/era5_land_2000_2026", "data/04_weather_risk_forecasting/raw/era5_land_2000_2026"),
    ("data/v4/raw/era5_land_00utc", "data/v4/raw/era5_land_00utc"),
    ("data/v4/raw/era5_land_0609utc", "data/v4/raw/era5_land_0609utc"),
    ("data/v4/cube/base", "data/v4/cube/base"),
    ("data/v4/cube/labels", "data/v4/cube/labels"),
    ("data/v4/interim/firms_points.parquet", "data/v4/interim/firms_points.parquet"),
    ("data/v4/interim/firms_nrt_points.parquet", "data/v4/interim/firms_nrt_points.parquet"),
    ("data/v4/interim/modis_points.parquet", "data/v4/interim/modis_points.parquet"),          # v4.2 aux features
    ("data/v4/interim/modis_nrt_points.parquet", "data/v4/interim/modis_nrt_points.parquet"),
    ("data/v4/interim/nwp/openmeteo_prevruns_calib_2024.parquet", "data/v4/interim/nwp/openmeteo_prevruns_calib_2024.parquet"),
    ("data/v4/interim/nwp/openmeteo_prevruns_valid_2025_2026.parquet", "data/v4/interim/nwp/openmeteo_prevruns_valid_2025_2026.parquet"),
    ("data/v4/interim/legacy_v3_weather_risk.parquet", "data/v4/interim/legacy_v3_weather_risk.parquet"),
    ("data/v4/static/static_010_from_1km.parquet", "data/v4/static/static_010_from_1km.parquet"),
    ("data/v4/static/cell_province.parquet", "data/v4/static/cell_province.parquet"),
    ("data/v4/static/pixels_1km.parquet", "data/v4/static/pixels_1km.parquet"),
    ("data/v4/static/pixel_q_1km.parquet", "data/v4/static/pixel_q_1km.parquet"),
    ("models/v4/downscale_1km.txt", "models/v4/downscale_1km.txt"),
    ("reports/v4/downscale_1km.json", "reports/v4/downscale_1km.json"),
    ("data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet",
     "data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet"),
    ("data/04_weather_risk_forecasting/processed/static_human_grid_010.parquet",
     "data/04_weather_risk_forecasting/processed/static_human_grid_010.parquet"),
    ("data/04_weather_risk_forecasting/processed/_cache_climatology_010_pre2023.parquet",
     "data/04_weather_risk_forecasting/processed/_cache_climatology_010_pre2023.parquet"),
    ("data/04_weather_risk_forecasting/raw/climate/oni.data", "data/04_weather_risk_forecasting/raw/climate/oni.data"),
    ("data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.parquet",
     "data/05_multimodal_fusion/events/vietnam_real_wildfire_catalog_2000_2026.parquet"),
]

DOWNLOADS: list[str] = [
    "models/v4",
    "reports/v4",
    "models/v4_prev",
    "reports/v4_prev",
    "data/v4/cube/feat/meta.json",
    "data/v4/cube/labels/label_sensor.npy",
    "data/v4/cube/labels/label_valid.npy",
    "data/v4/interim/nwp/nwp_error_summary_2024.json",
]


def _tz() -> None:
    import time

    os.environ["TZ"] = TZ
    time.tzset()


@app.function(image=image, volumes={"/vol": vol}, secrets=[modal.Secret.from_name(CDS_SECRET)],
              cpu=2.0, memory=8192, timeout=24 * 3600)
def era5_download(workers: int = 2) -> list[str]:
    """ERA5-Land 00 UTC (2000->now) + 06/09 UTC for the months after the legacy archive; commit after every file."""
    import concurrent.futures as cf
    from datetime import date

    _tz()
    from vnfire.ingest import era5_cds

    for p in list(era5_cds.OUT_00.glob("*.lock")) + list(era5_cds.OUT_0609.glob("*.lock")):
        p.unlink(missing_ok=True)  # stale locks from an interrupted container
    jobs = era5_cds.build_jobs(list(range(2000, 2027)), include_0609_after=date(2026, 11, 1))
    print(f"[era5] {len(jobs)} CDS requests", flush=True)
    out = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(era5_cds._retrieve, req, path) for req, path in jobs]
        for f in cf.as_completed(futs):
            r = f.result()
            out.append(r)
            print(f"[era5] {r}", flush=True)
            vol.commit()
    return out


@app.function(image=image, volumes={"/vol": vol}, cpu=16.0, memory=65536, timeout=60 * 60 * 20,
              secrets=[modal.Secret.from_name(CDS_SECRET)])  # key only used by the gwis stage (EWDS)
# Long full-chain runs were preempted 3x on 16/12/2026; add nonpreemptible=True (3x CPU/RAM price) if that recurs.
def pipeline(stages: str, quick: bool = False) -> str:
    _tz()
    vol.reload()
    from vnfire import pipeline as pl

    done = []
    for st in [s.strip() for s in stages.split(",") if s.strip()]:
        pl.run([st], quick=quick)
        vol.commit()  # persist after every stage -> a crash never loses finished work
        done.append(st)
    return f"finished stages: {done}"


@app.function(image=image, volumes={"/vol": vol}, cpu=1.0, memory=2048, timeout=1800)
def snapshot(tag: str = "") -> str:
    """Before retraining: copy the release being replaced to models|reports/v4_prev (always refreshed; the
    champion/challenger step and the report compare against it) and, if ``tag`` is given, to models|reports/<tag>
    (kept forever, never overwritten)."""
    import shutil

    vol.reload()
    done = []
    for kind in ("models", "reports"):
        src = Path(f"/vol/{kind}/v4")
        prev = Path(f"/vol/{kind}/v4_prev")
        if prev.exists():
            shutil.rmtree(prev)
        shutil.copytree(src, prev)
        done.append(f"{src} -> {prev}")
        mp = prev / "meta.json"
        if kind == "models" and tag and mp.is_file():  # label releases trained before meta["release"] existed
            import json

            meta = json.loads(mp.read_text(encoding="utf-8"))
            if "release" not in meta:
                meta["release"] = tag.replace("_", ".")
                mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if tag and not Path(f"/vol/{kind}/{tag}").exists():
            shutil.copytree(src, f"/vol/{kind}/{tag}")
            done.append(f"{src} -> /vol/{kind}/{tag}")
    vol.commit()
    print("[snapshot] " + "; ".join(done), flush=True)
    return "; ".join(done)


def _remote_sizes(prefix: str) -> dict[str, int]:
    try:
        return {e.path.lstrip("/"): e.size for e in vol.listdir(f"/{prefix}", recursive=True)
                if e.type == modal.volume.FileEntryType.FILE}
    except Exception:  # noqa: BLE001 - path not on the volume yet
        return {}


def _upload() -> None:
    todo: list[tuple[Path, str]] = []
    for local, remote in UPLOADS:
        p = ROOT / local
        if not p.exists():
            print(f"  (skip, missing locally) {local}")
            continue
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file() and x.suffix not in (".lock", ".part"))
        have = _remote_sizes(remote) if p.is_dir() else _remote_sizes(str(Path(remote).parent).replace("\\", "/"))
        for f in files:
            rel = remote if p.is_file() else f"{remote}/{f.relative_to(p).as_posix()}"
            if have.get(rel) == f.stat().st_size:
                continue
            todo.append((f, rel))
    total = sum(f.stat().st_size for f, _ in todo) / 1e6
    print(f"Uploading {len(todo)} file(s), {total:,.0f} MB to volume {VOL_NAME}")
    import time

    failed = []
    for i, (f, rel) in enumerate(todo, 1):  # one file per batch + retries: a network drop never loses finished files
        for attempt in range(6):
            try:
                with vol.batch_upload(force=True) as batch:
                    batch.put_file(str(f), f"/{rel}")
                print(f"  [{i}/{len(todo)}] {rel} ({f.stat().st_size / 1e6:,.0f} MB)", flush=True)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  retry {attempt + 1} {rel}: {str(exc)[:100]}", flush=True)
                time.sleep(15 * (attempt + 1))
        else:
            failed.append(rel)
    if failed:
        raise SystemExit(f"upload failed for {len(failed)} file(s): {failed[:5]} -> rerun the same command")
    print("  upload done")


@app.function(image=image, volumes={"/vol": vol}, cpu=1.0, memory=2048, timeout=24 * 3600)
def orchestrate(stages: str, quick: bool = False, snapshot_tag: str = "") -> str:
    """Runs remotely, so the whole chain survives a closed laptop with ``modal run --detach``."""
    st = [s.strip() for s in stages.split(",") if s.strip()]
    if "snapshot" in st:  # e.g. --stages snapshot,train,evaluate,events
        snapshot.remote(snapshot_tag)
        st.remove("snapshot")
    if "era5" in st:
        for attempt in range(3):  # CDS hiccups: finished files are skipped on the retry
            res = era5_download.remote()
            bad = [r for r in res if r.startswith("FAIL")]
            print(f"[orchestrate] ERA5 attempt {attempt + 1}: {len(res) - len(bad)} ok, {len(bad)} failed", flush=True)
            if not bad:
                break
            print("\n".join(bad), flush=True)
        else:
            raise RuntimeError("ERA5 download incomplete after 3 attempts -> rerun later (progress is kept)")
        st.remove("era5")
    if not st:
        return "era5 only"
    call = pipeline.spawn(",".join(st), quick)
    print(f"[orchestrate] pipeline spawned: {call.object_id}", flush=True)
    return call.get()


@app.local_entrypoint()
def upload() -> None:
    _upload()


@app.local_entrypoint()
def main(stages: str = "era5,cube,labels,features,pools,snapshot,train,select,evaluate,events", quick: bool = False, upload: bool = True,
         snapshot_tag: str = "") -> None:
    if upload:
        _upload()
    call = orchestrate.spawn(stages, quick, snapshot_tag)
    print(f"Spawned {call.object_id}; with --detach it keeps running after you disconnect.")
    print(call.get())


def _download_path(remote: str) -> None:
    entries = _remote_sizes(remote)
    paths = list(entries) or [remote]
    for rel in paths:
        dst = ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            for chunk in vol.read_file(rel):
                f.write(chunk)
        print(f"  downloaded {rel}")


@app.local_entrypoint()
def download() -> None:
    for remote in DOWNLOADS:
        try:
            _download_path(remote)
        except Exception as exc:  # noqa: BLE001
            print(f"  (skip) {remote}: {exc}")
