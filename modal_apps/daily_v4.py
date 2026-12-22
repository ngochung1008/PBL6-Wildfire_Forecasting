"""Daily wildfire forecast on Modal — schedules are in Vietnam time (Asia/Ho_Chi_Minh, UTC+7).

Schedules (deploy once, they then run every day by themselves):
  * 18:30 VN  daily_forecast   FIRMS NRT + Open-Meteo -> features -> forecasts leads 1..90 + 1 km pixels + verification
  * 07:15 VN  morning_verify   cheap: overnight S-NPP pass -> label update -> score earlier forecasts
  * 03:00 VN  era5_refresh     ERA5-Land from Copernicus CDS (replaces provisional Open-Meteo days; slow queue)

Secrets (keys never go into the code or git):
    * ``cds-api`` (already exists on Modal, variables CDS_URL / CDS_KEY) -> used by default for ERA5 (era5_cds._client).
    * optional FIRMS key, created by YOU in a terminal:
          modal secret create vnfire-firms FIRMS_MAP_KEY=<your FIRMS map key>
      then deploy with VNFIRE_SECRETS="cds-api,vnfire-firms". Without it the job uses FIRMS' public 7-day file.

Deploy / run:
    modal deploy modal_apps/daily_v4.py                       # activates the schedules
    modal run modal_apps/daily_v4.py::run_now                 # one forecast right now (as-of = latest complete day)
    modal run modal_apps/daily_v4.py::run_now --as-of 2026-12-14
    modal run modal_apps/daily_v4.py::fetch_latest            # copy the latest forecast into data/v4/predictions/

Prerequisite: the training app has filled the volume (modal run --detach modal_apps/train_v4.py).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("vnfire-v4-daily")
vol = modal.Volume.from_name("vnfire-v4", create_if_missing=True)
TZ = "Asia/Ho_Chi_Minh"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==2.4.6", "pandas==3.1.2", "pyarrow==26.0.1", "scipy==1.17.1", "scikit-learn==1.9.1", "lightgbm==4.7.0",
        "joblib==1.6.0", "pyyaml==6.0.5", "requests==2.34.2", "rasterio==1.4.4", "xarray==2026.9.0", "netCDF4==1.7.5.1.post1", "h5netcdf==1.9.0", "cdsapi==0.7.7",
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

_names = os.environ.get("VNFIRE_SECRETS", "cds-api")
SECRETS = [modal.Secret.from_name(n.strip()) for n in _names.split(",") if n.strip()]


def _tz() -> None:
    import time

    os.environ["TZ"] = TZ
    time.tzset()


@app.function(image=image, volumes={"/vol": vol}, secrets=SECRETS, cpu=8.0, memory=49152, timeout=3 * 3600,
              schedule=modal.Cron("30 18 * * *", timezone=TZ), retries=1)
def daily_forecast(as_of: str | None = None) -> dict:
    _tz()
    vol.reload()
    from vnfire.ops import daily
    from vnfire.ops.notify import notify

    try:
        return daily.run(as_of=as_of)
    except Exception as exc:
        notify(f"Dự báo hằng ngày LỖI (as-of {as_of or 'hôm nay'}): {exc!r}"[:1500], "ERROR")
        raise
    finally:
        vol.commit()


@app.function(image=image, volumes={"/vol": vol}, secrets=SECRETS, cpu=2.0, memory=16384, timeout=3600,
              schedule=modal.Cron("15 7 * * *", timezone=TZ))
def morning_verify() -> None:
    _tz()
    vol.reload()
    from vnfire.ops import daily
    from vnfire.ops.notify import notify

    try:
        daily.run(verify_only=True)
    except Exception as exc:
        notify(f"Chấm điểm buổi sáng LỖI: {exc!r}"[:1500], "ERROR")
        raise
    finally:
        vol.commit()


@app.function(image=image, volumes={"/vol": vol}, secrets=SECRETS, cpu=2.0, memory=16384, timeout=6 * 3600,
              schedule=modal.Cron("0 3 * * *", timezone=TZ))
def era5_refresh() -> None:
    _tz()
    vol.reload()
    from vnfire.ops import daily
    from vnfire.ops.notify import notify

    try:
        daily.refresh_era5()
    except Exception as exc:
        notify(f"Cập nhật ERA5 LỖI (bản tin vẫn chạy bằng Open-Meteo tạm tính): {exc!r}"[:1500], "WARN")
        raise
    finally:
        vol.commit()


@app.local_entrypoint()
def run_now(as_of: str = "") -> None:
    print(daily_forecast.remote(as_of or None).get("top_cells_lead1", [])[:10])


@app.local_entrypoint()
def fetch_latest() -> None:
    import json

    raw = b"".join(vol.read_file("data/v4/predictions/latest.json"))
    latest = json.loads(raw)
    as_of = latest["as_of"]
    dst = ROOT / "data" / "v4" / "predictions"
    (dst / as_of).mkdir(parents=True, exist_ok=True)
    (dst / "latest.json").write_bytes(raw)
    for name in ("cells.parquet", "pixels.parquet", "summary.json"):
        try:
            with open(dst / as_of / name, "wb") as f:
                for chunk in vol.read_file(f"data/v4/predictions/{as_of}/{name}"):
                    f.write(chunk)
            print("downloaded", as_of, name)
        except Exception as exc:  # noqa: BLE001
            print("skip", name, exc)
    try:
        with open(dst / "verification.csv", "wb") as f:
            for chunk in vol.read_file("data/v4/predictions/verification.csv"):
                f.write(chunk)
    except Exception:  # noqa: BLE001
        pass
