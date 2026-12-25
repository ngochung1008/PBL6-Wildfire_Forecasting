"""Upload the 0.1° feature cube + the static tables FeatureStore needs to the Modal Volume (one-off, ~5.5 GB).

Layout on the volume mirrors the repo (`/vol/data/...`) so remote code runs with VNFIRE_DATA=/vol/data.
Run: env/Scripts/python.exe ml_pipeline/06_grid010/00_upload_cube_modal.py
"""

from __future__ import annotations

import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
VOL_NAME = "wildfire-g010-data"
FILES = [
    "data/01_forest_segmentation/processed/forest_model_predictions_grid_010.parquet",
    "data/04_weather_risk_forecasting/processed/static_human_grid_010.parquet",
    "data/04_weather_risk_forecasting/processed/_cache_climatology_010_pre2023.parquet",
    "data/v4/static/static_010_from_1km.parquet",
]
CUBE_DIR = "data/v4/cube/feat"


def main() -> None:
    t0 = time.time()
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    n = sum(1 for _ in (ROOT / CUBE_DIR).rglob("*") if _.is_file())
    print(f"[upload] {CUBE_DIR} ({n} files) + {len(FILES)} static tables -> volume '{VOL_NAME}' ...", flush=True)
    with vol.batch_upload(force=True) as b:
        b.put_directory(str(ROOT / CUBE_DIR), "/" + CUBE_DIR)
        for f in FILES:
            b.put_file(str(ROOT / f), "/" + f)
    print(f"[upload] DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
