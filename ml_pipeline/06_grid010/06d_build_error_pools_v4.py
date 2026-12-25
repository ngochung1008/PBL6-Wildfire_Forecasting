"""Grid 0.1° v4 — add forecast WIND-VECTOR errors to the v3 error pools (local CPU).

v3 pool rows (2024, 64 cells, leads 1–3: t_max, rh_min, vpd13, wind_max, rain24, srad residuals) are joined on
(date, lead, cell) with the Open-Meteo Previous-Runs wind forecasts (06c_fetch_openmeteo_wind_cloud.py) and the
ERA5-Land truth u/v at 13h and 16h (12_fetch_era5land_wind_soil.py) → res_u13, res_v13, res_u16, res_v16 (m/s).
One joint record per (date, lead, cell) keeps the correlation between the errors of all variables.
Cloud forecasts are NOT turned into residuals (no cloud truth in ERA5-Land; srad already carries the cloud signal).
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/06d_build_error_pools_v4.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.samples import FeatureStore  # noqa: E402

NWP = ROOT / "data" / "v4" / "interim" / "nwp"
EXTRA = ROOT / "data" / "v4" / "cube" / "extra"
SRC = NWP / "openmeteo_prevruns_v4_wind_cloud_64cells_to2024-12-31.parquet"
OUT = NWP / "error_pools_v4_2024.parquet"
W = ("u13", "v13", "u16", "v16")


def main() -> None:
    S = FeatureStore(mmap=True)
    pools = pd.read_parquet(NWP / "error_pools_v3_2024.parquet")
    fc = pd.read_parquet(SRC)
    fc["date"] = pd.to_datetime(fc["date"])
    m = pools.merge(fc[["date", "lead", "cell_idx", *W]], on=["date", "lead", "cell_idx"], how="inner")
    t = np.array([S.date_index(d) for d in m["date"]])
    c = m["cell_idx"].to_numpy()
    for v in W:
        truth = np.load(EXTRA / f"{v}.npy", mmap_mode="r")[t, c]
        m[f"truth_{v}"] = truth
        m[f"res_{v}"] = m[v] - truth
    m = m.dropna(subset=[f"res_{v}" for v in W])
    m.to_parquet(OUT, index=False)
    summ = {"rows": len(m), "v3_rows": len(pools), "cells": int(m["cell_idx"].nunique())}
    for k in (1, 2, 3):
        d = m[m["lead"] == k]
        sp_f, sp_t = np.hypot(d["u13"], d["v13"]), np.hypot(d["truth_u13"], d["truth_v13"])
        ang = np.degrees(np.arctan2(d["u13"] * d["truth_v13"] - d["v13"] * d["truth_u13"], d["u13"] * d["truth_u13"] + d["v13"] * d["truth_v13"]))
        ok = (sp_t > 2) & (sp_f > 2)
        summ[f"lead{k}"] = {"rmse_u13": round(float(np.sqrt((d["res_u13"] ** 2).mean())), 2),
                            "rmse_v13": round(float(np.sqrt((d["res_v13"] ** 2).mean())), 2),
                            "corr_u13": round(float(np.corrcoef(d["u13"], d["truth_u13"])[0, 1]), 3),
                            "corr_v13": round(float(np.corrcoef(d["v13"], d["truth_v13"])[0, 1]), 3),
                            "dir_err_median_deg(both>2m/s)": round(float(np.median(np.abs(ang[ok]))), 1),
                            "speed_bias": round(float((sp_f - sp_t).mean()), 2)}
    (NWP / "error_pools_v4_2024.summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
