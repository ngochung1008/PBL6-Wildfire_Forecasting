"""Grid 0.1° — v3 forecast-error pools (local CPU): archived Open-Meteo forecasts 2024 (64 cells, leads 1–3, incl.
solar radiation) minus ERA5-Land truth from the cube → residual records for training-time error injection.

Same schema as vnfire nwp_error.build_pools (+ res_srad), so 07_g010_v3_final_modal.Injector can draw joint errors
conditioned on (lead, dry season, truth-rain bin). Only 2024 rows are used (the real Test is never touched here).
Run: PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/06b_build_error_pools_v3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.nwp_error import RAIN_BINS  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402

NWP_DIR = ROOT / "data" / "v4" / "interim" / "nwp"
SRC = NWP_DIR / "openmeteo_prevruns_v3_64cells.parquet"
OUT = NWP_DIR / "error_pools_v3_2024.parquet"
VARS = ("t_max", "rh_min", "vpd13", "wind_max", "rain24", "srad")


def main() -> None:
    store = FeatureStore(mmap=True)
    f = pd.read_parquet(SRC)
    f["date"] = pd.to_datetime(f["date"])
    f = f[(f["date"] >= "2024-01-01") & (f["date"] <= "2024-12-31") & f["lead"].between(1, 3)].dropna(subset=list(VARS)).copy()
    di = (f["date"] - store.dates[0]).dt.days.to_numpy()
    c = f["cell_idx"].to_numpy()
    for v in VARS:
        f[f"truth_{v}"] = np.asarray(store.F[v][di, c], dtype=np.float32)
        f[f"res_{v}"] = f[v] - f[f"truth_{v}"]
    f["month"] = f["date"].dt.month
    f["dry_season"] = f["month"].isin([11, 12, 1, 2, 3, 4]).astype(np.int8)
    f["rain_bin"] = np.digitize(f["truth_rain24"], RAIN_BINS[1:-1])
    f = f.dropna()
    f.to_parquet(OUT, index=False)
    old = pd.read_parquet(NWP_DIR / "error_pools_2024.parquet")
    summ = {}
    for name, d in (("v2_16cells", old[old["lead"] <= 3]), ("v3_64cells", f)):
        summ[name] = {int(k): {"n": int(len(g)), "rmse_t_max": round(float(np.sqrt((g["res_t_max"] ** 2).mean())), 3),
                               "rmse_rh_min": round(float(np.sqrt((g["res_rh_min"] ** 2).mean())), 3),
                               "rain_corr": round(float(np.corrcoef(g["rain24"], g["truth_rain24"])[0, 1]), 3),
                               **({"rmse_srad": round(float(np.sqrt((g["res_srad"] ** 2).mean())), 3),
                                   "srad_corr": round(float(np.corrcoef(g["srad"], g["truth_srad"])[0, 1]), 3),
                                   "srad_bias": round(float(g["res_srad"].mean()), 3)} if "res_srad" in g else {})}
                       for k, g in d.groupby("lead")}
    summ["cells"] = int(f["cell_idx"].nunique())
    (NWP_DIR / "error_pools_v3_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[pools v3] {len(f):,} records, {summ['cells']} cells -> {OUT}\n{json.dumps(summ, indent=1, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
