"""One entry point for every v4 stage (runs identically on a laptop or inside Modal).

    python -m vnfire.pipeline --stages features,pools,train,evaluate
Stages:
  era5      download missing ERA5-Land fields from CDS (needs ~/.cdsapirc)
  cube      ERA5-Land -> daily base cube (VN dates)
  labels    FIRMS VIIRS points -> classified points + daily label cubes
  static    1 km static rasters (WorldCover/Hansen/DEM/OSM/WorldPop) + 0.10° aggregates
  features  derived daily feature cube + train-only climatologies
  pools     NWP forecast-error pools (Open-Meteo archive vs ERA5)
  train     fire_core / fire_nwp / rain_core
  evaluate  honest test report (reports/v4/EVALUATION_V4.md)
  events    backtest on documented real wildfires (press + Global Fire Atlas), 2024 ->
  downscale 1 km within-cell model + q-map
"""

from __future__ import annotations

import argparse
import time


def run(stages: list[str], quick: bool = False) -> None:
    t0 = time.perf_counter()
    for st in stages:
        ts = time.perf_counter()
        print(f"\n===== stage: {st} =====", flush=True)
        if st == "era5":
            from vnfire.ingest import era5_cds

            era5_cds.run(list(range(2000, 2027)), 1, None)
        elif st == "cube":
            from vnfire.ingest import era5_cube

            era5_cube.build()
        elif st == "labels":
            import numpy as np
            import pandas as pd

            from vnfire.ingest import firms
            from vnfire.ingest.era5_cube import BASE_DIR

            # archive points (re-classified only if missing) + NRT backfill after the archive ends
            if not firms.POINTS_PATH.is_file():
                firms.build()
            pts = firms.combined_points()
            dates = pd.DatetimeIndex(np.load(BASE_DIR / "dates.npy"))
            # labels may extend past the last weather day (FIRMS is faster than ERA5)
            last = max(dates[-1], pts["vn_date"].max())
            firms.rasterize_labels(pd.date_range(dates[0], last, freq="D"), _n_cells(), pts)
        elif st == "static":
            from vnfire.ingest import static_1km

            static_1km.build()
        elif st == "features":
            from vnfire.features import cube

            cube.build()
        elif st == "pools":
            from vnfire.features.nwp_error import build_pools_from_store
            from vnfire.features.samples import FeatureStore

            build_pools_from_store(FeatureStore())
        elif st == "train":
            from vnfire.models import train

            train.main(quick=quick)
        elif st == "select":  # champion/challenger per model on the validation year (see vnfire/models/release.py)
            from vnfire.models import release

            release.select_against_prev()
        elif st == "evaluate":
            from vnfire.eval import evaluate

            evaluate.evaluate()
        elif st == "events":
            from vnfire.eval import events

            events.run()
        elif st == "province":  # national vs per-province patrol shortlists (34 units, 2025)
            from vnfire.eval import province_policy

            province_policy.evaluate()
        elif st == "gwis":  # official CEMS/GWIS fire-danger indices (needs EWDS terms accepted)
            from vnfire.eval import gwis_compare

            gwis_compare.run()
        elif st == "downscale":
            from vnfire.models import downscale

            downscale.main()
        else:
            raise ValueError(st)
        print(f"===== {st} done in {time.perf_counter()-ts:.0f}s =====", flush=True)
    print(f"pipeline finished in {time.perf_counter()-t0:.0f}s", flush=True)


def _n_cells() -> int:
    from vnfire.grid import load_grid

    return len(load_grid())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="features,pools,train,evaluate")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run([s.strip() for s in a.stages.split(",") if s.strip()], a.quick)
