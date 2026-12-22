"""scripts/v5_nwp_by_region.py — Chạy: PYTHONPATH=. python -X utf8 scripts/v5_nwp_by_region.py reports/v5/release/nwp_by_region.json
So recall theo vùng của fire_nwp (thời tiết dự báo mô phỏng, như evaluate) giữa v4.2 và v5, lead 1 và 3, test 2025→."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from vnfire.config import TEST_START, V4_INTERIM, PROJECT_ROOT
from vnfire.features.samples import FeatureStore
from vnfire.features.nwp_error import ErrorInjector
from vnfire.features.nwp_features import inject_nwp
from vnfire.models.forecaster import Forecaster
from vnfire.regions import region_names_of
store = FeatureStore(mmap=True)
regions = region_names_of(store.grid)
last = store.dates[-1]
out = {}
for tag, d in (("v4.2", "models/v4"), ("v5.0", "models/v5")):
    fc = Forecaster(PROJECT_ROOT / d).bind(store)
    for k in (1, 3):
        inj = ErrorInjector(pd.read_parquet(V4_INTERIM / "nwp" / "error_pools_2024.parquet"), seed=99)
        rows = store.full_grid_rows(TEST_START, last, k)
        p = np.empty(len(rows["y"]), np.float32)
        for i in range(0, len(p), 400_000):
            sl = slice(i, i + 400_000)
            Xn = store.make_X(rows["t0"][sl], rows["cell"][sl], rows["lead"][sl], nwp=inject_nwp(store, rows["t0"][sl], rows["cell"][sl], rows["lead"][sl], inj))
            p[sl] = fc.predict("fire_nwp", Xn, k)
        thr = fc.thresholds_for("fire_nwp", k, regions)[rows["cell"]]
        y = rows["y"].astype(bool); a = p >= thr; reg = regions[rows["cell"]]
        ndays = len(np.unique(rows["T"]))
        r = {"all": {"recall": round(float(a[y].mean()), 3), "precision": round(float(y[a].mean()), 3), "alerts_per_day": round(float(a.sum() / ndays), 1)}}
        for rn in pd.unique(regions):
            m = reg == rn
            r[rn] = {"recall": round(float(a[m & y].sum() / max(1, (m & y).sum())), 3), "alerts_per_day": round(float(a[m].sum() / ndays), 2),
                     "precision": round(float(y[m & a].mean()), 3) if (m & a).any() else None}
        out[f"{tag}/lead{k}"] = r
        print(tag, k, r["all"], "ĐB", r["Đông Bắc"], "BTB", r["Bắc Trung Bộ"], "TN", r["Tây Nguyên"], flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
