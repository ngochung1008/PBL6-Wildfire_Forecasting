"""D1/D2 bổ sung ($0, chỉ ĐỌC mô hình): điểm THÔ (trước isotonic) của fire_nwp v5.0 và v4.2, lead 1, toàn lưới.

Lý do: xác suất phục vụ sau isotonic chỉ có ~282 mức trên 1 triệu ô-ngày val → nhiều ô đồng hạng, PR-AUC/top-K bị
kéo xuống. Isotonic là hàm không giảm nên xếp hạng theo điểm thô = xếp hạng phục vụ + phá hoà bằng chính mô hình đó
(xác suất hiển thị, ngưỡng và tập cảnh báo tại ngưỡng KHÔNG đổi).

Tái lập ĐÚNG giao thức của cache: cùng hàng (full_grid_rows), cùng bước 200.000, cùng ErrorInjector seed 99, một lần
bốc sai số mỗi khối như v6_diagnosis_val.py / v6_test_once.py. Kiểm tra: isotonic(điểm thô) phải trùng xác suất cache.
Ghi: data/v4/diag/raw_nwp_lead1_{val2024,test}.parquet  (T, cell, raw_v50, raw_v42)
Chạy:  PYTHONPATH=. python -X utf8 scripts/stage2_raw_nwp.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.config import MODELS_V4, TEST_START, V4_INTERIM, VAL_END, VAL_START  # noqa: E402
from vnfire.features.nwp_error import ErrorInjector  # noqa: E402
from vnfire.features.nwp_features import inject_nwp  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402
from vnfire.models.forecaster import Forecaster  # noqa: E402

DIAG = ROOT / "data" / "v4" / "diag"
t_start = time.time()


def run(store, models, T0, T1, cache: Path, cols: tuple[str, str], out: Path):
    inj = ErrorInjector(pd.read_parquet(V4_INTERIM / "nwp" / "error_pools_2024.parquet"), seed=99)
    rows = store.full_grid_rows(T0, T1, 1)
    n = len(rows["t0"])
    raw = {k: np.empty(n, np.float64) for k in ("raw_v50", "raw_v42")}
    cal = {k: np.empty(n, np.float32) for k in ("v50", "v42")}
    step = 200_000
    for i in range(0, n, step):
        sl = slice(i, i + step)
        t0, c, ld = rows["t0"][sl], rows["cell"][sl], rows["lead"][sl]
        Xn = store.make_X(t0, c, ld, nwp=inject_nwp(store, t0, c, ld, inj))
        for m in ("v50", "v42"):
            raw["raw_" + m][sl] = models[m].raw("fire_nwp", Xn, 1)
            cal[m][sl] = models[m].predict("fire_nwp", Xn, 1)
        print(f"[{time.time() - t_start:5.0f}s] {out.name} {min(i + step, n):,}/{n:,}", flush=True)
    ref = pd.read_parquet(cache, columns=["T", "cell", *cols])
    assert (ref["T"].to_numpy() == rows["T"]).all() and (ref["cell"].to_numpy() == rows["cell"]).all(), "lệch hàng"
    for m, col in zip(("v50", "v42"), cols):
        d = float(np.abs(ref[col].to_numpy(np.float64) - cal[m]).max())
        print(f"  kiểm tra {m}: |isotonic(raw) − cache {col}|max = {d:.2e}", flush=True)
        assert d < 1e-6, "không tái lập được cache → dừng"
    pd.DataFrame({"T": rows["T"].astype(np.int32), "cell": rows["cell"].astype(np.int32), **raw}).to_parquet(out, index=False)


def main():
    store = FeatureStore(mmap=True)
    models = {"v50": Forecaster(MODELS_V4).bind(store), "v42": Forecaster(ROOT / "models" / "v4_2").bind(store)}
    run(store, models, VAL_START, VAL_END, DIAG / "val_lead1_2024_v6.parquet", ("p_v5", "p_v42"),
        DIAG / "raw_nwp_lead1_val2024.parquet")
    last = store.dates[np.nonzero(store.label_valid)[0].max()]
    run(store, models, TEST_START, last, DIAG / f"test_lead1_nwp_{TEST_START}_{last.date()}_release.parquet",
        ("R_v50", "R_v42"), DIAG / "raw_nwp_lead1_test.parquet")
    print("done", flush=True)


if __name__ == "__main__":
    main()
