"""Chặng D: điểm tính sẵn theo lô (lookup_v6._work) TRÙNG với hindcast(strict=True) — tức là cắt vật lý mọi dữ liệu
sau ngày as-of không làm đổi kết quả. Cần cube + models/v4 ở máy (bỏ qua nếu thiếu). Chạy:
    python -X utf8 -m pytest -q tests/unit/test_lookup_v6.py
"""

from __future__ import annotations

import numpy as np
import pytest

from vnfire.config import MODELS_V4


@pytest.mark.skipif(not (MODELS_V4 / "meta.json").is_file(), reason="không có mô hình ở máy")
@pytest.mark.parametrize("target,lead", [("2024-03-12", 1), ("2025-04-12", 3)])
def test_batch_equals_strict_hindcast(target, lead, tmp_path):
    from vnfire.eval import lookup_v6 as L
    from vnfire.eval.hindcast import hindcast
    from vnfire.features.cube import FEAT_DIR
    from vnfire.features.samples import FeatureStore
    from vnfire.models.forecaster import Forecaster

    if not (FEAT_DIR / "meta.json").is_file():
        pytest.skip("không có cube")
    store = FeatureStore(mmap=True)
    fc = Forecaster(MODELS_V4).bind(store)
    L._G.update(store=store, models={"m": fc})
    T = store.date_index(target)
    _, out = L._work((T, T + 1))
    batch = out[("m", lead)][0].astype(np.float32)
    import pandas as pd

    as_of = str((pd.Timestamp(target) - pd.Timedelta(days=lead)).date())
    import vnfire.eval.hindcast as H

    H.REPORTS_V4 = tmp_path  # không ghi đè reports/v4/hindcast
    s = hindcast(as_of, target=target, strict=True, store=store, fc=fc)
    assert s["strict_truncation"] is True
    import glob

    ref = pd.read_csv(glob.glob(str(tmp_path / "hindcast" / f"hindcast_{as_of}_{target}.csv"))[0])
    ref = ref.set_index("grid_id").loc[store.grid["grid_id"].astype(str), "p_fire"].to_numpy(np.float32)
    np.testing.assert_allclose(batch, ref.astype(np.float16).astype(np.float32), rtol=0, atol=2e-3)
