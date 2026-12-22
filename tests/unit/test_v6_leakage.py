"""v6: kiểm tra KHÔNG rò rỉ dữ liệu 2024 (val) / 2025+ (test) / tương lai vào đặc trưng và dòng huấn luyện.

Dùng store giả nhỏ (cùng giao diện FeatureStore) → chạy ở máy trong vài giây:
    python -X utf8 -m pytest -q tests/unit/test_v6_leakage.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnfire.config import TRAIN_END, TRAIN_START, VAL_END, VAL_START
from vnfire.features.samples import CAL_COLS, FeatureStore
from vnfire.features.v6_features import V6Extras


class FakeStore:
    def __init__(self, n_cells: int = 6, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dates = pd.date_range("2011-01-01", "2026-12-10", freq="D")
        n = len(self.dates)
        self.n_cells = n_cells
        self.y_fire = (rng.random((n, n_cells)) < 0.05).astype(np.int8)
        self.label_valid = np.ones(n, bool)
        self.region = np.arange(n_cells) % 3
        self.F = {k: rng.normal(size=(n, n_cells)).astype(np.float32) * s + o
                  for k, s, o in (("dry_days", 3, 5), ("fwi_7d_z", 1, 0), ("rh_min", 15, 60), ("vpd13", 0.8, 1.5),
                                  ("wind_max", 4, 12), ("t_max", 4, 30), ("rain24", 5, 2))}
        self.cal = rng.random((n + 92, len(CAL_COLS))).astype(np.float32)

    def date_index(self, d) -> int:
        return int((pd.Timestamp(d) - self.dates[0]).days)

    sample = FeatureStore.sample


def _rows(s: FakeStore, a, b, lead=1):
    T = np.arange(s.date_index(a), s.date_index(b) + 1)
    TT, CC = np.meshgrid(T, np.arange(s.n_cells), indexing="ij")
    return TT.ravel() - lead, CC.ravel(), np.full(TT.size, lead)


def _idx_from(s: FakeStore, d) -> int:
    return s.date_index(d)


@pytest.mark.parametrize("kind", ["regseason", "extreme"])
def test_val_test_data_never_used(kind):
    """Đổi toàn bộ nhãn + thời tiết từ 2024-01-01 trở đi → đặc trưng của dòng có t0 < 2024 KHÔNG đổi, và thống kê
    (đường mùa vụ / ngưỡng cực trị) dùng cho dòng 2024+ cũng không đổi."""
    s1, s2 = FakeStore(), FakeStore()
    i24 = _idx_from(s2, VAL_START)
    rng = np.random.default_rng(5)
    s2.y_fire[i24:] = (rng.random(s2.y_fire[i24:].shape) < 0.5).astype(np.int8)
    for k in s2.F:
        s2.F[k][i24:] = s2.F[k][i24:] * 3 + 7
    e1, e2 = V6Extras(s1, [kind]), V6Extras(s2, [kind])
    t0, c, ld = _rows(s1, "2013-01-01", "2023-12-31")
    np.testing.assert_array_equal(e1.make(t0, c, ld), e2.make(t0, c, ld))
    if kind == "regseason":
        np.testing.assert_array_equal(e1.rs_all, e2.rs_all)
    else:
        for v in e1.ext_thr:
            np.testing.assert_array_equal(e1.ext_thr[v], e2.ext_thr[v])


def test_regseason_loyo_excludes_own_year():
    """Dòng huấn luyện năm 2017: đổi nhãn năm 2017 → đường mùa vụ (và đỉnh mùa) của dòng đó không đổi."""
    s1, s2 = FakeStore(), FakeStore()
    a, b = _idx_from(s2, "2017-01-01"), _idx_from(s2, "2017-12-31")
    s2.y_fire[a:b + 1] = 1 - s2.y_fire[a:b + 1]
    e1, e2 = V6Extras(s1, ["regseason"]), V6Extras(s2, ["regseason"])
    t0, c, ld = _rows(s1, "2017-01-02", "2017-12-31")
    X1, X2 = e1.make(t0, c, ld), e2.make(t0, c, ld)
    np.testing.assert_array_equal(X1[:, :2], X2[:, :2])  # v6_reg_season, v6_reg_days_to_peak


def test_regseason_ignores_pre_train_years():
    s1, s2 = FakeStore(), FakeStore()
    s2.y_fire[: _idx_from(s2, TRAIN_START)] = 1
    np.testing.assert_array_equal(V6Extras(s1, ["regseason"]).rs_all, V6Extras(s2, ["regseason"]).rs_all)


def test_extreme_uses_only_past_of_t0():
    """Đổi thời tiết SAU t0 → đặc trưng cực trị tại t0 không đổi (ngưỡng tính từ năm huấn luyện nên cắt ở 2024)."""
    s1, s2 = FakeStore(), FakeStore()
    cut = _idx_from(s1, "2024-06-15")
    for k in s2.F:
        s2.F[k][cut + 1:] += 50
    e1, e2 = V6Extras(s1, ["extreme"]), V6Extras(s2, ["extreme"])
    t0 = np.full(s1.n_cells, cut)
    c = np.arange(s1.n_cells)
    np.testing.assert_array_equal(e1.make(t0, c, np.ones_like(c)), e2.make(t0, c, np.ones_like(c)))


def test_train_rows_target_dates():
    from vnfire.models.experiments_v6 import train_rows

    s = FakeStore()
    cfg = {"features": "v5", "alpha": 0.0, "extra": [], "inj": "global", "subset": "all"}
    tr, va = train_rows(s, cfg, quick=False)
    T_tr = s.dates[0] + pd.to_timedelta(tr["t0"] + tr["lead"], unit="D")
    T_va = s.dates[0] + pd.to_timedelta(va["t0"] + va["lead"], unit="D")
    assert T_tr.max() <= pd.Timestamp(TRAIN_END) and T_tr.min() >= pd.Timestamp(TRAIN_START)
    assert T_va.min() >= pd.Timestamp(VAL_START) and T_va.max() <= pd.Timestamp(VAL_END)
    assert (tr["t0"] < s.date_index(VAL_START)).all()


def test_train_rows_new_subset_is_fire_free_at_asof():
    from vnfire.models.experiments_v6 import train_rows

    s = FakeStore()
    cfg = {"features": "v5", "alpha": 0.0, "extra": [], "inj": "global", "subset": "new"}
    tr, _ = train_rows(s, cfg, quick=False)
    assert (s.y_fire[tr["t0"], tr["cell"]] == 0).all() and (s.y_fire[tr["t0"] - 1, tr["cell"]] == 0).all()
