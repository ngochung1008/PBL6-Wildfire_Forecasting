"""Vì sao F1 của v4 (~0,23) thấp hơn F1 "0,44–0,49" của bản cũ? Đo lại CÙNG mô hình v4 theo cách chấm cũ.

Bản cũ (`reports/all_models_evaluation_summary.json`, mô hình 04_weather_risk) chấm trên lưới 0,25° (460 ô, ~27 km)
và nhãn 48h/72h là "có cháy trong 2/3 ngày tới". Script này giữ nguyên mô hình v4 (`fire_core`, không dùng dự báo
thời tiết) và chỉ đổi CÁCH CHẤM:

  A. ô 0,1°, đúng 1 ngày (cách chấm chính thức của v4)
  B. ô 0,1°, "có cháy trong 3 ngày tới"
  C. ô 0,25° (gộp 0,1° vào ô 0,25° như code cũ), đúng 1 ngày   <- tương đương "24h" bản cũ
  D. ô 0,25°, "có cháy trong 3 ngày tới"                        <- tương đương "72h" bản cũ

Xác suất gộp: P(khối/ khoảng có cháy) = 1 - Π(1 - p). Ngưỡng chọn trên val 2024 (tối đa F1), áp lên test 2025→.
Chạy:  PYTHONPATH=. python -X utf8 scripts/f1_explain.py      (~10 phút)
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score

from vnfire.config import REPORTS_V4, TEST_START, VAL_END, VAL_START
from vnfire.features.samples import FeatureStore
from vnfire.models.forecaster import Forecaster

LEADS = (1, 2, 3)
store = FeatureStore(mmap=True)
fc = Forecaster().bind(store)
nT, nC = len(store.dates), store.n_cells
a_val, a_test = store.date_index(VAL_START), store.date_index(TEST_START)
b_val = store.date_index(VAL_END)

# Q[l][t0, c] = p(cháy tại t0+l | thông tin đến t0); NaN nếu ngày đích không có nhãn hợp lệ
Q = {}
for lead in LEADS:
    rows = store.full_grid_rows(VAL_START, store.dates[-1], lead)
    p = np.empty(len(rows["t0"]), dtype=np.float32)
    for i in range(0, len(p), 300_000):
        sl = slice(i, i + 300_000)
        p[sl] = fc.predict("fire_core", store.make_X(rows["t0"][sl], rows["cell"][sl], rows["lead"][sl]), lead)
    q = np.full((nT, nC), np.nan, dtype=np.float32)
    q[rows["t0"], rows["cell"]] = p
    Q[lead] = q
    print(f"lead {lead}: {len(p):,} dự báo", flush=True)

Y = store.y_fire.astype(bool)
V = store.label_valid


def target(t0: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p, y, ok) theo as-of t0 cho cửa sổ 1..window ngày."""
    p_none = np.ones((len(t0), nC), dtype=np.float64)
    y = np.zeros((len(t0), nC), dtype=bool)
    ok = np.ones(len(t0), dtype=bool)
    for lead in range(1, window + 1):
        T = t0 + lead
        inside = T < nT
        Tc = np.minimum(T, nT - 1)
        ok &= inside & V[Tc]
        p_none *= 1.0 - np.nan_to_num(Q[lead][t0], nan=0.0)
        y |= Y[Tc]
    return 1.0 - p_none, y, ok


# ô 0,1° -> ô 0,25° đúng như code cũ: làm tròn tâm về bội 0,25
blk_lat = np.round(store.grid["lat_center"].to_numpy() / 0.25) * 0.25
blk_lon = np.round(store.grid["lon_center"].to_numpy() / 0.25) * 0.25
_, blk = np.unique(np.stack([blk_lat, blk_lon], 1), axis=0, return_inverse=True)
blk = blk.ravel()
nB = int(blk.max() + 1)
M = np.zeros((nC, nB), dtype=np.float64)
M[np.arange(nC), blk] = 1.0


def to_blocks(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lp = np.log1p(-np.clip(p, 0, 1 - 1e-9)) @ M
    return 1.0 - np.exp(lp), (y.astype(np.float64) @ M) > 0


def f1_at(p: np.ndarray, y: np.ndarray, thr: float) -> dict:
    a = p >= thr
    tp = int((a & y).sum())
    prec = tp / max(int(a.sum()), 1)
    rec = tp / max(int(y.sum()), 1)
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 3)}


def best_thr(p: np.ndarray, y: np.ndarray) -> float:
    o = np.argsort(-p)
    ys = y[o]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    f1 = 2 * tp / (k + ys.sum())
    return float(p[o][int(np.argmax(f1))])


out = {"test": [str(TEST_START), str(store.dates[-1].date())], "model": f"fire_core ({fc.meta.get('release', 'v4')}, không NWP)", "rows": {}}
t0_val = np.arange(a_val - 1, b_val - 2)  # mọi ngày đích nằm trong 2024
t0_test = np.arange(a_test - 1, nT - 1)
for name, window, blocks in [("A. 0,1° · đúng 1 ngày", 1, False), ("B. 0,1° · trong 3 ngày", 3, False),
                             ("C. 0,25° · đúng 1 ngày (≈ 24h bản cũ)", 1, True),
                             ("D. 0,25° · trong 3 ngày (≈ 72h bản cũ)", 3, True)]:
    res = {}
    for split, t0 in (("val", t0_val), ("test", t0_test)):
        p, y, ok = target(t0, window)
        p, y = p[ok], y[ok]
        if blocks:
            p, y = to_blocks(p, y)
        res[split] = (p.ravel(), y.ravel())
    thr = best_thr(*res["val"])
    p, y = res["test"]
    base = float(y.mean())
    row = {"cells": nB if blocks else nC, "positive_rate": round(base, 4), "threshold_from_val": round(thr, 4),
           **f1_at(p, y, thr), "pr_auc": round(float(average_precision_score(y, p)), 3),
           "f1_random_all_alert": round(2 * base / (1 + base), 3)}
    out["rows"][name] = row
    print(name, row, flush=True)

out["old_reference"] = {
    "source": "reports/all_models_evaluation_summary.json (04_weather_risk, lưới 0,25°, 460 ô, test year>=2025)",
    "24h": {"positive_rate": 0.0684, "f1": 0.442}, "48h": {"f1": 0.494}, "72h": {"f1": 0.526},
    "v3_0.1deg_same_task": "models/weather_risk/metrics_weather_010_prod.json: 24h F1 0.279, 72h F1 0.338",
}
(REPORTS_V4 / "f1_explain.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
