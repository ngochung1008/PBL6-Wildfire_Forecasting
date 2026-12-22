"""Khi cháy thật xảy ra, mô hình (dự báo trước 1 ngày) có bắt được không? Tách theo cỡ đám cháy và cháy mới/đang cháy.

Test 2025-01-01 → ngày cuối của file điểm cháy. Dự báo lead 1 của `fire_core` (không dùng dự báo thời tiết).
"Bắt được" theo 3 mức: (a) đúng ô vượt ngưỡng cảnh báo, (b) đúng ô nằm trong top 5% ô của ngày,
(c) có cảnh báo trong ô hoặc 8 ô lân cận (vùng 3x3, khoảng 30 km).
Chạy:  python -X utf8 scripts/fire_capture_check.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from vnfire.config import REPORTS_V4, TEST_START
from vnfire.features.samples import FeatureStore
from vnfire.grid import neighbor_matrix
from vnfire.models.forecaster import Forecaster
from vnfire.models.grid005 import forest_points, pixel_table

LEAD = 1
store = FeatureStore(mmap=True)
fc = Forecaster().bind(store)
pts = forest_points()
last = str(pts["vn_date"].max().date())
px = pixel_table()
cell_of = px.set_index(["pix_r", "pix_c"])["cell_idx"]
pts["cell"] = cell_of.reindex(pd.MultiIndex.from_arrays([pts["pix_r"], pts["pix_c"]])).to_numpy()
pts = pts.dropna(subset=["cell"])
size = pts.groupby(["vn_date", "cell"]).size()  # số điểm VIIRS 375 m trong ô-ngày (thô: cỡ đám cháy)

rows = store.full_grid_rows(TEST_START, last, LEAD)
p = np.empty(len(rows["t0"]), dtype=np.float32)
for i in range(0, len(p), 300_000):
    sl = slice(i, i + 300_000)
    p[sl] = fc.predict("fire_core", store.make_X(rows["t0"][sl], rows["cell"][sl], rows["lead"][sl]), LEAD)
from vnfire.regions import region_names_of

thr = fc.thresholds_for("fire_core", LEAD, region_names_of(store.grid))  # ngưỡng theo ô (= ngưỡng phục vụ)
T, cell, y = rows["T"], rows["cell"], rows["y"].astype(bool)
n = store.n_cells
P = np.zeros((T.max() + 1, n), dtype=np.float32)
P[T, cell] = p
A = P >= thr[None, :]
adj = neighbor_matrix(1, include_self=True, g=store.grid).tocsr()
A3 = (adj @ A.T.astype(np.float32)).T > 0  # có cảnh báo trong vùng 3x3
rank = pd.DataFrame({"T": T, "p": p}).groupby("T")["p"].rank(ascending=False, method="first").to_numpy()
top5 = rank <= int(0.05 * n)
ongoing = (store.y_fire[np.maximum(T - 1, 0), cell] > 0) | (store.y_fire[np.maximum(T - 2, 0), cell] > 0)  # biết tại as-of

fire = pd.DataFrame({"date": store.dates[T[y]], "cell": cell[y], "alert": A[T[y], cell[y]], "alert3x3": A3[T[y], cell[y]],
                     "top5": top5[y], "ongoing": ongoing[y], "p": p[y]})
fire["points"] = size.reindex(pd.MultiIndex.from_arrays([fire["date"], fire["cell"].astype(float)])).fillna(1).to_numpy()
fire["size"] = pd.cut(fire["points"], [0, 1, 4, 1e9], labels=["nhỏ (1 điểm)", "vừa (2–4 điểm)", "lớn (≥5 điểm)"])


def summ(g: pd.DataFrame) -> dict:
    return {"n": int(len(g)), "alert": round(float(g["alert"].mean()), 3), "top5": round(float(g["top5"].mean()), 3),
            "alert3x3": round(float(g["alert3x3"].mean()), 3)}


out = {"test": [str(TEST_START), last], "lead": LEAD, "threshold": round(float(np.median(thr)), 4), "threshold_by_region": len(set(thr.tolist())) > 1, "all": summ(fire),
       "by_size": {str(k): summ(g) for k, g in fire.groupby("size", observed=True)},
       "by_state": {"cháy mới (2 ngày trước không cháy)": summ(fire[~fire["ongoing"]]),
                    "đang cháy dở (có cháy 1–2 ngày trước)": summ(fire[fire["ongoing"]])},
       "alerts_per_day": round(float(A[np.unique(T)].sum(axis=1).mean()), 1),
       "precision_alert": round(float(y[p >= thr[cell]].mean()), 3)}
print(json.dumps(out, ensure_ascii=False, indent=1))
(REPORTS_V4 / "fire_capture_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
