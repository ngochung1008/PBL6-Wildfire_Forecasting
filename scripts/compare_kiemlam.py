"""v4 có bắt cháy tốt hơn cách cảnh báo cấp III/IV/V của Kiểm lâm (pcccr.vn) không? — so CÙNG diện tích cảnh báo.

Cách của Kiểm lâm: cấp nguy cơ theo chỉ số Nesterov P (số ngày không mưa × khô hanh), cấp I < 1000 < II < 2500 < III
< 5000 < IV < 10000 < V, cảnh báo các xã có rừng ở cấp III trở lên. Ở đây tái lập trên ô 0,1° có rừng
(`is_forest_eligible`), P tính tại ngày as-of (cùng thông tin với v4). Bản đồ cấp của chính pcccr.vn ngày 21/12/2026
trùng gần như hoàn toàn danh sách tỉnh mà Nesterov của hệ thống này cho ra (xem docs/v4/BAO_VE_DO_AN.md mục 3e).

Với mỗi mức (≥ III, ≥ IV, V): Kiểm lâm cảnh báo k ô/ngày -> v4 cảnh báo đúng k ô rủi ro nhất mỗi ngày -> so số ô-ngày
cháy bắt được. Test 2025-01-01 → ngày nhãn cuối, dự báo cho ngày mai (lead 1), v4 = fire_core (không dùng dự báo
thời tiết, cách thận trọng).
Chạy:  PYTHONPATH=. python -X utf8 scripts/compare_kiemlam.py      (~5 phút)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from vnfire.config import REPORTS_V4, TEST_START
from vnfire.features.fwi import nesterov_class
from vnfire.features.samples import FeatureStore
from vnfire.models.forecaster import Forecaster

LEAD = 1
store = FeatureStore(mmap=True)
fc = Forecaster().bind(store)
names = store.feature_names()
ix = names.index("nesterov_log")
rows = store.full_grid_rows(TEST_START, store.dates[-1], LEAD)
n = len(rows["t0"])
p = np.empty(n, dtype=np.float32)
P = np.empty(n, dtype=np.float32)
for i in range(0, n, 300_000):
    sl = slice(i, i + 300_000)
    X = store.make_X(rows["t0"][sl], rows["cell"][sl], rows["lead"][sl])
    p[sl] = fc.predict("fire_core", X, LEAD)
    P[sl] = np.expm1(X[:, ix])
y = rows["y"].astype(bool)
T = rows["T"]
forest = store.grid["is_forest_eligible"].to_numpy(dtype=bool)[rows["cell"]]
cls = nesterov_class(P)
days = len(np.unique(T))
df = pd.DataFrame({"T": T, "p": p, "y": y})
rank_v4 = df.groupby("T")["p"].rank(ascending=False, method="first").to_numpy()


def score(alert: np.ndarray) -> dict:
    tp = int((alert & y).sum())
    na = int(alert.sum())
    prec, rec = tp / max(na, 1), tp / max(int(y.sum()), 1)
    return {"o_canh_bao_moi_ngay": round(na / days, 1), "ty_le_dien_tich": round(na / n, 4),
            "bat_duoc": tp, "recall": round(rec, 3), "precision": round(prec, 3),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 3)}


out = {"test": [str(TEST_START), str(store.dates[T.max()].date())], "lead": LEAD, "o_ngay_chay": int(y.sum()),
       "so_ngay": days, "rows": {}}
for lvl, name in ((3, "≥ cấp III"), (4, "≥ cấp IV"), (5, "cấp V")):
    kl = forest & (cls >= lvl)
    k_day = pd.Series(kl).groupby(T).transform("sum").to_numpy()  # số ô Kiểm lâm cảnh báo trong ngày đó
    v4_same = rank_v4 <= k_day
    a, b = score(kl), score(v4_same)
    k_need = int(np.ceil(np.quantile(rank_v4[y], a["recall"])))  # số ô/ngày v4 cần để bắt bằng Kiểm lâm
    out["rows"][name] = {"kiem_lam_nesterov": a, "v4_cung_dien_tich": b,
                         "v4_bat_them": f"{b['bat_duoc'] / max(a['bat_duoc'], 1):.2f}×",
                         "v4_bat_bang_chi_can_o_moi_ngay": k_need,
                         "v4_bat_bang_dien_tich_bang": round(k_need / max(a["o_canh_bao_moi_ngay"], 1e-9), 3)}
    print(name, out["rows"][name], flush=True)
thr = fc.threshold("fire_core", LEAD)
out["v4_nguong_F1"] = {"threshold": round(thr, 4), **score(p >= thr)}
# mùa mưa / mùa khô: Nesterov báo nhiều nhưng ít cháy ở đâu?
month = store.dates[T].month
days_in_month = pd.Series(np.unique(T)).map(lambda t: store.dates[t].month).value_counts()
v4a = p >= thr
for lvl in (3, 4):
    kl = forest & (cls >= lvl)
    m = pd.DataFrame({"m": month, "a": kl, "hit": kl & y, "y": y, "v": v4a, "vhit": v4a & y}).groupby("m").sum()
    out[f"theo_thang_cap{lvl}"] = {int(k): {"kl_o_canh_bao_ngay": round(r.a / days_in_month[k], 1),
                                           "kl_precision": round(r.hit / max(r.a, 1), 3),
                                           "o_chay_ngay": round(r.y / days_in_month[k], 1),
                                           "v4_o_canh_bao_ngay": round(r.v / days_in_month[k], 1),
                                           "v4_precision": round(r.vhit / max(r.v, 1), 3)} for k, r in m.iterrows()}
print(json.dumps(out["v4_nguong_F1"], ensure_ascii=False))
(REPORTS_V4 / "compare_kiemlam.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
