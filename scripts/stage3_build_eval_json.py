"""Giai đoạn 3 — MỘT nguồn số liệu chuẩn cho trang "Đánh giá mô hình" và "Bản đồ đánh giá" ($0, chỉ đọc).

Đầu vào (đều đã có, không chọn lại gì):
  reports/v6/stage2/d012_results.json, d2_region_check.json, tiebreak_results.json, press_ranks_d2.csv
  data/v4/diag/val_lead1_2024_v6.parquet, test_lead1_nwp_..._release.parquet  (v5.0 + NWP phục vụ, lead 1)
  data/v4/cube/feat/clim/clim_ff.npy (khí hậu cháy 2012–2023, ngoài mẫu với val/test), firms_points.parquet, press_events_v6
Đầu ra:
  reports/v6/stage2/eval_summary_canonical.json   — mọi con số + đường PR/ROC/hiệu chuẩn + bảng quét ngưỡng/top-K
  reports/v6/stage2/eval_days/<YYYY-MM-DD>.json   — ngày minh hoạ: xác suất từng ô, ô cháy VIIRS, điểm VIIRS, vụ báo chí
Ngưỡng so sánh đúng như phục vụ: xác suất float32 ≥ ngưỡng float32 (vnfire/ops/daily.py).
Chạy:  PYTHONPATH=. python -X utf8 scripts/stage3_build_eval_json.py      (~2 phút)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_local_d012 as S  # noqa: E402
from vnfire.grid import load_grid  # noqa: E402
from vnfire.regions import REGION_NAMES  # noqa: E402

OUT = S.OUT
DAYS_DIR = OUT / "eval_days"
R = json.loads((OUT / "d012_results.json").read_text(encoding="utf-8"))
RG = json.loads((OUT / "d2_region_check.json").read_text(encoding="utf-8"))
TB = json.loads((OUT / "tiebreak_results.json").read_text(encoding="utf-8"))
META = json.loads((ROOT / "models/v4/meta.json").read_text(encoding="utf-8"))
THR_F1 = np.float32(META["thresholds"]["fire_nwp"]["1"])  # ngưỡng phát hành (Max F1 trên val 2024)
THR_F2 = np.float32(R["thr"]["v50"]["2.0"])                # Max F2 chọn trên val 2024
CLIM = np.load(S.FEAT / "clim" / "clim_ff.npy", mmap_mode="r")


def r4(x, d=6):
    return None if x is None else round(float(x), d)


def load(split):
    days, d = S.load_val() if split == "val" else S.load_test()
    # xác suất phục vụ là float32 — giữ đúng kiểu để so ngưỡng như daily.py
    P = d["v50"].astype(np.float32)
    doy = ((S.DATE0 + pd.to_timedelta(days, unit="D")).dayofyear.to_numpy() - 1).clip(0, 365)
    return days, d["y"], P, np.asarray(CLIM[doy], dtype=np.float64)


def thr_sweep(Y, P, levels):
    """P/R/F1/F2 và số ô/ngày khi cảnh báo P ≥ t, với mọi mức t (float32)."""
    p, y = P.ravel(), Y.ravel()
    o = np.argsort(-p, kind="stable")
    ps, cy = p[o], np.cumsum(y[o])
    out = []
    for t in levels:
        k = int(np.searchsorted(-ps, -t, side="right"))  # số phần tử ≥ t
        tp = int(cy[k - 1]) if k else 0
        P_, R_ = tp / max(k, 1), tp / y.sum()
        out.append({"t": r4(t, 6), "P": r4(P_), "R": r4(R_), "F1": r4(2 * P_ * R_ / max(P_ + R_, 1e-12)),
                    "F2": r4(5 * P_ * R_ / max(4 * P_ + R_, 1e-12)), "cells_day": r4(k / Y.shape[0], 1)})
    return out


def topk_sweep(Y, P, ks):
    rank = S.day_rank(P.astype(np.float64))
    pos = np.sort(rank[Y])
    nd, npos = Y.shape[0], Y.sum()
    out = []
    for K in ks:
        h = int(np.searchsorted(pos, K, side="right"))
        P_, R_ = h / (K * nd), h / npos
        out.append({"K": int(K), "P": r4(P_), "R": r4(R_), "F1": r4(2 * P_ * R_ / max(P_ + R_, 1e-12))})
    return out


def roc_pts(y, s, n=160):
    fpr, tpr, _ = roc_curve(y, s)
    idx = np.unique(np.r_[np.linspace(0, len(fpr) - 1, n).astype(int), len(fpr) - 1])
    return [[r4(fpr[i]), r4(tpr[i])] for i in idx]


def calib(Y, P):
    edges = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0001]
    p, y = P.ravel().astype(np.float64), Y.ravel()
    b = np.digitize(p, edges) - 1
    rows = []
    for i in range(len(edges) - 1):
        m = b == i
        if m.sum() < 50:
            continue
        rows.append({"lo": edges[i], "hi": min(edges[i + 1], 1.0), "n": int(m.sum()), "p_mean": r4(p[m].mean(), 5), "obs": r4(y[m].mean(), 5)})
    return rows


# ───────────────────────────── đường cong & quét ─────────────────────────────
curves, sweeps, extra = {}, {}, {}
data = {s: load(s) for s in ("val", "test")}
levels = np.unique(np.concatenate([np.unique(data[s][2]) for s in data]))[::-1]
levels = levels[(levels >= 0.01) & (levels <= 0.6)]
ks = list(range(1, 301)) + list(range(305, 1001, 5)) + list(range(1025, 2794, 25))
for s, (days, Y, P, CL) in data.items():
    y = Y.ravel()
    sw = thr_sweep(Y, P, levels)
    sweeps[s] = {"threshold": sw, "topk": topk_sweep(Y, P, ks)}
    curves[s] = {
        "pr": [[x["R"], x["P"]] for x in sw],
        "roc_v50": roc_pts(y, P.ravel().astype(np.float64)),
        "roc_clim": roc_pts(y, CL.ravel()),
        "calibration": calib(Y, P),
    }
    extra[s] = {"pr_auc_v50": r4(average_precision_score(y, P.ravel())), "roc_v50": r4(roc_auc_score(y, P.ravel())),
                "pr_auc_clim": r4(average_precision_score(y, CL.ravel())), "roc_clim": r4(roc_auc_score(y, CL.ravel())),
                "base_rate": r4(y.mean(), 5), "n_days": int(Y.shape[0]), "n_pos": int(y.sum()),
                "brier_v50": r4(np.mean((P.ravel().astype(np.float64) - y) ** 2), 5)}
    # chính xác như phục vụ: float32 ≥ float32
    for nm, t in (("F1", THR_F1), ("F2", THR_F2)):
        a = P >= t
        m = S.prf(Y, a)
        extra[s][f"op_{nm}"] = {"thr": r4(t, 6), "P": r4(m["P"]), "R": r4(m["R"]), "F1": r4(m["F1"]),
                                "F2": r4(5 * m["P"] * m["R"] / max(4 * m["P"] + m["R"], 1e-12)), "cells_day": r4(m["alerts"] / Y.shape[0], 1)}
    print(s, extra[s]["pr_auc_v50"], extra[s]["op_F1"], flush=True)

# ── kiểm tra chéo với báo cáo Giai đoạn 2 (cùng nguồn, phải khớp) ──
for s in ("val", "test"):
    assert abs(extra[s]["pr_auc_v50"] - R[s]["v50"]["pr"]) < 1e-4, s
    for nm, b in (("F1", "1"), ("F2", "2")):
        ref = R[s]["v50"][f"F{b}max"]
        assert abs(extra[s][f"op_{nm}"]["F1"] - ref["F1"]) < 1e-4 and abs(extra[s][f"op_{nm}"]["cells_day"] - ref["alerts_day"]) < 0.1, (s, nm)
    for K in (52, 140, 279, 293, 750):
        row = next(x for x in sweeps[s]["topk"] if x["K"] == K)
        assert abs(row["R"] - R[s]["v50"][f"K{K}"]["R"]) < 1e-4, (s, K)

# ─────────────────────────────── điểm vận hành ───────────────────────────────
kl_test = R["kiemlam"]["test"]
k_eq = kl_test[">=III"]["v50"]["need_cells_day_for_kl_recall"]  # 267
ops = [
    {"id": "f1", "label": "Max F1", "mode": "threshold", "value": r4(THR_F1, 6),
     "desc": "Ngưỡng phát hành v5.0 (chọn trên val 2024). Cân bằng báo sót và báo nhầm."},
    {"id": "f2", "label": "Max F2", "mode": "threshold", "value": r4(THR_F2, 6),
     "desc": "Coi trọng bắt được cháy gấp đôi tránh báo nhầm (ngưỡng chọn trên val 2024)."},
    {"id": "kl_recall", "label": "Bằng recall Kiểm lâm", "mode": "topk", "value": int(k_eq),
     "desc": f"Số ô/ngày cố định để VNFire bắt được {kl_test['>=III']['kl']['R'] * 100:.1f} % ô-ngày cháy như Kiểm lâm cấp ≥ III (test)."},
    {"id": "kl_area", "label": "Cùng diện tích Kiểm lâm", "mode": "topk", "value": 750,
     "desc": "750 ô/ngày = diện tích trung bình Kiểm lâm (mô phỏng) xếp cấp ≥ III trong test."},
]
for o in ops:
    for s in ("val", "test"):
        if o["mode"] == "threshold":
            o[s] = extra[s]["op_F1" if o["id"] == "f1" else "op_F2"]
        else:
            row = next(x for x in sweeps[s]["topk"] if x["K"] == o["value"])
            o[s] = {"P": row["P"], "R": row["R"], "F1": row["F1"], "cells_day": float(o["value"])}

# ─────────────────────────────── so với Kiểm lâm ───────────────────────────────
kiemlam = {}
for s in ("val", "test"):
    k = R["kiemlam"][s]
    kiemlam[s] = [{"level": lv, "kl_cells_day": r4(k[lv]["kl"]["cells_day"], 0), "kl_R": r4(k[lv]["kl"]["R"]), "kl_P": r4(k[lv]["kl"]["P"]),
                   "v50_R": r4(k[lv]["v50"]["R"]), "v50_P": r4(k[lv]["v50"]["P"]), "v50_need": k[lv]["v50"]["need_cells_day_for_kl_recall"],
                   **({"core_v42_R": r4(k[lv]["core_v42 (như compare_kiemlam.json)"]["R"]),
                       "core_v42_need": k[lv]["core_v42 (như compare_kiemlam.json)"]["need_cells_day_for_kl_recall"]} if s == "test" else {})}
                  for lv in (">=III", ">=IV", "V")]

# ──────────────────────────── vì sao giữ v5.0 ────────────────────────────
cands = []
for key, label in (("v50", "v5.0 + NWP (đang phục vụ)"), ("v50_tb", "v5.0, phá đồng hạng bằng điểm thô"),
                   ("prob2", "Trộn v4.2 + v5.0"), ("prob3", "Trộn v4.2 + v5.0 + X6")):
    if key == "v50_tb":
        cands.append({"key": key, "label": label, "pr_val": r4(TB["val"]["metrics"]["v50_raw"]["pr"]),
                      "pr_test": r4(TB["test"]["metrics"]["v50_raw"]["pr"]), "roc_test": r4(TB["test"]["metrics"]["v50_raw"]["roc"]),
                      "f1_test": r4(R["test"]["v50"]["F1max"]["F1"]), "cells_day_test": r4(R["test"]["v50"]["F1max"]["alerts_day"], 0),
                      "top5_test": r4(TB["test"]["metrics"]["v50_raw"]["top5"]), "weights": None,
                      "note": "Cùng xác suất, cùng ngưỡng, cùng ô cảnh báo; chỉ đổi thứ tự trong cùng bậc isotonic."})
        continue
    cands.append({"key": key, "label": label, "pr_val": r4(R["val"][key]["pr"]), "pr_test": r4(R["test"][key]["pr"]),
                  "roc_test": r4(R["test"][key]["roc"]), "f1_test": r4(R["test"][key]["F1max"]["F1"]),
                  "cells_day_test": r4(R["test"][key]["F1max"]["alerts_day"], 0), "top5_test": r4(R["test"][key]["top5"]),
                  "weights": R["d2"][key]["w"] if key in R["d2"] else None})
region = {}
for s in ("val", "test"):
    base = RG[s]["cand"]["v50"]["region_top5"]
    region[s] = {"n_pos": RG[s]["n_pos"], "v50": {r: r4(base[r]) for r in REGION_NAMES},
                 "delta": {k: {r: r4(RG[s]["cand"][k]["region_top5"][r] - base[r]) for r in REGION_NAMES} for k in ("prob2", "prob3")},
                 "ci90": {k: {r: [r4(x) for x in RG[s]["cand"][k]["region_d_vs_v50_ci90"][r]] for r in REGION_NAMES} for k in ("prob2", "prob3")}}
    tb = TB[s]["region_top5"]
    region[s]["delta"]["v50_tb"] = {r: r4(tb["v50_raw"][r] - tb["v50"][r]) for r in REGION_NAMES}

# ─────────────────────────────── vụ báo chí ───────────────────────────────
ev = pd.read_parquet(ROOT / "data/v4/interim/press_events_v6.parquet").set_index("event_id")
pr = pd.read_csv(OUT / "press_ranks_d2.csv")
pr = pr[pr["geo_ok"]]
press_rows = []
for r in pr.itertuples():
    e = ev.loc[r.event_id]
    press_rows.append({"event_id": r.event_id, "grid_id": str(e["grid_id_010"]), "split": r.split, "fire_date": r.fire_date, "origin": r.origin, "sat": r.sat,
                       "province": e["province"], "place": e["place_text"] if isinstance(e["place_text"], str) else None,
                       "title": e["title"] if isinstance(e["title"], str) else None,
                       "lat": r4(e["lat"], 4), "lon": r4(e["lon"], 4),
                       "v50_cell": r4(r.v50, 1), "v50_3x3": r4(r.v50_3, 1), "prob3_3x3": r4(r.prob3_3, 1), "v42_3x3": r4(r.v42_3, 1)})
press = {"rows": press_rows,
         # mốc xếp hạng ngẫu nhiên (giải tích, như BASELINE của lookup_routes): ô đúng có phân vị đều trên [0, 100];
         # tốt nhất trong 9 ô = min của 9 biến đều → trung vị 100·(1 − 0,5^(1/9)) = 7,4 %, P(≤ 5 %) = 1 − 0,95^9, P(≤ 10 %) = 1 − 0,9^9
         "random_baseline": {"exact_median_pct": 50.0, "exact_p_top5": 0.05, "exact_p_top10": 0.10,
                             "best3x3_median_pct": r4(100 * (1 - 0.5 ** (1 / 9)), 1), "best3x3_p_top5": r4(1 - 0.95 ** 9, 3),
                             "best3x3_p_top10": r4(1 - 0.9 ** 9, 3)},
         "summary": {s: {k: R["press"][s]["geo_ok (chính)"][k] for k in
                                             ("n", "v50_3", "prob3_3", "v42_3", "S2_3", "v50", "prob3", "v42")}
                                         for s in ("val_2024", "test_2025plus")}}
from eval_press_links import link_check  # noqa: E402  (25/12/2026: ghi chú link nguồn, không đổi bộ vụ)

press["link_check"], _press_links_note = link_check(press_rows, ev.reset_index(), press["random_baseline"]["best3x3_median_pct"])

# ─────────────────────────────── chấm có dung sai ───────────────────────────────
tol = {}
for s in ("val", "test"):
    d = R["d0"][s]
    pick = {"v50_f1": "v50@thrF1", "v50_140": "v50@140", "persistence": "persistence (cháy hôm qua)", "random52": "random@52", "random140": "random@140"}
    tol[s] = {"events": d["_events"], "rows": {k: {m: r4(d[v][m]) for m in d[v]} for k, v in pick.items()}}

# ─────────────────────────────── ngày minh hoạ ───────────────────────────────
g = load_grid()
days_t, Y_t, P_t, _ = data["test"]
per_day_fire = Y_t.sum(axis=1)
dts = (S.DATE0 + pd.to_timedelta(days_t, unit="D"))
presets = []
test_press = [x for x in press_rows if x["split"] == "test_2025plus"]
for d in sorted({x["fire_date"] for x in test_press}):
    evs = [x for x in test_press if x["fire_date"] == d]
    best = min(x["v50_3x3"] for x in evs)
    presets.append({"date": d, "kind": "press", "n_press": len(evs), "v50_best_3x3_pct": best,
                    "label": f"{d[8:10]}/{d[5:7]}/{d[:4]}", "note": "; ".join(f"{x['province']}" for x in evs)})
for yr in (2025, 2026):
    m = dts.year == yr
    i = np.nonzero(m)[0][int(np.argmax(per_day_fire[m]))]
    presets.append({"date": str(dts[i].date()), "kind": "peak", "n_press": 0, "v50_best_3x3_pct": None,
                    "label": f"{dts[i].day:02d}/{dts[i].month:02d}/{yr}", "note": f"Ngày nhiều ô cháy nhất {yr} ({int(per_day_fire[i])} ô)"})

viirs = pd.read_parquet(ROOT / "data/v4/interim/firms_points.parquet",
                        columns=["latitude", "longitude", "vn_date", "frp", "fire_class", "satellite", "cell_idx"])
viirs["vn_date"] = pd.to_datetime(viirs["vn_date"]).dt.normalize()
DAYS_DIR.mkdir(parents=True, exist_ok=True)
for f in DAYS_DIR.glob("*.json"):
    f.unlink()
for pz in presets:
    T = int((pd.Timestamp(pz["date"]) - S.DATE0).days)
    i = int(np.searchsorted(days_t, T))
    assert days_t[i] == T
    pts = viirs[viirs["vn_date"] == pd.Timestamp(pz["date"])]
    pz["n_fire_cells"] = int(Y_t[i].sum())
    pz["n_viirs"] = int(len(pts))
    day = {"date": pz["date"], "as_of": str((pd.Timestamp(pz["date"]) - pd.Timedelta(days=1)).date()), "lead": 1,
           "model": "v5.0 + NWP (fire_nwp, thời tiết dự báo mô phỏng: ERA5 + sai số Open-Meteo, seed 99)",
           "p": [r4(v, 6) for v in P_t[i]], "fire": [int(v) for v in np.nonzero(Y_t[i])[0]],
           "viirs": [[r4(a.latitude, 4), r4(a.longitude, 4), r4(a.frp, 1), a.fire_class, int(a.cell_idx) if a.cell_idx == a.cell_idx else -1]
                     for a in pts.itertuples()],
           "press": [x for x in test_press if x["fire_date"] == pz["date"]]}
    (DAYS_DIR / f"{pz['date']}.json").write_text(json.dumps(day, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

# ─────────────────────────────── ghi file chuẩn ───────────────────────────────
summary = {
    "schema": "vnfire.eval_summary.v1",
    "generated_by": "scripts/stage3_build_eval_json.py",
    "sources": ["reports/v6/stage2/d012_results.json", "reports/v6/stage2/d2_region_check.json",
                "reports/v6/stage2/tiebreak_results.json", "reports/v6/stage2/STAGE2_D0_D2.md"],
    "model": {
        "release": META["release"], "trained_at_vn": META.get("trained_at_vn"), "lead": 1,
        "served": "fire_nwp (LightGBM, 160 đặc trưng = 153 đặc trưng lõi + 7 đặc trưng thời tiết dự báo Open-Meteo), dùng cho tầm 1–7 ngày khi có dự báo thời tiết",
        "fallback": "fire_core (LightGBM, 153 đặc trưng; tách fire_core_s cho tầm ≤ 14 ngày và fire_core_l cho tầm xa), dùng khi không có dự báo thời tiết và cho trang Tra cứu",
        "calibration": "Isotonic theo từng tầm dự báo, khớp trên val 2024",
        "alert_rule": f"Cảnh báo khi xác suất ≥ {float(THR_F1):.4f} (ngưỡng Max F1 chọn trên val 2024, một ngưỡng toàn quốc)",
        "ensemble": "Không phải ensemble: mỗi tầm dự báo là một mô hình LightGBM duy nhất + hiệu chuẩn isotonic",
        "splits": {"train": META["splits"]["train"], "val": META["splits"]["val"], "test": ["2025-01-01", "2026-12-10"]},
        "label": "Ô 0,1° có rừng × ngày giờ VN có ≥ 1 điểm VIIRS 375 m (độ tin cậy không thấp, trên lớp phủ rừng, đã loại nguồn nhiệt công nghiệp)",
        "grid": "2.793 ô 0,1° (~11 km) có rừng",
        "nwp_in_eval": "Trong đánh giá, thời tiết dự báo = ERA5 thật + sai số Open-Meteo 2024 bốc mẫu (seed 99), vì không lưu được dự báo quá khứ",
    },
    "protocol": {
        "selection_on": "val 2024 (trọng số, ngưỡng, hiệu chuẩn)",
        "test_note": "Test 2025-01-01 → 2026-12-10 đã từng được mở một lần ở v6 (reports/v6/exp/TEST_OPENED.log); không dùng để chọn bất kỳ thứ gì.",
        "why_pr_auc": "Chỉ 1,8 % ô-ngày test có cháy. ROC-AUC cao (0,90) phần lớn nhờ các ô dễ (khí hậu đơn thuần đã 0,83); PR-AUC đo trực tiếp độ đúng của các ô được xếp rủi ro cao và so được với mức ngẫu nhiên (= tỷ lệ cháy).",
    },
    "headline": {s: extra[s] for s in extra},
    "headline_tiebreak": {s: {"pr_auc_v50_tiebreak": r4(TB[s]["metrics"]["v50_raw"]["pr"]),
                              "ci90_delta": [r4(x) for x in TB[s]["boot"]["v50_raw-v50"]["d_pr_ci90"]]} for s in ("val", "test")},
    "operating_points": ops,
    "kiemlam": kiemlam,
    "candidates": cands,
    "region": region,
    "press": press,
    "tolerant": tol,
    "curves": curves,
    "sweeps": sweeps,
    "presets": presets,
    "notes": {
        "press_links": _press_links_note,
        "recall_750": ("81,9 % = mỗi ngày VNFire cảnh báo đúng bằng số ô Kiểm lâm (mô phỏng) xếp cấp ≥ III NGÀY ĐÓ (trung bình 750 ô/ngày, "
                       "nhiều vào mùa khô, ít vào mùa mưa) — so sánh cùng diện tích từng ngày. 81,3 % = cố định 750 ô MỖI ngày. "
                       "Cả hai đều là top-K theo từng ngày, không phải ngưỡng toàn cục. So với Kiểm lâm dùng 81,9 %; ngân sách cố định dùng 81,3 %."),
        "prf_test": ("Số chính thức test ở ngưỡng Max F1: P 26,6 % / R 28,3 % / F1 27,4 %, 52 ô/ngày. Stage 1 ghi 27,0 / 27,6 / 27,3 (50 ô/ngày) vì "
                     "so xác suất float32 với ngưỡng float64 0,154525386 nên loại mất bậc isotonic nằm đúng ngưỡng (1.336 ô-ngày, 2,1 ô/ngày). "
                     "Hệ thống phục vụ (vnfire/ops/daily.py) ép ngưỡng về float32 nên bậc đó ĐƯỢC cảnh báo → dùng 26,6 / 28,3 / 27,4."),
        "kiemlam_sim": "Mô phỏng phương pháp Nesterov (cấp I–V theo số ngày khô hanh), không phải bản tin chính thức của Cục Kiểm lâm.",
        "pcccr": ("v2.pcccr.vn hiển thị cấp nguy cơ III–V theo xã tính từ số ngày khô hanh và đếm điểm cháy; trang không công bố F1/AUC "
                  "trên cùng lưới, cùng nhãn, cùng ngày. Vì vậy không so thô F1/AUC với con số nhớ từ trang đó; so công bằng phải cùng lưới, "
                  "cùng nhãn, cùng ngày và cùng diện tích cảnh báo như bảng ở đây."),
        "tolerant": ("Chấm dung sai: vụ cháy = các ô-ngày cháy liền nhau trong 3×3 ô và ±1 ngày; cảnh báo 'gần đám cháy thật' nếu nằm trong 3×3 ô "
                     "quanh một ô-ngày cháy, từ 1 ngày trước đến ngày cuối của vụ. Chỉ là số bổ sung; số chính vẫn chấm đúng ô, đúng ngày."),
        "tiebreak": ("Xác suất phục vụ chỉ có vài trăm mức (bậc isotonic) nên nhiều ô đồng hạng. Xếp theo điểm thô của chính mô hình (không khớp "
                     "tham số nào) cho PR-AUC 0,210 thay vì 0,205; cảnh báo tại ngưỡng không đổi."),
    },
}
(OUT / "eval_summary_canonical.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("presets:", [(p["date"], p["kind"], p["n_fire_cells"], p["n_viirs"]) for p in presets])
print("wrote", OUT / "eval_summary_canonical.json", round((OUT / "eval_summary_canonical.json").stat().st_size / 1024), "KB")
