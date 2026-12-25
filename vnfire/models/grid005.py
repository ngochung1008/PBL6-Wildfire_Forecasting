"""Sản phẩm lưới 0,05° (~5,5 km): gộp lớp 1 km, không train lại mô hình thời tiết.

Mỗi ô 0,10° (tâm ở bội số 0,1°) chia thành 4 ô con 0,05° (tâm ở tâm ô ± 0,025°), mỗi ô con gồm 25 pixel 0,01°.

    P(ô con, T) = P(ô cha, T) × g(S_ô con)

* ``S`` = tổng tỉ trọng ``share`` của mô hình độ nhạy cảm 1 km (``models/v4/downscale_1km.txt``) trên 25 pixel của ô con.
  Tổng ``S`` trong một ô cha bằng 1. ``S`` chỉ phụ thuộc dữ liệu tĩnh và lịch sử cháy trước thời điểm dùng.
* ``g`` = P(ô con có cháy | ô cha có cháy), hồi quy isotonic tăng dần theo ``S``.
  Fit trên **năm 2024 (val)**, với ``S`` tính từ lịch sử cháy 2012–2023. Mô hình 1 km học nhãn 2018–2023, nên 2024 nằm
  ngoài dữ liệu train của nó. Tổng ``g`` của 4 ô con khoảng 1,1–1,2 vì một ô cha đang cháy có thể có nhiều ô con cháy.
* Chấm điểm trung thực trên test 2025 → ngày cuối của file điểm cháy:
  ``S`` tính từ lịch sử 2012–2024, ``P(ô cha)`` là dự báo ``fire_core`` của v4 (chỉ dùng dữ liệu đến t₀).
  So với: (a) chia đều trong ô cha (không dùng thông tin 1 km), (b) khí hậu cháy 0,05° theo tháng (train 2012–2023).
* Bản vận hành: ``S`` tính từ toàn bộ lịch sử (cột ``share`` trong ``pixel_q_1km.parquet``), cùng hàm ``g``.
  Ghi ra ``data/v4/static/sub005_map.parquet``. Bản tin hằng ngày chỉ cần nhân P(ô cha) với cột ``g``.

Chạy:  python -X utf8 -m vnfire.models.grid005 [--leads 1,7,30,90]
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from vnfire.config import MODELS_V4, REPORTS_V4, TEST_START, V4_INTERIM, V4_STATIC, VAL_END, VAL_START
from vnfire.models.downscale import features, fire_raster

SUB_MAP = V4_STATIC / "sub005_map.parquet"
META = MODELS_V4 / "grid005.json"  # thresholds per lead (chosen on val 2024) + g breakpoints
TRAIN_START, TRAIN_END = "2012-03-01", "2023-12-31"


def _log(m: str) -> None:
    print(f"[grid005 {time.strftime('%H:%M:%S')}] {m}", flush=True)


# ----------------------------------------------------------------------------------------------- geometry
def pixel_table() -> pd.DataFrame:
    """Pixel 0,01° → ô cha, ô con (sub = 4·cell + góc phần tư) và tâm ô con."""
    px = pd.read_parquet(V4_STATIC / "pixels_1km.parquet")
    q = pd.read_parquet(V4_STATIC / "pixel_q_1km.parquet", columns=["pix_r", "pix_c", "share"])
    px = px.merge(q, on=["pix_r", "pix_c"], how="left", validate="1:1")
    from vnfire.grid import load_grid

    g = load_grid()
    lat0 = g["lat_center"].to_numpy()[px["cell_idx"].to_numpy()]
    lon0 = g["lon_center"].to_numpy()[px["cell_idx"].to_numpy()]
    north = (px["lat"].to_numpy() >= lat0).astype(int)
    east = (px["lon"].to_numpy() >= lon0).astype(int)
    px["sub"] = px["cell_idx"].to_numpy() * 4 + north * 2 + east
    px["sub_lat"] = np.round(lat0 + np.where(north == 1, 0.025, -0.025), 3)
    px["sub_lon"] = np.round(lon0 + np.where(east == 1, 0.025, -0.025), 3)
    return px


def sub_share(px: pd.DataFrame, pixel_share: np.ndarray, n_cells: int) -> np.ndarray:
    """Tổng tỉ trọng pixel trong từng ô con, chuẩn hoá để tổng trong ô cha = 1."""
    s = np.bincount(px["sub"].to_numpy(), weights=pixel_share, minlength=4 * n_cells)
    tot = s.reshape(n_cells, 4).sum(axis=1, keepdims=True)
    return (s.reshape(n_cells, 4) / np.where(tot > 0, tot, 1.0)).ravel()


def share_from_history(bst: lgb.Booster, px: pd.DataFrame, pts: pd.DataFrame, a: str, b: str) -> np.ndarray:
    hist = fire_raster(pts, a, b)
    n_years = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
    s = bst.predict(features(px, hist, n_years))
    return s / pd.Series(s).groupby(px["cell_idx"].to_numpy()).transform("sum").to_numpy()


# ----------------------------------------------------------------------------------------------- labels
def forest_points() -> pd.DataFrame:
    """Điểm cháy rừng của cảm biến chính mỗi ngày (cùng quy tắc với nhãn v4: S-NPP → NOAA-20 → NOAA-21)."""
    p = pd.read_parquet(V4_INTERIM / "firms_points.parquet", columns=["vn_date", "pix_r", "pix_c", "satellite", "fire_class"])
    sat = p["satellite"].astype(str)
    days = p["vn_date"]
    has = {s: set(days[sat == s].unique()) for s in ("N", "N20", "N21")}
    use = np.where(days.isin(has["N"]), "N", np.where(days.isin(has["N20"]), "N20", "N21"))
    p = p[(sat.to_numpy() == use) & (p["fire_class"].astype(str) == "forest").to_numpy()]
    return p[["vn_date", "pix_r", "pix_c"]].reset_index(drop=True)


def sub_fire_days(pts: pd.DataFrame, px: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """(ngày, ô con) có ít nhất một điểm cháy rừng."""
    key = px.set_index(["pix_r", "pix_c"])["sub"]
    s = pts[(pts["vn_date"] >= a) & (pts["vn_date"] <= b)]
    sub = key.reindex(pd.MultiIndex.from_arrays([s["pix_r"], s["pix_c"]])).to_numpy()
    out = pd.DataFrame({"vn_date": s["vn_date"].to_numpy(), "sub": sub}).dropna()
    out["sub"] = out["sub"].astype(np.int64)
    return out.drop_duplicates().reset_index(drop=True)


def fit_g(fires: pd.DataFrame, S: np.ndarray) -> IsotonicRegression:
    """Trên mọi ngày-ô cha có cháy: y = ô con có cháy, x = S của ô con."""
    fires = fires.assign(cell=fires["sub"] // 4)
    parent = fires[["vn_date", "cell"]].drop_duplicates()
    subs = (parent["cell"].to_numpy()[:, None] * 4 + np.arange(4)[None, :]).ravel()
    days = np.repeat(parent["vn_date"].to_numpy(), 4)
    burned = set(zip(fires["vn_date"].to_numpy(), fires["sub"].to_numpy()))
    y = np.fromiter(((d, s) in burned for d, s in zip(days, subs)), dtype=np.int8, count=len(subs))
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(S[subs], y)
    _log(f"g fitted on {len(parent):,} parent fire cell-days; sub burn rate {y.mean():.3f}; "
         f"burning subs per burning parent {y.sum() / len(parent):.2f}")
    return iso


# ----------------------------------------------------------------------------------------------- evaluation
def _topk_capture(day: np.ndarray, y: np.ndarray, p: np.ndarray, frac: float) -> float:
    """Tỉ lệ ô cháy nằm trong top ``frac`` diện tích rủi ro nhất của từng ngày."""
    df = pd.DataFrame({"d": day, "y": y, "p": p + 1e-12 * np.random.default_rng(0).random(len(p))})
    df["r"] = df.groupby("d")["p"].rank(ascending=False, method="first")
    n_per_day = df.groupby("d")["p"].transform("size")
    hit = df.loc[df["r"] <= np.maximum(1, np.floor(frac * n_per_day)), "y"].sum()
    return float(hit / max(df["y"].sum(), 1))


def _report(y: np.ndarray, p: np.ndarray, day: np.ndarray, thr: float | None = None) -> dict:
    r = {"pr_auc": round(float(average_precision_score(y, p)), 4), "roc_auc": round(float(roc_auc_score(y, p)), 4),
         "base_rate": round(float(y.mean()), 5), "mean_pred": round(float(p.mean()), 5),
         "recall_top1pct_area": round(_topk_capture(day, y, p, 0.01), 4),
         "recall_top5pct_area": round(_topk_capture(day, y, p, 0.05), 4)}
    if thr is not None:
        a = p >= thr
        tp = float((a & (y == 1)).sum())
        prec, rec = tp / max(a.sum(), 1), tp / max(y.sum(), 1)
        r.update(threshold=round(float(thr), 5), precision=round(prec, 4), recall=round(rec, 4),
                 f1=round(2 * prec * rec / max(prec + rec, 1e-9), 4))
    return r


def _best_f1_thr(y: np.ndarray, p: np.ndarray) -> float:
    from vnfire.eval.metrics import best_f1_threshold

    return float(best_f1_threshold(y, p))


def evaluate(leads=(1, 7, 30, 90)) -> dict:
    from vnfire.features.samples import FeatureStore
    from vnfire.models.forecaster import Forecaster

    t_all = time.perf_counter()
    px = pixel_table()
    store = FeatureStore(mmap=True)
    n_cells = store.n_cells
    px = px[px["cell_idx"] < n_cells].reset_index(drop=True)
    pts = forest_points()
    last = str(pts["vn_date"].max().date())
    bst = lgb.Booster(model_file=str(MODELS_V4 / "downscale_1km.txt"))

    # ---- g on val 2024 with history 2012–2023 (never seen by the 1 km model's labels or by g's test)
    S_val = sub_share(px, share_from_history(bst, px, pts, "2012-01-20", "2023-12-31"), n_cells)
    g = fit_g(sub_fire_days(pts, px, str(VAL_START), str(VAL_END)), S_val)
    # ---- test S with history up to 2024
    S_te = sub_share(px, share_from_history(bst, px, pts, "2012-01-20", "2024-12-31"), n_cells)
    g_val, g_te = g.predict(S_val), g.predict(S_te)

    # ---- 0.05° climatology baseline: (sub, month) frequency on train years
    tr = sub_fire_days(pts, px, TRAIN_START, TRAIN_END)
    tr["m"] = tr["vn_date"].dt.month
    n_days_m = pd.Series(pd.date_range(TRAIN_START, TRAIN_END).month).value_counts()
    clim = np.zeros((4 * n_cells, 13), dtype=np.float32)
    cnt = tr.groupby(["sub", "m"]).size()
    clim[cnt.index.get_level_values(0), cnt.index.get_level_values(1)] = (
        cnt.to_numpy() / n_days_m.reindex(cnt.index.get_level_values(1)).to_numpy())

    fc = Forecaster().bind(store)
    thresholds: dict[str, float] = {}
    res: dict = {"test_period": [str(TEST_START), last], "val_period": [str(VAL_START), str(VAL_END)],
                 "g_fit": {"n_points": int(len(g.X_thresholds_)),
                           "mean_sum_g_per_cell": round(float(g_te.reshape(n_cells, 4).sum(axis=1).mean()), 3)},
                 "leads": {}}
    for k in leads:
        tk = time.perf_counter()
        out = {}
        for split, a, b, gg in (("val", VAL_START, VAL_END, g_val), ("test", TEST_START, last, g_te)):
            rows = store.full_grid_rows(a, b, k)
            p10 = np.empty(len(rows["t0"]), dtype=np.float32)
            step = 300_000
            for i in range(0, len(p10), step):
                sl = slice(i, i + step)
                X = store.make_X(rows["t0"][sl], rows["cell"][sl], rows["lead"][sl])
                p10[sl] = fc.predict("fire_core", X, k)
            T, cell = rows["T"], rows["cell"]
            dates = store.dates[T]
            fires = sub_fire_days(pts, px, str(pd.Timestamp(a).date()), str(pd.Timestamp(b).date()))
            # 0.05° rows: every (T, sub) of the same target days
            sub = (cell[:, None] * 4 + np.arange(4)[None, :]).ravel()
            dsub = np.repeat(dates.values, 4)
            fire_key = pd.MultiIndex.from_arrays([fires["vn_date"], fires["sub"]])
            y05 = pd.MultiIndex.from_arrays([dsub, sub]).isin(fire_key).astype(np.int8)
            p05 = (np.repeat(p10, 4) * gg[sub]).astype(np.float32)
            p05_uniform = (np.repeat(p10, 4) * 0.25).astype(np.float32)
            p05_clim = clim[sub, pd.DatetimeIndex(dsub).month.to_numpy()]
            y10 = y05.reshape(-1, 4).max(axis=1)  # parent label rebuilt from the same points (consistency)
            day10, day05 = T, np.repeat(T, 4)
            if split == "val":
                thr05 = _best_f1_thr(y05, p05)
                thr10 = _best_f1_thr(y10, p10)
                thresholds[str(k)] = round(thr05, 6)
                continue
            agree = float((y10 == (store.y_fire[T, cell] > 0)).mean())
            out = {
                "n_rows_010": int(len(p10)), "n_rows_005": int(len(p05)), "label_agreement_010_vs_cube": round(agree, 5),
                "v4_010": _report(y10, p10, day10, thr10),
                "v4_005_from_1km": _report(y05, p05, day05, thr05),
                "uniform_split_005": _report(y05, p05_uniform, day05),
                "climatology_005": _report(y05, p05_clim, day05),
            }
        res["leads"][str(k)] = out
        _log(f"lead {k}: 0.05° PR-AUC v4 {out['v4_005_from_1km']['pr_auc']} | uniform {out['uniform_split_005']['pr_auc']} | "
             f"clim {out['climatology_005']['pr_auc']} | top5% area v4 {out['v4_005_from_1km']['recall_top5pct_area']} "
             f"vs 0.1° {out['v4_010']['recall_top5pct_area']} ({time.perf_counter() - tk:.0f}s)")

    # ---- operational map: S from all history (pixel_q_1km.share), same g
    S_op = sub_share(px, px["share"].fillna(0).to_numpy(), n_cells)
    first = px.drop_duplicates("sub").set_index("sub").sort_index()
    m = pd.DataFrame({"sub": np.arange(4 * n_cells), "cell_idx": np.arange(4 * n_cells) // 4})
    m["lat"] = first["sub_lat"].reindex(m["sub"]).to_numpy()
    m["lon"] = first["sub_lon"].reindex(m["sub"]).to_numpy()
    m["S"] = S_op.astype(np.float32)
    m["g"] = g.predict(S_op).astype(np.float32)
    m["sub_id"] = [f"VN_005_{int(round(a * 1000)):05d}_{int(round(b * 1000)):06d}" for a, b in zip(m["lat"], m["lon"])]
    m.to_parquet(SUB_MAP, index=False)
    META.write_text(json.dumps({"thresholds": thresholds, "g_x": [float(v) for v in g.X_thresholds_],
                                "g_y": [float(v) for v in g.y_thresholds_], "val_period": res["val_period"],
                                "note": "P(0.05° sub) = P(0.1° cell) x g; alert if P >= threshold of the nearest evaluated lead"},
                               indent=2), encoding="utf-8")
    res["operational_map"] = {"file": str(SUB_MAP.relative_to(SUB_MAP.parents[3])), "subcells": int(len(m))}
    res["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    REPORTS_V4.mkdir(parents=True, exist_ok=True)
    (REPORTS_V4 / "grid005_eval.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(res)
    return res


def write_markdown(res: dict) -> None:
    L = [
        "# Bản đồ 0,05° gộp từ lớp 1 km — đánh giá trên test (sinh tự động bởi `vnfire.models.grid005`)",
        "",
        f"- Test: {res['test_period'][0]} → {res['test_period'][1]}. Hàm hiệu chỉnh `g` và ngưỡng F1 chọn trên val {res['val_period'][0]} → {res['val_period'][1]}.",
        f"- Công thức: P(ô 0,05°) = P(ô 0,1° của v4) × g(S), với S = tỉ trọng 1 km của ô con. Tổng g trung bình trong một ô cha: {res['g_fit']['mean_sum_g_per_cell']}.",
        "- Nhãn: điểm cháy rừng VIIRS của cảm biến chính mỗi ngày (giống nhãn v4).",
        "- \"Top 5% diện tích\": mỗi ngày chọn 5% số ô rủi ro nhất, đo tỉ lệ ô cháy bắt được. Cùng 5% diện tích ở 0,1° và 0,05° là cùng số km² tuần tra.",
        "",
        "| Lead | Lưới | Mô hình | PR-AUC | ROC-AUC | Top 1% diện tích | Top 5% diện tích | F1 (ngưỡng val) | TB dự báo / tỉ lệ thật |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, e in res["leads"].items():
        for grid, name, key in (("0,1°", "v4 (ô 0,1°)", "v4_010"), ("0,05°", "**v4 gộp 1 km**", "v4_005_from_1km"),
                                ("0,05°", "chia đều trong ô", "uniform_split_005"), ("0,05°", "khí hậu 0,05°", "climatology_005")):
            r = e[key]
            f1 = f"{r['f1']:.3f}" if "f1" in r else "—"
            L.append(f"| {k} | {grid} | {name} | {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['recall_top1pct_area']:.1%} | "
                     f"{r['recall_top5pct_area']:.1%} | {f1} | {r['mean_pred']:.4f} / {r['base_rate']:.4f} |")
    L += ["", "PR-AUC ở hai lưới không so trực tiếp được (tỉ lệ cháy khác nhau). So sánh công bằng giữa hai lưới là cột \"Top x% diện tích\".", ""]
    (REPORTS_V4 / "GRID005_EVAL.md").write_text("\n".join(L), encoding="utf-8")


def _nearest_threshold(th: dict, lead: int) -> float:
    keys = np.array(sorted(int(k) for k in th))
    return float(th[str(int(keys[np.argmin(np.abs(keys - lead))]))])


def forecast_005(cells: pd.DataFrame, sub_map: pd.DataFrame | None = None, meta: dict | None = None) -> pd.DataFrame:
    """Bản tin hằng ngày: ``cells`` (cell_idx, lead, p_fire, …) → mọi ô 0,05° cho mọi lead.

    Mức rủi ro dùng cùng thang với ô 0,1°: 0,5× · 1× · 2× · 4× ngưỡng F1 của lead (ngưỡng 0,05° chọn trên val 2024).
    """
    m = pd.read_parquet(SUB_MAP) if sub_map is None else sub_map
    meta = json.loads(META.read_text(encoding="utf-8")) if meta is None else meta
    c = cells[["cell_idx", "lead", "p_fire"]].merge(m[["sub", "sub_id", "cell_idx", "lat", "lon", "g"]], on="cell_idx")
    p = (c["p_fire"].to_numpy() * c["g"].to_numpy()).astype(np.float32)
    thr = c["lead"].map({k: _nearest_threshold(meta["thresholds"], int(k)) for k in c["lead"].unique()}).to_numpy(np.float32)
    out = pd.DataFrame({
        "sub": c["sub"].to_numpy(np.int32), "sub_id": c["sub_id"], "cell_idx": c["cell_idx"].to_numpy(np.int32),
        "lead": c["lead"].to_numpy(np.int16), "lat": c["lat"].to_numpy(np.float32), "lon": c["lon"].to_numpy(np.float32),
        "p_fire": p, "threshold": thr, "alert": (p >= thr).astype(np.int8),
        "risk_level": (1 + (p >= 0.5 * thr).astype(int) + (p >= thr) + (p >= 2 * thr) + (p >= 4 * thr)).astype(np.int8),
    })
    return out.sort_values(["lead", "sub"]).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", default="1,7,30,90")
    a = ap.parse_args()
    evaluate(tuple(int(x) for x in a.leads.split(",")))
