"""v6 Chặng C2: kiểm định MỘT LẦN trên test 2025-01-01 → ngày cuối có nhãn (ở máy, $0). Chỉ để BÁO CÁO.

Chạy sau khi việc chọn trên val 2024 đã khép lại (scripts/v6_select.py: không bản nào đạt mọi tiêu chí). Danh sách mở
cố định trước (reports/v6/exp/TEST_OPENED.log): X0_v5base, X0b_v42ref, X1b_alpha0, X6_combo, S2 = stacking chung
[X6, X4, X0b] khớp trên TOÀN BỘ 2024. Cùng giao thức với val: lead 1, fire_nwp, sai số NWP bốc mẫu seed 99.
Bản PHÁT HÀNH v5.0 (models/v4) và v4.2 (models/v4_2) được dự báo lại ở đây bằng fire_nwp (cache test cũ là fire_core).

Ghi: reports/v6/TEST_ONCE.md, reports/v6/test_once.json, data/v4/diag/v6_test_scores.parquet
Chạy: PYTHONIOENCODING=utf-8 python -X utf8 scripts/v6_test_once.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from v6_select import KS, RBAR_KS, logit  # noqa: E402

from vnfire.config import MODELS_V4, TEST_START, V4_INTERIM, VAL_END, VAL_START  # noqa: E402
from vnfire.eval.metrics import best_f1_threshold  # noqa: E402
from vnfire.features.nwp_error import ErrorInjector  # noqa: E402
from vnfire.features.nwp_features import inject_nwp  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402
from vnfire.models.forecaster import Forecaster  # noqa: E402
from vnfire.regions import REGION_NAMES  # noqa: E402

EXP = ROOT / "reports" / "v6" / "exp"
VAL_CACHE = ROOT / "data" / "v4" / "diag" / "val_lead1_2024_v6.parquet"
EVENTS = ROOT / "data" / "v4" / "interim" / "press_events_v6.parquet"
OUT = ROOT / "reports" / "v6"
SCORES = ROOT / "data" / "v4" / "diag" / "v6_test_scores.parquet"
OPEN = ["X0_v5base", "X0b_v42ref", "X1b_alpha0", "X6_combo"]
STACK = ["X6_combo", "X4_newspec", "X0b_v42ref"]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def stack_feats(d: pd.DataFrame) -> np.ndarray:
    new = (~d["ongoing"].to_numpy()).astype(np.float64)
    Z = [logit(d[c].to_numpy()) for c in STACK]
    return np.column_stack(Z + [Z[1] * new, new])


def release_test(store, last) -> pd.DataFrame:
    cache = ROOT / "data" / "v4" / "diag" / f"test_lead1_nwp_{TEST_START}_{last.date()}_release.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    m5, m42 = Forecaster(MODELS_V4).bind(store), Forecaster(ROOT / "models" / "v4_2").bind(store)
    log(f"phát hành: {m5.meta.get('release')} / {m42.meta.get('release', 'v4.2')}")
    inj = ErrorInjector(pd.read_parquet(V4_INTERIM / "nwp" / "error_pools_2024.parquet"), seed=99)
    rows = store.full_grid_rows(TEST_START, last, 1)
    n = len(rows["t0"])
    p5, p42 = np.empty(n, np.float32), np.empty(n, np.float32)
    step = 200_000
    for i in range(0, n, step):
        sl = slice(i, i + step)
        t0, c, ld = rows["t0"][sl], rows["cell"][sl], rows["lead"][sl]
        Xn = store.make_X(t0, c, ld, nwp=inject_nwp(store, t0, c, ld, inj))
        p5[sl], p42[sl] = m5.predict("fire_nwp", Xn, 1), m42.predict("fire_nwp", Xn, 1)
        log(f"  {min(i + step, n):,}/{n:,}")
    T, cell = rows["T"], rows["cell"]
    t0 = T - 1
    y = store.y_fire
    ong = (y[np.maximum(t0, 0), cell] > 0) | (y[np.maximum(t0 - 1, 0), cell] > 0)
    df = pd.DataFrame({"T": T.astype(np.int32), "cell": cell.astype(np.int32), "y": rows["y"].astype(bool),
                       "ongoing": ong, "R_v50": p5, "R_v42": p42})
    df.to_parquet(cache, index=False)
    return df


def metrics(df: pd.DataFrame, col: str, val: pd.DataFrame | None, n_cells: int) -> tuple[dict, np.ndarray]:
    y = df["y"].to_numpy()
    new = y & ~df["ongoing"].to_numpy()
    reg = df["region"].to_numpy()
    pct = (df.groupby("T")[col].rank(ascending=False, method="average") / n_cells).to_numpy()
    out = {"pr_auc": round(float(average_precision_score(y, df[col])), 4)}
    for k in KS:
        out[f"top{k}"] = round(float((pct[y] <= k / 100).mean()), 4)
        out[f"top{k}_new"] = round(float((pct[new] <= k / 100).mean()), 4)
    out["rbar"] = round(float(np.mean([out[f"top{k}"] for k in RBAR_KS])), 4)
    out["top5_by_region"] = {REGION_NAMES[r]: round(float((pct[y & (reg == r)] <= 0.05).mean()), 4)
                             for r in range(len(REGION_NAMES)) if (y & (reg == r)).any()}
    if val is not None:  # ngưỡng cảnh báo: isotonic + F1 trên VAL, áp nguyên cho test
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(val[col], val["y"])
        thr = float(best_f1_threshold(val["y"].to_numpy(), iso.predict(val[col])))
        al = iso.predict(df[col]) >= thr
        tp = int((al & y).sum())
        out["alerts_per_day"] = round(float(al.sum() / df["T"].nunique()), 1)
        out["alert_precision"] = round(tp / max(int(al.sum()), 1), 3)
        out["alert_recall"] = round(tp / max(int(y.sum()), 1), 3)
        out["alert_recall_by_region"] = {REGION_NAMES[r]: round(float(al[y & (reg == r)].mean()), 3)
                                         for r in range(len(REGION_NAMES)) if (y & (reg == r)).any()}
    return out, pct


def grid005(store, df: pd.DataFrame, cols: list[str], last) -> dict:
    """Bản trung thực như grid005.evaluate: S từ lịch sử 2012–2024, g khớp trên 2024 (S 2012–2023), chấm cháy test."""
    import lightgbm as lgb

    from vnfire.models import grid005 as G

    px = G.pixel_table()
    px = px[px["cell_idx"] < store.n_cells].reset_index(drop=True)
    pts = G.forest_points()
    bst = lgb.Booster(model_file=str(MODELS_V4 / "downscale_1km.txt"))
    S_val = G.sub_share(px, G.share_from_history(bst, px, pts, "2012-01-20", "2023-12-31"), store.n_cells)
    S_te = G.sub_share(px, G.share_from_history(bst, px, pts, "2012-01-20", "2024-12-31"), store.n_cells)
    g = G.fit_g(G.sub_fire_days(pts, px, str(VAL_START), str(VAL_END)), S_val).predict(S_te)
    fires = G.sub_fire_days(pts, px, str(TEST_START), str(last.date()))
    n = store.n_cells
    T, cell = df["T"].to_numpy(), df["cell"].to_numpy()
    sub = (cell[:, None] * 4 + np.arange(4)[None, :]).ravel()
    T4 = np.repeat(T, 4)
    y05 = pd.MultiIndex.from_arrays([store.dates[T4], sub]).isin(pd.MultiIndex.from_arrays([fires["vn_date"], fires["sub"]]))
    ong = np.repeat(df["ongoing"].to_numpy(), 4)[y05]
    reg = np.repeat(df["region"].to_numpy(), 4)[y05]
    res = {"n_pos": int(y05.sum())}
    for c in cols:
        p05 = np.repeat(df[c].to_numpy(), 4) * g[sub]
        pct = (pd.DataFrame({"T": T4, "p": p05}).groupby("T")["p"].rank(ascending=False, method="average")
               / (4 * n)).to_numpy()[y05]
        res[c] = {**{f"top{k}": round(float((pct <= k / 100).mean()), 4) for k in KS},
                  **{f"top{k}_new": round(float((pct[~ong] <= k / 100).mean()), 4) for k in (1, 5, 10)},
                  "top5_tay_nguyen": round(float((pct[reg == REGION_NAMES.index("Tây Nguyên")] <= 0.05).mean()), 4)}
        log(f"  0,05° {c} top5 {res[c]['top5']}")
    return res


def press(store, df: pd.DataFrame, pcts: dict[str, np.ndarray]) -> tuple[pd.DataFrame, dict]:
    e = pd.read_parquet(EVENTS)
    e = e[(e["kind"] == "press") & e["dup_of_event_id"].isna() & (e["split"] == "test_2025plus")
          & e["in_forest_grid"].astype(bool) & (e["date_precision"] == "day")
          & ~e["flags"].fillna("").str.contains("non_forest|approx_date")
          & e["geo_level"].isin(["commune", "district", "given_coords", "catalog_coords"])
          & ~e.get("curated_after_freeze", pd.Series(False, index=e.index)).fillna(False).astype(bool)
          & e.get("excluded_reason", pd.Series(None, index=e.index, dtype=object)).isna()]  # 25/12: vụ thêm sau khi chốt
    gid = {g: i for i, g in enumerate(store.grid["grid_id"])}
    la = np.round(store.grid["lat_center"].to_numpy() * 10).astype(int)
    lo = np.round(store.grid["lon_center"].to_numpy() * 10).astype(int)
    key = pd.Series(np.arange(len(df)), index=pd.MultiIndex.from_arrays([df["T"].to_numpy(), df["cell"].to_numpy()]))
    rows = []
    for r in e.itertuples():
        c = gid.get(r.grid_id_010)
        T = store.date_index(r.fire_date)
        if c is None or (T, c) not in key.index:
            continue
        nb = np.nonzero((np.abs(la - la[c]) <= 1) & (np.abs(lo - lo[c]) <= 1))[0]
        idx_nb = [key.loc[(T, j)] for j in nb if (T, j) in key.index]
        i = key.loc[(T, c)]
        rec = {"event_id": r.event_id, "fire_date": r.fire_date, "region": REGION_NAMES[store.region[c]],
               "sat_detected": r.sat_detected, "multi_site": "multi_site" in (r.flags or ""), "http": r.http_status}
        for k, v in pcts.items():
            rec[f"{k}_pct"] = round(float(v[i]) * 100, 1)
            rec[f"{k}_best3x3"] = round(float(v[idx_nb].min()) * 100, 1)
        rows.append(rec)
    t = pd.DataFrame(rows)
    summ = {"n": len(t), "sat_detected": int(t["sat_detected"].eq(True).sum()), "sat_missed": int(t["sat_detected"].eq(False).sum()),
            "random_exact_median_pct": 50.0, "random_best3x3_median_pct": 7.4, "random_best3x3_p_top5": 0.37}
    for k in pcts:
        summ[k] = {"median_exact": float(t[f"{k}_pct"].median()), "median_best3x3": float(t[f"{k}_best3x3"].median()),
                   "exact_in_top5": int((t[f"{k}_pct"] <= 5).sum()), "best3x3_in_top5": int((t[f"{k}_best3x3"] <= 5).sum()),
                   "sat_seen_median_exact": float(t.loc[t["sat_detected"].eq(True), f"{k}_pct"].median()),
                   "sat_missed_median_exact": float(t.loc[t["sat_detected"].eq(False), f"{k}_pct"].median())}
    return t, summ


def main() -> None:
    t_all = time.time()
    store = FeatureStore(mmap=True)
    last = store.dates[np.nonzero(store.label_valid)[0].max()]
    df = release_test(store, last)
    for n in OPEN + ["X4_newspec"]:
        z = np.load(EXP / f"{n}_test_sealed.npz")
        assert (z["T"].astype(np.int32) == df["T"].to_numpy()).all() and (z["cell"] == df["cell"].to_numpy()).all(), n
        df[n] = z["pt_raw"]
    df["region"] = store.region[df["cell"].to_numpy()]
    # val (để khớp S2 và ngưỡng cảnh báo) — CHỈ 2024
    val = pd.read_parquet(VAL_CACHE, columns=["T", "cell", "y", "ongoing", "p_v5", "p_v42"]).rename(
        columns={"p_v5": "R_v50", "p_v42": "R_v42"})
    for n in OPEN + ["X4_newspec"]:
        val[n] = np.load(EXP / f"{n}_val.npz")["pv_raw"]
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(stack_feats(val), val["y"])
    val["S2"] = lr.predict_proba(stack_feats(val))[:, 1]  # xác suất (không phải logit): lớp 0,05° nhân với g
    df["S2"] = lr.predict_proba(stack_feats(df))[:, 1]
    cols = ["R_v42", "R_v50"] + OPEN + ["S2"]
    res, pcts = {}, {}
    for c in cols:
        res[c], pcts[c] = metrics(df, c, val, store.n_cells)
        log(f"{c:12s} R̄ {res[c]['rbar']:.4f} top5 {res[c]['top5']:.4f} new5 {res[c]['top5_new']:.4f} "
            f"TN {res[c]['top5_by_region']['Tây Nguyên']:.4f} PR {res[c]['pr_auc']:.4f} al/d {res[c]['alerts_per_day']} "
            f"rec {res[c]['alert_recall']}")
    log("0,05°…")
    try:
        r05 = grid005(store, df, ["R_v42", "R_v50", "X0b_v42ref", "S2"], last)
    except Exception as exc:  # noqa: BLE001
        r05 = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        log(f"  ! 0,05° lỗi {exc}")
    pr, prs = press(store, df, {c: pcts[c] for c in ["R_v42", "R_v50", "X0b_v42ref", "S2"]})
    out = {"test_period": [str(TEST_START), str(last.date())], "n_rows": int(len(df)), "n_pos": int(df["y"].sum()),
           "opened": cols, "results_010": res, "results_005": r05, "press_test": prs, "elapsed_s": round(time.time() - t_all)}
    (OUT / "test_once.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    df[["T", "cell"] + cols].to_parquet(SCORES, index=False)
    L = [f"# Chặng C2 (v6): kiểm định một lần trên test {out['test_period'][0]} → {out['test_period'][1]} "
         "(tự sinh bởi scripts/v6_test_once.py)", "",
         "Lead 1, fire_nwp, sai số NWP bốc mẫu seed 99 (như val). Ngưỡng cảnh báo = isotonic + F1 khớp trên VAL 2024, "
         "áp nguyên cho test. Mở sau khi chọn trên val đã khép lại; KHÔNG dùng để chọn.", "",
         "| mô hình | R̄ | top1 | top2 | top5 | top10 | cháy mới top5 | Tây Nguyên top5 | PR-AUC | cảnh báo/ngày | recall cảnh báo | precision |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cols:
        r = res[c]
        L.append(f"| {c} | {r['rbar'] * 100:.2f} | {r['top1'] * 100:.1f} | {r['top2'] * 100:.1f} | {r['top5'] * 100:.1f} | "
                 f"{r['top10'] * 100:.1f} | {r['top5_new'] * 100:.1f} | {r['top5_by_region']['Tây Nguyên'] * 100:.1f} | "
                 f"{r['pr_auc']:.4f} | {r['alerts_per_day']} | {r['alert_recall'] * 100:.1f}% | {r['alert_precision']:.3f} |")
    L += ["", "## Top 5 % theo vùng (%)", "", "| mô hình | " + " | ".join(REGION_NAMES) + " |", "|---|" + "---|" * len(REGION_NAMES)]
    for c in cols:
        L.append(f"| {c} | " + " | ".join(f"{res[c]['top5_by_region'].get(k, float('nan')) * 100:.1f}" for k in REGION_NAMES) + " |")
    L += ["", "## Recall của cảnh báo (ngưỡng F1 từ val) theo vùng (%)", "", "| mô hình | " + " | ".join(REGION_NAMES) + " |",
          "|---|" + "---|" * len(REGION_NAMES)]
    for c in cols:
        L.append(f"| {c} | " + " | ".join(f"{res[c]['alert_recall_by_region'].get(k, float('nan')) * 100:.1f}" for k in REGION_NAMES) + " |")
    L += ["", "## Lớp 0,05° (S lịch sử 2012–2024, g khớp 2024)", "", "```", json.dumps(r05, ensure_ascii=False, indent=1), "```",
          "", f"## Vụ báo chí test (n = {prs['n']}; vệ tinh thấy {prs['sat_detected']}, bỏ sót {prs['sat_missed']})", "",
          "Mốc ngẫu nhiên: ô chính xác trung vị 50 %; ô tốt nhất 3×3 trung vị 7,4 %, xác suất vào top 5 % là 37 %.", "",
          pr.to_markdown(index=False), "", "```", json.dumps({k: v for k, v in prs.items() if isinstance(v, dict)},
                                                               ensure_ascii=False, indent=1), "```"]
    (OUT / "TEST_ONCE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"xong {out['elapsed_s']} s → reports/v6/TEST_ONCE.md")


if __name__ == "__main__":
    main()
