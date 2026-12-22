"""Chặng B (v6): chẩn đoán lỗi có hệ thống trên dữ liệu ≤ 2024. Chạy ở máy, $0, chỉ ĐỌC mô hình (không huấn luyện).

Nguồn: cube đặc trưng ở máy, models/v4 (= v5.0 đang phục vụ), models/v4_2 (v4.2), data/v4/interim/press_events_v6.parquet.

1. val 2024 (sạch: mô hình chỉ học ≤ 2023; 2024 chỉ dùng dừng sớm/ngưỡng), lead 1, toàn lưới 2.793 ô × 366 ngày:
   * v5.0 fire_nwp (đang phục vụ; thời tiết dự báo = ERA5 thật + sai số Open-Meteo 2024 bốc mẫu, seed 99 như evaluate.py)
   * v5.0 fire_nwp "oracle" (sai số dự báo = 0 → đo phần lỗi do NWP)
   * v5.0 fire_core (không dùng dự báo thời tiết), v4.2 fire_nwp (cùng sai số bốc mẫu)
   Đo theo nhóm: tất cả / cháy mới bùng / cháy tiếp diễn / từng vùng (vnfire/regions.py):
   recall tại top 1/2/5/10/20 % diện tích (xếp hạng toàn quốc từng ngày), phân vị hạng, top-% tối thiểu để bắt 50 %/80 %.
   Lớp 0,05° (grid005: P(ô) × g): cùng các chỉ số trên 11.172 ô con. LƯU Ý: g được khớp trên chính vụ cháy 2024
   (như grid005.evaluate) → số 0,05° trên val hơi lạc quan.
2. Phân loại ô-ngày cháy bị trượt (ngoài top 5 %, v5.0 phục vụ), ưu tiên theo thứ tự:
   (b) NWP: bản oracle bắt được (≤ top 5 %) → sai số dự báo thời tiết làm trượt
   (c) vùng: v4.2 bắt được mà v5.0 không → đặc trưng/trọng số vùng của v5 làm lệch hạng
   (d) thời tiết bình thường: FWI ngày đó dưới trung vị toàn quốc VÀ fwi_7d_z ≤ 0 (không khô bất thường)
   (a) còn lại: thời tiết khô/nguy hiểm nhưng mô hình vẫn xếp thấp → thiếu tín hiệu đánh lửa (người đốt, lịch sử cháy)
3. Vụ báo chí: val 2024 (sạch) và train ≤ 2023 (TRONG MẪU: ô-ngày có điểm VIIRS là mẫu dương lúc train → lạc quan;
   vụ vệ tinh bỏ sót là mẫu âm lúc train → bi quan). Hạng ô chính xác + ô tốt nhất 3×3 (bù sai số geocode), lead 1–3.

Ghi: reports/v6/diagnosis_val2024.json, reports/v6/DIAGNOSIS_TABLES.md; cache data/v4/diag/val_lead1_2024_v6.parquet
Chạy: PYTHONIOENCODING=utf-8 python -X utf8 scripts/v6_diagnosis_val.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vnfire.config import MODELS_V4, VAL_END, VAL_START, V4_INTERIM  # noqa: E402
from vnfire.features.nwp_error import ErrorInjector  # noqa: E402
from vnfire.features.nwp_features import inject_nwp  # noqa: E402
from vnfire.features.samples import FeatureStore  # noqa: E402
from vnfire.models.forecaster import Forecaster  # noqa: E402
from vnfire.regions import REGION_NAMES, region_names_of  # noqa: E402

CACHE = ROOT / "data" / "v4" / "diag" / "val_lead1_2024_v6.parquet"
EVENTS = ROOT / "data" / "v4" / "interim" / "press_events_v6.parquet"
OUT = ROOT / "reports" / "v6"
KS = (0.01, 0.02, 0.05, 0.10, 0.20)
MISS_K = 0.05


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class ZeroInj:
    """Dự báo hoàn hảo: sai số 0, mưa dự báo = mưa thật."""

    def draw(self, lead, dry, truth_rain):
        z = np.zeros((len(truth_rain), 5), dtype=np.float32)
        z[:, 4] = truth_rain
        return z


# ───────────────────────── dự báo toàn lưới val 2024 ─────────────────────────
def predict_grid(store, models, inj, zero, T_start, T_end, lead, extra=True) -> pd.DataFrame:
    rows = store.full_grid_rows(T_start, T_end, lead)
    names = store.feature_names()
    ix = {n: i for i, n in enumerate(names)}
    n = len(rows["t0"])
    out = {k: np.empty(n, np.float32) for k in ("p_v5", "p_v5_oracle", "p_v5_core", "p_v42")}
    wcols = ["fwi", "fwi_7d_z", "nesterov_log", "T_clim_ff", "rh_min", "dry_days", "wind_max", "ff_7d"]
    W = {c: np.empty(n, np.float32) for c in wcols}
    step = 200_000
    for i in range(0, n, step):
        sl = slice(i, i + step)
        t0, c, ld = rows["t0"][sl], rows["cell"][sl], rows["lead"][sl]
        X = store.make_X(t0, c, ld)
        out["p_v5_core"][sl] = models["v5"].predict("fire_core", X, lead)
        for cname in wcols:
            W[cname][sl] = X[:, ix[cname]]
        del X
        Xn = store.make_X(t0, c, ld, nwp=inject_nwp(store, t0, c, ld, inj))
        out["p_v5"][sl] = models["v5"].predict("fire_nwp", Xn, lead)
        out["p_v42"][sl] = models["v42"].predict("fire_nwp", Xn, lead)
        del Xn
        Xo = store.make_X(t0, c, ld, nwp=inject_nwp(store, t0, c, ld, zero))
        out["p_v5_oracle"][sl] = models["v5"].predict("fire_nwp", Xo, lead)
        del Xo
        gc.collect()
        if extra:
            log(f"  dự báo {min(i + step, n):,}/{n:,}")
    T, cell = rows["T"], rows["cell"]
    t0 = T - lead
    ongoing = (store.y_fire[np.maximum(t0, 0), cell] > 0) | (store.y_fire[np.maximum(t0 - 1, 0), cell] > 0)
    df = pd.DataFrame({"T": T.astype(np.int32), "cell": cell.astype(np.int32), "y": rows["y"].astype(bool),
                       "ongoing": ongoing, "rain_T": store.F["rain24"][T, cell].astype(np.float32), **out, **W})
    return df


def add_rank_pct(df: pd.DataFrame, cols, n_cells: int) -> pd.DataFrame:
    for c in cols:
        r = df.groupby("T")[c].rank(ascending=False, method="average")
        df[c + "_pct"] = (r / n_cells).astype(np.float32)
    return df


def curve(pct: np.ndarray) -> dict:
    if len(pct) == 0:
        return {"n": 0}
    d = {"n": int(len(pct))}
    for k in KS:
        d[f"recall_top{int(k * 100)}"] = round(float((pct <= k).mean()), 4)
    d["median_rank_pct"] = round(float(np.median(pct)) * 100, 2)
    d["top_pct_for_50"] = round(float(np.quantile(pct, 0.5)) * 100, 2)
    d["top_pct_for_80"] = round(float(np.quantile(pct, 0.8)) * 100, 2)
    return d


def group_curves(df: pd.DataFrame, region: np.ndarray, models) -> dict:
    pos = df[df["y"]]
    reg = region[pos["cell"].to_numpy()]
    res = {}
    for m in models:
        pct = pos[m + "_pct"].to_numpy()
        new = ~pos["ongoing"].to_numpy()
        g = {"all": curve(pct), "new": curve(pct[new]), "ongoing": curve(pct[~new]),
             "pr_auc_all": round(float(average_precision_score(df["y"], df[m])), 4)}
        g["by_region"] = {r: {"all": curve(pct[reg == r]), "new": curve(pct[(reg == r) & new])} for r in REGION_NAMES}
        res[m] = g
    return res


def classify(df: pd.DataFrame, region: np.ndarray) -> dict:
    pos = df[df["y"]].copy()
    # FWI ngày đó so với toàn quốc cùng ngày (phân vị trong ngày)
    df_fwi_rank = df.groupby("T")["fwi"].rank(pct=True)
    pos["fwi_day_pct"] = df_fwi_rank[pos.index].to_numpy()
    miss = pos[pos["p_v5_pct"] > MISS_K].copy()
    cls = np.full(len(miss), "a_ignition", dtype=object)
    normal = (miss["fwi_day_pct"] < 0.5) & (miss["fwi_7d_z"] <= 0)
    cls[normal.to_numpy()] = "d_normal_weather"
    cls[(miss["p_v42_pct"] <= MISS_K).to_numpy()] = "c_region_rank"
    cls[(miss["p_v5_oracle_pct"] <= MISS_K).to_numpy()] = "b_nwp"
    miss["cls"] = cls
    miss["region"] = region[miss["cell"].to_numpy()]
    miss["new"] = ~miss["ongoing"]
    # nhóm (a) tách thêm: ô không có lịch sử cháy mùa này (khí hậu cháy dưới trung vị các ô cháy)
    hist_low = miss["T_clim_ff"] < pos["T_clim_ff"].median()

    def share(s):
        v = s.value_counts(normalize=True).round(3).to_dict()
        return {k: v.get(k, 0.0) for k in ("a_ignition", "b_nwp", "c_region_rank", "d_normal_weather")}
    out = {"n_pos": int(len(pos)), "n_missed_top5": int(len(miss)), "miss_rate": round(len(miss) / max(len(pos), 1), 3),
           "all": share(miss["cls"]), "new": share(miss.loc[miss["new"], "cls"]),
           "ongoing": share(miss.loc[~miss["new"], "cls"]),
           "a_with_low_history_share": round(float(hist_low[miss["cls"] == "a_ignition"].mean()), 3),
           "rain_ge1mm_on_fire_day_share_missed": round(float((miss["rain_T"] >= 1).mean()), 3),
           "rain_ge1mm_on_fire_day_share_caught": round(float((pos.loc[pos["p_v5_pct"] <= MISS_K, "rain_T"] >= 1).mean()), 3),
           "by_region": {r: {"n_missed": int((miss["region"] == r).sum()),
                             "miss_rate": round(float((miss["region"] == r).sum() / max((region[pos["cell"]] == r).sum(), 1)), 3),
                             **share(miss.loc[miss["region"] == r, "cls"])} for r in REGION_NAMES}}
    return out


# ───────────────────────── 0,05° ─────────────────────────
def grid005_curves(store, df: pd.DataFrame, region: np.ndarray) -> dict:
    import lightgbm as lgb

    from vnfire.models import grid005 as G

    px = G.pixel_table()
    px = px[px["cell_idx"] < store.n_cells].reset_index(drop=True)
    pts = G.forest_points()
    bst = lgb.Booster(model_file=str(MODELS_V4 / "downscale_1km.txt"))
    S_val = G.sub_share(px, G.share_from_history(bst, px, pts, "2012-01-20", "2023-12-31"), store.n_cells)
    fires = G.sub_fire_days(pts, px, str(VAL_START), str(VAL_END))
    g = G.fit_g(fires, S_val).predict(S_val)
    n = store.n_cells
    T = df["T"].to_numpy()
    cell = df["cell"].to_numpy()
    sub = (cell[:, None] * 4 + np.arange(4)[None, :]).ravel()
    dates = store.dates[np.repeat(T, 4)]
    y05 = pd.MultiIndex.from_arrays([dates, sub]).isin(pd.MultiIndex.from_arrays([fires["vn_date"], fires["sub"]]))
    res = {"note": "g khớp trên vụ cháy val 2024 (như grid005.evaluate) → lạc quan nhẹ"}
    ong = np.repeat(df["ongoing"].to_numpy(), 4)
    reg = region[sub // 4]
    for m in ("p_v5", "p_v42"):
        p05 = np.repeat(df[m].to_numpy(), 4) * g[sub]
        d = pd.DataFrame({"T": np.repeat(T, 4), "p": p05})
        pct = (d.groupby("T")["p"].rank(ascending=False, method="average") / (4 * n)).to_numpy()
        pp, nn, rr = pct[y05], ~ong[y05], reg[y05]
        res[m] = {"all": curve(pp), "new": curve(pp[nn]),
                  "by_region": {r: curve(pp[rr == r]) for r in REGION_NAMES}}
        del d, p05
    return res


# ───────────────────────── vụ báo chí ─────────────────────────
def press(store, models, inj, zero, region) -> list[dict]:
    ev = pd.read_parquet(EVENTS)
    ev = ev[(ev["kind"] == "press") & ev["dup_of_event_id"].isna() & ev["in_forest_grid"].astype(bool)
            & ev["split"].isin(["train_le2023", "val_2024"]) & (ev["date_precision"] == "day")
            & ev["geo_level"].isin(["commune", "district", "given_coords", "catalog_coords"])]
    ev = ev[pd.to_datetime(ev["fire_date"]) >= pd.Timestamp("2012-03-01")]
    gid = {g: i for i, g in enumerate(store.grid["grid_id"])}
    la = np.round(store.grid["lat_center"].to_numpy() * 10).astype(int)
    lo = np.round(store.grid["lon_center"].to_numpy() * 10).astype(int)
    out = []
    for e in ev.itertuples():
        c = gid.get(e.grid_id_010)
        if c is None:
            continue
        nb = np.nonzero((np.abs(la - la[c]) <= 1) & (np.abs(lo - lo[c]) <= 1))[0]
        rec = {"event_id": e.event_id, "origin": e.origin, "split": e.split, "fire_date": e.fire_date,
               "region": region[c], "geo_level": e.geo_level, "sat_detected": e.sat_detected,
               "train_candidate": bool(e.train_label_candidate), "http_status": e.http_status, "area_ha": e.area_ha}
        for lead in (1, 2, 3):
            d = predict_grid(store, models, inj, zero, e.fire_date, e.fire_date, lead, extra=False)
            if not len(d):
                continue
            d = add_rank_pct(d, ["p_v5", "p_v42", "p_v5_oracle"], store.n_cells)
            row = d[d["cell"] == c].iloc[0]
            rec[f"l{lead}_v5_pct"] = round(float(row["p_v5_pct"]) * 100, 2)
            rec[f"l{lead}_v5_best3x3_pct"] = round(float(d.loc[d["cell"].isin(nb), "p_v5_pct"].min()) * 100, 2)
            rec[f"l{lead}_v42_best3x3_pct"] = round(float(d.loc[d["cell"].isin(nb), "p_v42_pct"].min()) * 100, 2)
            rec[f"l{lead}_oracle_best3x3_pct"] = round(float(d.loc[d["cell"].isin(nb), "p_v5_oracle_pct"].min()) * 100, 2)
            if lead == 1:
                fwi_pct = d["fwi"].rank(pct=True)
                rec["fwi_day_pct"] = round(float(fwi_pct[row.name]) * 100, 1)
                rec["fwi_7d_z"] = round(float(row["fwi_7d_z"]), 2)
                rec["rain_T"] = round(float(row["rain_T"]), 1)
                rec["ongoing"] = bool(row["ongoing"])
        out.append(rec)
    return out


def md(res: dict) -> str:
    L = ["# Chặng B: bảng chẩn đoán ≤ 2024 (tự sinh bởi scripts/v6_diagnosis_val.py)", ""]
    v = res["val2024_010"]
    rows = []
    for m in ("p_v5", "p_v5_oracle", "p_v5_core", "p_v42"):
        for grp in ("all", "new", "ongoing"):
            rows.append({"model": m, "group": grp, **v[m][grp]})
    L += ["## val 2024, 0,1°, lead 1 (recall theo top-% diện tích, xếp hạng toàn quốc từng ngày)", "",
          pd.DataFrame(rows).to_markdown(index=False), ""]
    rows = []
    for r in REGION_NAMES:
        for m in ("p_v5", "p_v42"):
            rows.append({"region": r, "model": m, **{f"all_{k}": x for k, x in v[m]["by_region"][r]["all"].items()},
                         **{f"new_{k}": x for k, x in v[m]["by_region"][r]["new"].items() if k != "n"}})
    L += ["## Theo vùng (v5.0 vs v4.2)", "", pd.DataFrame(rows).to_markdown(index=False), ""]
    g5 = res.get("val2024_005")
    if g5:
        rows = [{"model": m, "group": grp, **g5[m][grp]} for m in ("p_v5", "p_v42") for grp in ("all", "new")]
        L += ["## 0,05° (grid005; g khớp trên 2024 → lạc quan nhẹ)", "", pd.DataFrame(rows).to_markdown(index=False), ""]
        rows = [{"region": r, **g5["p_v5"]["by_region"][r]} for r in REGION_NAMES]
        L += ["### 0,05° theo vùng (v5.0)", "", pd.DataFrame(rows).to_markdown(index=False), ""]
    c = res["miss_classes"]
    L += ["## Phân loại ô-ngày cháy bị trượt (ngoài top 5 %, v5.0)", "", "```", json.dumps(c, ensure_ascii=False, indent=1), "```", ""]
    if res.get("press"):
        L += ["## Vụ báo chí (val 2024 sạch; train ≤ 2023 TRONG MẪU)", "", pd.DataFrame(res["press"]).to_markdown(index=False), ""]
    return "\n".join(L) + "\n"


def main() -> None:
    t0 = time.time()
    store = FeatureStore(mmap=True)
    region = region_names_of(store.grid)
    models = {"v5": Forecaster(MODELS_V4).bind(store), "v42": Forecaster(ROOT / "models" / "v4_2").bind(store)}
    log(f"v5 = {models['v5'].meta.get('release')} · v4.2 = {models['v42'].meta.get('release', 'v4.2')}")
    inj = ErrorInjector(pd.read_parquet(V4_INTERIM / "nwp" / "error_pools_2024.parquet"), seed=99)
    zero = ZeroInj()
    if CACHE.exists():
        df = pd.read_parquet(CACHE)
        log(f"đọc cache {CACHE.name}")
    else:
        log("dự báo toàn lưới val 2024, lead 1…")
        df = predict_grid(store, models, inj, zero, VAL_START, VAL_END, 1)
        df.to_parquet(CACHE)
    mods = ["p_v5", "p_v5_oracle", "p_v5_core", "p_v42", "fwi", "T_clim_ff"]
    df = add_rank_pct(df, mods, store.n_cells)
    res = {"val_period": [str(VAL_START), str(VAL_END)], "lead": 1, "n_rows": int(len(df)), "n_pos": int(df["y"].sum()),
           "val2024_010": group_curves(df, region, mods), "miss_classes": classify(df, region)}
    log("0,1° xong; tính 0,05°…")
    try:
        res["val2024_005"] = grid005_curves(store, df, region)
    except Exception as exc:  # noqa: BLE001  — không chặn phần còn lại
        res["val2024_005"] = None
        res["val2024_005_error"] = f"{type(exc).__name__}: {exc}"[:300]
        log(f"  ! 0,05° lỗi: {exc}")
    log("vụ báo chí…")
    res["press"] = press(store, models, inj, zero, region)
    res["elapsed_s"] = round(time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnosis_val2024.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (OUT / "DIAGNOSIS_TABLES.md").write_text(md(res), encoding="utf-8")
    log(f"xong ({res['elapsed_s']} s) → reports/v6/diagnosis_val2024.json, DIAGNOSIS_TABLES.md")


if __name__ == "__main__":
    main()
