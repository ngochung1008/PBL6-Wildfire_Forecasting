"""Bước 0 của kế hoạch v5 — chẩn đoán vì sao v4.2 yếu ở miền Bắc / Bắc Trung Bộ, cháy mới và vụ báo chí.

Chỉ ĐỌC dữ liệu và mô hình hiện có (không huấn luyện). Tập test 2025-01-01 → ngày nhãn cuối cùng, dự báo trước 1 ngày
bằng `fire_core` (giống scripts/fire_capture_check.py, không dùng dự báo thời tiết NWP).

Đo:
  A. Theo 8 vùng (theo tỉnh cũ 63): tỉ lệ cháy nền, PR-AUC v4 / khí hậu / Nesterov / FWI, recall ở ngưỡng toàn quốc,
     recall top 5% toàn quốc và top 5% trong vùng, recall cháy mới / cháy lặp lại.
  B. Theo tháng (gộp 2025–2026) và vùng × tháng cho các vùng phía Bắc.
  C. Tầm quan trọng đặc trưng (gain) theo nhóm: lịch sử cháy, khí hậu cháy, thời tiết, nhiên liệu/tĩnh, lịch.
  D. Giả thuyết 2 (thiếu nhãn): vụ báo chí có điểm nhiệt gần không, theo vệ tinh và lớp thảm phủ; mật độ phát hiện
     theo vùng; tỉ lệ ngày nhiều mây (ước lượng gián tiếp từ bức xạ ERA5 `srad`, không phải ảnh mây thật).

Chạy:  python -X utf8 scripts/v5_diagnosis.py        (lần đầu ~5–10 phút, có cache dự báo ở data/v4/diag/)
Kết quả: reports/v5/diagnosis.json (+ CSV), phần diễn giải viết tay ở reports/v5/DIAGNOSIS.md.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from vnfire.config import EVENT_CATALOG, TEST_START, V4_INTERIM
from vnfire.features.samples import FeatureStore
from vnfire.grid import cell_index_lookup, grid_id_010
from vnfire.models.forecaster import Forecaster

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("VNFIRE_DIAG_OUT", ROOT / "reports" / "v5"))  # chấm bản mới: VNFIRE_MODELS=models/v5 VNFIRE_DIAG_OUT=reports/v5/release
CACHE = ROOT / "data" / "v4" / "diag"
LEAD = 1

REGIONS: dict[str, list[str]] = {
    "Tây Bắc": ["LaiChâu", "ĐiệnBiên", "SơnLa", "HoàBình"],
    "Đông Bắc": ["HàGiang", "CaoBằng", "BắcKạn", "LạngSơn", "TuyênQuang", "TháiNguyên", "PhúThọ", "BắcGiang", "QuảngNinh",
                 "LàoCai", "YênBái"],
    "ĐB sông Hồng": ["HàNội", "VĩnhPhúc", "BắcNinh", "HảiDương", "HảiPhòng", "HưngYên", "TháiBình", "HàNam", "NamĐịnh",
                     "NinhBình"],
    "Bắc Trung Bộ": ["ThanhHóa", "NghệAn", "HàTĩnh", "QuảngBình", "QuảngTrị", "ThừaThiênHuế"],
    "Nam Trung Bộ": ["ĐàNẵng", "QuảngNam", "QuảngNgãi", "BìnhĐịnh", "PhúYên", "KhánhHòa", "NinhThuận", "BìnhThuận"],
    "Tây Nguyên": ["KonTum", "GiaLai", "ĐắkLắk", "ĐắkNông", "LâmĐồng"],
    "Đông Nam Bộ": ["BìnhPhước", "TâyNinh", "BìnhDương", "ĐồngNai", "BàRịa-VũngTàu", "HồChíMinh"],
    "ĐBSCL": ["LongAn", "TiềnGiang", "BếnTre", "TràVinh", "VĩnhLong", "ĐồngTháp", "AnGiang", "KiênGiang", "CầnThơ",
              "HậuGiang", "SócTrăng", "BạcLiêu", "CàMau"],
}
NORTH = ["Tây Bắc", "Đông Bắc", "ĐB sông Hồng", "Bắc Trung Bộ"]


def ap(y: np.ndarray, s: np.ndarray) -> float | None:
    return round(float(average_precision_score(y, s)), 4) if y.sum() > 0 and (~y).sum() > 0 else None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ dự báo tập test
def predictions(store: FeatureStore, fc: Forecaster) -> pd.DataFrame:
    last = str(store.dates[np.nonzero(store.label_valid)[0].max()].date())
    from vnfire.config import MODELS_V4

    f = CACHE / f"test_lead{LEAD}_{TEST_START}_{last}_{MODELS_V4.name}.parquet"
    if f.exists():
        log(f"đọc cache {f.name}")
        return pd.read_parquet(f)
    rows = store.full_grid_rows(TEST_START, last, LEAD)
    names = store.feature_names()
    ix = {n: i for i, n in enumerate(names)}
    n = len(rows["t0"])
    p = np.empty(n, np.float32)
    clim = np.empty(n, np.float32)
    nest = np.empty(n, np.float32)
    fwi = np.empty(n, np.float32)
    step = 250_000
    for i in range(0, n, step):
        sl = slice(i, i + step)
        X = store.make_X(rows["t0"][sl], rows["cell"][sl], rows["lead"][sl], use_loyo=False)
        p[sl] = fc.predict("fire_core", X, LEAD)
        clim[sl] = X[:, ix["T_clim_ff"]]
        nest[sl] = np.expm1(X[:, ix["nesterov_log"]]) * np.clip(X[:, ix["s_fuel_prob_mean"]], 0, 1)
        fwi[sl] = X[:, ix["fwi"]]
        log(f"dự báo {min(i + step, n):,}/{n:,}")
    T, cell = rows["T"], rows["cell"]
    # "lặp lại" = ô đã có cháy rừng 1–2 ngày trước ngày as-of (biết được tại thời điểm dự báo), như fire_capture_check
    t0 = T - LEAD
    ongoing = (store.y_fire[np.maximum(t0, 0), cell] > 0) | (store.y_fire[np.maximum(t0 - 1, 0), cell] > 0)
    # có cháy trong 365 ngày trước as-of (ô "năm nào cũng cháy")
    df = pd.DataFrame({"T": T.astype(np.int32), "cell": cell.astype(np.int32), "y": rows["y"].astype(bool), "p": p,
                       "clim": clim, "nest": nest, "fwi": fwi, "ongoing": ongoing})
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def region_of_cells(store: FeatureStore) -> np.ndarray:
    lut = {p: r for r, ps in REGIONS.items() for p in ps}
    reg = store.grid["province_name"].map(lut)
    missing = store.grid.loc[reg.isna(), "province_name"].unique()
    assert not len(missing), f"tỉnh chưa gán vùng: {missing}"
    return reg.to_numpy()


def summarize(g: pd.DataFrame, thr: float, n_days: int) -> dict:
    y = g["y"].to_numpy()
    out = {
        "cells": int(g["cell"].nunique()),
        "cell_days": int(len(g)),
        "fires": int(y.sum()),
        "base_rate": round(float(y.mean()), 5),
        "pr_auc_v4": ap(y, g["p"].to_numpy()),
        "pr_auc_climatology": ap(y, g["clim"].to_numpy()),
        "pr_auc_nesterov": ap(y, g["nest"].to_numpy()),
        "pr_auc_fwi": ap(y, g["fwi"].to_numpy()),
        "alerts_per_day": round(float((g["p"] >= thr).sum() / n_days), 2),
        "precision_at_thr": round(float(y[g["p"] >= thr].mean()), 3) if (g["p"] >= thr).any() else None,
    }
    if out["pr_auc_v4"] and out["base_rate"]:
        out["lift_v4"] = round(out["pr_auc_v4"] / out["base_rate"], 1)
        out["v4_minus_clim"] = round(out["pr_auc_v4"] - (out["pr_auc_climatology"] or 0), 4)
    f = g[g["y"]]
    if len(f):
        out["recall_alert"] = round(float((f["p"] >= thr).mean()), 3)
        out["recall_top5_national"] = round(float(f["top5"].mean()), 3)
        out["recall_top5_in_region"] = round(float(f["top5_reg"].mean()), 3)
        out["share_new"] = round(float((~f["ongoing"]).mean()), 3)
        nf, of = f[~f["ongoing"]], f[f["ongoing"]]
        out["recall_alert_new"] = round(float((nf["p"] >= thr).mean()), 3) if len(nf) else None
        out["recall_top5_new"] = round(float(nf["top5"].mean()), 3) if len(nf) else None
        out["recall_alert_ongoing"] = round(float((of["p"] >= thr).mean()), 3) if len(of) else None
        out["pr_auc_v4_new_only"] = ap(g.loc[~g["ongoing"], "y"].to_numpy(), g.loc[~g["ongoing"], "p"].to_numpy())
        out["pr_auc_clim_new_only"] = ap(g.loc[~g["ongoing"], "y"].to_numpy(), g.loc[~g["ongoing"], "clim"].to_numpy())
    return out


# ------------------------------------------------------------------------------------------------ C. tầm quan trọng
def feature_group(name: str) -> str:
    n = name
    if n.startswith("r_"):  # v5: hoạt động cháy / thời tiết / khí hậu tính gộp theo 8 vùng (vnfire.regions)
        return "đặc trưng cấp vùng (v5)"
    if n.startswith("T_clim") or n.startswith("t0_clim") or n in ("d_season_ramp", "d_season_ratio_log", "d_fwi_season_ramp"):
        return "khí hậu cháy / mùa (trung bình nhiều năm)" if ("ff" in n or "vall" in n or "wild" in n or "agro" in n
                                                              or "modis" in n or "season" in n) else "khí hậu thời tiết"
    if n.startswith("s_"):
        return "tĩnh: nhiên liệu, địa hình, con người"
    if n.startswith("T_") or n == "lead_days":
        return "lịch (ngày trong năm, thứ…)"
    fire_keys = ("ff_", "_ff", "anyf", "vall", "modis", "wild", "agro", "frp", "n_viirs", "n_modis", "region_ff",
                 "d_ff", "d_nb1_ff", "d_persist")
    if any(k in n for k in fire_keys):
        return "lịch sử cháy gần đây của ô và lân cận"
    if n.startswith("nwp_"):
        return "dự báo thời tiết (NWP)"
    if n in ("oni_asof", "oni_trend3m"):
        return "ENSO"
    return "thời tiết / độ ẩm nhiên liệu đến ngày as-of"


def importance() -> dict:
    out = {}
    for m in ("fire_core_s", "fire_nwp"):
        from vnfire.config import MODELS_V4  # VNFIRE_MODELS=models/v5 khi chấm bản mới

        f = MODELS_V4 / f"{m}_importance.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d["group"] = d["feature"].map(feature_group)
        tot = d["gain"].sum()
        grp = (d.groupby("group")["gain"].sum() / tot).sort_values(ascending=False).round(4)
        top = d.sort_values("gain", ascending=False).head(15)
        out[m] = {"share_by_group": grp.to_dict(),
                  "top15": [{"feature": r.feature, "group": r.group, "share": round(r.gain / tot, 4)} for r in top.itertuples()]}
    return out


# ------------------------------------------------------------------------------------------------ D. giả thuyết 2
def hav_km(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = np.sin((lat2 - lat1) * r / 2) ** 2 + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def press_events(store: FeatureStore, df: pd.DataFrame, reg_of: np.ndarray, cloudy: np.ndarray) -> list[dict]:
    ev = pd.read_parquet(EVENT_CATALOG)
    ev["start_date"] = pd.to_datetime(ev["start_date"])
    ev["end_date"] = pd.to_datetime(ev["end_date"]).fillna(ev["start_date"])
    # vụ báo chí = mọi nguồn trừ đa giác vệ tinh GFA (gồm VN_Press_Level_A/B/C và tên báo: Tuổi Trẻ, Tiền Phong…)
    ev = ev[(ev["start_date"] >= "2024-01-01") & ~ev["source_type"].astype(str).str.contains("GFA")].copy()
    lut = cell_index_lookup()
    ev["cell"] = pd.Series(grid_id_010(ev["lat"].to_numpy(), ev["lon"].to_numpy()), index=ev.index).map(lut)
    ev = ev[ev["cell"].notna() & (ev["cell"] < store.n_cells)]
    v = pd.read_parquet(V4_INTERIM / "firms_points.parquet",
                        columns=["latitude", "longitude", "satellite", "frp", "vn_date", "fire_class", "cell_idx"])
    m = pd.read_parquet(V4_INTERIM / "modis_points.parquet", columns=["latitude", "longitude", "vn_date"])
    for d in (v, m):
        d["vn_date"] = pd.to_datetime(d["vn_date"])
    # vệ tinh dùng làm nhãn mỗi ngày (S-NPP → NOAA-20 → NOAA-21), như vnfire.models.grid005.forest_points
    sat = v["satellite"].astype(str)
    has = {s: set(v.loc[sat == s, "vn_date"].unique()) for s in ("N", "N20", "N21")}
    lab_sat = pd.Series(np.where(v["vn_date"].isin(has["N"]), "N", np.where(v["vn_date"].isin(has["N20"]), "N20", "N21")))
    v["is_label_sat"] = (sat.to_numpy() == lab_sat.to_numpy())
    score = df.set_index(["T", "cell"])
    out = []
    for e in ev.itertuples():
        a, b = e.start_date - pd.Timedelta(days=1), e.end_date + pd.Timedelta(days=1)
        w = v[(v["vn_date"] >= a) & (v["vn_date"] <= b)]
        dist = hav_km(e.lat, e.lon, w["latitude"].to_numpy(), w["longitude"].to_numpy())
        near5, near10 = w[dist <= 5], w[dist <= 10]
        wm = m[(m["vn_date"] >= a) & (m["vn_date"] <= b)]
        dm = hav_km(e.lat, e.lon, wm["latitude"].to_numpy(), wm["longitude"].to_numpy())
        c = int(e.cell)
        t = store.date_index(e.start_date)
        days = [store.date_index(d) for d in pd.date_range(e.start_date, e.end_date)]
        days = [x for x in days if 0 <= x < store.y_fire.shape[0]]
        lab = bool(any(store.y_fire[x, c] > 0 for x in days)) if days else None
        r = {"event_id": e.event_id, "date": str(e.start_date.date()), "province": e.province, "region": reg_of[c],
             "source": e.source_type, "set": "test" if e.start_date >= pd.Timestamp(TEST_START) else "val_2024",
             "viirs_all_5km": int(len(near5)), "viirs_all_10km": int(len(near10)),
             "viirs_label_sat_10km": int(near10["is_label_sat"].sum()),
             "viirs_forest_10km": int((near10["fire_class"].astype(str) == "forest").sum()),
             "viirs_forest_label_sat_10km": int(((near10["fire_class"].astype(str) == "forest") & near10["is_label_sat"]).sum()),
             "viirs_classes_10km": near10["fire_class"].astype(str).value_counts().to_dict(),
             "viirs_sats_10km": near10["satellite"].astype(str).value_counts().to_dict(),
             "modis_10km": int((dm <= 10).sum()),
             "cell_labelled_fire": lab,
             "cloudy_proxy_event_days": (round(float(np.mean([cloudy[x, c] for x in days])), 2) if days and cloudy is not None else None)}
        if (t, c) in score.index:
            s = score.loc[(t, c)]
            r["p_v4"] = round(float(s["p"]), 4)
        out.append(r)
    return out


def cloudy_proxy(store: FeatureStore) -> np.ndarray | None:
    """Ngày 'nhiều mây' (ước lượng): bức xạ ngày < 60% mức trời quang của chính ô đó cùng tháng (phân vị 90, 2013–2024).
    Đây chỉ là đại lượng gián tiếp từ ERA5 `srad` (bức xạ trung bình ngày), không phải ảnh mây lúc vệ tinh bay qua."""
    if "srad" not in store.F:
        return None
    s = np.asarray(store.F["srad"], dtype=np.float32)
    months = store.dates.month.to_numpy()
    years = store.dates.year.to_numpy()
    ref = np.zeros((13, s.shape[1]), np.float32)
    for mo in range(1, 13):
        sel = (months == mo) & (years >= 2013) & (years <= 2024)
        ref[mo] = np.nanpercentile(s[sel], 90, axis=0)
    return s < 0.6 * ref[months]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    store = FeatureStore(mmap=True)
    fc = Forecaster().bind(store)
    thr = fc.threshold("fire_core", LEAD)
    df = predictions(store, fc)
    reg_of = region_of_cells(store)
    df["region"] = reg_of[df["cell"].to_numpy()]
    df["date"] = store.dates[df["T"].to_numpy()]
    df["month"] = df["date"].dt.month
    n_days = df["T"].nunique()
    n = store.n_cells
    df["rank"] = df.groupby("T")["p"].rank(ascending=False, method="first")
    df["top5"] = df["rank"] <= int(0.05 * n)
    df["rank_reg"] = df.groupby(["T", "region"])["p"].rank(ascending=False, method="first")
    reg_size = pd.Series(reg_of).value_counts()
    df["top5_reg"] = df["rank_reg"] <= np.ceil(0.05 * df["region"].map(reg_size).to_numpy())
    log(f"test {df['date'].min().date()} → {df['date'].max().date()}, {n_days} ngày, {int(df['y'].sum()):,} ô-ngày cháy")

    res: dict = {"test": [str(df["date"].min().date()), str(df["date"].max().date())], "lead": LEAD,
                 "model": "fire_core (không NWP)", "threshold": round(thr, 4), "n_days": int(n_days)}
    res["national"] = summarize(df, thr, n_days)
    res["by_region"] = {r: summarize(g, thr, n_days) for r, g in df.groupby("region")}
    tot_f = int(df["y"].sum())
    for r, d in res["by_region"].items():
        d["share_of_cells"] = round(d["cells"] / n, 3)
        d["share_of_fires"] = round(d["fires"] / tot_f, 3)
        d["share_of_alerts"] = round(d["alerts_per_day"] / max(res["national"]["alerts_per_day"], 1e-9), 3)
    log("xong theo vùng")
    res["by_month"] = {int(mo): summarize(g, thr, g["T"].nunique()) for mo, g in df.groupby("month")}
    north = df[df["region"].isin(NORTH)]
    res["north_by_month"] = {int(mo): summarize(g, thr, g["T"].nunique()) for mo, g in north.groupby("month")}
    res["region_x_month_recall_top5"] = (df[df["y"]].groupby(["region", "month"])["top5"].mean().unstack().round(3)
                                         .where(df[df["y"]].groupby(["region", "month"]).size().unstack() >= 20)
                                         .to_dict(orient="index"))
    log("xong theo tháng")
    # lịch sử cháy của ô: ô cháy mới trong vùng đã từng cháy trong 365 ngày trước?
    res["importance"] = importance()
    # mật độ phát hiện & nhãn theo vùng (toàn bộ 2013–2024, tập huấn luyện + validation)
    yall = store.y_fire
    years = store.dates.year.to_numpy()
    sel = (years >= 2013) & (years <= 2024) & store.label_valid
    pos_rate = yall[sel].mean(axis=0)
    forest = store.grid["is_forest_eligible"].astype(bool).to_numpy()
    cloudy = cloudy_proxy(store)
    months = store.dates.month.to_numpy()
    dens = {}
    for r in REGIONS:
        mask = reg_of == r
        d = {"label_rate_2013_2024": round(float(pos_rate[mask].mean()), 5),
             "forest_cells": int((mask & forest).sum())}
        if cloudy is not None:
            for name, ms in (("cloudy_share_jan_apr", (1, 2, 3, 4)), ("cloudy_share_may_aug", (5, 6, 7, 8)),
                             ("cloudy_share_sep_dec", (9, 10, 11, 12))):
                tsel = sel & np.isin(months, ms)
                d[name] = round(float(cloudy[np.ix_(tsel, mask)].mean()), 3)
        dens[r] = d
    res["detection_and_cloud_by_region"] = dens
    log("xong mật độ / mây")
    ev = press_events(store, df, reg_of, cloudy)
    res["press_events"] = ev
    evd = pd.DataFrame(ev)
    if len(evd):
        def ev_sum(e: pd.DataFrame) -> dict:
            return {"n": int(len(e)),
                    "any_viirs_10km": int((e["viirs_all_10km"] > 0).sum()),
                    "viirs_label_sat_10km": int((e["viirs_label_sat_10km"] > 0).sum()),
                    "viirs_forest_10km": int((e["viirs_forest_10km"] > 0).sum()),
                    "viirs_forest_label_sat_10km": int((e["viirs_forest_label_sat_10km"] > 0).sum()),
                    "modis_10km": int((e["modis_10km"] > 0).sum()),
                    "cell_labelled_fire": int(e["cell_labelled_fire"].fillna(False).sum())}
        res["press_events_summary"] = {s: ev_sum(e) for s, e in evd.groupby("set")}
        res["press_events_summary"]["all"] = ev_sum(evd)
        evd.drop(columns=["viirs_classes_10km", "viirs_sats_10km"]).to_csv(OUT / "press_events_detection.csv", index=False,
                                                                          encoding="utf-8-sig")
    pd.DataFrame(res["by_region"]).T.to_csv(OUT / "by_region.csv", encoding="utf-8-sig")
    pd.DataFrame(res["by_month"]).T.to_csv(OUT / "by_month.csv", encoding="utf-8-sig")
    (OUT / "diagnosis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"ghi {OUT / 'diagnosis.json'}")


if __name__ == "__main__":
    main()
