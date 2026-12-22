"""Daily operational forecast (all times Vietnam, UTC+7).

Run after 17:00 VN (the as-of day's 13h/16h weather and the S-NPP afternoon pass are then available):

    python -m vnfire.ops.daily                      # as-of = today (after 17:00) or yesterday (before 17:00)
    python -m vnfire.ops.daily --as-of 2026-12-14   # re-issue a past day (uses the data available now)
    python -m vnfire.ops.daily --era5               # also refresh ERA5-Land from CDS first (slow, needs key)
    python -m vnfire.ops.daily --verify-only        # only score earlier forecasts against new FIRMS data

Steps
  1. FIRMS VIIRS NRT (S-NPP + NOAA-20) -> NRT point store (de-duplicated, classified by land cover)
  2. Open-Meteo: past 31 days + 16-day forecast for every cell (0.2° mesh)
  3. base_ops cube = ERA5-Land up to its last day + bias-corrected Open-Meteo days up to the as-of day
  4. label cube (archive + NRT) and the full feature cube (FWI/Nesterov state continuous since 2000)
  5. forecasts for leads 1..OPS_MAX_LEAD=7 (fire_nwp with the real Open-Meteo forecast; fire_core fallback; rain outlook)
     + 1 km pixel risk for leads 1..7
  6. verification of every earlier forecast whose target day now has satellite observations

Outputs: data/v4/predictions/<as_of>/{cells.parquet, pixels.parquet, summary.json}, data/v4/predictions/latest.json,
data/v4/predictions/verification.csv
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd

from vnfire.config import CUBE_START, NWP_MAX_LEAD, OPS_MAX_LEAD, V4_CUBE, V4_DIR, V4_PRED, V4_STATIC, now_vn, today_vn
from vnfire.ingest.era5_cube import BASE_DIR, BASE_VARS, load_base, load_dates

BASE_OPS = V4_CUBE / "base_ops"
LABEL_OPS = V4_CUBE / "labels_ops"
FEAT_OPS = V4_CUBE / "feat_ops"
LIVE_DIR = V4_DIR / "live"
VERIF_CSV = V4_PRED / "verification.csv"
PIXEL_LEADS = (1, 2, 3, 5, 7)
VERIF_LEADS = (1, 2, 3, 5, 7, 14, 30, 60, 90)
RISK_NAMES = {1: "Rất thấp", 2: "Thấp", 3: "Trung bình (cảnh báo)", 4: "Cao", 5: "Rất cao"}


def _log(msg: str) -> None:
    print(f"[daily {now_vn():%Y-%m-%d %H:%M:%S} VN] {msg}", flush=True)


def default_as_of() -> pd.Timestamp:
    now = now_vn()
    d = today_vn() if now.hour >= 17 else today_vn() - pd.Timedelta(days=1)
    return pd.Timestamp(d)


# ----------------------------------------------------------------------------- step 0: ERA5 (optional)
def refresh_era5() -> None:
    from vnfire.ingest.era5_cds import has_credentials

    if not has_credentials():
        _log("ERA5 refresh skipped (no CDS credentials) -> Open-Meteo fills the gap")
        return
    from datetime import timedelta

    from vnfire.ingest import era5_cds, era5_cube

    t = today_vn()
    start = (t.replace(day=1) - timedelta(days=1)).replace(day=1)
    years = sorted({t.year, start.year})
    era5_cds.run(years, 1, start)
    era5_cube.update_tail()


# ----------------------------------------------------------------------------- step 1: FIRMS NRT
def refresh_firms() -> pd.Timestamp | None:
    from vnfire.ingest import firms

    raw = firms.fetch_nrt(day_range=5)
    nrt = firms.append_nrt(raw)
    try:  # v4.2 auxiliary MODIS features (Terra/Aqua); a failure only leaves the latest MODIS days empty
        firms.append_modis_nrt(firms.fetch_nrt(day_range=5, sources=firms.MODIS_NRT_SOURCES, public=firms.MODIS_PUBLIC_7D))
    except Exception as exc:  # noqa: BLE001
        _log(f"MODIS NRT unavailable ({str(exc)[:120]}) -> MODIS features of the newest days are 0")
    return None if nrt is None or nrt.empty else pd.Timestamp(nrt["vn_date"].max())


# ----------------------------------------------------------------------------- step 2+3: weather
def build_base_ops(as_of: pd.Timestamp) -> tuple[dict, dict[str, np.ndarray] | None]:
    from vnfire.ingest import openmeteo_live as om

    era_dates = load_dates()
    last_era = era_dates[-1]
    info: dict = {"era5_last_day": str(last_era.date()), "as_of": str(as_of.date())}
    BASE_OPS.mkdir(parents=True, exist_ok=True)
    fc_raw = None
    gap = pd.date_range(last_era + pd.Timedelta(days=1), as_of, freq="D")
    need_live = len(gap) > 0 or as_of >= pd.Timestamp(today_vn()) - pd.Timedelta(days=1)
    if need_live:
        past_days = int(np.clip((pd.Timestamp(today_vn()) - last_era).days + 14, 31, 92))
        om_dates, om_raw = om.fetch_live(past_days=past_days, forecast_days=16)
        LIVE_DIR.mkdir(parents=True, exist_ok=True)  # keep the raw pull: audit trail of what the forecast saw
        np.savez_compressed(LIVE_DIR / f"openmeteo_{now_vn():%Y%m%d_%H%M}.npz",
                            dates=om_dates.values.astype("datetime64[D]"), **om_raw)
        tail = slice(max(0, len(era_dates) - 120), len(era_dates))
        era_tail = {k: np.asarray(load_base(k)[tail]) for k in BASE_VARS}
        om_corr, binfo = om.bias_correct(om_dates, om_raw, era_dates[tail], era_tail)
        info["bias_correction"] = binfo
        missing = gap.difference(om_dates)
        if len(missing):
            raise RuntimeError(f"Open-Meteo does not cover provisional days {missing[0].date()}..{missing[-1].date()}")
        if as_of in om_dates and om_dates.get_loc(as_of) + NWP_MAX_LEAD < len(om_dates):
            fc_raw = om.daily_forecast_features(om_dates, om_raw, as_of, NWP_MAX_LEAD)
    n_keep = int(min((as_of - era_dates[0]).days, len(era_dates) - 1)) + 1
    dates_ops = pd.date_range(era_dates[0], as_of, freq="D")
    for k in BASE_VARS:
        era = load_base(k)
        arr = np.empty((len(dates_ops), era.shape[1]), dtype=np.float32)
        arr[:n_keep] = era[:n_keep]
        if len(gap):
            arr[n_keep:] = om_corr[k][om_dates.get_indexer(gap)]
        np.save(BASE_OPS / f"{k}.npy", arr)
    np.save(BASE_OPS / "dates.npy", dates_ops.values.astype("datetime64[D]"))
    if (BASE_DIR / "cells.parquet").is_file():
        shutil.copyfile(BASE_DIR / "cells.parquet", BASE_OPS / "cells.parquet")
    info["provisional_days"] = [str(d.date()) for d in gap]
    info["nwp_forecast_available"] = fc_raw is not None
    _log(f"base_ops ready: ERA5 to {last_era.date()}, {len(gap)} provisional Open-Meteo day(s) to {as_of.date()}")
    return info, fc_raw


# ----------------------------------------------------------------------------- step 4: labels + features
def build_features(as_of: pd.Timestamp, info: dict) -> None:
    from vnfire.features import cube
    from vnfire.features.cube import FEAT_DIR
    from vnfire.ingest import firms
    from vnfire.grid import load_grid

    dates_ops = pd.DatetimeIndex(np.load(BASE_OPS / "dates.npy"))
    firms.rasterize_labels(dates_ops, len(load_grid()), firms.combined_points(), label_dir=LABEL_OPS)
    cube.build(save_dir=FEAT_OPS, base_dir=BASE_OPS, label_dir=LABEL_OPS, reuse_clim_dir=FEAT_DIR,
               extra_meta={"ops": info})


# ----------------------------------------------------------------------------- step 5: forecast
def issue_forecast(as_of: pd.Timestamp, fc_raw: dict[str, np.ndarray] | None, info: dict) -> dict:
    from vnfire.features.fwi import nesterov_class
    from vnfire.features.nwp_features import nwp_from_daily_forecast
    from vnfire.features.samples import FeatureStore
    from vnfire.models.forecaster import Forecaster

    store = FeatureStore(feat_dir=FEAT_OPS, mmap=True)
    fc = Forecaster().bind(store)
    t0 = store.date_index(as_of)
    if t0 != len(store.dates) - 1:
        raise RuntimeError(f"feature cube ends {store.dates[-1].date()} but as-of is {as_of.date()}")
    n = store.n_cells
    cells = np.arange(n)
    t0v = np.full(n, t0)
    dry0 = np.asarray(store.F["dry_days"][t0])
    names_core = store.feature_names()
    clim_col = names_core.index("T_clim_ff")
    prov, prov_old = _provinces(store.grid)
    from vnfire.regions import region_names_of

    regions = region_names_of(store.grid)
    frames = []
    for lead in range(1, OPS_MAX_LEAD + 1):
        lv = np.full(n, lead)
        X = store.make_X(t0v, cells, lv, use_loyo=False)
        model = "fire_core"
        if lead <= NWP_MAX_LEAD and fc_raw is not None and fc.has("fire_nwp"):
            nwp = nwp_from_daily_forecast(fc_raw, dry0, lead)
            p = fc.predict("fire_nwp", store.make_X(t0v, cells, lv, nwp=nwp, use_loyo=False), lead)
            model = "fire_nwp"
        else:
            p = fc.predict("fire_core", X, lead)
        thr = fc.thresholds_for(model, lead, regions)  # v4: một ngưỡng toàn quốc; v5 có thể theo vùng
        p_rain = fc.predict("rain_core", X, lead) if fc.has("rain_core") else np.full(n, np.nan, dtype=np.float32)
        level = (1 + (p >= 0.5 * thr).astype(int) + (p >= thr) + (p >= 2 * thr) + (p >= 4 * thr)).astype(np.int8)
        frames.append(pd.DataFrame({
            "cell_idx": cells.astype(np.int32), "lead": np.int16(lead),
            "target_date": (as_of + pd.Timedelta(days=lead)).date(),
            "p_fire": p.astype(np.float32), "threshold": thr.astype(np.float32), "alert": (p >= thr).astype(np.int8),
            "risk_level": level, "p_rain_ge1mm": p_rain.astype(np.float32),
            "climatology": X[:, clim_col].astype(np.float32), "model": model,
        }))
    df = pd.concat(frames, ignore_index=True)
    # official-style Nesterov P at the as-of day (what Kiểm lâm would publish) -> stored per cell for verification
    P = np.expm1(np.asarray(store.F["nesterov_log"][t0]))
    ncls = nesterov_class(P)
    g = store.grid[["grid_id", "lat_center", "lon_center"]].assign(
        cell_idx=np.arange(n), province=prov, province_old=prov_old,
        nesterov_p=P.astype(np.float32), nesterov_class=np.asarray(ncls).astype(np.int8))
    df = df.merge(g, on="cell_idx", how="left")
    df = add_province_topk(df)
    out_dir = V4_PRED / str(as_of.date())
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "cells.parquet", index=False)

    # 1 km pixels for the short leads
    q_path = V4_STATIC / "pixel_q_1km.parquet"
    if q_path.is_file():
        from vnfire.models.downscale import pixel_risk

        q = pd.read_parquet(q_path)
        parts = []
        for lead in PIXEL_LEADS:
            pc = df.loc[df["lead"] == lead].sort_values("cell_idx")["p_fire"].to_numpy()
            r = pixel_risk(pc, q)
            top = np.argsort(-r)[:20000]
            parts.append(pd.DataFrame({"lead": np.int16(lead), "pix_r": q["pix_r"].to_numpy()[top], "pix_c": q["pix_c"].to_numpy()[top],
                                       "lat": q["lat"].to_numpy()[top] if "lat" in q else np.nan,
                                       "lon": q["lon"].to_numpy()[top] if "lon" in q else np.nan,
                                       "cell_idx": q["cell_idx"].to_numpy()[top], "p_fire_1km": r[top]}))
        pd.concat(parts, ignore_index=True).to_parquet(out_dir / "pixels.parquet", index=False)

    # 0.05° product: P(sub) = P(cell) x g(S) from the 1 km layer (vnfire.models.grid005; evaluated in GRID005_EVAL.md)
    from vnfire.models.grid005 import META as G005_META, SUB_MAP, forecast_005

    if SUB_MAP.is_file() and G005_META.is_file():
        forecast_005(df).to_parquet(out_dir / "cells_005.parquet", index=False)

    l1 = df[df["lead"] == 1].sort_values("p_fire", ascending=False)
    summary = {
        "issued_at_vn": now_vn().isoformat(timespec="minutes"),
        "as_of": str(as_of.date()),
        "data": info,
        "model_version": fc.meta.get("version", "v4"),
        "alerts_per_lead": {int(k): int(v) for k, v in df.groupby("lead")["alert"].sum().items() },
        "top_cells_lead1": l1.head(25)[["grid_id", "province", "lat_center", "lon_center", "p_fire", "risk_level", "climatology"]]
        .round(4).to_dict(orient="records"),
        "top_provinces_lead1_7": (df[df["lead"] <= 7].groupby("province")["p_fire"].sum().sort_values(ascending=False).head(10)
                                  .round(3).to_dict()),
        "nesterov_class_counts_asof": {f"cap_{int(k)}": int(v) for k, v in zip(*np.unique(ncls, return_counts=True))},
        "risk_level_names": RISK_NAMES,
        "files": {"cells": str(out_dir / "cells.parquet"), "pixels": str(out_dir / "pixels.parquet"),
                  "cells_005": str(out_dir / "cells_005.parquet")},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (V4_PRED / "latest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    _log(f"forecast issued for as-of {as_of.date()}: lead-1 alerts={summary['alerts_per_lead'].get(1)}")
    return summary


def _provinces(grid: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(2025 province unit, pre-merger GADM province) for every cell."""
    from vnfire.admin2025 import new_province, province_table

    t = province_table()
    if t is not None:
        t = t.set_index("grid_id")
        return (grid["grid_id"].map(t["province"]).fillna("").to_numpy(),
                grid["grid_id"].map(t["province_old"]).fillna("").to_numpy())
    old = grid.get("province_name", pd.Series([""] * len(grid))).fillna("").astype(str)
    return old.map(new_province).to_numpy(), old.to_numpy()


PROV_TOP_FRAC = 0.05  # per-province shortlist: the top 5% cells of every province (at least 1) for each lead


def add_province_topk(df: pd.DataFrame, frac: float = PROV_TOP_FRAC) -> pd.DataFrame:
    """Rank cells inside their province for each lead and flag the province shortlist.

    A national top-K concentrates on the Central Highlands / Northwest; every provincial Kiểm lâm unit instead
    needs its own ordered list. Same total size as a national top-5%, split by province size.
    """
    key = ["lead", "province"]
    df["rank_in_province"] = df.groupby(key)["p_fire"].rank(ascending=False, method="first").astype(np.int32)
    size = df.groupby(key)["p_fire"].transform("size")
    quota = np.maximum(1, np.ceil(frac * size)).astype(np.int32)
    df["top_province"] = (df["rank_in_province"] <= quota).astype(np.int8)
    # national shortlist (same size K = sum of the provincial quotas): the best cell of every province is always in,
    # the rest of K by national rank. On test 2025–2026 (lead 1) it keeps 36.9% recall vs 39.0% for a pure national
    # top-K, while no province with fires is left with zero hits (7 provinces were) -> reports/v4/PROVINCE_POLICY.md
    df["shortlist"] = np.int8(0)
    for _, g in df.groupby("lead"):
        k = int(quota[g.index].groupby(g["province"]).first().sum())
        must = g.index[g["rank_in_province"].to_numpy() == 1]
        rest = g.drop(index=must).nlargest(max(0, k - len(must)), "p_fire").index
        df.loc[must.append(rest), "shortlist"] = 1
    return df


# ----------------------------------------------------------------------------- step 6: verification
def verify() -> pd.DataFrame:
    """Score every stored forecast whose target day now has S-NPP labels (ops label cube)."""
    from sklearn.metrics import average_precision_score

    if not (LABEL_OPS / "label_valid.npy").is_file():
        return pd.DataFrame()
    valid = np.load(LABEL_OPS / "label_valid.npy")
    dates = pd.date_range(pd.Timestamp(CUBE_START), periods=len(valid), freq="D")  # label cubes start at CUBE_START
    y_all = np.load(LABEL_OPS / "fire_forest.npy", mmap_mode="r")
    old = pd.read_csv(VERIF_CSV) if VERIF_CSV.is_file() else pd.DataFrame(columns=["as_of", "lead"])
    done = set(zip(old["as_of"].astype(str), old["lead"].astype(int)))
    rows = []
    for d in sorted(p for p in V4_PRED.iterdir() if p.is_dir() and (p / "cells.parquet").is_file()):
        a = pd.Timestamp(d.name)
        todo = [L for L in VERIF_LEADS if (str(a.date()), L) not in done]
        if not todo:
            continue
        df = None
        for L in todo:
            T = a + pd.Timedelta(days=L)
            if T > dates[-1]:
                continue
            ti = int((T - dates[0]).days)
            if ti >= len(valid) or not valid[ti]:
                continue
            if df is None:
                df = pd.read_parquet(d / "cells.parquet")
            s = df[df["lead"] == L].sort_values("cell_idx")
            y = (np.asarray(y_all[ti])[s["cell_idx"].to_numpy()] > 0).astype(int)
            p = s["p_fire"].to_numpy()
            k = max(1, int(round(0.01 * len(p))))
            top = np.argsort(-p)[:k]
            n_f = int(y.sum())
            rows.append({
                "as_of": str(a.date()), "lead": L, "target_date": str(T.date()), "fire_cells": n_f,
                "alerts": int(s["alert"].sum()), "alerts_hit": int((s["alert"].to_numpy() * y).sum()),
                "recall_alerts": round(float((s["alert"].to_numpy() * y).sum() / n_f), 4) if n_f else None,
                "hits_top1pct": int(y[top].sum()), "recall_top1pct": round(float(y[top].sum() / n_f), 4) if n_f else None,
                "pr_auc": round(float(average_precision_score(y, p)), 4) if 0 < n_f < len(y) else None,
                "pr_auc_climatology": round(float(average_precision_score(y, s["climatology"].to_numpy())), 4) if 0 < n_f < len(y) else None,
                **_extra_scores(s, y),
                "scored_at_vn": now_vn().isoformat(timespec="minutes"),
            })
    new = pd.DataFrame(rows)
    if len(new):
        out = pd.concat([old, new], ignore_index=True)
        out.to_csv(VERIF_CSV, index=False, encoding="utf-8")
        _log(f"verification: +{len(new)} scored (as-of, lead) pairs")
        return out
    return old


def _extra_scores(s: pd.DataFrame, y: np.ndarray) -> dict:
    """Head-to-head with the official Nesterov index and the national vs per-province shortlists (5% of cells)."""
    from sklearn.metrics import average_precision_score

    n_f = int(y.sum())
    out: dict = {}
    if not n_f:
        return out
    k = max(1, int(round(0.05 * len(y))))
    out["recall_top5pct"] = round(float(y[np.argsort(-s["p_fire"].to_numpy())[:k]].sum() / n_f), 4)
    if "top_province" in s:
        out["recall_top5pct_by_province"] = round(float((s["top_province"].to_numpy() * y).sum() / n_f), 4)
    if "shortlist" in s:
        out["recall_shortlist"] = round(float((s["shortlist"].to_numpy() * y).sum() / n_f), 4)
        out["provinces_with_fire"] = int(s.loc[y > 0, "province"].nunique()) if "province" in s else None
        out["provinces_with_fire_missed_by_shortlist"] = (
            int(s.loc[y > 0, "province"].nunique() - s.loc[(y > 0) & (s["shortlist"].to_numpy() > 0), "province"].nunique())
            if "province" in s else None)
    if "nesterov_p" in s:
        nes = s["nesterov_p"].to_numpy()
        if n_f < len(y):
            out["pr_auc_nesterov"] = round(float(average_precision_score(y, nes)), 4)
        out["recall_top5pct_nesterov"] = round(float(y[np.argsort(-nes, kind="stable")[:k]].sum() / n_f), 4)
        if "province" in s:
            r = s.groupby("province")["nesterov_p"].rank(ascending=False, method="first").to_numpy()
            q = np.maximum(1, np.ceil(PROV_TOP_FRAC * s.groupby("province")["nesterov_p"].transform("size").to_numpy()))
            out["recall_top5pct_by_province_nesterov"] = round(float(((r <= q) * y).sum() / n_f), 4)
    return out


# ----------------------------------------------------------------------------- orchestration
def run(as_of: str | None = None, era5: bool = False, firms: bool = True, verify_only: bool = False) -> dict:
    t_start = time.perf_counter()
    a = pd.Timestamp(as_of) if as_of else default_as_of()
    _log(f"start, as-of {a.date()}")
    if era5:
        refresh_era5()
    last_fire = refresh_firms() if firms else None
    if firms:  # lớp "điểm đang cháy 72 giờ qua" cho bản đồ (phát hiện, không phải dự báo)
        from vnfire.ops.hotspots import export_recent

        _log(f"hotspots: {export_recent()}")
    if verify_only:  # cheap morning job: labels up to today, then score earlier forecasts
        from vnfire.grid import load_grid
        from vnfire.ingest import firms as fm

        fm.rasterize_labels(pd.date_range(pd.Timestamp(CUBE_START), pd.Timestamp(today_vn()), freq="D"),
                            len(load_grid()), fm.combined_points(), label_dir=LABEL_OPS)
        verify()
        return {}
    info, fc_raw = build_base_ops(a)
    info["firms_nrt_last_day"] = str(last_fire.date()) if last_fire is not None else None
    build_features(a, info)
    summary = issue_forecast(a, fc_raw, info)
    verify()
    _log(f"done in {time.perf_counter() - t_start:.0f}s")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--era5", action="store_true")
    ap.add_argument("--no-firms", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    x = ap.parse_args()
    run(x.as_of, x.era5, not x.no_firms, x.verify_only)
