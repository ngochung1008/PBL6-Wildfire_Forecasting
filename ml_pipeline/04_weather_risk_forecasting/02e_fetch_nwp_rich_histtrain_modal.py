"""Fetch Historical-Forecast Open-Meteo NWP ONLY for TRAIN backfill (2022-07-01..2023-12-31).

STRICT GOVERNANCE:
  - Val (2024-07-01..2025-06-30) and Test (2025-07-01..2026-11-13) MUST remain 100% pure
    `previous-runs-api` forecasts. This file is ONLY used inside Train to increase NWP
    training coverage from ~22.6% -> ~99%.
  - Outputs the EXACT same column schema as `openmeteo_nwp_t1_t3` + `openmeteo_nwp_rich_2024_2026`
    with causal `issue_date = valid_date - lead` mapping for lead in (1, 2, 3).

Outputs:
  - data/04_weather_risk_forecasting/external/openmeteo_nwp_hist_train_2022h2_2023.parquet
  - data/04_weather_risk_forecasting/external/openmeteo_nwp_hist_train_meta.json
"""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import modal
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
FOREST_GRID_PATH = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"

app = modal.App("wildfire-v45-nwp-hist-train")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install("requests", "numpy", "pandas", "pyarrow")

BASE_T1_COLS = ["nwp_rain_t1", "nwp_t2m_t1", "nwp_rh_t1", "nwp_wind_t1", "nwp_vpd_t1"]
BASE_T2_COLS = ["nwp_rain_t2", "nwp_t2m_t2", "nwp_vpd_t2"]
BASE_T3_COLS = ["nwp_rain_t3", "nwp_t2m_t3", "nwp_vpd_t3"]
RICH_T1_COLS = [
    "nwp_aft_vpd_mean_t1", "nwp_aft_vpd_max_t1", "nwp_aft_rh_min_t1", "nwp_aft_rh_mean_t1",
    "nwp_aft_t2m_max_t1", "nwp_aft_wind_mean_t1", "nwp_aft_gust_mean_t1", "nwp_gust_max_t1",
    "nwp_aft_swrad_mean_t1", "nwp_swrad_sum_t1", "nwp_aft_cloud_mean_t1",
    "nwp_dry_hours_rh45_t1", "nwp_dry_hours_rh35_t1", "nwp_high_vpd_hours_t1",
    "nwp_night_rh_max_t1", "nwp_night_dew_dep_min_t1", "nwp_et0_sum_t1",
    "nwp_cape_max_t1", "nwp_rain_am_t1", "nwp_rain_pm_t1", "nwp_rain_hours_t1",
    "nwp_rich_rain_sum_t1",
]
RICH_T2_COLS = ["nwp_aft_vpd_max_t2", "nwp_et0_sum_t2", "nwp_gust_max_t2", "nwp_aft_cloud_mean_t2"]
RICH_T3_COLS = ["nwp_aft_vpd_max_t3", "nwp_et0_sum_t3", "nwp_gust_max_t3", "nwp_aft_cloud_mean_t3"]

ALL_FEATS = BASE_T1_COLS + BASE_T2_COLS + BASE_T3_COLS + RICH_T1_COLS + RICH_T2_COLS + RICH_T3_COLS


@app.function(image=_IMG, cpu=2.0, memory=8192, timeout=1800)
def fetch_hist_train(grids: list[dict]) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import requests

    t0 = time.time()
    lats = np.array([float(g["grid_lat"]) for g in grids], dtype=np.float64)
    lons = np.array([float(g["grid_lon"]) for g in grids], dtype=np.float64)

    # Identical 2.0 deg clustering -> ~18 clusters
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, (la, lo) in enumerate(zip(lats, lons)):
        buckets.setdefault((int(round(la / 2.0)), int(round(lo / 2.0))), []).append(i)
    c_lats = np.array([round(float(np.mean(lats[ix])), 3) for ix in buckets.values()], dtype=np.float64)
    c_lons = np.array([round(float(np.mean(lons[ix])), 3) for ix in buckets.values()], dtype=np.float64)
    n_c = len(c_lats)
    print(f"[HistTrain] Using {n_c} clusters", flush=True)

    d2 = (lats[:, None] - c_lats[None, :]) ** 2 + (lons[:, None] - c_lons[None, :]) ** 2
    nn = np.argpartition(d2, kth=2, axis=1)[:, :3]
    W = np.zeros((len(grids), n_c), dtype=np.float32)
    ri = np.arange(len(grids))[:, None]
    wt = 1.0 / (d2[ri, nn] + 0.02)
    W[ri, nn] = (wt / wt.sum(axis=1, keepdims=True)).astype(np.float32)

    url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    hourly_vars = ",".join([
        "precipitation",
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "wind_speed_10m",
        "wind_gusts_10m",
        "vapour_pressure_deficit",
        "shortwave_radiation",
        "et0_fao_evapotranspiration",
        "cloud_cover",
        "cape",
    ])
    # Strictly cover issue_date 2022-07-01..2023-12-31 (fetch valid_date through 2024-01-05 for lead=3)
    chunks = [
        ("2022-07-01", "2022-09-30"),
        ("2022-10-01", "2022-12-31"),
        ("2023-01-01", "2023-03-31"),
        ("2023-04-01", "2023-06-30"),
        ("2023-07-01", "2023-09-30"),
        ("2023-10-01", "2024-01-05"),
    ]
    tasks = [(s, min(n_c, s + 2), a, b) for s in range(0, n_c, 2) for (a, b) in chunks]
    print(f"[HistTrain] Total requests: {len(tasks)} (2 clusters x quarterly, 2022H2-2023)", flush=True)

    cd_lock = threading.Lock()
    cd_until = [0.0]

    def _tetens(t: np.ndarray, rh: np.ndarray) -> np.ndarray:
        es = 0.6108 * np.exp((17.27 * t) / (t + 237.3))
        return np.maximum(es - es * np.clip(rh, 1.0, 100.0) / 100.0, 0.0).astype(np.float32)

    def _agg_hourly(obj: dict) -> pd.DataFrame:
        hd = pd.DataFrame(obj["hourly"])
        t = pd.to_datetime(hd["time"])
        hd["valid_date"] = t.dt.normalize()
        hr = t.dt.hour.to_numpy()
        m_aft = (hr >= 12) & (hr <= 16)
        m_ngt = (hr >= 0) & (hr <= 6)
        m_am = (hr >= 0) & (hr <= 11)
        m_pm = (hr >= 12) & (hr <= 23)

        def _col(name: str) -> np.ndarray:
            return pd.to_numeric(hd.get(name, pd.Series(np.nan, index=hd.index)), errors="coerce").to_numpy(dtype=np.float32)

        pr = _col("precipitation")
        tm = _col("temperature_2m")
        rh = _col("relative_humidity_2m")
        td = _col("dew_point_2m")
        w = _col("wind_speed_10m")
        g = _col("wind_gusts_10m")
        vpd = _col("vapour_pressure_deficit")
        sw = _col("shortwave_radiation")
        et = _col("et0_fao_evapotranspiration")
        cl = _col("cloud_cover")
        cp = _col("cape")
        dd = tm - td

        tmp = pd.DataFrame({
            "valid_date": hd["valid_date"],
            "_pr": pr, "_tm": tm, "_rh": rh, "_w": w,
            "_vpd_aft": np.where(m_aft, vpd, np.nan),
            "_rh_aft": np.where(m_aft, rh, np.nan),
            "_tm_aft": np.where(m_aft, tm, np.nan),
            "_w_aft": np.where(m_aft, w, np.nan),
            "_g_aft": np.where(m_aft, g, np.nan),
            "_g": g,
            "_sw_aft": np.where(m_aft, sw, np.nan),
            "_sw": sw,
            "_cl_aft": np.where(m_aft, cl, np.nan),
            "_dry45": np.where(np.isnan(rh), np.nan, (rh < 45.0).astype(np.float32)),
            "_dry35": np.where(np.isnan(rh), np.nan, (rh < 35.0).astype(np.float32)),
            "_hvpd": np.where(np.isnan(vpd), np.nan, (vpd > 2.0).astype(np.float32)),
            "_rh_ngt": np.where(m_ngt, rh, np.nan),
            "_dd_ngt": np.where(m_ngt, dd, np.nan),
            "_et": et, "_cp": cp,
            "_pr_am": np.where(m_am, pr, np.nan),
            "_pr_pm": np.where(m_pm, pr, np.nan),
            "_pr_hr": np.where(np.isnan(pr), np.nan, (pr >= 0.2).astype(np.float32)),
        })

        def _nsum(s: pd.Series) -> float:
            return float(np.nansum(s)) if s.notna().any() else np.nan

        d = tmp.groupby("valid_date", as_index=False).agg(
            rain_sum=("_pr", _nsum),
            t2m_max=("_tm", "max"),
            rh_min=("_rh", "min"),
            wind_max=("_w", "max"),
            aft_vpd_mean=("_vpd_aft", "mean"),
            aft_vpd_max=("_vpd_aft", "max"),
            aft_rh_min=("_rh_aft", "min"),
            aft_rh_mean=("_rh_aft", "mean"),
            aft_t2m_max=("_tm_aft", "max"),
            aft_wind_mean=("_w_aft", "mean"),
            aft_gust_mean=("_g_aft", "mean"),
            gust_max=("_g", "max"),
            aft_swrad_mean=("_sw_aft", "mean"),
            swrad_sum=("_sw", _nsum),
            aft_cloud_mean=("_cl_aft", "mean"),
            dry_hours_rh45=("_dry45", _nsum),
            dry_hours_rh35=("_dry35", _nsum),
            high_vpd_hours=("_hvpd", _nsum),
            night_rh_max=("_rh_ngt", "max"),
            night_dew_dep_min=("_dd_ngt", "min"),
            et0_sum=("_et", _nsum),
            cape_max=("_cp", "max"),
            rain_am=("_pr_am", _nsum),
            rain_pm=("_pr_pm", _nsum),
            rain_hours=("_pr_hr", _nsum),
        )
        d["vpd_tetens"] = _tetens(d["t2m_max"].to_numpy(dtype=np.float32), d["rh_min"].to_numpy(dtype=np.float32))
        return d

    c_parts: dict[int, list[pd.DataFrame]] = {ci: [] for ci in range(n_c)}

    def _fetch_one(task: tuple[int, int, str, str]) -> list[tuple[int, pd.DataFrame]]:
        start_i, end_i, a, b = task
        params = {
            "latitude": ",".join(str(x) for x in c_lats[start_i:end_i]),
            "longitude": ",".join(str(x) for x in c_lons[start_i:end_i]),
            "start_date": a,
            "end_date": b,
            "hourly": hourly_vars,
            "timezone": "Asia/Ho_Chi_Minh",
        }
        sess = requests.Session()
        js = None
        for att in range(6):
            with cd_lock:
                wait_s = cd_until[0] - time.time()
            if wait_s > 0:
                time.sleep(wait_s)
            try:
                r = sess.get(url, params=params, timeout=75)
                if r.status_code == 200:
                    js = r.json()
                    break
                print(f"  HTTP {r.status_code} (c{start_i}..{end_i-1}, {a}..{b}, att={att}): {r.text[:140]}", flush=True)
                if r.status_code == 429:
                    with cd_lock:
                        cd_until[0] = max(cd_until[0], time.time() + 62.0)
                    time.sleep(62.0)
                else:
                    time.sleep(4.0 * (att + 1))
            except Exception as e:
                print(f"  ERR (c{start_i}..{end_i-1}, {a}..{b}, att={att}): {e}", flush=True)
                time.sleep(4.0 * (att + 1))
        if js is None:
            return []
        items = js if isinstance(js, list) else [js]
        out: list[tuple[int, pd.DataFrame]] = []
        for offset, obj in enumerate(items):
            if "hourly" in obj:
                out.append((start_i + offset, _agg_hourly(obj)))
        time.sleep(0.8)
        return out

    done_ok = 0
    done_all = 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_fetch_one, t) for t in tasks]
        for fut in as_completed(futs):
            res_list = fut.result()
            done_all += 1
            if res_list:
                done_ok += 1
                for ci, agg_d in res_list:
                    c_parts[ci].append(agg_d)
            if done_all % 10 == 0 or done_all == len(tasks):
                print(f"  [HistTrain] {done_all}/{len(tasks)} (ok={done_ok}) elapsed={time.time()-t0:.1f}s", flush=True)

    cdfs = {ci: pd.concat(ps, ignore_index=True).drop_duplicates("valid_date").sort_values("valid_date") for ci, ps in c_parts.items() if ps}
    print(f"[HistTrain] Valid clusters: {len(cdfs)}/{n_c} (reqs ok={done_ok}/{len(tasks)})", flush=True)
    if not cdfs:
        raise RuntimeError("No HistTrain clusters succeeded!")

    base_dates = pd.date_range("2022-07-01", "2023-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    n_d = len(base_dates)
    d2i = {d: i for i, d in enumerate(base_dates)}
    f2i = {f: i for i, f in enumerate(ALL_FEATS)}
    arr_c = np.full((n_d, n_c, len(ALL_FEATS)), np.nan, dtype=np.float32)

    src_map_t1 = [
        ("nwp_rain_t1", "rain_sum"), ("nwp_t2m_t1", "t2m_max"), ("nwp_rh_t1", "rh_min"),
        ("nwp_wind_t1", "wind_max"), ("nwp_vpd_t1", "vpd_tetens"),
        ("nwp_aft_vpd_mean_t1", "aft_vpd_mean"), ("nwp_aft_vpd_max_t1", "aft_vpd_max"),
        ("nwp_aft_rh_min_t1", "aft_rh_min"), ("nwp_aft_rh_mean_t1", "aft_rh_mean"),
        ("nwp_aft_t2m_max_t1", "aft_t2m_max"), ("nwp_aft_wind_mean_t1", "aft_wind_mean"),
        ("nwp_aft_gust_mean_t1", "aft_gust_mean"), ("nwp_gust_max_t1", "gust_max"),
        ("nwp_aft_swrad_mean_t1", "aft_swrad_mean"), ("nwp_swrad_sum_t1", "swrad_sum"),
        ("nwp_aft_cloud_mean_t1", "aft_cloud_mean"), ("nwp_dry_hours_rh45_t1", "dry_hours_rh45"),
        ("nwp_dry_hours_rh35_t1", "dry_hours_rh35"), ("nwp_high_vpd_hours_t1", "high_vpd_hours"),
        ("nwp_night_rh_max_t1", "night_rh_max"), ("nwp_night_dew_dep_min_t1", "night_dew_dep_min"),
        ("nwp_et0_sum_t1", "et0_sum"), ("nwp_cape_max_t1", "cape_max"),
        ("nwp_rain_am_t1", "rain_am"), ("nwp_rain_pm_t1", "rain_pm"),
        ("nwp_rain_hours_t1", "rain_hours"), ("nwp_rich_rain_sum_t1", "rain_sum"),
    ]
    src_map_t2 = [
        ("nwp_rain_t2", "rain_sum"), ("nwp_t2m_t2", "t2m_max"), ("nwp_vpd_t2", "vpd_tetens"),
        ("nwp_aft_vpd_max_t2", "aft_vpd_max"), ("nwp_et0_sum_t2", "et0_sum"),
        ("nwp_gust_max_t2", "gust_max"), ("nwp_aft_cloud_mean_t2", "aft_cloud_mean"),
    ]
    src_map_t3 = [
        ("nwp_rain_t3", "rain_sum"), ("nwp_t2m_t3", "t2m_max"), ("nwp_vpd_t3", "vpd_tetens"),
        ("nwp_aft_vpd_max_t3", "aft_vpd_max"), ("nwp_et0_sum_t3", "et0_sum"),
        ("nwp_gust_max_t3", "gust_max"), ("nwp_aft_cloud_mean_t3", "aft_cloud_mean"),
    ]

    for ci, cdf in cdfs.items():
        for lead, mp in ((1, src_map_t1), (2, src_map_t2), (3, src_map_t3)):
            idts = (cdf["valid_date"] - pd.Timedelta(days=lead)).dt.strftime("%Y-%m-%d").tolist()
            dst_ix = [f2i[d] for d, _ in mp]
            vals = cdf[[s for _, s in mp]].to_numpy(dtype=np.float32)
            for r_i, idt in enumerate(idts):
                di = d2i.get(idt)
                if di is not None:
                    arr_c[di, ci, dst_ix] = vals[r_i]

    arr_g = np.einsum("gc,dcf->dgf", W, np.nan_to_num(arr_c, nan=0.0))
    ws = np.einsum("gc,dcf->dgf", W, (~np.isnan(arr_c)).astype(np.float32))
    arr_g = np.where(ws > 0.3, arr_g / np.maximum(ws, 1e-6), np.nan).astype(np.float32)

    df_out = pd.DataFrame({
        "issue_date": np.repeat(base_dates, len(grids)),
        "grid_id": np.tile([g["grid_id"] for g in grids], n_d),
    })
    for fi, fc in enumerate(ALL_FEATS):
        df_out[fc] = arr_g[:, :, fi].reshape(-1)

    df_out["nwp_rain_sum_3d_fwd"] = (df_out["nwp_rain_t1"] + df_out["nwp_rain_t2"] + df_out["nwp_rain_t3"]).astype(np.float32)
    df_out["nwp_will_rain_t1"] = np.where(df_out["nwp_rain_t1"].notna(), (df_out["nwp_rain_t1"] >= 2.0).astype(np.float32), np.nan)
    rain_t1 = np.maximum(df_out["nwp_rich_rain_sum_t1"].to_numpy(dtype=np.float32), 0.0)
    df_out["nwp_ffdi_proxy_t1"] = (
        df_out["nwp_aft_vpd_max_t1"].to_numpy(dtype=np.float32)
        * np.log1p(np.maximum(df_out["nwp_gust_max_t1"].to_numpy(dtype=np.float32), 0.0))
        * np.exp(-0.15 * rain_t1)
    ).astype(np.float32)
    df_out["nwp_et0_minus_rain_t1"] = (df_out["nwp_et0_sum_t1"] - df_out["nwp_rich_rain_sum_t1"]).astype(np.float32)
    df_out["nwp_et0_sum_3d_fwd"] = (df_out["nwp_et0_sum_t1"] + df_out["nwp_et0_sum_t2"] + df_out["nwp_et0_sum_t3"]).astype(np.float32)

    cov = (
        df_out.assign(_y=df_out["issue_date"].str[:4])
        .groupby("_y")["nwp_aft_vpd_max_t1"]
        .apply(lambda s: round(float(s.notna().mean()) * 100.0, 2))
        .to_dict()
    )
    print(f"[HistTrain] DONE in {time.time()-t0:.1f}s | rows={len(df_out):,} | cov={cov}", flush=True)
    buf = io.BytesIO()
    df_out.to_parquet(buf, index=False, compression="zstd")
    return {
        "parquet_bytes": buf.getvalue(),
        "meta": {
            "mode": "historical_forecast_train_backfill_only_2022h2_2023",
            "clusters_ok": len(cdfs),
            "clusters_total": n_c,
            "reqs_ok": done_ok,
            "reqs_total": len(tasks),
            "coverage_pct_by_year": cov,
            "rows": int(len(df_out)),
            "cols": int(len(df_out.columns)),
            "elapsed_s": round(time.time() - t0, 1),
        },
    }


def main() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in fg["grid_id"].astype(str)]
    with app.run():
        res = fetch_hist_train.remote(grids)
    out_pq = EXT_DIR / "openmeteo_nwp_hist_train_2022h2_2023.parquet"
    out_meta = EXT_DIR / "openmeteo_nwp_hist_train_meta.json"
    out_pq.write_bytes(res["parquet_bytes"])
    out_meta.write_text(json.dumps(res["meta"], indent=2), encoding="utf-8")
    print(f"[HistTrain] SAVED -> {out_pq} | meta={res['meta']}")


if __name__ == "__main__":
    main()
