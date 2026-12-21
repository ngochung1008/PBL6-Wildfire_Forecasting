"""Step 1 (Stage 05 v5 — Hướng 1): Fetch TWO high-signal real physical datasets via Modal CPU:
  1. `openmeteo_nwp_rich_t2_t3_2024_2026.parquet` (100% pure `previous-runs-api` leads t+2, t+3)
     - 5 core fire-weather hourly variables x leads (2, 3) = 10 vars -> 16 daily features:
       cloud_cover, shortwave_radiation, vapour_pressure_deficit, et0_fao_evapotranspiration,
       relative_humidity_2m (peak afternoon 12h-16h + daily sums/dry hours).
     - Strict causal mapping: issue_date = valid_date - lead.
     - 4 cluster groups (3 clusters/call) x 6 half-years = 24 sequential requests.

  2. `openmeteo_nwp_rich_t2_t3_hist_2022h2_2023.parquet` (Train-ONLY backfill <= 2023-12-31)
     + `era5_land_soil_moisture_2022h2_2026.parquet` (REAL ERA5-Land Soil Moisture, strict lag-1!)
     - `archive-api` 2018-01-01..2026-11-15: soil_moisture_0_to_7cm, soil_moisture_7_to_28cm,
       soil_temperature_0_to_7cm.
     - DOY climatology (mu, sd with ±7d circular window) fit STRICTLY on 2018-2023.
     - Strict causal lag-1 shift: issue_date = obs_date + 1 day.

Uses the EXACT same deterministic 12 k-means Vietnam clusters + 3-NN IDW as `02e_fetch_nwp_rich_prevruns_modal.py`.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import time
from pathlib import Path

import modal
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
FOREST_GRID_PATH = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"

app = modal.App("wildfire-v5-nwp-t2t3-era5sm")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install("requests", "numpy", "pandas", "pyarrow")

RICH_T2T3_FEATS = [
    "nwp_aft_cloud_mean_t2", "nwp_aft_swrad_mean_t2", "nwp_swrad_sum_t2",
    "nwp_aft_vpd_max_t2", "nwp_aft_vpd_mean_t2", "nwp_aft_rh_min_t2",
    "nwp_dry_hours_rh45_t2", "nwp_et0_sum_t2",
    "nwp_aft_cloud_mean_t3", "nwp_aft_swrad_mean_t3", "nwp_swrad_sum_t3",
    "nwp_aft_vpd_max_t3", "nwp_aft_vpd_mean_t3", "nwp_aft_rh_min_t3",
    "nwp_dry_hours_rh45_t3", "nwp_et0_sum_t3",
]

ERA5_SM_FEATS = [
    "era5_sm07_mean", "era5_sm07_min", "era5_sm728_mean", "era5_st07_max",
    "era5_sm07_delta_7d", "era5_sm07_delta_14d", "era5_sm728_delta_14d", "era5_sm07_anom_z",
]


def _kmeans_12(lats: np.ndarray, lons: np.ndarray, k: int = 12, iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
    pts = np.column_stack([lats, lons]).astype(np.float64)
    idx0 = int(np.argmax(pts[:, 0]))
    centers = [pts[idx0]]
    for _ in range(k - 1):
        d2 = np.min(np.stack([np.sum((pts - c) ** 2, axis=1) for c in centers], axis=1), axis=1)
        centers.append(pts[int(np.argmax(d2))])
    C = np.stack(centers, axis=0)
    for _ in range(iters):
        d2 = np.sum((pts[:, None, :] - C[None, :, :]) ** 2, axis=2)
        lab = np.argmin(d2, axis=1)
        new_C = C.copy()
        for ci in range(k):
            m = lab == ci
            if np.any(m):
                new_C[ci] = pts[m].mean(axis=0)
        if np.max(np.abs(new_C - C)) < 1e-6:
            break
        C = new_C
    return np.round(C[:, 0], 3), np.round(C[:, 1], 3)


def _idw_weights(lats: np.ndarray, lons: np.ndarray, c_lats: np.ndarray, c_lons: np.ndarray) -> np.ndarray:
    d2 = (lats[:, None] - c_lats[None, :]) ** 2 + (lons[:, None] - c_lons[None, :]) ** 2
    nn = np.argpartition(d2, kth=2, axis=1)[:, :3]
    W = np.zeros((len(lats), len(c_lats)), dtype=np.float32)
    ri = np.arange(len(lats))[:, None]
    wt = 1.0 / (d2[ri, nn] + 0.02)
    W[ri, nn] = (wt / wt.sum(axis=1, keepdims=True)).astype(np.float32)
    return W


def _nsum(s: pd.Series) -> float:
    return float(np.nansum(s)) if s.notna().any() else np.nan


def _interp_to_grids(arr_c: np.ndarray, W: np.ndarray, base_dates: list[str], grids: list[dict], feats: list[str]) -> pd.DataFrame:
    arr_g = np.einsum("gc,dcf->dgf", W, np.nan_to_num(arr_c, nan=0.0))
    ws = np.einsum("gc,dcf->dgf", W, (~np.isnan(arr_c)).astype(np.float32))
    arr_g = np.where(ws > 0.3, arr_g / np.maximum(ws, 1e-6), np.nan).astype(np.float32)
    df_out = pd.DataFrame({
        "issue_date": np.repeat(base_dates, len(grids)),
        "grid_id": np.tile([g["grid_id"] for g in grids], len(base_dates)),
    })
    for fi, fc in enumerate(feats):
        df_out[fc] = arr_g[:, :, fi].reshape(-1)
    return df_out


@app.function(image=_IMG, cpu=2.0, memory=8192, timeout=2700)
def fetch_rich_t2_t3_prevruns(grids: list[dict]) -> dict:
    import requests

    t0 = time.time()
    lats = np.array([float(g["grid_lat"]) for g in grids], dtype=np.float64)
    lons = np.array([float(g["grid_lon"]) for g in grids], dtype=np.float64)
    n_c = 12
    c_lats, c_lons = _kmeans_12(lats, lons, k=n_c)
    W = _idw_weights(lats, lons, c_lats, c_lons)

    end_dt = min(dt.date(2026, 11, 16), dt.datetime.utcnow().date() - dt.timedelta(days=1))
    end_str = end_dt.strftime("%Y-%m-%d")
    url = "https://previous-runs-api.open-meteo.com/v1/forecast"
    hvars = ",".join([
        "cloud_cover_previous_day2", "cloud_cover_previous_day3",
        "shortwave_radiation_previous_day2", "shortwave_radiation_previous_day3",
        "vapour_pressure_deficit_previous_day2", "vapour_pressure_deficit_previous_day3",
        "et0_fao_evapotranspiration_previous_day2", "et0_fao_evapotranspiration_previous_day3",
        "relative_humidity_2m_previous_day2", "relative_humidity_2m_previous_day3",
    ])
    half_chunks = [
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-06-30"),
        ("2026-07-01", end_str),
    ]
    tasks = [(s, min(n_c, s + 3), a, b) for s in range(0, n_c, 3) for (a, b) in half_chunks]
    print(f"[PrevRuns t2t3] Total sequential requests: {len(tasks)} (4 groups x 3 clusters x 6 half-years x 10 vars)", flush=True)

    def _agg_lead(obj: dict, k: int) -> pd.DataFrame:
        hd = pd.DataFrame(obj["hourly"])
        t = pd.to_datetime(hd["time"])
        vdate = t.dt.normalize()
        hr = t.dt.hour.to_numpy()
        m_aft = (hr >= 12) & (hr <= 16)

        def _col(name: str) -> np.ndarray:
            return pd.to_numeric(hd.get(f"{name}_previous_day{k}", pd.Series(np.nan, index=hd.index)), errors="coerce").to_numpy(dtype=np.float32)

        cl = _col("cloud_cover")
        sw = _col("shortwave_radiation")
        vpd = _col("vapour_pressure_deficit")
        et = _col("et0_fao_evapotranspiration")
        rh = _col("relative_humidity_2m")
        tmp = pd.DataFrame({
            "valid_date": vdate,
            "_cl_aft": np.where(m_aft, cl, np.nan),
            "_sw_aft": np.where(m_aft, sw, np.nan),
            "_sw": sw,
            "_vpd_aft": np.where(m_aft, vpd, np.nan),
            "_rh_aft": np.where(m_aft, rh, np.nan),
            "_dry45": np.where(np.isnan(rh), np.nan, (rh < 45.0).astype(np.float32)),
            "_et": et,
        })
        return tmp.groupby("valid_date", as_index=False).agg(**{
            f"nwp_aft_cloud_mean_t{k}": ("_cl_aft", "mean"),
            f"nwp_aft_swrad_mean_t{k}": ("_sw_aft", "mean"),
            f"nwp_swrad_sum_t{k}": ("_sw", _nsum),
            f"nwp_aft_vpd_max_t{k}": ("_vpd_aft", "max"),
            f"nwp_aft_vpd_mean_t{k}": ("_vpd_aft", "mean"),
            f"nwp_aft_rh_min_t{k}": ("_rh_aft", "min"),
            f"nwp_dry_hours_rh45_t{k}": ("_dry45", _nsum),
            f"nwp_et0_sum_t{k}": ("_et", _nsum),
        })

    c_parts: dict[int, dict[int, list[pd.DataFrame]]] = {ci: {2: [], 3: []} for ci in range(n_c)}
    sess = requests.Session()
    done_ok = 0

    for idx, (s_i, e_i, a, b) in enumerate(tasks, 1):
        params = {
            "latitude": ",".join(str(x) for x in c_lats[s_i:e_i]),
            "longitude": ",".join(str(x) for x in c_lons[s_i:e_i]),
            "start_date": a,
            "end_date": b,
            "hourly": hvars,
            "timezone": "Asia/Ho_Chi_Minh",
        }
        js = None
        for att in range(6):
            try:
                r = sess.get(url, params=params, timeout=150)
                if r.status_code == 200:
                    js = r.json()
                    break
                print(f"  [PrevRuns t2t3] HTTP {r.status_code} (c{s_i}..{e_i-1}, {a}..{b}, att={att}): {r.text[:140]}", flush=True)
                time.sleep(65.0 if r.status_code == 429 else 5.0 * (att + 1))
            except Exception as e:
                print(f"  [PrevRuns t2t3] ERR (c{s_i}..{e_i-1}, {a}..{b}, att={att}): {e}", flush=True)
                time.sleep(5.0 * (att + 1))
        if js is not None:
            done_ok += 1
            items = js if isinstance(js, list) else [js]
            for off, obj in enumerate(items):
                if "hourly" in obj:
                    for k in (2, 3):
                        c_parts[s_i + off][k].append(_agg_lead(obj, k))
        if idx % 4 == 0 or idx == len(tasks):
            print(f"  [PrevRuns t2t3] {idx}/{len(tasks)} (ok={done_ok}) elapsed={time.time()-t0:.1f}s", flush=True)
        time.sleep(2.5)

    valid_c = sum(1 for ci in range(n_c) if c_parts[ci][2] and c_parts[ci][3])
    print(f"[PrevRuns t2t3] Valid clusters: {valid_c}/{n_c} (reqs ok={done_ok}/{len(tasks)})", flush=True)
    if valid_c == 0:
        raise RuntimeError("No PrevRuns t2t3 clusters succeeded!")

    base_dates = pd.date_range("2024-01-01", "2026-11-15", freq="D").strftime("%Y-%m-%d").tolist()
    d2i = {d: i for i, d in enumerate(base_dates)}
    f2i = {f: i for i, f in enumerate(RICH_T2T3_FEATS)}
    arr_c = np.full((len(base_dates), n_c, len(RICH_T2T3_FEATS)), np.nan, dtype=np.float32)

    for ci in range(n_c):
        for k in (2, 3):
            if not c_parts[ci][k]:
                continue
            cdf = pd.concat(c_parts[ci][k], ignore_index=True).drop_duplicates("valid_date").sort_values("valid_date")
            cols_k = [c for c in RICH_T2T3_FEATS if c.endswith(f"_t{k}")]
            dst_ix = [f2i[c] for c in cols_k]
            idts = (cdf["valid_date"] - pd.Timedelta(days=k)).dt.strftime("%Y-%m-%d").tolist()
            vals = cdf[cols_k].to_numpy(dtype=np.float32)
            for ri, idt in enumerate(idts):
                di = d2i.get(idt)
                if di is not None:
                    arr_c[di, ci, dst_ix] = vals[ri]

    df_out = _interp_to_grids(arr_c, W, base_dates, grids, RICH_T2T3_FEATS)
    cov = (
        df_out.assign(_y=df_out["issue_date"].str[:4])
        .groupby("_y")["nwp_aft_cloud_mean_t2"]
        .apply(lambda s: round(float(s.notna().mean()) * 100.0, 2))
        .to_dict()
    )
    print(f"[PrevRuns t2t3] DONE in {time.time()-t0:.1f}s | rows={len(df_out):,} | cov_t2={cov}", flush=True)
    buf = io.BytesIO()
    df_out.to_parquet(buf, index=False, compression="zstd")
    return {
        "parquet_bytes": buf.getvalue(),
        "meta": {
            "mode": "previous_runs_rich_t2_t3_12c_24calls_10vars",
            "clusters_ok": valid_c, "clusters_total": n_c,
            "reqs_ok": done_ok, "reqs_total": len(tasks),
            "coverage_pct_by_year_t2": cov,
            "rows": int(len(df_out)), "cols": int(len(df_out.columns)),
            "elapsed_s": round(time.time() - t0, 1),
        },
    }


@app.function(image=_IMG, cpu=2.0, memory=8192, timeout=2100)
def fetch_hist_t2t3_and_era5_sm(grids: list[dict]) -> dict:
    import requests

    t0 = time.time()
    lats = np.array([float(g["grid_lat"]) for g in grids], dtype=np.float64)
    lons = np.array([float(g["grid_lon"]) for g in grids], dtype=np.float64)
    n_c = 12
    c_lats, c_lons = _kmeans_12(lats, lons, k=n_c)
    W = _idw_weights(lats, lons, c_lats, c_lons)
    sess = requests.Session()

    # ------------------------------------------------------------------
    # PART 1: historical-forecast-api TRAIN-ONLY backfill (2022H2-2023)
    # ------------------------------------------------------------------
    h_url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    h_vars = "cloud_cover,shortwave_radiation,vapour_pressure_deficit,et0_fao_evapotranspiration,relative_humidity_2m"
    h_chunks = [
        ("2022-07-01", "2022-12-31"),
        ("2023-01-01", "2023-06-30"),
        ("2023-07-01", "2024-01-05"),
    ]
    h_tasks = [(s, min(n_c, s + 3), a, b) for s in range(0, n_c, 3) for (a, b) in h_chunks]
    print(f"[Hist t2t3] Total sequential requests: {len(h_tasks)}", flush=True)

    h_parts: dict[int, list[pd.DataFrame]] = {ci: [] for ci in range(n_c)}
    h_ok = 0
    for idx, (s_i, e_i, a, b) in enumerate(h_tasks, 1):
        params = {
            "latitude": ",".join(str(x) for x in c_lats[s_i:e_i]),
            "longitude": ",".join(str(x) for x in c_lons[s_i:e_i]),
            "start_date": a, "end_date": b, "hourly": h_vars, "timezone": "Asia/Ho_Chi_Minh",
        }
        js = None
        for att in range(6):
            try:
                r = sess.get(h_url, params=params, timeout=120)
                if r.status_code == 200:
                    js = r.json()
                    break
                print(f"  [Hist t2t3] HTTP {r.status_code} (c{s_i}..{e_i-1}, {a}..{b}, att={att}): {r.text[:120]}", flush=True)
                time.sleep(65.0 if r.status_code == 429 else 4.0 * (att + 1))
            except Exception as e:
                print(f"  [Hist t2t3] ERR (c{s_i}..{e_i-1}, {a}..{b}, att={att}): {e}", flush=True)
                time.sleep(4.0 * (att + 1))
        if js is not None:
            h_ok += 1
            items = js if isinstance(js, list) else [js]
            for off, obj in enumerate(items):
                if "hourly" in obj:
                    hd = pd.DataFrame(obj["hourly"])
                    t = pd.to_datetime(hd["time"])
                    hr = t.dt.hour.to_numpy()
                    m_aft = (hr >= 12) & (hr <= 16)
                    cl = pd.to_numeric(hd["cloud_cover"], errors="coerce").to_numpy(dtype=np.float32)
                    sw = pd.to_numeric(hd["shortwave_radiation"], errors="coerce").to_numpy(dtype=np.float32)
                    vpd = pd.to_numeric(hd["vapour_pressure_deficit"], errors="coerce").to_numpy(dtype=np.float32)
                    et = pd.to_numeric(hd["et0_fao_evapotranspiration"], errors="coerce").to_numpy(dtype=np.float32)
                    rh = pd.to_numeric(hd["relative_humidity_2m"], errors="coerce").to_numpy(dtype=np.float32)
                    tmp = pd.DataFrame({
                        "valid_date": t.dt.normalize(),
                        "_cl_aft": np.where(m_aft, cl, np.nan),
                        "_sw_aft": np.where(m_aft, sw, np.nan),
                        "_sw": sw,
                        "_vpd_aft": np.where(m_aft, vpd, np.nan),
                        "_rh_aft": np.where(m_aft, rh, np.nan),
                        "_dry45": np.where(np.isnan(rh), np.nan, (rh < 45.0).astype(np.float32)),
                        "_et": et,
                    })
                    agg = tmp.groupby("valid_date", as_index=False).agg(
                        aft_cloud_mean=("_cl_aft", "mean"),
                        aft_swrad_mean=("_sw_aft", "mean"),
                        swrad_sum=("_sw", _nsum),
                        aft_vpd_max=("_vpd_aft", "max"),
                        aft_vpd_mean=("_vpd_aft", "mean"),
                        aft_rh_min=("_rh_aft", "min"),
                        dry_hours_rh45=("_dry45", _nsum),
                        et0_sum=("_et", _nsum),
                    )
                    h_parts[s_i + off].append(agg)
        time.sleep(1.5)

    h_dates = pd.date_range("2022-07-01", "2023-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    hd2i = {d: i for i, d in enumerate(h_dates)}
    hf2i = {f: i for i, f in enumerate(RICH_T2T3_FEATS)}
    h_arr = np.full((len(h_dates), n_c, len(RICH_T2T3_FEATS)), np.nan, dtype=np.float32)
    src_base = ["aft_cloud_mean", "aft_swrad_mean", "swrad_sum", "aft_vpd_max", "aft_vpd_mean", "aft_rh_min", "dry_hours_rh45", "et0_sum"]
    for ci in range(n_c):
        if not h_parts[ci]:
            continue
        cdf = pd.concat(h_parts[ci], ignore_index=True).drop_duplicates("valid_date").sort_values("valid_date")
        vals = cdf[src_base].to_numpy(dtype=np.float32)
        for k in (2, 3):
            dst_ix = [hf2i[f"nwp_{b}_t{k}"] for b in src_base]
            idts = (cdf["valid_date"] - pd.Timedelta(days=k)).dt.strftime("%Y-%m-%d").tolist()
            for ri, idt in enumerate(idts):
                di = hd2i.get(idt)
                if di is not None:
                    h_arr[di, ci, dst_ix] = vals[ri]
    df_hist = _interp_to_grids(h_arr, W, h_dates, grids, RICH_T2T3_FEATS)
    hist_cov = (
        df_hist.assign(_y=df_hist["issue_date"].str[:4])
        .groupby("_y")["nwp_aft_cloud_mean_t2"]
        .apply(lambda s: round(float(s.notna().mean()) * 100.0, 2))
        .to_dict()
    )
    print(f"[Hist t2t3] DONE ok={h_ok}/{len(h_tasks)} rows={len(df_hist):,} cov={hist_cov} ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # PART 2: REAL ERA5-Land Soil Moisture (archive-api, 2018-2026)
    # ------------------------------------------------------------------
    e_url = "https://archive-api.open-meteo.com/v1/archive"
    e_vars = "soil_moisture_0_to_7cm,soil_moisture_7_to_28cm,soil_temperature_0_to_7cm"
    e_chunks = [
        ("2018-01-01", "2020-12-31"),
        ("2021-01-01", "2023-12-31"),
        ("2024-01-01", "2026-11-15"),
    ]
    e_tasks = [(s, min(n_c, s + 3), a, b) for s in range(0, n_c, 3) for (a, b) in e_chunks]
    print(f"[ERA5-SM] Total sequential requests: {len(e_tasks)}", flush=True)

    e_parts: dict[int, list[pd.DataFrame]] = {ci: [] for ci in range(n_c)}
    e_ok = 0
    for idx, (s_i, e_i, a, b) in enumerate(e_tasks, 1):
        params = {
            "latitude": ",".join(str(x) for x in c_lats[s_i:e_i]),
            "longitude": ",".join(str(x) for x in c_lons[s_i:e_i]),
            "start_date": a, "end_date": b, "hourly": e_vars, "timezone": "Asia/Ho_Chi_Minh",
        }
        js = None
        for att in range(6):
            try:
                r = sess.get(e_url, params=params, timeout=150)
                if r.status_code == 200:
                    js = r.json()
                    break
                print(f"  [ERA5-SM] HTTP {r.status_code} (c{s_i}..{e_i-1}, {a}..{b}, att={att}): {r.text[:140]}", flush=True)
                time.sleep(65.0 if r.status_code == 429 else 4.0 * (att + 1))
            except Exception as e:
                print(f"  [ERA5-SM] ERR (c{s_i}..{e_i-1}, {a}..{b}, att={att}): {e}", flush=True)
                time.sleep(4.0 * (att + 1))
        if js is not None:
            e_ok += 1
            items = js if isinstance(js, list) else [js]
            for off, obj in enumerate(items):
                if "hourly" in obj:
                    hd = pd.DataFrame(obj["hourly"])
                    t = pd.to_datetime(hd["time"])
                    tmp = pd.DataFrame({
                        "obs_date": t.dt.normalize(),
                        "sm07": pd.to_numeric(hd.get("soil_moisture_0_to_7cm", pd.Series(np.nan, index=hd.index)), errors="coerce").to_numpy(dtype=np.float32),
                        "sm728": pd.to_numeric(hd.get("soil_moisture_7_to_28cm", pd.Series(np.nan, index=hd.index)), errors="coerce").to_numpy(dtype=np.float32),
                        "st07": pd.to_numeric(hd.get("soil_temperature_0_to_7cm", pd.Series(np.nan, index=hd.index)), errors="coerce").to_numpy(dtype=np.float32),
                    })
                    agg = tmp.groupby("obs_date", as_index=False).agg(
                        era5_sm07_mean=("sm07", "mean"),
                        era5_sm07_min=("sm07", "min"),
                        era5_sm728_mean=("sm728", "mean"),
                        era5_st07_max=("st07", "max"),
                    )
                    e_parts[s_i + off].append(agg)
        time.sleep(1.5)

    sm_dates = pd.date_range("2022-07-01", "2026-11-15", freq="D").strftime("%Y-%m-%d").tolist()
    sd2i = {d: i for i, d in enumerate(sm_dates)}
    e_arr = np.full((len(sm_dates), n_c, len(ERA5_SM_FEATS)), np.nan, dtype=np.float32)

    valid_ec = 0
    for ci in range(n_c):
        if not e_parts[ci]:
            continue
        valid_ec += 1
        cdf = pd.concat(e_parts[ci], ignore_index=True).drop_duplicates("obs_date").sort_values("obs_date").reset_index(drop=True)
        # Reindex daily to guarantee exact 7d/14d lags
        full_idx = pd.date_range("2018-01-01", cdf["obs_date"].max(), freq="D")
        cdf = cdf.set_index("obs_date").reindex(full_idx).rename_axis("obs_date").reset_index()
        cdf["era5_sm07_delta_7d"] = (cdf["era5_sm07_mean"] - cdf["era5_sm07_mean"].shift(7)).astype(np.float32)
        cdf["era5_sm07_delta_14d"] = (cdf["era5_sm07_mean"] - cdf["era5_sm07_mean"].shift(14)).astype(np.float32)
        cdf["era5_sm728_delta_14d"] = (cdf["era5_sm728_mean"] - cdf["era5_sm728_mean"].shift(14)).astype(np.float32)

        # DOY climatology fit STRICTLY on 2018-01-01..2023-12-31 with ±7d circular window
        doy = cdf["obs_date"].dt.dayofyear.to_numpy()
        tr_m = (cdf["obs_date"] >= "2018-01-01") & (cdf["obs_date"] <= "2023-12-31")
        tr_doy = doy[tr_m.to_numpy()]
        tr_val = cdf.loc[tr_m, "era5_sm07_mean"].to_numpy(dtype=np.float32)
        mu_d = np.full(367, np.nan, dtype=np.float32)
        sd_d = np.full(367, np.nan, dtype=np.float32)
        for d_i in range(1, 367):
            diff = np.abs(tr_doy - d_i)
            circ = np.minimum(diff, 366 - diff)
            vals = tr_val[(circ <= 7) & (~np.isnan(tr_val))]
            if len(vals) >= 10:
                mu_d[d_i] = float(vals.mean())
                sd_d[d_i] = float(max(vals.std(), 1e-3))
        anom = (cdf["era5_sm07_mean"].to_numpy(dtype=np.float32) - mu_d[doy]) / np.maximum(sd_d[doy], 1e-3)
        cdf["era5_sm07_anom_z"] = np.clip(anom, -5.0, 5.0).astype(np.float32)

        # STRICT CAUSAL LAG-1: issue_date = obs_date + 1 day!
        idts = (cdf["obs_date"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").tolist()
        vals = cdf[ERA5_SM_FEATS].to_numpy(dtype=np.float32)
        for ri, idt in enumerate(idts):
            di = sd2i.get(idt)
            if di is not None:
                e_arr[di, ci, :] = vals[ri]

    df_sm = _interp_to_grids(e_arr, W, sm_dates, grids, ERA5_SM_FEATS)
    sm_cov = (
        df_sm.assign(_y=df_sm["issue_date"].str[:4])
        .groupby("_y")["era5_sm07_mean"]
        .apply(lambda s: round(float(s.notna().mean()) * 100.0, 2))
        .to_dict()
    )
    print(f"[ERA5-SM] DONE ok={e_ok}/{len(e_tasks)} clusters={valid_ec}/{n_c} rows={len(df_sm):,} cov={sm_cov} ({time.time()-t0:.1f}s)", flush=True)

    b_hist, b_sm = io.BytesIO(), io.BytesIO()
    df_hist.to_parquet(b_hist, index=False, compression="zstd")
    df_sm.to_parquet(b_sm, index=False, compression="zstd")
    return {
        "hist_bytes": b_hist.getvalue(),
        "sm_bytes": b_sm.getvalue(),
        "hist_meta": {"mode": "historical_forecast_rich_t2_t3_train_only", "reqs_ok": h_ok, "reqs_total": len(h_tasks), "cov_t2": hist_cov, "rows": int(len(df_hist))},
        "sm_meta": {"mode": "era5_land_archive_soil_moisture_lag1_causal", "doy_clim_fit": "2018-2023", "clusters_ok": valid_ec, "reqs_ok": e_ok, "reqs_total": len(e_tasks), "cov_by_year": sm_cov, "rows": int(len(df_sm)), "elapsed_s": round(time.time() - t0, 1)},
    }


def main() -> None:
    t0 = time.time()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in fg["grid_id"].astype(str)]

    with app.run():
        f_prev = fetch_rich_t2_t3_prevruns.spawn(grids)
        f_hs = fetch_hist_t2t3_and_era5_sm.spawn(grids)

        r_hs = f_hs.get()
        (EXT_DIR / "openmeteo_nwp_rich_t2_t3_hist_2022h2_2023.parquet").write_bytes(r_hs["hist_bytes"])
        (EXT_DIR / "era5_land_soil_moisture_2022h2_2026.parquet").write_bytes(r_hs["sm_bytes"])
        (EXT_DIR / "era5_land_soil_moisture_meta.json").write_text(json.dumps(r_hs["sm_meta"], indent=2), encoding="utf-8")
        print(f"[v5 Fetch] SAVED Hist t2t3 + ERA5-SM | hist={r_hs['hist_meta']} | sm={r_hs['sm_meta']}", flush=True)

        r_prev = f_prev.get()
        (EXT_DIR / "openmeteo_nwp_rich_t2_t3_2024_2026.parquet").write_bytes(r_prev["parquet_bytes"])
        (EXT_DIR / "openmeteo_nwp_rich_t2_t3_meta.json").write_text(json.dumps(r_prev["meta"], indent=2), encoding="utf-8")
        print(f"[v5 Fetch] SAVED PrevRuns t2t3 | meta={r_prev['meta']}", flush=True)

    print(f"[v5 Fetch] ALL DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
