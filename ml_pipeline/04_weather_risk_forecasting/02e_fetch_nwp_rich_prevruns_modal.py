"""Fetch Rich Peak-Afternoon Open-Meteo Previous-Runs NWP (t+1, 2024-01-01..2026-11-16).

Ultra-compact: ONLY 18 total HTTP calls!
  - 12 deterministic k-means spatial clusters covering Vietnam (3 groups x 4 clusters/call)
  - 6 half-year chunks (2024H1..2026H2)
  - 6 highest-signal t+1 hourly fire-weather variables (rain/t2m/rh_min/wind/vpd already in openmeteo_nwp_t1_t3):
      relative_humidity_2m, wind_gusts_10m, vapour_pressure_deficit,
      shortwave_radiation, et0_fao_evapotranspiration, cloud_cover
  - Single-threaded sequential requests.Session(), timeout=150s, 3.0s pacing, 65s cooldown on HTTP 429.

Strictly causal: `valid_date` with `_previous_day1` -> `issue_date = valid_date - 1 day`.

Outputs:
  - data/04_weather_risk_forecasting/external/openmeteo_nwp_rich_2024_2026.parquet
  - data/04_weather_risk_forecasting/external/openmeteo_nwp_rich_meta.json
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

app = modal.App("wildfire-v45-nwp-rich-18calls")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install("requests", "numpy", "pandas", "pyarrow")

RICH_FEATS = [
    "nwp_aft_vpd_mean_t1",
    "nwp_aft_vpd_max_t1",
    "nwp_aft_rh_min_t1",
    "nwp_aft_rh_mean_t1",
    "nwp_aft_gust_mean_t1",
    "nwp_gust_max_t1",
    "nwp_aft_swrad_mean_t1",
    "nwp_swrad_sum_t1",
    "nwp_aft_cloud_mean_t1",
    "nwp_dry_hours_rh45_t1",
    "nwp_dry_hours_rh35_t1",
    "nwp_high_vpd_hours_t1",
    "nwp_night_rh_max_t1",
    "nwp_et0_sum_t1",
]


def _kmeans(lats: np.ndarray, lons: np.ndarray, k: int = 12, iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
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


@app.function(image=_IMG, cpu=2.0, memory=8192, timeout=1800)
def fetch_rich_18(grids: list[dict]) -> dict:
    import requests

    t0 = time.time()
    lats = np.array([float(g["grid_lat"]) for g in grids], dtype=np.float64)
    lons = np.array([float(g["grid_lon"]) for g in grids], dtype=np.float64)

    n_c = 12
    c_lats, c_lons = _kmeans(lats, lons, k=n_c)
    print(f"[Rich18] Using {n_c} deterministic k-means clusters", flush=True)

    d2 = (lats[:, None] - c_lats[None, :]) ** 2 + (lons[:, None] - c_lons[None, :]) ** 2
    nn = np.argpartition(d2, kth=2, axis=1)[:, :3]
    W = np.zeros((len(grids), n_c), dtype=np.float32)
    ri = np.arange(len(grids))[:, None]
    wt = 1.0 / (d2[ri, nn] + 0.02)
    W[ri, nn] = (wt / wt.sum(axis=1, keepdims=True)).astype(np.float32)

    end_dt = min(dt.date(2026, 11, 16), dt.datetime.utcnow().date() - dt.timedelta(days=1))
    end_str = end_dt.strftime("%Y-%m-%d")
    url = "https://previous-runs-api.open-meteo.com/v1/forecast"
    hvars = ",".join([
        "relative_humidity_2m_previous_day1",
        "wind_gusts_10m_previous_day1",
        "vapour_pressure_deficit_previous_day1",
        "shortwave_radiation_previous_day1",
        "et0_fao_evapotranspiration_previous_day1",
        "cloud_cover_previous_day1",
    ])
    half_chunks = [
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
        ("2025-01-01", "2025-06-30"),
        ("2025-07-01", "2025-12-31"),
        ("2026-01-01", "2026-06-30"),
        ("2026-07-01", end_str),
    ]
    tasks = [(s, min(n_c, s + 4), a, b) for s in range(0, n_c, 4) for (a, b) in half_chunks]
    print(f"[Rich18] Total sequential requests: {len(tasks)} (3 groups x 4 clusters x 6 half-years x 6 vars)", flush=True)

    def _nsum(s: pd.Series) -> float:
        return float(np.nansum(s)) if s.notna().any() else np.nan

    def _agg(obj: dict) -> pd.DataFrame:
        hd = pd.DataFrame(obj["hourly"])
        t = pd.to_datetime(hd["time"])
        hd["valid_date"] = t.dt.normalize()
        hr = t.dt.hour.to_numpy()
        m_aft = (hr >= 12) & (hr <= 16)
        m_ngt = (hr >= 0) & (hr <= 6)

        def _col(name: str) -> np.ndarray:
            return pd.to_numeric(hd.get(name, pd.Series(np.nan, index=hd.index)), errors="coerce").to_numpy(dtype=np.float32)

        rh1 = _col("relative_humidity_2m_previous_day1")
        g1 = _col("wind_gusts_10m_previous_day1")
        vpd1 = _col("vapour_pressure_deficit_previous_day1")
        sw1 = _col("shortwave_radiation_previous_day1")
        et1 = _col("et0_fao_evapotranspiration_previous_day1")
        cl1 = _col("cloud_cover_previous_day1")

        tmp = pd.DataFrame({
            "valid_date": hd["valid_date"],
            "_vpd_aft": np.where(m_aft, vpd1, np.nan),
            "_rh_aft": np.where(m_aft, rh1, np.nan),
            "_g_aft": np.where(m_aft, g1, np.nan),
            "_g": g1,
            "_sw_aft": np.where(m_aft, sw1, np.nan),
            "_sw": sw1,
            "_cl_aft": np.where(m_aft, cl1, np.nan),
            "_dry45": np.where(np.isnan(rh1), np.nan, (rh1 < 45.0).astype(np.float32)),
            "_dry35": np.where(np.isnan(rh1), np.nan, (rh1 < 35.0).astype(np.float32)),
            "_hvpd": np.where(np.isnan(vpd1), np.nan, (vpd1 > 2.0).astype(np.float32)),
            "_rh_ngt": np.where(m_ngt, rh1, np.nan),
            "_et": et1,
        })
        return tmp.groupby("valid_date", as_index=False).agg(
            nwp_aft_vpd_mean_t1=("_vpd_aft", "mean"),
            nwp_aft_vpd_max_t1=("_vpd_aft", "max"),
            nwp_aft_rh_min_t1=("_rh_aft", "min"),
            nwp_aft_rh_mean_t1=("_rh_aft", "mean"),
            nwp_aft_gust_mean_t1=("_g_aft", "mean"),
            nwp_gust_max_t1=("_g", "max"),
            nwp_aft_swrad_mean_t1=("_sw_aft", "mean"),
            nwp_swrad_sum_t1=("_sw", _nsum),
            nwp_aft_cloud_mean_t1=("_cl_aft", "mean"),
            nwp_dry_hours_rh45_t1=("_dry45", _nsum),
            nwp_dry_hours_rh35_t1=("_dry35", _nsum),
            nwp_high_vpd_hours_t1=("_hvpd", _nsum),
            nwp_night_rh_max_t1=("_rh_ngt", "max"),
            nwp_et0_sum_t1=("_et", _nsum),
        )

    c_parts: dict[int, list[pd.DataFrame]] = {ci: [] for ci in range(n_c)}
    sess = requests.Session()
    done_ok = 0

    for idx, (start_i, end_i, a, b) in enumerate(tasks, 1):
        params = {
            "latitude": ",".join(str(x) for x in c_lats[start_i:end_i]),
            "longitude": ",".join(str(x) for x in c_lons[start_i:end_i]),
            "start_date": a,
            "end_date": b,
            "hourly": hvars,
            "timezone": "Asia/Ho_Chi_Minh",
        }
        js = None
        for att in range(5):
            try:
                r = sess.get(url, params=params, timeout=150)
                if r.status_code == 200:
                    js = r.json()
                    break
                print(f"  HTTP {r.status_code} (c{start_i}..{end_i-1}, {a}..{b}, att={att}): {r.text[:140]}", flush=True)
                time.sleep(65.0 if r.status_code == 429 else 5.0 * (att + 1))
            except Exception as e:
                print(f"  ERR (c{start_i}..{end_i-1}, {a}..{b}, att={att}): {e}", flush=True)
                time.sleep(5.0 * (att + 1))
        if js is not None:
            done_ok += 1
            items = js if isinstance(js, list) else [js]
            for offset, obj in enumerate(items):
                if "hourly" in obj:
                    c_parts[start_i + offset].append(_agg(obj))
        if idx % 3 == 0 or idx == len(tasks):
            print(f"  [Rich18] {idx}/{len(tasks)} (ok={done_ok}) elapsed={time.time()-t0:.1f}s", flush=True)
        time.sleep(3.0)

    cdfs = {ci: pd.concat(ps, ignore_index=True).drop_duplicates("valid_date").sort_values("valid_date") for ci, ps in c_parts.items() if ps}
    print(f"[Rich18] Valid clusters: {len(cdfs)}/{n_c} (reqs ok={done_ok}/{len(tasks)})", flush=True)
    if not cdfs:
        raise RuntimeError("No Rich18 clusters succeeded!")

    all_dates = set()
    for cdf in cdfs.values():
        all_dates.update((cdf["valid_date"] - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").tolist())
    base_dates = sorted(d for d in all_dates if "2024-01-01" <= d <= end_str)
    n_d = len(base_dates)
    d2i = {d: i for i, d in enumerate(base_dates)}
    arr_c = np.full((n_d, n_c, len(RICH_FEATS)), np.nan, dtype=np.float32)

    for ci, cdf in cdfs.items():
        idts = (cdf["valid_date"] - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").tolist()
        vals = cdf[RICH_FEATS].to_numpy(dtype=np.float32)
        for r_i, idt in enumerate(idts):
            di = d2i.get(idt)
            if di is not None:
                arr_c[di, ci, :] = vals[r_i]

    arr_g = np.einsum("gc,dcf->dgf", W, np.nan_to_num(arr_c, nan=0.0))
    ws = np.einsum("gc,dcf->dgf", W, (~np.isnan(arr_c)).astype(np.float32))
    arr_g = np.where(ws > 0.3, arr_g / np.maximum(ws, 1e-6), np.nan).astype(np.float32)

    df_out = pd.DataFrame({
        "issue_date": np.repeat(base_dates, len(grids)),
        "grid_id": np.tile([g["grid_id"] for g in grids], n_d),
    })
    for fi, fc in enumerate(RICH_FEATS):
        df_out[fc] = arr_g[:, :, fi].reshape(-1)

    cov = (
        df_out.assign(_y=df_out["issue_date"].str[:4])
        .groupby("_y")["nwp_aft_vpd_max_t1"]
        .apply(lambda s: round(float(s.notna().mean()) * 100.0, 2))
        .to_dict()
    )
    print(f"[Rich18] DONE in {time.time()-t0:.1f}s | rows={len(df_out):,} | cov={cov}", flush=True)
    buf = io.BytesIO()
    df_out.to_parquet(buf, index=False, compression="zstd")
    return {
        "parquet_bytes": buf.getvalue(),
        "meta": {
            "mode": "previous_runs_rich_12c_18calls_6vars",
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
        res = fetch_rich_18.remote(grids)
    out_pq = EXT_DIR / "openmeteo_nwp_rich_2024_2026.parquet"
    out_meta = EXT_DIR / "openmeteo_nwp_rich_meta.json"
    out_pq.write_bytes(res["parquet_bytes"])
    out_meta.write_text(json.dumps(res["meta"], indent=2), encoding="utf-8")
    print(f"[Rich18] SAVED -> {out_pq} | meta={res['meta']}")


if __name__ == "__main__":
    main()
