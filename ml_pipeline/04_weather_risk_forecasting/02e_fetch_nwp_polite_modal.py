"""Fetch Open-Meteo Previous-Runs NWP (t+1, t+2, t+3) using polite batch-coordinate requests
(8 clusters per HTTP call -> only 12 HTTP requests total for 2024-2026!) to avoid 429 rate limits."""

from __future__ import annotations

import datetime as dt
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
FOREST_GRID_PATH = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"

import modal

app = modal.App("wildfire-v4-nwp-polite")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install("requests", "numpy", "pandas", "pyarrow")


@app.function(image=_IMG, cpu=2.0, memory=8192, timeout=1200)
def fetch_nwp_polite(grids: list[dict]) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import requests

    t0 = time.time()
    lats = np.array([float(g["grid_lat"]) for g in grids], dtype=np.float64)
    lons = np.array([float(g["grid_lon"]) for g in grids], dtype=np.float64)
    # 1.8 deg clusters -> ~20 clusters covering all of Vietnam smoothly
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, (la, lo) in enumerate(zip(lats, lons)):
        buckets.setdefault((int(round(la / 1.8)), int(round(lo / 1.8))), []).append(i)
    c_lats = np.array([round(float(np.mean(lats[ix])), 3) for ix in buckets.values()], dtype=np.float64)
    c_lons = np.array([round(float(np.mean(lons[ix])), 3) for ix in buckets.values()], dtype=np.float64)
    n_c = len(c_lats)
    print(f"[NWP] Using {n_c} clusters", flush=True)

    d2 = (lats[:, None] - c_lats[None, :]) ** 2 + (lons[:, None] - c_lons[None, :]) ** 2
    nn = np.argpartition(d2, kth=2, axis=1)[:, :3]
    W = np.zeros((len(grids), n_c), dtype=np.float32)
    ri = np.arange(len(grids))[:, None]
    wt = 1.0 / (d2[ri, nn] + 0.02)
    W[ri, nn] = (wt / wt.sum(axis=1, keepdims=True)).astype(np.float32)

    end_dt = min(dt.date(2026, 11, 16), dt.datetime.utcnow().date() - dt.timedelta(days=1))
    end_str = end_dt.strftime("%Y-%m-%d")
    url = "https://previous-runs-api.open-meteo.com/v1/forecast"
    hourly_vars = ",".join([
        "precipitation_previous_day1", "precipitation_previous_day2", "precipitation_previous_day3",
        "temperature_2m_previous_day1", "temperature_2m_previous_day2", "temperature_2m_previous_day3",
        "relative_humidity_2m_previous_day1", "relative_humidity_2m_previous_day2", "relative_humidity_2m_previous_day3",
        "wind_speed_10m_previous_day1",
    ])
    # Quarterly chunks (2024Q1..2026Q4) x 2 clusters per call keeps server gen_time ~3-4s and avoids ReadTimeout
    quarter_chunks = []
    for yr in (2024, 2025, 2026):
        for ms, me in (("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")):
            a = f"{yr}-{ms}"
            b = f"{yr}-{me}"
            if a > end_str:
                continue
            if b > end_str:
                b = end_str
            quarter_chunks.append((a, b))

    tasks = []
    for start_i in range(0, n_c, 2):
        end_i = min(n_c, start_i + 2)
        for a, b in quarter_chunks:
            tasks.append((start_i, end_i, a, b))
    print(f"[NWP] Total lightweight requests: {len(tasks)} (2 clusters x quarterly)", flush=True)

    c_parts: dict[int, list[pd.DataFrame]] = {ci: [] for ci in range(n_c)}

    def _fetch_one(task: tuple[int, int, str, str]) -> list[tuple[int, pd.DataFrame]]:
        start_i, end_i, a, b = task
        lat_str = ",".join(str(x) for x in c_lats[start_i:end_i])
        lon_str = ",".join(str(x) for x in c_lons[start_i:end_i])
        params = {
            "latitude": lat_str, "longitude": lon_str,
            "start_date": a, "end_date": b,
            "hourly": hourly_vars, "timezone": "Asia/Ho_Chi_Minh",
        }
        js = None
        for att in range(4):
            try:
                r = requests.get(url, params=params, timeout=60)
                if r.status_code == 200:
                    js = r.json()
                    break
                print(f"  HTTP {r.status_code} (c{start_i}..{end_i-1}, {a}..{b}, att={att}): {r.text[:140]}", flush=True)
                time.sleep(3.0 * (att + 1) if r.status_code == 429 else 2.0 * (att + 1))
            except Exception as e:
                print(f"  ERR (c{start_i}..{end_i-1}, {a}..{b}, att={att}): {e}", flush=True)
                time.sleep(2.5 * (att + 1))
        if js is None:
            return []
        items = js if isinstance(js, list) else [js]
        out: list[tuple[int, pd.DataFrame]] = []
        for offset, obj in enumerate(items):
            if "hourly" not in obj:
                continue
            hd = pd.DataFrame(obj["hourly"])
            hd["valid_date"] = pd.to_datetime(hd["time"]).dt.normalize()
            agg_d = hd.groupby("valid_date", as_index=False).agg(
                precipitation_sum_previous_day1=("precipitation_previous_day1", lambda s: float(np.nansum(s)) if s.notna().any() else np.nan),
                precipitation_sum_previous_day2=("precipitation_previous_day2", lambda s: float(np.nansum(s)) if s.notna().any() else np.nan),
                precipitation_sum_previous_day3=("precipitation_previous_day3", lambda s: float(np.nansum(s)) if s.notna().any() else np.nan),
                temperature_2m_max_previous_day1=("temperature_2m_previous_day1", "max"),
                temperature_2m_max_previous_day2=("temperature_2m_previous_day2", "max"),
                temperature_2m_max_previous_day3=("temperature_2m_previous_day3", "max"),
                relative_humidity_2m_min_previous_day1=("relative_humidity_2m_previous_day1", "min"),
                relative_humidity_2m_min_previous_day2=("relative_humidity_2m_previous_day2", "min"),
                relative_humidity_2m_min_previous_day3=("relative_humidity_2m_previous_day3", "min"),
                wind_speed_10m_max_previous_day1=("wind_speed_10m_previous_day1", "max"),
            )
            out.append((start_i + offset, agg_d))
        time.sleep(0.35)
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
            if done_all % 15 == 0 or done_all == len(tasks):
                print(f"  [NWP] progress {done_all}/{len(tasks)} (ok={done_ok}) elapsed={time.time()-t0:.1f}s", flush=True)

    cdfs = {ci: pd.concat(ps, ignore_index=True).drop_duplicates("valid_date").sort_values("valid_date") for ci, ps in c_parts.items() if ps}
    print(f"[NWP] Valid clusters: {len(cdfs)}/{n_c} (reqs ok={done_ok}/{len(tasks)})", flush=True)
    if not cdfs:
        raise RuntimeError("No Open-Meteo clusters succeeded!")

    all_dates = set()
    for cdf in cdfs.values():
        all_dates.update(cdf["valid_date"].dt.strftime("%Y-%m-%d").tolist())
    base_dates = sorted(all_dates)
    n_d = len(base_dates)
    d2i = {d: i for i, d in enumerate(base_dates)}
    lead_feats = [
        "nwp_rain_t1", "nwp_t2m_t1", "nwp_rh_t1", "nwp_wind_t1", "nwp_vpd_t1",
        "nwp_rain_t2", "nwp_t2m_t2", "nwp_vpd_t2",
        "nwp_rain_t3", "nwp_t2m_t3", "nwp_vpd_t3",
    ]
    arr_c = np.full((n_d, n_c, len(lead_feats)), np.nan, dtype=np.float32)

    def tetens(t, rh):
        es = 0.6108 * np.exp((17.27 * t) / (t + 237.3))
        return np.maximum(es - es * np.clip(rh, 1.0, 100.0) / 100.0, 0.0).astype(np.float32)

    for ci, cdf in cdfs.items():
        for lead in (1, 2, 3):
            sfx = f"_previous_day{lead}"
            pr = pd.to_numeric(cdf[f"precipitation_sum{sfx}"], errors="coerce").to_numpy(dtype=np.float32)
            pt = pd.to_numeric(cdf[f"temperature_2m_max{sfx}"], errors="coerce").to_numpy(dtype=np.float32)
            ph = pd.to_numeric(cdf[f"relative_humidity_2m_min{sfx}"], errors="coerce").to_numpy(dtype=np.float32)
            pw = pd.to_numeric(cdf["wind_speed_10m_max_previous_day1"], errors="coerce").to_numpy(dtype=np.float32) if lead == 1 else np.zeros_like(pt)
            pv = tetens(pt, ph)
            idts = (cdf["valid_date"] - pd.Timedelta(days=lead)).dt.strftime("%Y-%m-%d").tolist()
            for r_i, idt in enumerate(idts):
                di = d2i.get(idt)
                if di is None:
                    continue
                if lead == 1:
                    arr_c[di, ci, 0:5] = [pr[r_i], pt[r_i], ph[r_i], pw[r_i], pv[r_i]]
                elif lead == 2:
                    arr_c[di, ci, 5:8] = [pr[r_i], pt[r_i], pv[r_i]]
                else:
                    arr_c[di, ci, 8:11] = [pr[r_i], pt[r_i], pv[r_i]]

    arr_g = np.einsum("gc,dcf->dgf", W, np.nan_to_num(arr_c, nan=0.0))
    ws = np.einsum("gc,dcf->dgf", W, (~np.isnan(arr_c)).astype(np.float32))
    arr_g = np.where(ws > 0.3, arr_g / np.maximum(ws, 1e-6), np.nan).astype(np.float32)

    df_out = pd.DataFrame({
        "issue_date": np.repeat(base_dates, len(grids)),
        "grid_id": np.tile([g["grid_id"] for g in grids], n_d),
    })
    for fi, fc in enumerate(lead_feats):
        df_out[fc] = arr_g[:, :, fi].reshape(-1)
    df_out["nwp_rain_sum_3d_fwd"] = (df_out["nwp_rain_t1"] + df_out["nwp_rain_t2"] + df_out["nwp_rain_t3"]).astype(np.float32)
    df_out["nwp_will_rain_t1"] = np.where(df_out["nwp_rain_t1"].notna(), (df_out["nwp_rain_t1"] >= 2.0).astype(np.float32), np.nan)
    cov = df_out.assign(_y=df_out["issue_date"].str[:4]).groupby("_y")["nwp_rain_t1"].apply(lambda s: round(float(s.notna().mean()) * 100.0, 2)).to_dict()
    print(f"[NWP] DONE in {time.time()-t0:.1f}s | coverage={cov}", flush=True)

    buf = io.BytesIO()
    df_out.to_parquet(buf, index=False, compression="zstd")
    return {"parquet_bytes": buf.getvalue(), "meta": {"mode": "previous_runs_hourly_batch", "clusters_ok": len(cdfs), "clusters_total": n_c, "coverage_pct_by_year": cov, "rows": int(len(df_out))}}


def main() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in fg["grid_id"].astype(str)]
    with app.run():
        res = fetch_nwp_polite.remote(grids)
    (EXT_DIR / "openmeteo_nwp_t1_t3_2022h2_2026.parquet").write_bytes(res["parquet_bytes"])
    (EXT_DIR / "openmeteo_nwp_meta.json").write_text(json.dumps(res["meta"], indent=2), encoding="utf-8")
    print(f"[NWP] SAVED! meta={res['meta']}")


if __name__ == "__main__":
    main()
