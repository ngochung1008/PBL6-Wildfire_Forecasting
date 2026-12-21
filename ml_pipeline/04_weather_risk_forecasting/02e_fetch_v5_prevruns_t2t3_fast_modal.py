"""Fast Retry for ONLY `openmeteo_nwp_rich_t2_t3_2024_2026.parquet` (100% pure `previous-runs-api`).
Does NOT re-fetch Hist t2/t3 or ERA5-Land Soil Moisture (already saved 100%).

Why the first run timed out:
  - 24 sequential calls x 10 vars (30 var-locations/call) triggered frequent HTTP 429 cooldowns
    while sharing time budget in one container.

Fix (mirrors the proven 18/18 recipe of `02e_fetch_nwp_rich_prevruns_modal.py`):
  - Splits lead `k=2` and lead `k=3` into 2 SEPARATE parallel Modal containers (distinct IPs!),
    each doing ONLY 18 calls (3 groups x 4 clusters x 6 half-years x 5 vars — strictly smaller
    than the proven 6-var 18/18 call!).
  - Uses explicit per-call progress logging, 150s timeout, 4s pacing, 65s cooldown on 429.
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

app = modal.App("wildfire-v5-prevruns-t2t3-fast")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install("requests", "numpy", "pandas", "pyarrow")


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


@app.function(image=_IMG, cpu=2.0, memory=8192, timeout=2700)
def fetch_prevruns_single_lead(grids: list[dict], lead_k: int) -> dict:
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
        f"cloud_cover_previous_day{lead_k}",
        f"shortwave_radiation_previous_day{lead_k}",
        f"vapour_pressure_deficit_previous_day{lead_k}",
        f"et0_fao_evapotranspiration_previous_day{lead_k}",
        f"relative_humidity_2m_previous_day{lead_k}",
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
    feats = [
        f"nwp_aft_cloud_mean_t{lead_k}",
        f"nwp_aft_swrad_mean_t{lead_k}",
        f"nwp_swrad_sum_t{lead_k}",
        f"nwp_aft_vpd_max_t{lead_k}",
        f"nwp_aft_vpd_mean_t{lead_k}",
        f"nwp_aft_rh_min_t{lead_k}",
        f"nwp_dry_hours_rh45_t{lead_k}",
        f"nwp_et0_sum_t{lead_k}",
    ]
    print(f"[PrevRuns t{lead_k}] Starting {len(tasks)} sequential calls (5 vars, 4 clusters/call)", flush=True)

    def _agg(obj: dict) -> pd.DataFrame:
        hd = pd.DataFrame(obj["hourly"])
        t = pd.to_datetime(hd["time"])
        hr = t.dt.hour.to_numpy()
        m_aft = (hr >= 12) & (hr <= 16)

        def _col(name: str) -> np.ndarray:
            return pd.to_numeric(hd.get(f"{name}_previous_day{lead_k}", pd.Series(np.nan, index=hd.index)), errors="coerce").to_numpy(dtype=np.float32)

        cl = _col("cloud_cover")
        sw = _col("shortwave_radiation")
        vpd = _col("vapour_pressure_deficit")
        et = _col("et0_fao_evapotranspiration")
        rh = _col("relative_humidity_2m")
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
        return tmp.groupby("valid_date", as_index=False).agg(**{
            f"nwp_aft_cloud_mean_t{lead_k}": ("_cl_aft", "mean"),
            f"nwp_aft_swrad_mean_t{lead_k}": ("_sw_aft", "mean"),
            f"nwp_swrad_sum_t{lead_k}": ("_sw", _nsum),
            f"nwp_aft_vpd_max_t{lead_k}": ("_vpd_aft", "max"),
            f"nwp_aft_vpd_mean_t{lead_k}": ("_vpd_aft", "mean"),
            f"nwp_aft_rh_min_t{lead_k}": ("_rh_aft", "min"),
            f"nwp_dry_hours_rh45_t{lead_k}": ("_dry45", _nsum),
            f"nwp_et0_sum_t{lead_k}": ("_et", _nsum),
        })

    c_parts: dict[int, list[pd.DataFrame]] = {ci: [] for ci in range(n_c)}
    sess = requests.Session()
    done_ok = 0

    for idx, (s_i, e_i, a, b) in enumerate(tasks, 1):
        params = {
            "latitude": ",".join(str(x) for x in c_lats[s_i:e_i]),
            "longitude": ",".join(str(x) for x in c_lons[s_i:e_i]),
            "start_date": a, "end_date": b, "hourly": hvars, "timezone": "Asia/Ho_Chi_Minh",
        }
        js = None
        for att in range(6):
            try:
                r = sess.get(url, params=params, timeout=150)
                if r.status_code == 200:
                    js = r.json()
                    break
                print(f"  [t{lead_k}] HTTP {r.status_code} (c{s_i}..{e_i-1}, {a}..{b}, att={att}): {r.text[:120]}", flush=True)
                time.sleep(65.0 if r.status_code == 429 else 5.0 * (att + 1))
            except Exception as e:
                print(f"  [t{lead_k}] ERR (c{s_i}..{e_i-1}, {a}..{b}, att={att}): {e}", flush=True)
                time.sleep(5.0 * (att + 1))
        if js is not None:
            done_ok += 1
            items = js if isinstance(js, list) else [js]
            for off, obj in enumerate(items):
                if "hourly" in obj:
                    c_parts[s_i + off].append(_agg(obj))
        print(f"  [t{lead_k}] {idx}/{len(tasks)} ok={done_ok} ({time.time()-t0:.1f}s)", flush=True)
        time.sleep(4.0)

    valid_c = sum(1 for ci in range(n_c) if c_parts[ci])
    if valid_c == 0:
        raise RuntimeError(f"No clusters succeeded for lead t{lead_k}!")

    base_dates = pd.date_range("2024-01-01", "2026-11-15", freq="D").strftime("%Y-%m-%d").tolist()
    d2i = {d: i for i, d in enumerate(base_dates)}
    arr_c = np.full((len(base_dates), n_c, len(feats)), np.nan, dtype=np.float32)

    for ci in range(n_c):
        if not c_parts[ci]:
            continue
        cdf = pd.concat(c_parts[ci], ignore_index=True).drop_duplicates("valid_date").sort_values("valid_date")
        idts = (cdf["valid_date"] - pd.Timedelta(days=lead_k)).dt.strftime("%Y-%m-%d").tolist()
        vals = cdf[feats].to_numpy(dtype=np.float32)
        for ri, idt in enumerate(idts):
            di = d2i.get(idt)
            if di is not None:
                arr_c[di, ci, :] = vals[ri]

    arr_g = np.einsum("gc,dcf->dgf", W, np.nan_to_num(arr_c, nan=0.0))
    ws = np.einsum("gc,dcf->dgf", W, (~np.isnan(arr_c)).astype(np.float32))
    arr_g = np.where(ws > 0.3, arr_g / np.maximum(ws, 1e-6), np.nan).astype(np.float32)

    df_out = pd.DataFrame({
        "issue_date": np.repeat(base_dates, len(grids)),
        "grid_id": np.tile([g["grid_id"] for g in grids], len(base_dates)),
    })
    for fi, fc in enumerate(feats):
        df_out[fc] = arr_g[:, :, fi].reshape(-1)

    cov = (
        df_out.assign(_y=df_out["issue_date"].str[:4])
        .groupby("_y")[f"nwp_aft_cloud_mean_t{lead_k}"]
        .apply(lambda s: round(float(s.notna().mean()) * 100.0, 2))
        .to_dict()
    )
    print(f"[PrevRuns t{lead_k}] DONE ok={done_ok}/{len(tasks)} clusters={valid_c}/{n_c} cov={cov} ({time.time()-t0:.1f}s)", flush=True)
    buf = io.BytesIO()
    df_out.to_parquet(buf, index=False, compression="zstd")
    return {
        "lead_k": lead_k,
        "parquet_bytes": buf.getvalue(),
        "meta": {"clusters_ok": valid_c, "reqs_ok": done_ok, "reqs_total": len(tasks), "cov": cov, "elapsed_s": round(time.time() - t0, 1)},
    }


def main() -> None:
    t0 = time.time()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in fg["grid_id"].astype(str)]

    with app.run():
        f2 = fetch_prevruns_single_lead.spawn(grids, 2)
        f3 = fetch_prevruns_single_lead.spawn(grids, 3)
        r2 = f2.get()
        r3 = f3.get()

    df2 = pd.read_parquet(io.BytesIO(r2["parquet_bytes"]))
    df3 = pd.read_parquet(io.BytesIO(r3["parquet_bytes"]))
    df_all = df2.merge(df3, on=["issue_date", "grid_id"], how="outer").sort_values(["issue_date", "grid_id"]).reset_index(drop=True)

    out_pq = EXT_DIR / "openmeteo_nwp_rich_t2_t3_2024_2026.parquet"
    out_meta = EXT_DIR / "openmeteo_nwp_rich_t2_t3_meta.json"
    df_all.to_parquet(out_pq, index=False, compression="zstd")
    meta = {
        "mode": "previous_runs_rich_t2_t3_parallel_18calls_5vars",
        "t2": r2["meta"],
        "t3": r3["meta"],
        "rows": int(len(df_all)),
        "cols": int(len(df_all.columns)),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[PrevRuns t2t3 Fast] SAVED {len(df_all):,} x {len(df_all.columns)} -> {out_pq} | meta={meta}")


if __name__ == "__main__":
    main()
