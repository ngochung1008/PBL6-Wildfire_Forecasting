"""Step 1 (Stage 05 v5.5): Fetch REAL MODIS 8-day Surface Reflectance (`MOD09A1`+`MYD09A1`)
and Land Surface Temperature (`MOD11A2`+`MYD11A2`) for ALL 460 Vietnam 0.25° cells (`2018-2026`)
via Microsoft Planetary Computer STAC (free SAS tokens, zero auth required!).

Extracts strictly causal physical canopy-moisture & thermal-stress drivers:
  - From `modis-09A1-061` (500m, Terra+Aqua, QA cloud-masked):
      * NDMI = (NIR b02 - SWIR1 b06) / (NIR b02 + SWIR1 b06)   [direct canopy water content!]
      * NBR  = (NIR b02 - SWIR2 b07) / (NIR b02 + SWIR2 b07)   [dryness / burn ratio]
      * NDVI = (NIR b02 - Red b01)   / (NIR b02 + Red b01)
      * NMDI = (b02 - (b06 - b07)) / max(b02 + (b06 - b07), 0.01) [multi-band drought index]
  - From `modis-11A2-061` (1km, Terra+Aqua, QC <= 1):
      * LST_Day_1km (°C, Terra+Aqua), LST_Night_1km (°C), LST_Day_Aqua_1km (13:30 peak heat!)
      * LST_Diurnal = LST_Day - LST_Night, TVDI_proxy = LST_Day / max(NDVI + 0.25, 0.25)

STRICT CAUSALITY:
  - `avail_date = end_datetime_date + 1 day` (never visible until AFTER the 8-day window ends!)
  - Forward-fill causally up to 32 days (tracking `age_days`); fallback long monsoon gaps with
    DOY climatology mean fit STRICTLY on `2018-01-01..2023-12-31` (±12d circular window).
  - DOY z-score anomalies fit STRICTLY on `2018-01-01..2023-12-31`.

Runs 9 parallel Modal CPU containers (1 per year 2018..2026).

Outputs:
  - data/04_weather_risk_forecasting/external/modis_ndmi_lst_8day_460grid_2022h2_2026.parquet
  - data/04_weather_risk_forecasting/external/modis_ndmi_lst_8day_meta.json
"""

from __future__ import annotations

import datetime as dt
import io
import json
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
FOREST_GRID_PATH = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"

VN_TILES = ("h27v06", "h27v07", "h28v06", "h28v07", "h28v08")
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"

app = modal.App("wildfire-v55-modis-ndmi-lst")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install(
    "rasterio", "pyproj", "requests", "numpy", "pandas", "pyarrow"
)

# Sum/count column names returned per (avail_date, grid_idx)
SR_KEYS = ("ndmi", "nbr", "ndvi", "nmdi")
LST_KEYS = ("lst_day", "lst_ngt", "lst_day_aqua")


@app.function(image=_IMG, cpu=4.0, memory=8192, timeout=1500)
def fetch_modis_year(grids: list[dict], year: int) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    import rasterio
    from pyproj import Transformer
    import requests

    t0 = time.time()
    n_g = len(grids)
    g_lats = np.array([float(g["grid_lat"]) for g in grids], dtype=np.float64)
    g_lons = np.array([float(g["grid_lon"]) for g in grids], dtype=np.float64)
    # Integer cell keys: round(lat*4)*10000 + round(lon*4) -> exact match to 0.25 deg grid
    g_keys = (np.round(g_lats * 4.0).astype(np.int64) * 10000 + np.round(g_lons * 4.0).astype(np.int64))
    key_order = np.argsort(g_keys)
    g_keys_sorted = g_keys[key_order]

    sess = requests.Session()
    tok_lock = threading.Lock()
    tok_cache: dict[str, tuple[str, float]] = {}

    def _get_token_for_href(href: str, force_refresh: bool = False) -> str:
        from urllib.parse import urlparse
        p = urlparse(href)
        container = p.path.strip("/").split("/")[0] if p.path.strip("/") else ""
        ck = f"{p.netloc}/{container}"
        if not force_refresh:
            with tok_lock:
                entry = tok_cache.get(ck)
                if entry is not None and (time.time() - entry[1]) < 1500.0:
                    return entry[0]
        for att in range(5):
            try:
                r = sess.get("https://planetarycomputer.microsoft.com/api/sas/v1/sign", params={"href": href}, timeout=30)
                if r.status_code == 200:
                    signed_href = r.json()["href"]
                    if "?" in signed_href:
                        tk = signed_href.split("?", 1)[1]
                        with tok_lock:
                            tok_cache[ck] = (tk, time.time())
                        return tk
            except Exception:
                pass
            time.sleep(2.0 * (att + 1))
        raise RuntimeError(f"Failed to sign href via Planetary Computer: {href}")

    def _sign(href: str, col: str, force_refresh: bool = False) -> str:
        tk = _get_token_for_href(href, force_refresh=force_refresh)
        sep = "&" if "?" in href else "?"
        return f"{href}{sep}{tk}"

    def _stac_search_all(col: str) -> list[dict]:
        payload: dict[str, Any] = {
            "collections": [col],
            "bbox": [102.0, 8.5, 109.5, 23.5],
            "datetime": f"{year}-01-01/{year}-12-31",
            "limit": 250,
        }
        items: list[dict] = []
        url = STAC_URL
        method = "POST"
        for _ in range(15):
            for att in range(4):
                try:
                    if method == "POST":
                        r = sess.post(url, json=payload, timeout=45)
                    else:
                        r = sess.get(url, timeout=45)
                    r.raise_for_status()
                    js = r.json()
                    break
                except Exception:
                    if att == 3:
                        raise
                    time.sleep(2.0 * (att + 1))
            for f in js.get("features", []):
                parts = f["id"].split(".")
                if len(parts) >= 3 and parts[2] in VN_TILES:
                    items.append(f)
            nxt = next((lk for lk in js.get("links", []) if lk.get("rel") == "next"), None)
            if not nxt:
                break
            url = nxt["href"]
            method = nxt.get("method", "GET").upper()
            if method == "POST" and "body" in nxt:
                payload = nxt["body"]
        return items

    tile_map_lock = threading.Lock()
    tile_maps: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    def _get_tile_lookup(col: str, tile: str, sample_href: str) -> tuple[np.ndarray, np.ndarray]:
        ck = (col, tile)
        with tile_map_lock:
            if ck in tile_maps:
                return tile_maps[ck]
        signed = _sign(sample_href, col)
        env_opts = dict(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
            GDAL_HTTP_MAX_RETRY="3",
            GDAL_HTTP_RETRY_DELAY="2",
        )
        with rasterio.Env(**env_opts), rasterio.open(signed) as ds:
            h, w = ds.height, ds.width
            tr = ds.transform
            crs = ds.crs
        cols_1d = np.arange(w, dtype=np.float64) + 0.5
        rows_1d = np.arange(h, dtype=np.float64) + 0.5
        xs = tr.c + cols_1d * tr.a
        ys = tr.f + rows_1d * tr.e
        xx, yy = np.meshgrid(xs, ys)
        tf = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lons_px, lats_px = tf.transform(xx.ravel(), yy.ravel())
        # Quick Vietnam bbox pre-filter
        in_bb = (lats_px >= 8.5) & (lats_px <= 23.75) & (lons_px >= 102.0) & (lons_px <= 109.75)
        bb_ix = np.flatnonzero(in_bb)
        px_keys = np.round(lats_px[bb_ix] * 4.0).astype(np.int64) * 10000 + np.round(lons_px[bb_ix] * 4.0).astype(np.int64)
        pos = np.searchsorted(g_keys_sorted, px_keys)
        pos_c = np.clip(pos, 0, n_g - 1)
        matched = g_keys_sorted[pos_c] == px_keys
        active_ix = bb_ix[matched].astype(np.int32)
        active_cid = key_order[pos_c[matched]].astype(np.int16)
        with tile_map_lock:
            tile_maps[ck] = (active_ix, active_cid)
        return active_ix, active_cid

    env_opts = dict(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
    )

    def _read_band(href: str, col: str, active_ix: np.ndarray) -> np.ndarray:
        for att in range(3):
            try:
                url = _sign(href, col, force_refresh=(att > 0))
                with rasterio.Env(**env_opts), rasterio.open(url) as ds:
                    arr = ds.read(1).ravel()[active_ix]
                return arr
            except Exception:
                if att == 2:
                    raise
                time.sleep(1.5 * (att + 1))
        raise RuntimeError("unreachable")

    def _proc_sr(item: dict) -> tuple[str, np.ndarray, np.ndarray] | None:
        fid = item["id"]
        tile = fid.split(".")[2]
        assets = item["assets"]
        needed = ("sur_refl_b01", "sur_refl_b02", "sur_refl_b06", "sur_refl_b07", "sur_refl_state_500m")
        if not all(k in assets for k in needed):
            return None
        end_str = item["properties"].get("end_datetime") or item["properties"].get("datetime")
        if not end_str:
            return None
        avail_date = (pd.to_datetime(end_str).date() + dt.timedelta(days=1)).strftime("%Y-%m-%d")
        active_ix, active_cid = _get_tile_lookup("modis-09A1-061", tile, assets["sur_refl_b02"]["href"])
        if active_ix.size == 0:
            return None
        b01 = _read_band(assets["sur_refl_b01"]["href"], "modis-09A1-061", active_ix).astype(np.float32)
        b02 = _read_band(assets["sur_refl_b02"]["href"], "modis-09A1-061", active_ix).astype(np.float32)
        b06 = _read_band(assets["sur_refl_b06"]["href"], "modis-09A1-061", active_ix).astype(np.float32)
        b07 = _read_band(assets["sur_refl_b07"]["href"], "modis-09A1-061", active_ix).astype(np.float32)
        st = _read_band(assets["sur_refl_state_500m"]["href"], "modis-09A1-061", active_ix).astype(np.uint16)

        clear = (((st & 3) == 0) | ((st & 3) == 3)) & (((st >> 2) & 1) == 0)
        rng_ok = (
            (b01 >= -100) & (b01 <= 16000)
            & (b02 >= -100) & (b02 <= 16000)
            & (b06 >= -100) & (b06 <= 16000)
            & (b07 >= -100) & (b07 <= 16000)
        )
        m = clear & rng_ok
        if not np.any(m):
            return None
        c = active_cid[m].astype(np.int64)
        r1 = np.maximum(b01[m] * 0.0001, 0.001)
        r2 = np.maximum(b02[m] * 0.0001, 0.001)
        r6 = np.maximum(b06[m] * 0.0001, 0.001)
        r7 = np.maximum(b07[m] * 0.0001, 0.001)

        ndmi = np.clip((r2 - r6) / (r2 + r6), -1.0, 1.0)
        nbr = np.clip((r2 - r7) / (r2 + r7), -1.0, 1.0)
        ndvi = np.clip((r2 - r1) / (r2 + r1), -1.0, 1.0)
        nmdi = np.clip((r2 - (r6 - r7)) / np.maximum(r2 + (r6 - r7), 0.01), -1.0, 1.0)

        sums = np.stack([
            np.bincount(c, weights=ndmi, minlength=n_g),
            np.bincount(c, weights=nbr, minlength=n_g),
            np.bincount(c, weights=ndvi, minlength=n_g),
            np.bincount(c, weights=nmdi, minlength=n_g),
        ], axis=1).astype(np.float64)
        cnts = np.bincount(c, minlength=n_g).astype(np.int32)
        return avail_date, sums, cnts

    def _proc_lst(item: dict) -> tuple[str, np.ndarray, np.ndarray] | None:
        fid = item["id"]
        tile = fid.split(".")[2]
        is_aqua = fid.startswith("MYD11A2")
        assets = item["assets"]
        needed = ("LST_Day_1km", "LST_Night_1km", "QC_Day", "QC_Night")
        if not all(k in assets for k in needed):
            return None
        end_str = item["properties"].get("end_datetime") or item["properties"].get("datetime")
        if not end_str:
            return None
        avail_date = (pd.to_datetime(end_str).date() + dt.timedelta(days=1)).strftime("%Y-%m-%d")
        active_ix, active_cid = _get_tile_lookup("modis-11A2-061", tile, assets["LST_Day_1km"]["href"])
        if active_ix.size == 0:
            return None
        raw_d = _read_band(assets["LST_Day_1km"]["href"], "modis-11A2-061", active_ix).astype(np.float32)
        qc_d = _read_band(assets["QC_Day"]["href"], "modis-11A2-061", active_ix).astype(np.uint8)
        raw_n = _read_band(assets["LST_Night_1km"]["href"], "modis-11A2-061", active_ix).astype(np.float32)
        qc_n = _read_band(assets["QC_Night"]["href"], "modis-11A2-061", active_ix).astype(np.uint8)

        d_c = raw_d * 0.02 - 273.15
        md = (raw_d > 0) & ((qc_d & 3) <= 1) & (d_c >= -5.0) & (d_c <= 65.0)
        n_c = raw_n * 0.02 - 273.15
        mn = (raw_n > 0) & ((qc_n & 3) <= 1) & (n_c >= -5.0) & (n_c <= 55.0)
        if not np.any(md) and not np.any(mn):
            return None

        sums = np.zeros((n_g, 3), dtype=np.float64)
        cnts = np.zeros((n_g, 3), dtype=np.int32)
        if np.any(md):
            cd = active_cid[md].astype(np.int64)
            sums[:, 0] = np.bincount(cd, weights=d_c[md], minlength=n_g)
            cnts[:, 0] = np.bincount(cd, minlength=n_g).astype(np.int32)
            if is_aqua:
                sums[:, 2] = sums[:, 0]
                cnts[:, 2] = cnts[:, 0]
        if np.any(mn):
            cn = active_cid[mn].astype(np.int64)
            sums[:, 1] = np.bincount(cn, weights=n_c[mn], minlength=n_g)
            cnts[:, 1] = np.bincount(cn, minlength=n_g).astype(np.int32)
        return avail_date, sums, cnts

    sr_items = _stac_search_all("modis-09A1-061")
    lst_items = _stac_search_all("modis-11A2-061")
    print(f"[MODIS {year}] Found STAC items: SR={len(sr_items)}, LST={len(lst_items)}", flush=True)

    # Pre-warm tile lookup maps sequentially once per tile (avoids duplicate pyproj transforms)
    for col, items, asset_k in (("modis-09A1-061", sr_items, "sur_refl_b02"), ("modis-11A2-061", lst_items, "LST_Day_1km")):
        seen_t = set()
        for it in items:
            tl = it["id"].split(".")[2]
            if tl not in seen_t and asset_k in it["assets"]:
                _get_tile_lookup(col, tl, it["assets"][asset_k]["href"])
                seen_t.add(tl)

    sr_acc: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sr_ok = sr_err = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_proc_sr, it) for it in sr_items]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res is not None:
                    ad, s, c = res
                    if ad in sr_acc:
                        sr_acc[ad] = (sr_acc[ad][0] + s, sr_acc[ad][1] + c)
                    else:
                        sr_acc[ad] = (s, c)
                sr_ok += 1
            except Exception as e:
                sr_err += 1
                if sr_err <= 5:
                    print(f"  [SR {year}] ERR: {e}", flush=True)

    lst_acc: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    lst_ok = lst_err = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_proc_lst, it) for it in lst_items]
        for fut in as_completed(futs):
            try:
                res = fut.result()
                if res is not None:
                    ad, s, c = res
                    if ad in lst_acc:
                        lst_acc[ad] = (lst_acc[ad][0] + s, lst_acc[ad][1] + c)
                    else:
                        lst_acc[ad] = (s, c)
                lst_ok += 1
            except Exception as e:
                lst_err += 1
                if lst_err <= 5:
                    print(f"  [LST {year}] ERR: {e}", flush=True)

    # Pack sparse non-zero rows into compact DataFrame
    all_dates = sorted(set(sr_acc.keys()) | set(lst_acc.keys()))
    rows = []
    for ad in all_dates:
        s_sr, c_sr = sr_acc.get(ad, (np.zeros((n_g, 4)), np.zeros(n_g, dtype=np.int32)))
        s_ls, c_ls = lst_acc.get(ad, (np.zeros((n_g, 3)), np.zeros((n_g, 3), dtype=np.int32)))
        active = (c_sr > 0) | (c_ls[:, 0] > 0) | (c_ls[:, 1] > 0)
        ix = np.flatnonzero(active)
        if ix.size == 0:
            continue
        rows.append(pd.DataFrame({
            "avail_date": ad,
            "grid_idx": ix.astype(np.int16),
            "sr_cnt": c_sr[ix].astype(np.int32),
            "ndmi_sum": s_sr[ix, 0].astype(np.float32),
            "nbr_sum": s_sr[ix, 1].astype(np.float32),
            "ndvi_sum": s_sr[ix, 2].astype(np.float32),
            "nmdi_sum": s_sr[ix, 3].astype(np.float32),
            "ld_cnt": c_ls[ix, 0].astype(np.int32),
            "ld_sum": s_ls[ix, 0].astype(np.float32),
            "ln_cnt": c_ls[ix, 1].astype(np.int32),
            "ln_sum": s_ls[ix, 1].astype(np.float32),
            "la_cnt": c_ls[ix, 2].astype(np.int32),
            "la_sum": s_ls[ix, 2].astype(np.float32),
        }))
    df_y = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    buf = io.BytesIO()
    df_y.to_parquet(buf, index=False, compression="zstd")
    meta_y = {
        "year": year,
        "sr_items": len(sr_items), "sr_ok": sr_ok, "sr_err": sr_err,
        "lst_items": len(lst_items), "lst_ok": lst_ok, "lst_err": lst_err,
        "rows": int(len(df_y)), "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[MODIS {year}] DONE {meta_y}", flush=True)
    return {"parquet_bytes": buf.getvalue(), "meta": meta_y}


def main() -> None:
    t0 = time.time()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grid_ids = fg["grid_id"].astype(str).tolist()
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in grid_ids]
    n_g = len(grid_ids)

    years = list(range(2018, 2027))
    print(f"[MODIS Fetch] Spawning {len(years)} parallel Modal containers (2018..2026) ...")
    with app.run():
        futs = [fetch_modis_year.spawn(grids, y) for y in years]
        res_list = [f.get() for f in futs]

    year_metas = [r["meta"] for r in res_list]
    dfs = [pd.read_parquet(io.BytesIO(r["parquet_bytes"])) for r in res_list]
    raw = pd.concat(dfs, ignore_index=True)
    raw.to_parquet(EXT_DIR / "modis_raw_2018_2026_cache.parquet", index=False, compression="zstd")

    # Re-aggregate across year boundaries in case an end_datetime spilled into Jan 1 of next year
    agg = raw.groupby(["avail_date", "grid_idx"], as_index=False).sum(numeric_only=True)

    all_dates = pd.date_range("2018-01-01", "2026-11-15", freq="D")
    n_d = len(all_dates)
    d2i = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(all_dates)}
    doy = all_dates.dayofyear.to_numpy()
    tr_mask_np = np.asarray((all_dates >= "2018-01-01") & (all_dates <= "2023-12-31"), dtype=bool)

    def _fill_arr(sum_col: str, cnt_col: str) -> np.ndarray:
        arr = np.full((n_d, n_g), np.nan, dtype=np.float32)
        ad_list = agg["avail_date"].tolist()
        gi_arr = agg["grid_idx"].to_numpy(dtype=np.int64)
        sc = agg[sum_col].to_numpy(dtype=np.float64)
        cc = agg[cnt_col].to_numpy(dtype=np.float64)
        for ri, ad in enumerate(ad_list):
            di = d2i.get(ad)
            if di is not None and cc[ri] > 0:
                arr[di, gi_arr[ri]] = float(sc[ri] / cc[ri])
        return arr

    raw_map = {
        "modis_ndmi": _fill_arr("ndmi_sum", "sr_cnt"),
        "modis_nbr": _fill_arr("nbr_sum", "sr_cnt"),
        "modis_ndvi": _fill_arr("ndvi_sum", "sr_cnt"),
        "modis_nmdi": _fill_arr("nmdi_sum", "sr_cnt"),
        "modis_lst_day_c": _fill_arr("ld_sum", "ld_cnt"),
        "modis_lst_night_c": _fill_arr("ln_sum", "ln_cnt"),
        "modis_lst_day_aqua_c": _fill_arr("la_sum", "la_cnt"),
    }

    # Causal forward-fill up to 32 days + track freshness age_days
    def _ffill_causal(arr: np.ndarray, max_gap: int = 32) -> tuple[np.ndarray, np.ndarray]:
        out = arr.copy()
        age = np.full((n_d, n_g), max_gap + 1, dtype=np.float32)
        last_val = np.full(n_g, np.nan, dtype=np.float32)
        last_age = np.full(n_g, max_gap + 1, dtype=np.float32)
        for t in range(n_d):
            v = arr[t]
            obs = ~np.isnan(v)
            last_val[obs] = v[obs]
            last_age[obs] = 0.0
            last_age[~obs] = np.minimum(last_age[~obs] + 1.0, max_gap + 1.0)
            use = (last_age <= max_gap) & (~np.isnan(last_val))
            out[t, use] = last_val[use]
            out[t, ~use] = np.nan
            age[t] = last_age
        return out, age

    # DOY climatology (±12d circular window) fit STRICTLY on 2018-2023
    def _doy_clim_and_z(arr_ff: np.ndarray, fallback_global: float) -> tuple[np.ndarray, np.ndarray]:
        # Per-grid ±12d circular DOY mean & global-pooled DOY std
        filled = arr_ff.copy()
        z = np.zeros_like(arr_ff, dtype=np.float32)
        tr_doy = doy[tr_mask_np]
        tr_vals = arr_ff[tr_mask_np]  # (n_tr, n_g)
        mu_d = np.full((367, n_g), np.nan, dtype=np.float32)
        sd_d = np.full((367, n_g), np.nan, dtype=np.float32)
        g_mu = np.nanmean(tr_vals, axis=0)
        g_mu = np.where(np.isnan(g_mu), fallback_global, g_mu).astype(np.float32)
        g_sd = np.nanstd(tr_vals, axis=0)
        g_sd = np.where(np.isnan(g_sd) | (g_sd < 1e-3), max(float(np.nanstd(tr_vals)), 0.05), g_sd).astype(np.float32)

        for d_i in range(1, 367):
            diff = np.abs(tr_doy - d_i)
            circ = np.minimum(diff, 366 - diff)
            sub = tr_vals[circ <= 12]
            cnt = (~np.isnan(sub)).sum(axis=0)
            with np.errstate(all="ignore"):
                m = np.nanmean(sub, axis=0)
                s = np.nanstd(sub, axis=0)
            mu_d[d_i] = np.where(cnt >= 6, m, g_mu)
            sd_d[d_i] = np.where((cnt >= 6) & (s > 1e-3), s, g_sd)

        clim_t = mu_d[doy]
        sd_t = np.maximum(sd_d[doy], 1e-3)
        miss = np.isnan(filled)
        filled[miss] = clim_t[miss]
        z = np.clip((filled - clim_t) / sd_t, -5.0, 5.0).astype(np.float32)
        return filled.astype(np.float32), z

    # Measure REAL clear-sky coverage (after <=32d causal ffill, BEFORE DOY fallback!)
    cov_before_fb: dict[str, dict[str, float]] = {}
    ff_map: dict[str, np.ndarray] = {}
    ndmi_ff, ndmi_age = _ffill_causal(raw_map["modis_ndmi"], max_gap=32)
    lst_ff, lst_age = _ffill_causal(raw_map["modis_lst_day_c"], max_gap=32)
    for k, a in raw_map.items():
        ff, _ = _ffill_causal(a, max_gap=32)
        ff_map[k] = ff
        if k in ("modis_ndmi", "modis_lst_day_c", "modis_lst_day_aqua_c"):
            ys = {}
            for y in range(2022, 2027):
                ym = all_dates.year == y
                if y == 2022:
                    ym &= (all_dates >= "2022-07-01")
                ys[str(y)] = round(float((~np.isnan(ff[ym])).mean()) * 100.0, 2)
            cov_before_fb[k] = ys

    print(f"[MODIS] Clear-sky coverage (<=32d causal ffill, BEFORE DOY fallback): {cov_before_fb}")

    # Derived raw combos before DOY fallback
    ff_map["modis_lst_diurnal_c"] = (ff_map["modis_lst_day_c"] - ff_map["modis_lst_night_c"]).astype(np.float32)
    ff_map["modis_tvdi_proxy"] = (ff_map["modis_lst_day_c"] / np.maximum(ff_map["modis_ndvi"] + 0.25, 0.25)).astype(np.float32)

    defaults = {
        "modis_ndmi": 0.30, "modis_nbr": 0.45, "modis_ndvi": 0.65, "modis_nmdi": 0.45,
        "modis_lst_day_c": 29.0, "modis_lst_night_c": 20.0, "modis_lst_day_aqua_c": 30.0,
        "modis_lst_diurnal_c": 9.0, "modis_tvdi_proxy": 32.0,
    }
    filled_map: dict[str, np.ndarray] = {}
    anom_map: dict[str, np.ndarray] = {}
    for k, arr in ff_map.items():
        fl, z = _doy_clim_and_z(arr, defaults[k])
        filled_map[k] = fl
        if k in ("modis_ndmi", "modis_nbr", "modis_nmdi", "modis_lst_day_c", "modis_tvdi_proxy"):
            anom_map[k] = z

    def _delta(arr: np.ndarray, lag: int) -> np.ndarray:
        d = np.zeros_like(arr, dtype=np.float32)
        d[lag:] = arr[lag:] - arr[:-lag]
        return d

    # Slice to exact Fusion range: 2022-07-01..2026-11-15
    sl_m = np.asarray(all_dates >= "2022-07-01", dtype=bool)
    out_dates = all_dates[sl_m].strftime("%Y-%m-%d").tolist()
    df_out = pd.DataFrame({
        "issue_date": np.repeat(out_dates, n_g),
        "grid_id": np.tile(grid_ids, len(out_dates)),
        "modis_ndmi": filled_map["modis_ndmi"][sl_m].reshape(-1),
        "modis_nbr": filled_map["modis_nbr"][sl_m].reshape(-1),
        "modis_ndvi": filled_map["modis_ndvi"][sl_m].reshape(-1),
        "modis_nmdi": filled_map["modis_nmdi"][sl_m].reshape(-1),
        "modis_lst_day_c": filled_map["modis_lst_day_c"][sl_m].reshape(-1),
        "modis_lst_night_c": filled_map["modis_lst_night_c"][sl_m].reshape(-1),
        "modis_lst_day_aqua_c": filled_map["modis_lst_day_aqua_c"][sl_m].reshape(-1),
        "modis_lst_diurnal_c": filled_map["modis_lst_diurnal_c"][sl_m].reshape(-1),
        "modis_tvdi_proxy": filled_map["modis_tvdi_proxy"][sl_m].reshape(-1),
        "modis_ndmi_age_days": ndmi_age[sl_m].reshape(-1),
        "modis_lst_age_days": lst_age[sl_m].reshape(-1),
        "modis_ndmi_delta_16d": _delta(filled_map["modis_ndmi"], 16)[sl_m].reshape(-1),
        "modis_ndmi_delta_32d": _delta(filled_map["modis_ndmi"], 32)[sl_m].reshape(-1),
        "modis_nbr_delta_16d": _delta(filled_map["modis_nbr"], 16)[sl_m].reshape(-1),
        "modis_nmdi_delta_16d": _delta(filled_map["modis_nmdi"], 16)[sl_m].reshape(-1),
        "modis_lst_day_delta_16d": _delta(filled_map["modis_lst_day_c"], 16)[sl_m].reshape(-1),
        "modis_lst_day_delta_32d": _delta(filled_map["modis_lst_day_c"], 32)[sl_m].reshape(-1),
        "modis_ndmi_anom_z": anom_map["modis_ndmi"][sl_m].reshape(-1),
        "modis_nbr_anom_z": anom_map["modis_nbr"][sl_m].reshape(-1),
        "modis_nmdi_anom_z": anom_map["modis_nmdi"][sl_m].reshape(-1),
        "modis_lst_day_anom_z": anom_map["modis_lst_day_c"][sl_m].reshape(-1),
        "modis_tvdi_anom_z": anom_map["modis_tvdi_proxy"][sl_m].reshape(-1),
    })
    nulls = int(df_out.isna().sum().sum())
    assert nulls == 0, f"Found {nulls} NaNs in MODIS output!"

    out_pq = EXT_DIR / "modis_ndmi_lst_8day_460grid_2022h2_2026.parquet"
    out_meta = EXT_DIR / "modis_ndmi_lst_8day_meta.json"
    df_out.to_parquet(out_pq, index=False, compression="zstd")
    meta = {
        "source": "Planetary Computer STAC modis-09A1-061 + modis-11A2-061 (Terra+Aqua)",
        "tiles": list(VN_TILES),
        "causality": "avail_date = end_datetime + 1 day; DOY clim/std fit strictly 2018-2023",
        "rows": int(len(df_out)), "cols": int(len(df_out.columns)), "nulls": nulls,
        "coverage_before_doy_fallback_pct": cov_before_fb,
        "years": year_metas,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[MODIS Fetch] SAVED {len(df_out):,} x {len(df_out.columns)} -> {out_pq} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
