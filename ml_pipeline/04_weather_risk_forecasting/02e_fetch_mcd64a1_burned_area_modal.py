"""Step 1 (Stage 05 v5.6 — Zero-Auth MCD64A1 Label Audit): Fetch REAL MODIS Monthly Burned Area
(`modis-64A1-061`, 500m, C6.1) for ALL 460 Vietnam 0.25° cells (`2022-2026`) via Microsoft
Planetary Computer STAC (using verified `/api/sas/v1/sign?href=...` signing, zero auth!).

Extracts per-cell exact daily burn dates (`Burn_Date`, `Burn_Date_Uncertainty`, `QA`) and
monthly unmapped-land fractions (persistent cloud/missing data).

Outputs:
  - data/04_weather_risk_forecasting/external/mcd64a1_burned_area_daily_460grid_2022h2_2026.parquet
  - data/04_weather_risk_forecasting/external/mcd64a1_burned_area_meta.json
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
PX_AREA_HA = 21.4658  # nominal 463.31m x 463.31m MODIS sinusoidal pixel area in hectares

app = modal.App("wildfire-v56-mcd64a1")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install(
    "rasterio", "pyproj", "requests", "numpy", "pandas", "pyarrow"
)


@app.function(image=_IMG, cpu=2.0, memory=4096, timeout=600)
def fetch_mcd64a1_year(grids: list[dict], year: int) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    from urllib.parse import urlparse
    import rasterio
    from pyproj import Transformer
    import requests

    t0 = time.time()
    n_g = len(grids)
    g_lats = np.array([float(g["grid_lat"]) for g in grids], dtype=np.float64)
    g_lons = np.array([float(g["grid_lon"]) for g in grids], dtype=np.float64)
    g_keys = np.round(g_lats * 4.0).astype(np.int64) * 10000 + np.round(g_lons * 4.0).astype(np.int64)
    key_order = np.argsort(g_keys)
    g_keys_sorted = g_keys[key_order]

    sess = requests.Session()
    tok_lock = threading.Lock()
    tok_cache: dict[str, tuple[str, float]] = {}

    def _sign(href: str, force_refresh: bool = False) -> str:
        p = urlparse(href)
        container = p.path.strip("/").split("/")[0] if p.path.strip("/") else ""
        ck = f"{p.netloc}/{container}"
        if not force_refresh:
            with tok_lock:
                entry = tok_cache.get(ck)
                if entry is not None and (time.time() - entry[1]) < 1500.0:
                    sep = "&" if "?" in href else "?"
                    return f"{href}{sep}{entry[0]}"
        for att in range(5):
            try:
                r = sess.get("https://planetarycomputer.microsoft.com/api/sas/v1/sign", params={"href": href}, timeout=30)
                if r.status_code == 200:
                    sh = r.json()["href"]
                    if "?" in sh:
                        tk = sh.split("?", 1)[1]
                        with tok_lock:
                            tok_cache[ck] = (tk, time.time())
                        return sh
            except Exception:
                pass
            time.sleep(2.0 * (att + 1))
        raise RuntimeError(f"Failed to sign {href}")

    # Paginated STAC search
    payload: dict[str, Any] = {
        "collections": ["modis-64A1-061"],
        "bbox": [102.0, 8.5, 109.5, 23.5],
        "datetime": f"{year}-01-01/{year}-12-31",
        "limit": 250,
    }
    items: list[dict] = []
    url, method = STAC_URL, "POST"
    for _ in range(10):
        r = sess.post(url, json=payload, timeout=45) if method == "POST" else sess.get(url, timeout=45)
        r.raise_for_status()
        js = r.json()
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

    print(f"[MCD64A1 {year}] Found {len(items)} tile-month items", flush=True)
    env_opts = dict(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
    )

    tile_map_lock = threading.Lock()
    tile_maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get_tile_lookup(tile: str, sample_href: str) -> tuple[np.ndarray, np.ndarray]:
        with tile_map_lock:
            if tile in tile_maps:
                return tile_maps[tile]
        with rasterio.Env(**env_opts), rasterio.open(_sign(sample_href)) as ds:
            h, w, tr, crs = ds.height, ds.width, ds.transform, ds.crs
        xs = tr.c + (np.arange(w, dtype=np.float64) + 0.5) * tr.a
        ys = tr.f + (np.arange(h, dtype=np.float64) + 0.5) * tr.e
        xx, yy = np.meshgrid(xs, ys)
        lons_px, lats_px = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
        in_bb = (lats_px >= 8.5) & (lats_px <= 23.75) & (lons_px >= 102.0) & (lons_px <= 109.75)
        bb_ix = np.flatnonzero(in_bb)
        px_keys = np.round(lats_px[bb_ix] * 4.0).astype(np.int64) * 10000 + np.round(lons_px[bb_ix] * 4.0).astype(np.int64)
        pos = np.clip(np.searchsorted(g_keys_sorted, px_keys), 0, n_g - 1)
        matched = g_keys_sorted[pos] == px_keys
        res = (bb_ix[matched].astype(np.int32), key_order[pos[matched]].astype(np.int16))
        with tile_map_lock:
            tile_maps[tile] = res
        return res

    def _read_band(href: str, active_ix: np.ndarray) -> np.ndarray:
        for att in range(3):
            try:
                with rasterio.Env(**env_opts), rasterio.open(_sign(href, force_refresh=(att > 0))) as ds:
                    return ds.read(1).ravel()[active_ix]
            except Exception:
                if att == 2:
                    raise
                time.sleep(1.5 * (att + 1))
        raise RuntimeError("unreachable")

    # Pre-warm tile lookups
    seen = set()
    for it in items:
        tl = it["id"].split(".")[2]
        if tl not in seen and "Burn_Date" in it["assets"]:
            _get_tile_lookup(tl, it["assets"]["Burn_Date"]["href"])
            seen.add(tl)

    def _proc(item: dict) -> tuple[str, str, pd.DataFrame, np.ndarray, np.ndarray]:
        fid = item["id"]
        tile = fid.split(".")[2]
        s_dt = item["properties"]["start_datetime"]
        e_dt = item["properties"]["end_datetime"]
        item_year = int(s_dt[:4])
        ym = s_dt[:7]
        end_date = e_dt[:10]
        assets = item["assets"]
        active_ix, active_cid = _get_tile_lookup(tile, assets["Burn_Date"]["href"])
        bd = _read_band(assets["Burn_Date"]["href"], active_ix).astype(np.int16)
        bu = _read_band(assets["Burn_Date_Uncertainty"]["href"], active_ix).astype(np.uint8)
        qa = _read_band(assets["QA"]["href"], active_ix).astype(np.uint8)

        is_land = (qa & 1) == 1
        is_unmap = is_land & (bd == -1)
        land_cnt = np.bincount(active_cid[is_land].astype(np.int64), minlength=n_g).astype(np.int32)
        unmap_cnt = np.bincount(active_cid[is_unmap].astype(np.int64), minlength=n_g).astype(np.int32)

        burned = (bd > 0) & (bd <= 366) & ((qa & 3) == 3)
        b_rows = []
        if np.any(burned):
            b_doy = bd[burned]
            b_cid = active_cid[burned].astype(np.int64)
            b_unc = bu[burned].astype(np.float64)
            for doy_v in np.unique(b_doy):
                # Validate calendar day in item_year
                try:
                    bdate = (dt.date(item_year, 1, 1) + dt.timedelta(days=int(doy_v) - 1)).strftime("%Y-%m-%d")
                except Exception:
                    continue
                md = b_doy == doy_v
                cd = b_cid[md]
                ud = b_unc[md]
                cnt = np.bincount(cd, minlength=n_g).astype(np.int32)
                usum = np.bincount(cd, weights=ud, minlength=n_g).astype(np.float64)
                ule3 = np.bincount(cd[ud <= 3.0], minlength=n_g).astype(np.int32)
                ix = np.flatnonzero(cnt > 0)
                b_rows.append(pd.DataFrame({
                    "burn_date": bdate,
                    "grid_idx": ix.astype(np.int16),
                    "burned_px": cnt[ix].astype(np.int32),
                    "unc_sum": usum[ix].astype(np.float32),
                    "unc_le3_px": ule3[ix].astype(np.int32),
                }))
        df_b = pd.concat(b_rows, ignore_index=True) if b_rows else pd.DataFrame(columns=["burn_date", "grid_idx", "burned_px", "unc_sum", "unc_le3_px"])
        return ym, end_date, df_b, land_cnt, unmap_cnt

    burn_parts: list[pd.DataFrame] = []
    ym_land: dict[str, np.ndarray] = {}
    ym_unmap: dict[str, np.ndarray] = {}
    max_end = ""
    ok = err = 0

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_proc, it) for it in items]
        for fut in as_completed(futs):
            try:
                ym, ed, df_b, lc, uc = fut.result()
                if ed > max_end:
                    max_end = ed
                if len(df_b) > 0:
                    burn_parts.append(df_b)
                ym_land[ym] = ym_land.get(ym, np.zeros(n_g, dtype=np.int64)) + lc
                ym_unmap[ym] = ym_unmap.get(ym, np.zeros(n_g, dtype=np.int64)) + uc
                ok += 1
            except Exception as e:
                err += 1
                if err <= 5:
                    print(f"  [MCD64A1 {year}] ERR: {e}", flush=True)

    df_burn = pd.concat(burn_parts, ignore_index=True) if burn_parts else pd.DataFrame(columns=["burn_date", "grid_idx", "burned_px", "unc_sum", "unc_le3_px"])
    unmap_rows = []
    for ym in sorted(ym_land.keys()):
        lc = ym_land[ym]
        uc = ym_unmap[ym]
        frac = np.where(lc > 0, uc / np.maximum(lc, 1), 0.0).astype(np.float32)
        unmap_rows.append(pd.DataFrame({
            "ym": ym, "grid_idx": np.arange(n_g, dtype=np.int16), "unmapped_frac": frac,
        }))
    df_unmap = pd.concat(unmap_rows, ignore_index=True) if unmap_rows else pd.DataFrame(columns=["ym", "grid_idx", "unmapped_frac"])

    bb, bu_buf = io.BytesIO(), io.BytesIO()
    df_burn.to_parquet(bb, index=False, compression="zstd")
    df_unmap.to_parquet(bu_buf, index=False, compression="zstd")
    meta = {
        "year": year, "items": len(items), "ok": ok, "err": err,
        "max_end_date": max_end, "burn_rows": int(len(df_burn)),
        "total_burned_px": int(df_burn["burned_px"].sum()) if len(df_burn) else 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[MCD64A1 {year}] DONE {meta}", flush=True)
    return {"burn_bytes": bb.getvalue(), "unmap_bytes": bu_buf.getvalue(), "meta": meta}


def main() -> None:
    t0 = time.time()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grid_ids = fg["grid_id"].astype(str).tolist()
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in grid_ids]
    n_g = len(grid_ids)

    years = list(range(2022, 2027))
    print(f"[MCD64A1 Fetch] Spawning {len(years)} parallel Modal containers (2022..2026) ...")
    with app.run():
        res_list = [f.get() for f in [fetch_mcd64a1_year.spawn(grids, y) for y in years]]

    year_metas = [r["meta"] for r in res_list]
    max_end = max(m["max_end_date"] for m in year_metas if m["max_end_date"])
    burn_raw = pd.concat([pd.read_parquet(io.BytesIO(r["burn_bytes"])) for r in res_list], ignore_index=True)
    unmap_raw = pd.concat([pd.read_parquet(io.BytesIO(r["unmap_bytes"])) for r in res_list], ignore_index=True)

    burn_agg = burn_raw.groupby(["burn_date", "grid_idx"], as_index=False).sum(numeric_only=True)
    unmap_agg = unmap_raw.groupby(["ym", "grid_idx"], as_index=False)["unmapped_frac"].mean()

    # Build daily arrays over 2022-06-25..2026-11-20 for clean window shifts
    pad_dates = pd.date_range("2022-06-25", "2026-11-20", freq="D")
    n_p = len(pad_dates)
    d2i = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(pad_dates)}

    bpx = np.zeros((n_p, n_g), dtype=np.int32)
    usum = np.zeros((n_p, n_g), dtype=np.float32)
    ule3 = np.zeros((n_p, n_g), dtype=np.int32)
    for row in burn_agg.itertuples(index=False):
        di = d2i.get(str(row.burn_date))
        if di is not None:
            gi = int(row.grid_idx)
            bpx[di, gi] += int(row.burned_px)
            usum[di, gi] += float(row.unc_sum)
            ule3[di, gi] += int(row.unc_le3_px)

    def _window_max(arr: np.ndarray, off_start: int, off_end: int) -> np.ndarray:
        out = np.zeros_like(arr)
        for off in range(off_start, off_end + 1):
            shifted = np.zeros_like(arr)
            if off > 0:
                shifted[:-off] = arr[off:]
            elif off < 0:
                shifted[-off:] = arr[:off]
            else:
                shifted = arr
            out = np.maximum(out, shifted)
        return out

    w_24 = _window_max(bpx, 1, 1)
    w_48 = _window_max(bpx, 1, 2)
    w_72 = _window_max(bpx, 1, 3)
    w_n3 = _window_max(bpx, -2, 4)  # ±3 days around t+1!

    sl_m = np.asarray((pad_dates >= "2022-07-01") & (pad_dates <= "2026-11-15"), dtype=bool)
    out_dates = pad_dates[sl_m].strftime("%Y-%m-%d").tolist()
    n_d = len(out_dates)
    unc_mean = np.where(bpx > 0, usum / np.maximum(bpx, 1), 0.0).astype(np.float32)

    df_out = pd.DataFrame({
        "issue_date": np.repeat(out_dates, n_g),
        "grid_id": np.tile(grid_ids, n_d),
        "grid_idx": np.tile(np.arange(n_g, dtype=np.int16), n_d),
        "mcd64_has_coverage": np.repeat([1 if d <= max_end else 0 for d in out_dates], n_g).astype(np.int8),
        "mcd64_burned_px_0d": bpx[sl_m].reshape(-1).astype(np.int32),
        "mcd64_burned_ha_0d": (bpx[sl_m].reshape(-1).astype(np.float32) * PX_AREA_HA),
        "mcd64_unc_mean_0d": unc_mean[sl_m].reshape(-1),
        "mcd64_unc_le3_px_0d": ule3[sl_m].reshape(-1).astype(np.int32),
        "mcd64_fire_24h_px1": (w_24[sl_m] >= 1).reshape(-1).astype(np.int8),
        "mcd64_fire_24h_px2": (w_24[sl_m] >= 2).reshape(-1).astype(np.int8),
        "mcd64_fire_48h_px1": (w_48[sl_m] >= 1).reshape(-1).astype(np.int8),
        "mcd64_fire_48h_px2": (w_48[sl_m] >= 2).reshape(-1).astype(np.int8),
        "mcd64_fire_72h_px1": (w_72[sl_m] >= 1).reshape(-1).astype(np.int8),
        "mcd64_fire_72h_px2": (w_72[sl_m] >= 2).reshape(-1).astype(np.int8),
        "mcd64_near_3d_px1": (w_n3[sl_m] >= 1).reshape(-1).astype(np.int8),
        "mcd64_near_3d_px2": (w_n3[sl_m] >= 2).reshape(-1).astype(np.int8),
    })
    df_out["ym"] = df_out["issue_date"].str[:7]
    df_out = df_out.merge(unmap_agg, on=["ym", "grid_idx"], how="left")
    df_out["mcd64_unmapped_frac"] = df_out["unmapped_frac"].fillna(0.0).astype(np.float32)
    df_out = df_out.drop(columns=["ym", "unmapped_frac", "grid_idx"])
    nulls = int(df_out.isna().sum().sum())
    assert nulls == 0, f"Found {nulls} NaNs in MCD64A1 output!"

    out_pq = EXT_DIR / "mcd64a1_burned_area_daily_460grid_2022h2_2026.parquet"
    out_meta = EXT_DIR / "mcd64a1_burned_area_meta.json"
    df_out.to_parquet(out_pq, index=False, compression="zstd")

    cov_df = df_out[df_out["mcd64_has_coverage"] == 1]
    meta = {
        "source": "Planetary Computer STAC modis-64A1-061 (MCD64A1 C6.1 500m Burned Area)",
        "tiles": list(VN_TILES),
        "max_end_date": max_end,
        "rows": int(len(df_out)), "cols": int(len(df_out.columns)), "nulls": nulls,
        "total_burned_ha_2022h2_2026": round(float(cov_df["mcd64_burned_ha_0d"].sum()), 1),
        "burned_celldays_px1": int((cov_df["mcd64_burned_px_0d"] >= 1).sum()),
        "burned_celldays_px2": int((cov_df["mcd64_burned_px_0d"] >= 2).sum()),
        "years": year_metas,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[MCD64A1 Fetch] SAVED {len(df_out):,} x {len(df_out.columns)} -> {out_pq} | meta={meta}")


if __name__ == "__main__":
    main()
