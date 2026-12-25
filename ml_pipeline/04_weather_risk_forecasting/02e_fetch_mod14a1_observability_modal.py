"""Phase 0.4 (Stage 05 v6): Fetch DAILY satellite observability (cloud / clear / fire) per 0.25° cell
from MODIS Thermal Anomalies `MOD14A1` (Terra) + `MYD14A1` (Aqua) C6.1 via Planetary Computer STAC.

WHY: FIRMS labels = (fire happens) AND (satellite sees the ground). The `FireMask` layer of MOD14A1 is
produced by the very same MODIS fire algorithm and classifies every 1 km pixel of every day as
    0/1/2 not processed | 3 non-fire water | 4 CLOUD | 5 non-fire land | 6 unknown | 7/8/9 fire (low/nom/high)
so it tells us, per cell-day, whether a fire COULD have been detected. Aqua (13:30 / 01:30) shares the
overpass time of VIIRS S-NPP / NOAA-20 / NOAA-21, Terra covers 10:30 / 22:30.

LABEL-SIDE ONLY (STRICT): these columns describe the TARGET day and are used exclusively for
error analysis, label-reliability weighting and observation-aware losses. They are NEVER model inputs.

Runs one Modal CPU container per year (I/O bound — a GPU would not help).

Outputs:
  - data/04_weather_risk_forecasting/external/mod14a1_observability_daily_460grid_2022h2_2026.parquet
      obs_date, grid_id, {terra,aqua}_{npx,obs,cloud,unk,fire,fire_nh}  (pixel counts, NaN-free; npx=0 => no data)
  - data/04_weather_risk_forecasting/external/mod14a1_observability_meta.json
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
OUT_PQ = EXT_DIR / "mod14a1_observability_daily_460grid_2022h2_2026.parquet"
OUT_META = EXT_DIR / "mod14a1_observability_meta.json"

COLLECTION = "modis-14A1-061"
VN_TILES = ("h27v06", "h27v07", "h28v06", "h28v07", "h28v08")
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
DATE_START, DATE_END = "2022-06-25", "2026-11-20"
YEARS = (2022, 2023, 2024, 2025, 2026)
KEYS = ("npx", "obs", "cloud", "unk", "fire", "fire_nh")

app = modal.App("wildfire-v6-mod14a1-observability")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install(
    "rasterio", "pyproj", "requests", "numpy", "pandas", "pyarrow"
)


@app.function(image=_IMG, cpu=4.0, memory=8192, timeout=3600, retries=1)
def fetch_year(grids: list[dict], year: int) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    from urllib.parse import urlparse

    import rasterio
    import requests
    from pyproj import Transformer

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

    def _token(href: str, force: bool = False) -> str:
        p = urlparse(href)
        ck = f"{p.netloc}/{p.path.strip('/').split('/')[0]}"
        if not force:
            with tok_lock:
                e = tok_cache.get(ck)
                if e is not None and time.time() - e[1] < 1500.0:
                    return e[0]
        for att in range(6):
            try:
                r = sess.get(SIGN_URL, params={"href": href}, timeout=30)
                if r.status_code == 200 and "?" in r.json()["href"]:
                    tk = r.json()["href"].split("?", 1)[1]
                    with tok_lock:
                        tok_cache[ck] = (tk, time.time())
                    return tk
            except Exception:
                pass
            time.sleep(2.0 * (att + 1))
        raise RuntimeError(f"PC sign failed: {href}")

    def _signed(href: str, force: bool = False) -> str:
        return f"{href}{'&' if '?' in href else '?'}{_token(href, force)}"

    def _search() -> list[dict]:
        lo = max(f"{year}-01-01", DATE_START)
        hi = min(f"{year}-12-31", DATE_END)
        payload: dict[str, Any] = {"collections": [COLLECTION], "bbox": [102.0, 8.3, 109.8, 23.6],
                                   "datetime": f"{lo}/{hi}", "limit": 250}
        items: list[dict] = []
        url, method = STAC_URL, "POST"
        for _ in range(40):
            for att in range(5):
                try:
                    r = sess.post(url, json=payload, timeout=60) if method == "POST" else sess.get(url, timeout=60)
                    r.raise_for_status()
                    js = r.json()
                    break
                except Exception:
                    if att == 4:
                        raise
                    time.sleep(3.0 * (att + 1))
            for f in js.get("features", []):
                parts = f["id"].split(".")
                if len(parts) >= 3 and parts[2] in VN_TILES and "FireMask" in f["assets"]:
                    items.append(f)
            nxt = next((lk for lk in js.get("links", []) if lk.get("rel") == "next"), None)
            if not nxt:
                break
            url, method = nxt["href"], nxt.get("method", "GET").upper()
            if method == "POST" and "body" in nxt:
                payload = nxt["body"]
        # de-duplicate (reprocessed granules share the same A<yyyyddd>.<tile>)
        uniq: dict[str, dict] = {}
        for f in items:
            k = ".".join(f["id"].split(".")[:3])
            if k not in uniq or f["id"] > uniq[k]["id"]:
                uniq[k] = f
        return list(uniq.values())

    env_opts = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                    GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
    lut_lock = threading.Lock()
    luts: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _lut(tile: str, href: str) -> tuple[np.ndarray, np.ndarray]:
        with lut_lock:
            if tile in luts:
                return luts[tile]
        with rasterio.Env(**env_opts), rasterio.open(_signed(href)) as ds:
            h, w, tr, crs = ds.height, ds.width, ds.transform, ds.crs
        xs = tr.c + (np.arange(w) + 0.5) * tr.a
        ys = tr.f + (np.arange(h) + 0.5) * tr.e
        xx, yy = np.meshgrid(xs, ys)
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
        bb = np.flatnonzero((lat >= 8.3) & (lat <= 23.75) & (lon >= 102.0) & (lon <= 109.9))
        pk = np.round(lat[bb] * 4.0).astype(np.int64) * 10000 + np.round(lon[bb] * 4.0).astype(np.int64)
        pos = np.clip(np.searchsorted(g_keys_sorted, pk), 0, n_g - 1)
        hit = g_keys_sorted[pos] == pk
        res = (bb[hit].astype(np.int32), key_order[pos[hit]].astype(np.int64))
        with lut_lock:
            luts[tile] = res
        return res

    def _proc(item: dict) -> list[tuple[str, str, np.ndarray]]:
        fid = item["id"]
        sensor = "aqua" if fid.startswith("MYD") else "terra"
        tile = fid.split(".")[2]
        href = item["assets"]["FireMask"]["href"]
        start = pd.to_datetime(item["properties"].get("start_datetime") or item["properties"]["datetime"]).date()
        end_s = item["properties"].get("end_datetime")
        end = pd.to_datetime(end_s).date() if end_s else start + dt.timedelta(days=7)
        ix, cid = _lut(tile, href)
        if ix.size == 0:
            return []
        for att in range(4):
            try:
                with rasterio.Env(**env_opts), rasterio.open(_signed(href, force=att > 0)) as ds:
                    arr = ds.read()  # (bands, H, W) uint8, band b == day start + b
                break
            except Exception:
                if att == 3:
                    raise
                time.sleep(2.0 * (att + 1))
        flat = arr.reshape(arr.shape[0], -1)[:, ix]
        out = []
        for b in range(flat.shape[0]):
            day = start + dt.timedelta(days=b)
            if day > end:
                break
            v = flat[b]
            counts = np.stack([
                np.bincount(cid, minlength=n_g),
                np.bincount(cid, weights=np.isin(v, (3, 5, 7, 8, 9)), minlength=n_g),
                np.bincount(cid, weights=(v == 4), minlength=n_g),
                np.bincount(cid, weights=np.isin(v, (0, 1, 2, 6)), minlength=n_g),
                np.bincount(cid, weights=(v >= 7), minlength=n_g),
                np.bincount(cid, weights=(v >= 8), minlength=n_g),
            ], axis=1).astype(np.int32)
            out.append((day.strftime("%Y-%m-%d"), sensor, counts))
        return out

    items = _search()
    print(f"[MOD14A1 {year}] STAC items: {len(items)} (terra={sum(i['id'].startswith('MOD') for i in items)}, "
          f"aqua={sum(i['id'].startswith('MYD') for i in items)})", flush=True)
    for it in items:  # warm LUTs once per tile
        tl = it["id"].split(".")[2]
        if tl not in luts:
            _lut(tl, it["assets"]["FireMask"]["href"])

    acc: dict[tuple[str, str], np.ndarray] = {}
    ok = err = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_proc, it): it["id"] for it in items}
        for fut in as_completed(futs):
            try:
                for day, sensor, c in fut.result():
                    k = (day, sensor)
                    acc[k] = acc[k] + c if k in acc else c
                ok += 1
            except Exception as e:  # noqa: BLE001
                err += 1
                if err <= 8:
                    print(f"  [MOD14A1 {year}] ERR {futs[fut]}: {e}", flush=True)

    rows = []
    for (day, sensor), c in acc.items():
        if not (DATE_START <= day <= DATE_END):
            continue
        d = {"obs_date": day, "sensor": sensor, "grid_idx": np.arange(n_g, dtype=np.int16)}
        for j, k in enumerate(KEYS):
            d[k] = c[:, j]
        rows.append(pd.DataFrame(d))
    df_y = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    buf = io.BytesIO()
    df_y.to_parquet(buf, index=False, compression="zstd")
    meta = {"year": year, "items": len(items), "ok": ok, "err": err, "sensor_days": len(acc),
            "rows": int(len(df_y)), "elapsed_s": round(time.time() - t0, 1)}
    print(f"[MOD14A1 {year}] DONE {meta}", flush=True)
    return {"parquet_bytes": buf.getvalue(), "meta": meta}


def main() -> None:
    t0 = time.time()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    gid = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"])["grid_id"].astype(str).sort_values().tolist()
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in gid]
    n_g = len(grids)
    print(f"[MOD14A1] Spawning {len(YEARS)} Modal CPU containers for {n_g} grids ...", flush=True)
    with app.run():
        res = [f.get() for f in [fetch_year.spawn(grids, y) for y in YEARS]]

    raw = pd.concat([pd.read_parquet(io.BytesIO(r["parquet_bytes"])) for r in res if r["meta"]["rows"]], ignore_index=True)
    raw = raw.groupby(["obs_date", "sensor", "grid_idx"], as_index=False)[list(KEYS)].sum()

    dates = pd.date_range(DATE_START, DATE_END, freq="D").strftime("%Y-%m-%d")
    lattice = pd.DataFrame({"obs_date": np.repeat(dates, n_g), "grid_idx": np.tile(np.arange(n_g, dtype=np.int16), len(dates))})
    out = lattice
    for s in ("terra", "aqua"):
        sub = raw[raw["sensor"] == s].drop(columns="sensor").rename(columns={k: f"{s}_{k}" for k in KEYS})
        out = out.merge(sub, on=["obs_date", "grid_idx"], how="left")
    for c in [f"{s}_{k}" for s in ("terra", "aqua") for k in KEYS]:
        out[c] = out[c].fillna(0).astype(np.int32)
    out.insert(1, "grid_id", np.asarray(gid)[out["grid_idx"].to_numpy()])
    out = out.drop(columns="grid_idx").sort_values(["obs_date", "grid_id"]).reset_index(drop=True)
    out.to_parquet(OUT_PQ, index=False, compression="zstd")

    out["year"] = out["obs_date"].str[:4]
    cov = {s: {str(y): round(float((g[f"{s}_npx"] > 0).mean()) * 100.0, 2) for y, g in out.groupby("year")} for s in ("terra", "aqua")}
    clear = {s: {str(y): round(float((g[f"{s}_obs"].sum() / max(g[f"{s}_npx"].sum(), 1))) * 100.0, 2) for y, g in out.groupby("year")} for s in ("terra", "aqua")}
    meta = {
        "source": f"Planetary Computer STAC {COLLECTION} (MOD14A1 Terra + MYD14A1 Aqua C6.1, 1 km daily FireMask)",
        "usage": "LABEL-SIDE ONLY (target-day observability). Never a model input feature.",
        "classes": {"obs": [3, 5, 7, 8, 9], "cloud": [4], "unk": [0, 1, 2, 6], "fire": [7, 8, 9], "fire_nh": [8, 9]},
        "date_range": [DATE_START, DATE_END], "rows": int(len(out)), "grids": n_g,
        "cell_day_coverage_pct": cov, "clear_pixel_pct": clear,
        "years": [r["meta"] for r in res], "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MOD14A1] SAVED {len(out):,} rows -> {OUT_PQ}\n  coverage={cov}\n  clear%={clear}", flush=True)


if __name__ == "__main__":
    main()
