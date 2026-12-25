"""Grid 0.1° — fetch MODIS observability (cloud / clear) and MCD64A1 burned area on the 0.1° grid, 2012-2026 (Modal CPU).

Same sources and pixel classes as the 0.25° fetchers of stage 04 (02e_fetch_mod14a1_observability_modal.py,
02e_fetch_mcd64a1_burned_area_modal.py), re-aggregated to the 2,793 cells of the 0.1° grid (pixel -> nearest 0.1° centre)
and extended to the whole cube period. One Modal CPU container per (product, year), I/O bound.

  MOD14A1 (Terra 10:30) / MYD14A1 (Aqua 13:30, same overpass time as VIIRS) daily 1 km FireMask:
      npx = pixels, obs = clear observation (classes 3,5,7,8,9), cloud = class 4
  MCD64A1 monthly 500 m burn date (QA land + valid mapping): burned pixels per cell and burn day; land pixels per cell
Outputs (local, aligned to the cube dates of data/v5/cube/feat_lu/dates.npy):
  data/v5/cube/obs_burn/{terra,aqua}_{npx,obs,cloud}.npy   int16 (T, C)   (0 pixels = no data that day)
  data/v5/cube/obs_burn/mcd64_burn_px.npy                  int16 (T, C)   burned 500 m pixels with that burn date
  data/v5/cube/obs_burn/mcd64_burn_px_unc3.npy             int16 (T, C)   same, burn-date uncertainty <= 3 days
  data/v5/cube/obs_burn/mcd64_land_px.npy                  int32 (C,)     land pixels per cell (max over months)
  data/v5/cube/obs_burn/meta.json
Run:  env/Scripts/python.exe -m modal run ml_pipeline/06_grid010/35_g010_fetch_obs_burn_modal.py [--years 2012-2026]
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

ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path(__file__).resolve().parent
OUT = ROOT / "data" / "v5" / "cube" / "obs_burn"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
VN_TILES = ("h27v06", "h27v07", "h28v06", "h28v07", "h28v08")
BBOX = [102.0, 8.3, 109.8, 23.6]

app = modal.App("wildfire-g010-obs-burn")
IMG = modal.Image.debian_slim(python_version="3.11").pip_install("rasterio", "pyproj", "requests", "numpy", "pandas", "pyarrow")


def _client():
    import threading
    from urllib.parse import urlparse

    import requests

    sess = requests.Session()
    lock = threading.Lock()
    cache: dict[str, tuple[str, float]] = {}

    def signed(href: str, force: bool = False) -> str:
        p = urlparse(href)
        ck = f"{p.netloc}/{p.path.strip('/').split('/')[0]}"
        if not force:
            with lock:
                e = cache.get(ck)
                if e is not None and time.time() - e[1] < 1500.0:
                    return f"{href}{'&' if '?' in href else '?'}{e[0]}"
        for att in range(6):
            try:
                r = sess.get(SIGN_URL, params={"href": href}, timeout=30)
                if r.status_code == 200 and "?" in r.json()["href"]:
                    tk = r.json()["href"].split("?", 1)[1]
                    with lock:
                        cache[ck] = (tk, time.time())
                    return f"{href}{'&' if '?' in href else '?'}{tk}"
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2.0 * (att + 1))
        raise RuntimeError(f"PC sign failed: {href}")

    def search(collection: str, lo: str, hi: str, need: str) -> list[dict]:
        payload: dict[str, Any] = {"collections": [collection], "bbox": BBOX, "datetime": f"{lo}/{hi}", "limit": 250}
        items, url, method = [], STAC_URL, "POST"
        for _ in range(60):
            for att in range(5):
                try:
                    r = sess.post(url, json=payload, timeout=60) if method == "POST" else sess.get(url, timeout=60)
                    r.raise_for_status()
                    js = r.json()
                    break
                except Exception:  # noqa: BLE001
                    if att == 4:
                        raise
                    time.sleep(3.0 * (att + 1))
            for f in js.get("features", []):
                parts = f["id"].split(".")
                if len(parts) >= 3 and parts[2] in VN_TILES and need in f["assets"]:
                    items.append(f)
            nxt = next((lk for lk in js.get("links", []) if lk.get("rel") == "next"), None)
            if not nxt:
                break
            url, method = nxt["href"], nxt.get("method", "GET").upper()
            if method == "POST" and "body" in nxt:
                payload = nxt["body"]
        uniq: dict[str, dict] = {}
        for f in items:  # reprocessed granules share A<yyyyddd>.<tile>
            k = ".".join(f["id"].split(".")[:3])
            if k not in uniq or f["id"] > uniq[k]["id"]:
                uniq[k] = f
        return list(uniq.values())

    return signed, search


def _lut_factory(signed, keys_sorted: np.ndarray, order: np.ndarray):
    import threading

    import rasterio
    from pyproj import Transformer

    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
    lock = threading.Lock()
    luts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    n = len(keys_sorted)

    def lut(tile: str, href: str):
        with lock:
            if tile in luts:
                return luts[tile]
        with rasterio.Env(**env), rasterio.open(signed(href)) as ds:
            h, w, tr, crs = ds.height, ds.width, ds.transform, ds.crs
        xs = tr.c + (np.arange(w) + 0.5) * tr.a
        ys = tr.f + (np.arange(h) + 0.5) * tr.e
        xx, yy = np.meshgrid(xs, ys)
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
        bb = np.flatnonzero((lat >= 8.3) & (lat <= 23.75) & (lon >= 102.0) & (lon <= 109.9))
        pk = np.round(lat[bb] * 10.0).astype(np.int64) * 10000 + np.round(lon[bb] * 10.0).astype(np.int64)
        pos = np.clip(np.searchsorted(keys_sorted, pk), 0, n - 1)
        hit = keys_sorted[pos] == pk
        res = (bb[hit].astype(np.int32), order[pos[hit]].astype(np.int64))
        with lock:
            luts[tile] = res
        return res

    def read(href: str, ix: np.ndarray, all_bands: bool):
        for att in range(4):
            try:
                with rasterio.Env(**env), rasterio.open(signed(href, force=att > 0)) as ds:
                    a = ds.read() if all_bands else ds.read(1)[None]
                return a.reshape(a.shape[0], -1)[:, ix]
            except Exception:  # noqa: BLE001
                if att == 3:
                    raise
                time.sleep(2.0 * (att + 1))

    return lut, read


@app.function(image=IMG, cpu=4.0, memory=8192, timeout=3600, retries=1)
def fetch(product: str, year: int, cells: list[list[float]]) -> bytes:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import pandas as pd

    t0 = time.time()
    lat = np.array([c[0] for c in cells])
    lon = np.array([c[1] for c in cells])
    keys = np.round(lat * 10).astype(np.int64) * 10000 + np.round(lon * 10).astype(np.int64)
    order = np.argsort(keys)
    n = len(cells)
    signed, search = _client()
    lut, read = _lut_factory(signed, keys[order], order)
    lo, hi = f"{year}-01-01", f"{year}-12-31"
    errs = []
    if product == "obs":
        items = search("modis-14A1-061", lo, hi, "FireMask")
        acc: dict[tuple[str, str], np.ndarray] = {}

        def proc(it):
            sensor = "aqua" if it["id"].startswith("MYD") else "terra"
            href = it["assets"]["FireMask"]["href"]
            ix, cid = lut(it["id"].split(".")[2], href)
            if ix.size == 0:
                return []
            start = pd.to_datetime(it["properties"].get("start_datetime") or it["properties"]["datetime"]).date()
            e = it["properties"].get("end_datetime")
            end = pd.to_datetime(e).date() if e else start + dt.timedelta(days=7)
            flat = read(href, ix, True)
            out = []
            for b in range(flat.shape[0]):
                day = start + dt.timedelta(days=b)
                if day > end:
                    break
                v = flat[b]
                c = np.stack([np.bincount(cid, minlength=n), np.bincount(cid, weights=np.isin(v, (3, 5, 7, 8, 9)), minlength=n),
                              np.bincount(cid, weights=(v == 4), minlength=n)], 1).astype(np.int32)
                out.append((day.isoformat(), sensor, c))
            return out

        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(proc, it): it["id"] for it in items}
            for f in as_completed(futs):
                try:
                    for day, s, c in f.result():
                        acc[(day, s)] = acc[(day, s)] + c if (day, s) in acc else c
                except Exception as e:  # noqa: BLE001
                    errs.append(f"{futs[f]}: {e}")
        rows = [(d, s, c) for (d, s), c in acc.items() if d[:4] == str(year)]
        payload = {"product": product, "year": year, "items": len(items), "days": sorted({d for d, _, _ in rows}),
                   "data": {f"{d}|{s}": c.astype(np.int16) for d, s, c in rows}}
    else:
        items = search("modis-64A1-061", lo, hi, "Burn_Date")
        burn: dict[str, np.ndarray] = {}
        burn3: dict[str, np.ndarray] = {}
        land = np.zeros(n, np.int64)

        def proc(it):
            a = it["assets"]
            ix, cid = lut(it["id"].split(".")[2], a["Burn_Date"]["href"])
            if ix.size == 0:
                return None
            bd = read(a["Burn_Date"]["href"], ix, False)[0].astype(np.int16)
            bu = read(a["Burn_Date_Uncertainty"]["href"], ix, False)[0].astype(np.int16)
            qa = read(a["QA"]["href"], ix, False)[0].astype(np.uint8)
            is_land = (qa & 1) == 1
            lc = np.bincount(cid[is_land], minlength=n)
            ok = (bd > 0) & (bd <= 366) & ((qa & 3) == 3)
            yr = int(it["properties"]["start_datetime"][:4])
            out = []
            for doy in np.unique(bd[ok]):
                m = ok & (bd == doy)
                day = (dt.date(yr, 1, 1) + dt.timedelta(days=int(doy) - 1)).isoformat()
                out.append((day, np.bincount(cid[m], minlength=n), np.bincount(cid[m & (bu <= 3)], minlength=n)))
            return lc, out

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(proc, it): it["id"] for it in items}
            for f in as_completed(futs):
                try:
                    r = f.result()
                    if r is None:
                        continue
                    lc, out = r
                    land = np.maximum(land, lc)
                    for day, c, c3 in out:
                        burn[day] = burn.get(day, 0) + c
                        burn3[day] = burn3.get(day, 0) + c3
                except Exception as e:  # noqa: BLE001
                    errs.append(f"{futs[f]}: {e}")
        payload = {"product": product, "year": year, "items": len(items), "land": land.astype(np.int32),
                   "burn": {d: v.astype(np.int16) for d, v in burn.items()}, "burn3": {d: v.astype(np.int16) for d, v in burn3.items()}}
    payload["errors"] = errs[:10]
    payload["n_errors"] = len(errs)
    payload["elapsed_s"] = round(time.time() - t0, 1)
    print(f"[{product} {year}] items {payload['items']} errors {len(errs)} {payload['elapsed_s']}s", flush=True)
    import pickle

    return pickle.dumps(payload)


@app.local_entrypoint()
def main(years: str = "2012-2026") -> None:
    import pickle

    import pandas as pd

    a, b = (int(x) for x in years.split("-"))
    dates = pd.DatetimeIndex(np.load(ROOT / "data" / "v5" / "cube" / "feat_lu" / "dates.npy"))
    import sys

    sys.path.insert(0, str(ROOT))
    from vnfire.grid import load_grid

    g = load_grid()
    cells = g[["lat_center", "lon_center"]].to_numpy().tolist()
    T, C = len(dates), len(cells)
    di = {d.date().isoformat(): i for i, d in enumerate(dates)}
    OUT.mkdir(parents=True, exist_ok=True)
    arr = {f"{s}_{k}": np.zeros((T, C), np.int16) for s in ("terra", "aqua") for k in ("npx", "obs", "cloud")}
    arr["mcd64_burn_px"] = np.zeros((T, C), np.int16)
    arr["mcd64_burn_px_unc3"] = np.zeros((T, C), np.int16)
    land = np.zeros(C, np.int32)
    jobs = [(p, y) for y in range(a, b + 1) for p in ("obs", "burn")]
    meta = {"jobs": []}
    t = time.time()
    for r in fetch.starmap([(p, y, cells) for p, y in jobs]):
        r = pickle.loads(r)
        meta["jobs"].append({k: r[k] for k in ("product", "year", "items", "n_errors", "errors", "elapsed_s")})
        if r["product"] == "obs":
            for key, c in r["data"].items():
                d, s = key.split("|")
                if d in di:
                    for j, k in enumerate(("npx", "obs", "cloud")):
                        arr[f"{s}_{k}"][di[d]] = c[:, j]
        else:
            land = np.maximum(land, r["land"])
            for d, v in r["burn"].items():
                if d in di:
                    arr["mcd64_burn_px"][di[d]] += v
            for d, v in r["burn3"].items():
                if d in di:
                    arr["mcd64_burn_px_unc3"][di[d]] += v
        print(f"[local] {r['product']} {r['year']}: items {r['items']}, errors {r['n_errors']} ({time.time() - t:.0f}s)", flush=True)
    for k, v in arr.items():
        np.save(OUT / f"{k}.npy", v)
    np.save(OUT / "mcd64_land_px.npy", land)
    yr = np.asarray(dates.year)
    meta["coverage_by_year"] = {s: {int(y): round(float((arr[f"{s}_npx"][yr == y] > 0).mean()), 3) for y in range(a, b + 1)} for s in ("terra", "aqua")}
    meta["clear_share_by_year"] = {s: {int(y): round(float(arr[f"{s}_obs"][yr == y].sum() / max(arr[f"{s}_npx"][yr == y].sum(), 1)), 3)
                                       for y in range(a, b + 1)} for s in ("terra", "aqua")}
    meta["burned_px_by_year"] = {int(y): int(arr["mcd64_burn_px"][yr == y].sum()) for y in range(a, b + 1)}
    meta["source"] = "Planetary Computer modis-14A1-061 / modis-64A1-061 (C6.1); pixel -> nearest 0.1° cell centre"
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("coverage_by_year", "clear_share_by_year", "burned_px_by_year")}, indent=1), flush=True)
