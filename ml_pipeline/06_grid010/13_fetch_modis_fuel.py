"""Grid 0.1° v4 — vegetation / fuel state from MODIS C6.1 composites (Planetary Computer, anonymous) → per 0.1° cell.
Local CPU / I/O, no account.

Products (5 Vietnam tiles h27v06 h27v07 h28v06 h28v07 h28v08, 2011–2026):
  * MOD13A1 + MYD13A1 (16-day, Terra/Aqua offset by 8 days → 8-day cadence)  NDVI, EVI
    + NIR (b2) and MIR (b7, 2.1 µm) reflectance of the same cloud-screened composite → NDMI7 = (NIR-MIR)/(NIR+MIR),
    a live-fuel / canopy moisture proxy. (MOD09A1 8-day reflectance was dropped: residual cloud, QA bit-fields
    cannot be read from averaged overviews.)
  * MYD11A2 (Aqua 8-day LST, 13:30 overpass)  LST_Day_1km (°C)
COGs are read at a reduced overview (500 m products /4 → 2 km, 1 km LST /2 → 2 km): enough for an 11 km cell and
~16× less download. Pixels with nodata / out-of-range values are dropped; cell value = mean of valid pixels, with n.

Output (one parquet per product-year, resumable):
  data/v4/interim/modis/<product>_<year>.parquet  [start, end, cell_idx, <vars>, n]
  start/end = composite period. Features must use only composites with end + LAG_DAYS ≤ t0 (publication latency).
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/13_fetch_modis_fuel.py [--threads 8]
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.grid import load_grid  # noqa: E402

OUT = ROOT / "data" / "v4" / "interim" / "modis"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/{}"  # {account}/{container} of the blob href
TILES = ("h27v06", "h27v07", "h28v06", "h28v07", "h28v08")
YEARS = range(2011, 2027)
LAG_DAYS = 10  # documented for the feature builder
# product -> (collection, id prefix, {out var: (asset, scale, offset, vmin, vmax)}, overview factor)
PRODUCTS = {
    "vi": ("modis-13A1-061", ("MOD13A1", "MYD13A1"), {"ndvi": ("500m_16_days_NDVI", 1e-4, 0, -2000, 10000),
                                                      "evi": ("500m_16_days_EVI", 1e-4, 0, -2000, 10000),
                                                      "nir": ("500m_16_days_NIR_reflectance", 1e-4, 0, 0, 10000),
                                                      "mir": ("500m_16_days_MIR_reflectance", 1e-4, 0, 0, 10000)}, 4),
    "lst": ("modis-11A2-061", ("MYD11A2",), {"lst_day": ("LST_Day_1km", 0.02, -273.15, 7500, 65535)}, 2),
}
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="4",
           GDAL_HTTP_RETRY_DELAY="2")


class Tokens:
    def __init__(self) -> None:
        self.lock, self.cache = threading.Lock(), {}

    def get(self, href: str, force: bool = False) -> str:
        host, path = href.split("://", 1)[1].split("/", 1)
        col = f"{host.split('.')[0]}/{path.split('/')[0]}"  # storage account / container
        with self.lock:
            tok, t = self.cache.get(col, ("", 0.0))
            if force or not tok or time.time() - t > 1800:
                for att in range(6):
                    try:
                        tok = requests.get(TOKEN.format(col), timeout=60).json()["token"]
                        break
                    except Exception:  # noqa: BLE001
                        time.sleep(5 * (att + 1))
                self.cache[col] = (tok, time.time())
            return tok


def search(col: str, prefixes: tuple[str, ...], year: int) -> list[dict]:
    payload = {"collections": [col], "bbox": [102.0, 8.3, 109.8, 23.6], "datetime": f"{year}-01-01/{year}-12-31", "limit": 250}
    items, url, method = [], STAC, "POST"
    sess = requests.Session()
    for _ in range(100):
        for att in range(6):
            try:
                r = sess.post(url, json=payload, timeout=90) if method == "POST" else sess.get(url, timeout=90)
                r.raise_for_status()
                js = r.json()
                break
            except Exception:  # noqa: BLE001
                if att == 5:
                    raise
                time.sleep(5 * (att + 1))
        for f in js.get("features", []):
            p = f["id"].split(".")
            if p[0] in prefixes and len(p) >= 3 and p[2] in TILES:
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
    return sorted(uniq.values(), key=lambda f: f["id"])


class CellLUT:
    """Per (tile, overview shape): flat pixel index → 0.1° cell index (pixel centres inside a cell)."""

    def __init__(self) -> None:
        g = load_grid()
        key = np.rint(g["lat_center"].to_numpy() * 10).astype(np.int64) * 10000 + np.rint(g["lon_center"].to_numpy() * 10).astype(np.int64)
        self.order = np.argsort(key)
        self.keys = key[self.order]
        self.n = len(g)
        self.lock, self.cache = threading.Lock(), {}

    def get(self, tile: str, ds, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        from pyproj import Transformer

        k = (tile, shape)
        with self.lock:
            if k in self.cache:
                return self.cache[k]
        tr = ds.transform * ds.transform.scale(ds.width / shape[1], ds.height / shape[0])
        xs = tr.c + (np.arange(shape[1]) + 0.5) * tr.a
        ys = tr.f + (np.arange(shape[0]) + 0.5) * tr.e
        xx, yy = np.meshgrid(xs, ys)
        lon, lat = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
        pk = np.rint(lat * 10).astype(np.int64) * 10000 + np.rint(lon * 10).astype(np.int64)
        pos = np.clip(np.searchsorted(self.keys, pk), 0, self.n - 1)
        hit = self.keys[pos] == pk
        res = (np.flatnonzero(hit).astype(np.int64), self.order[pos[hit]].astype(np.int64))
        with self.lock:
            self.cache[k] = res
        return res


def process(item: dict, prod: str, toks: Tokens, lut: CellLUT) -> pd.DataFrame | None:
    import rasterio

    col, _, spec, fac = PRODUCTS[prod]
    tile = item["id"].split(".")[2]
    vals, n_ok = {}, None
    for var, (asset, scale, off, vmin, vmax) in spec.items():
        href = item["assets"][asset]["href"]
        for att in range(5):
            try:
                with rasterio.Env(**ENV), rasterio.open(f"{href}?{toks.get(href, force=att > 0)}") as ds:
                    shape = (ds.height // fac, ds.width // fac)
                    a = ds.read(1, out_shape=shape).astype(np.float64)
                    pix, cell = lut.get(tile, ds, shape)
                break
            except Exception:  # noqa: BLE001
                if att == 4:
                    print(f"    FAIL {item['id']} {asset}", flush=True)
                    return None
                time.sleep(3 * (att + 1))
        v = a.ravel()[pix]
        ok = (v >= vmin) & (v <= vmax)
        s = np.bincount(cell[ok], weights=v[ok] * scale + off, minlength=lut.n)
        c = np.bincount(cell[ok], minlength=lut.n)
        vals[var] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        n_ok = c if n_ok is None else np.minimum(n_ok, c)
    m = n_ok > 0
    if not m.any():
        return None
    pr = item["properties"]
    df = pd.DataFrame({k: v[m].astype(np.float32) for k, v in vals.items()})
    df.insert(0, "cell_idx", np.flatnonzero(m).astype(np.int16))
    df.insert(0, "end", pd.Timestamp(pr.get("end_datetime") or pr["datetime"]).tz_localize(None).normalize())
    df.insert(0, "start", pd.Timestamp(pr.get("start_datetime") or pr["datetime"]).tz_localize(None).normalize())
    df["sat"] = item["id"][:3]
    df["n"] = n_ok[m].astype(np.int16)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--products", default="vi,lst")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    toks, lut = Tokens(), CellLUT()
    t0 = time.time()
    for prod in a.products.split(","):
        col, prefixes, _, _ = PRODUCTS[prod]
        for year in YEARS:
            out = OUT / f"{prod}_{year}.parquet"
            if out.is_file():
                print(f"[modis] SKIP {out.name}", flush=True)
                continue
            items = search(col, prefixes, year)
            frames = []
            with ThreadPoolExecutor(a.threads) as ex:
                futs = [ex.submit(process, it, prod, toks, lut) for it in items]
                for f in as_completed(futs):
                    r = f.result()
                    if r is not None:
                        frames.append(r)
            df = pd.concat(frames, ignore_index=True)
            # cells on tile borders: merge the tiles of the same composite (weighted by n)
            vars_ = list(PRODUCTS[prod][2])
            for v in vars_:
                df[v] = df[v] * df["n"]
            df = df.groupby(["start", "end", "sat", "cell_idx"], as_index=False)[vars_ + ["n"]].sum()
            for v in vars_:
                df[v] = (df[v] / df["n"]).astype(np.float32)
            df.to_parquet(out, index=False)
            print(f"[modis] {out.name}: {len(items)} granules → {len(df)} rows, {df['cell_idx'].nunique()} cells · "
                  f"{time.time() - t0:.0f}s", flush=True)
    print("[modis] DONE", flush=True)


if __name__ == "__main__":
    main()
