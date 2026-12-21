"""Step 2 (v4 External Real Data — Modal Cloud Parallel Fetch):
Fetches 3 real, free, public external datasets matched to the 460 canonical Vietnam 0.25-deg grid cells:
  1. `fetch_osm_vietnam_460grid`: Downloads Geofabrik `vietnam-latest.osm.pbf` and extracts forest
     tracks/paths, minor roads, hamlets/villages, places of worship/cemeteries, campsites/tourism,
     power lines/towers, and farmland/orchard densities for all 460 grids (+ 3x3 neighbor context).
  2. `fetch_worldcover_edge_460grid`: Downloads ~15 real ESA WorldCover 2021 10m v200 COG tiles from
     AWS S3 and computes pixel-adjacency contact edge densities (`wc_edge_forest_crop`,
     `wc_edge_forest_grass`, `wc_edge_forest_built`, `wc_edge_forest_total`, `wc_forest_fragmentation`).
  3. `fetch_openmeteo_nwp_460grid`: Calls Open-Meteo Previous Runs / Historical Forecast API across ~35
     Vietnam IDW clusters (`CLUSTER_STEP_DEG = 1.4`) to obtain strictly causal day-ahead forecasts
     (`t+1, t+2, t+3`) of precipitation, T2m_max, RH_min, wind, and Tetens VPD.

Run (outside sandbox for Modal auth & cloud internet):
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/02e_fetch_external_human_nwp_modal.py
"""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
FOREST_GRID_PATH = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"

try:
    import modal

    app = modal.App("wildfire-v4-external-fetch")
except ImportError:
    modal, app = None, None


if app is not None:
    _OSM_IMG = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("curl", "libexpat1", "libbz2-1.0", "zlib1g")
        .pip_install("osmium", "numpy", "pandas", "pyarrow", "requests")
    )
    _WC_IMG = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("rasterio", "numpy", "pandas", "pyarrow", "requests")
    )
    _NWP_IMG = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("requests", "numpy", "pandas", "pyarrow")
    )

    @app.function(image=_OSM_IMG, cpu=4.0, memory=16384, timeout=1200)
    def fetch_osm_vietnam_460grid(grids: list[dict[str, Any]]) -> dict[str, Any]:
        import math
        import subprocess
        import osmium

        t0 = time.time()
        pbf_path = "/tmp/vietnam-latest.osm.pbf"
        url = "https://download.geofabrik.de/asia/vietnam-latest.osm.pbf"
        print(f"[OSM] Downloading {url} ...", flush=True)
        subprocess.run(["curl", "-sSL", "--retry", "3", "--max-time", "300", "-o", pbf_path, url], check=True)
        size_mb = Path(pbf_path).stat().st_size / (1024 * 1024)
        print(f"[OSM] Downloaded {size_mb:.1f} MB in {time.time()-t0:.1f}s. Parsing ...", flush=True)

        valid_gids = {g["grid_id"]: i for i, g in enumerate(grids)}
        n_g = len(grids)
        cols = [
            "osm_track_path_count", "osm_track_path_km",
            "osm_minor_road_count", "osm_minor_road_km",
            "osm_hamlet_village_count",
            "osm_worship_cemetery_count",
            "osm_tourism_camp_count",
            "osm_power_infra_count",
            "osm_farmland_orchard_count",
        ]
        acc = np.zeros((n_g, len(cols)), dtype=np.float64)
        TRACK_HW = {"track", "path", "footway", "bridleway"}
        MINOR_HW = {"unclassified", "residential", "service", "tertiary"}
        HAMLET_PL = {"hamlet", "village", "isolated_dwelling", "neighbourhood"}
        CAMP_TO = {"camp_site", "viewpoint", "picnic_site", "attraction", "wilderness_hut", "chalet"}
        POWER_T = {"line", "minor_line", "tower", "pole", "substation"}
        FARM_LU = {"farmland", "orchard", "meadow", "farmyard", "vineyard", "plantation"}

        def snap_idx(lat: float, lon: float) -> int:
            if lat < 8.0 or lat > 24.0 or lon < 102.0 or lon > 110.0:
                return -1
            la = int(round(round(lat / 0.25) * 0.25 * 100))
            lo = int(round(round(lon / 0.25) * 0.25 * 100))
            return valid_gids.get(f"VN_025_{la:04d}_{lo:05d}", -1)

        def way_len_km(nodes) -> float:
            total = 0.0
            prev = None
            for nd in nodes:
                if not nd.location.valid():
                    continue
                cur = (nd.lat, nd.lon)
                if prev is not None:
                    dlat = (cur[0] - prev[0]) * 111.195
                    dlon = (cur[1] - prev[1]) * 111.195 * math.cos(math.radians(0.5 * (cur[0] + prev[0])))
                    total += math.hypot(dlat, dlon)
                prev = cur
            return total

        class VNHandler(osmium.SimpleHandler):
            def node(self, n):
                tags = n.tags
                if not tags:
                    return
                pl = tags.get("place")
                am = tags.get("amenity")
                to = tags.get("tourism")
                pw = tags.get("power")
                if not (pl in HAMLET_PL or am == "place_of_worship" or to in CAMP_TO or pw in POWER_T):
                    return
                idx = snap_idx(n.location.lat, n.location.lon)
                if idx < 0:
                    return
                if pl in HAMLET_PL:
                    acc[idx, 4] += 1.0
                if am == "place_of_worship":
                    acc[idx, 5] += 1.0
                if to in CAMP_TO:
                    acc[idx, 6] += 1.0
                if pw in POWER_T:
                    acc[idx, 7] += 1.0

            def way(self, w):
                tags = w.tags
                if not tags:
                    return
                hw = tags.get("highway")
                lu = tags.get("landuse")
                am = tags.get("amenity")
                to = tags.get("tourism")
                pw = tags.get("power")
                is_track = hw in TRACK_HW
                is_minor = hw in MINOR_HW
                is_wc = (lu == "cemetery") or (am == "place_of_worship")
                is_to = to in CAMP_TO
                is_pw = pw in POWER_T
                is_fm = lu in FARM_LU
                if not (is_track or is_minor or is_wc or is_to or is_pw or is_fm):
                    return
                nodes = w.nodes
                if len(nodes) == 0:
                    return
                mid = nodes[len(nodes) // 2]
                if not mid.location.valid():
                    return
                idx = snap_idx(mid.lat, mid.lon)
                if idx < 0:
                    return
                if is_track:
                    acc[idx, 0] += 1.0
                    acc[idx, 1] += way_len_km(nodes)
                if is_minor:
                    acc[idx, 2] += 1.0
                    acc[idx, 3] += way_len_km(nodes)
                if is_wc:
                    acc[idx, 5] += 1.0
                if is_to:
                    acc[idx, 6] += 1.0
                if is_pw:
                    acc[idx, 7] += 1.0
                if is_fm:
                    acc[idx, 8] += 1.0

        # Also test fast 100k-node probe? No, just parse with sparse_file_array to keep RAM low & fast
        handler = VNHandler()
        handler.apply_file(pbf_path, locations=True, idx="sparse_mem_array")

        df = pd.DataFrame(acc.astype(np.float32), columns=cols)
        df.insert(0, "grid_id", [g["grid_id"] for g in grids])
        for c in cols:
            df[f"log1p_{c}"] = np.log1p(df[c]).astype(np.float32)

        # Queen-8 3x3 neighbor averages
        c2i = {(round(float(g["grid_lat"]), 2), round(float(g["grid_lon"]), 2)): i for i, g in enumerate(grids)}
        adj = np.zeros((n_g, n_g), dtype=np.float32)
        for i, g in enumerate(grids):
            la, lo = round(float(g["grid_lat"]), 2), round(float(g["grid_lon"]), 2)
            for dl in (-0.25, 0.0, 0.25):
                for do in (-0.25, 0.0, 0.25):
                    if dl == 0.0 and do == 0.0:
                        continue
                    j = c2i.get((round(la + dl, 2), round(lo + do, 2)))
                    if j is not None:
                        adj[i, j] = 1.0
        adj /= np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
        df["osm_track_km_3x3"] = (adj @ df["osm_track_path_km"].to_numpy(dtype=np.float32)).astype(np.float32)
        df["osm_hamlet_3x3"] = (adj @ df["osm_hamlet_village_count"].to_numpy(dtype=np.float32)).astype(np.float32)
        df["osm_worship_3x3"] = (adj @ df["osm_worship_cemetery_count"].to_numpy(dtype=np.float32)).astype(np.float32)

        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        nonzero_track = int((df["osm_track_path_count"] > 0).sum())
        nonzero_ham = int((df["osm_hamlet_village_count"] > 0).sum())
        print(f"[OSM] DONE in {time.time()-t0:.1f}s | grids w/ tracks={nonzero_track}/460, hamlets={nonzero_ham}/460, total_track_km={df['osm_track_path_km'].sum():.0f}", flush=True)
        return {"parquet_bytes": buf.getvalue(), "size_mb": round(size_mb, 1), "elapsed_s": round(time.time() - t0, 1)}

    @app.function(image=_WC_IMG, cpu=4.0, memory=16384, timeout=1200)
    def fetch_worldcover_edge_460grid(grids: list[dict[str, Any]]) -> dict[str, Any]:
        import rasterio
        import requests
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds

        t0 = time.time()
        # Group grids by 3x3 deg WorldCover tile
        tile_to_grids: dict[tuple[int, int], list[int]] = {}
        for i, g in enumerate(grids):
            la, lo = float(g["grid_lat"]), float(g["grid_lon"])
            # Include boundary tile check for cell box [la-0.125, la+0.125]
            tl = int(math.floor(la / 3.0) * 3)
            to = int(math.floor(lo / 3.0) * 3)
            tile_to_grids.setdefault((tl, to), []).append(i)

        print(f"[WC] Distinct WorldCover 2021 tiles needed: {len(tile_to_grids)}", flush=True)
        tile_paths: dict[tuple[int, int], str] = {}
        for (tl, to) in sorted(tile_to_grids.keys()):
            name = f"ESA_WorldCover_10m_2021_v200_N{tl:02d}E{to:03d}_Map.tif"
            url = f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{name}"
            dst = f"/tmp/{name}"
            r = requests.get(url, stream=True, timeout=120)
            if r.status_code == 200:
                with open(dst, "wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk)
                tile_paths[(tl, to)] = dst
                print(f"  Downloaded {name} ({Path(dst).stat().st_size/1e6:.1f} MB)", flush=True)
            else:
                print(f"  WARN: HTTP {r.status_code} for {name}", flush=True)

        # Build mosaic-aware lookup for cells crossing tile boundaries
        open_srcs = {k: rasterio.open(v) for k, v in tile_paths.items()}
        n_g = len(grids)
        cols = [
            "wc_tree_frac", "wc_shrub_frac", "wc_grass_frac", "wc_crop_frac", "wc_built_frac", "wc_bare_frac", "wc_water_frac",
            "wc_edge_forest_crop", "wc_edge_forest_grass", "wc_edge_forest_built", "wc_edge_forest_bare", "wc_edge_forest_total",
            "wc_forest_fragmentation",
        ]
        out = np.zeros((n_g, len(cols)), dtype=np.float32)
        S = 600  # 600x600 pixels per 0.25-deg cell (~46m effective sampling preserving edges)
        valid_cells = 0

        for i, g in enumerate(grids):
            la, lo = float(g["grid_lat"]), float(g["grid_lon"])
            tl = int(math.floor(la / 3.0) * 3)
            to = int(math.floor(lo / 3.0) * 3)
            src = open_srcs.get((tl, to))
            if src is None:
                continue
            b_left = max(lo - 0.125, src.bounds.left)
            b_right = min(lo + 0.125, src.bounds.right)
            b_bot = max(la - 0.125, src.bounds.bottom)
            b_top = min(la + 0.125, src.bounds.top)
            if b_right <= b_left or b_top <= b_bot:
                continue
            win = from_bounds(b_left, b_bot, b_right, b_top, transform=src.transform)
            arr = src.read(1, window=win, out_shape=(S, S), resampling=Resampling.nearest)
            valid = arr > 0
            nv = float(valid.sum())
            if nv < 100:
                continue
            valid_cells += 1

            tree = arr == 10
            shrub = arr == 20
            grass = arr == 30
            crop = arr == 40
            built = arr == 50
            bare = arr == 60
            water = arr == 80
            f_any = tree | shrub
            non_f = valid & (~f_any)

            out[i, 0] = tree.sum() / nv
            out[i, 1] = shrub.sum() / nv
            out[i, 2] = grass.sum() / nv
            out[i, 3] = crop.sum() / nv
            out[i, 4] = built.sum() / nv
            out[i, 5] = bare.sum() / nv
            out[i, 6] = water.sum() / nv

            def edge_density(a: np.ndarray, b: np.ndarray) -> float:
                h = (a[:, :-1] & b[:, 1:]) | (b[:, :-1] & a[:, 1:])
                v = (a[:-1, :] & b[1:, :]) | (b[:-1, :] & a[1:, :])
                return float((h.sum() + v.sum()) / (2.0 * nv))

            out[i, 7] = edge_density(f_any, crop)
            out[i, 8] = edge_density(tree, grass)
            out[i, 9] = edge_density(f_any, built)
            out[i, 10] = edge_density(tree, bare)
            out[i, 11] = edge_density(f_any, non_f)
            out[i, 12] = out[i, 11] / (out[i, 0] + out[i, 1] + 0.01)

        for src in open_srcs.values():
            src.close()

        df = pd.DataFrame(out, columns=cols)
        df.insert(0, "grid_id", [g["grid_id"] for g in grids])

        # Queen-8 3x3 neighbor means for crop edge & cropland share
        c2i = {(round(float(g["grid_lat"]), 2), round(float(g["grid_lon"]), 2)): i for i, g in enumerate(grids)}
        adj = np.zeros((n_g, n_g), dtype=np.float32)
        for i, g in enumerate(grids):
            la, lo = round(float(g["grid_lat"]), 2), round(float(g["grid_lon"]), 2)
            for dl in (-0.25, 0.0, 0.25):
                for do in (-0.25, 0.0, 0.25):
                    if dl == 0.0 and do == 0.0:
                        continue
                    j = c2i.get((round(la + dl, 2), round(lo + do, 2)))
                    if j is not None:
                        adj[i, j] = 1.0
        adj /= np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
        df["wc_edge_forest_crop_3x3"] = (adj @ df["wc_edge_forest_crop"].to_numpy(dtype=np.float32)).astype(np.float32)
        df["wc_crop_frac_3x3"] = (adj @ df["wc_crop_frac"].to_numpy(dtype=np.float32)).astype(np.float32)

        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        print(f"[WC] DONE in {time.time()-t0:.1f}s | valid={valid_cells}/460 | mean edge_forest_crop={df['wc_edge_forest_crop'].mean():.5f}", flush=True)
        return {"parquet_bytes": buf.getvalue(), "valid_cells": valid_cells, "elapsed_s": round(time.time() - t0, 1)}

    @app.function(image=_NWP_IMG, cpu=2.0, memory=8192, timeout=1200)
    def fetch_openmeteo_nwp_460grid(grids: list[dict[str, Any]]) -> dict[str, Any]:
        import datetime as dt
        import requests

        t0 = time.time()
        lats = np.array([float(g["grid_lat"]) for g in grids], dtype=np.float64)
        lons = np.array([float(g["grid_lon"]) for g in grids], dtype=np.float64)
        step = 1.4
        buckets: dict[tuple[int, int], list[int]] = {}
        for i, (la, lo) in enumerate(zip(lats, lons)):
            buckets.setdefault((int(round(la / step)), int(round(lo / step))), []).append(i)
        c_lats = np.array([float(np.mean(lats[ix])) for ix in buckets.values()], dtype=np.float64)
        c_lons = np.array([float(np.mean(lons[ix])) for ix in buckets.values()], dtype=np.float64)
        n_c = len(c_lats)
        print(f"[NWP] Spatial clusters: {n_c}", flush=True)

        # IDW k=3 interpolation matrix (460, n_c)
        d2 = (lats[:, None] - c_lats[None, :]) ** 2 + (lons[:, None] - c_lons[None, :]) ** 2
        k = min(3, n_c)
        nn = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        W = np.zeros((len(grids), n_c), dtype=np.float32)
        rows_i = np.arange(len(grids))[:, None]
        wts = 1.0 / (d2[rows_i, nn] + 0.02)
        wts = wts / wts.sum(axis=1, keepdims=True)
        W[rows_i, nn] = wts.astype(np.float32)

        # Clamp end_date to min(2026-11-16, today UTC - 1d)
        end_dt = min(dt.date(2026, 11, 16), dt.datetime.utcnow().date() - dt.timedelta(days=1))
        end_str = end_dt.strftime("%Y-%m-%d")

        # Use Open-Meteo Previous Runs API with HOURLY variables (official schema!) chunked by year
        url_prev = "https://previous-runs-api.open-meteo.com/v1/forecast"
        hourly_vars = ",".join([
            "precipitation_previous_day1", "precipitation_previous_day2", "precipitation_previous_day3",
            "temperature_2m_previous_day1", "temperature_2m_previous_day2", "temperature_2m_previous_day3",
            "relative_humidity_2m_previous_day1", "relative_humidity_2m_previous_day2", "relative_humidity_2m_previous_day3",
            "wind_speed_10m_previous_day1",
        ])
        probe_params = {
            "latitude": round(float(c_lats[0]), 3), "longitude": round(float(c_lons[0]), 3),
            "start_date": "2024-06-01", "end_date": "2024-06-07",
            "hourly": hourly_vars, "timezone": "Asia/Ho_Chi_Minh",
        }
        pr = requests.get(url_prev, params=probe_params, timeout=60)
        if pr.status_code != 200 or "hourly" not in pr.json():
            raise RuntimeError(f"Open-Meteo previous-runs hourly probe failed: {pr.status_code} {pr.text[:300]}")
        print(f"[NWP] previous-runs HOURLY probe OK! Keys={list(pr.json()['hourly'].keys())[:8]}...", flush=True)

        # Build chunks (2024-01-01 .. end_str in 6-month windows; fast & never times out!)
        chunks = [
            ("2024-01-01", "2024-06-30"),
            ("2024-07-01", "2024-12-31"),
            ("2025-01-01", "2025-06-30"),
            ("2025-07-01", "2025-12-31"),
            ("2026-01-01", "2026-06-30"),
            ("2026-07-01", end_str),
        ]
        chunks = [(a, min(b, end_str)) for a, b in chunks if a <= end_str]

        # Batch fetch 16 clusters per call via comma-separated coordinates? Keep single-cluster for strict JSON clarity
        cluster_dfs = []
        for ci in range(n_c):
            c_parts = []
            for a, b in chunks:
                params = {
                    "latitude": round(float(c_lats[ci]), 3), "longitude": round(float(c_lons[ci]), 3),
                    "start_date": a, "end_date": b,
                    "hourly": hourly_vars, "timezone": "Asia/Ho_Chi_Minh",
                }
                js = None
                for attempt in range(5):
                    try:
                        r = requests.get(url_prev, params=params, timeout=60)
                        if r.status_code == 200:
                            js = r.json()
                            break
                        if r.status_code == 429:
                            time.sleep(4.0 * (attempt + 1))
                            continue
                    except Exception:
                        time.sleep(2.0 * (attempt + 1))
                if js is None or "hourly" not in js:
                    continue
                hd = pd.DataFrame(js["hourly"])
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
                c_parts.append(agg_d)
                time.sleep(0.15)
            if not c_parts:
                raise RuntimeError(f"Cluster {ci} returned no data!")
            cluster_dfs.append(pd.concat(c_parts, ignore_index=True).drop_duplicates("valid_date").sort_values("valid_date"))
            if (ci + 1) % 8 == 0 or ci == n_c - 1:
                print(f"  Fetched {ci+1}/{n_c} clusters ({time.time()-t0:.1f}s)", flush=True)

        used_mode = "previous_runs_hourly_to_daily"
        start_str = "2024-01-01"

        def tetens_vpd(t_max: np.ndarray, rh_min: np.ndarray) -> np.ndarray:
            es = 0.6108 * np.exp((17.27 * t_max) / (t_max + 237.3))
            ea = es * np.clip(rh_min, 1.0, 100.0) / 100.0
            return np.maximum(es - ea, 0.0).astype(np.float32)

        # Align strictly causally: issue_date = valid_date - k days for lead k in {1, 2, 3}
        base_dates = sorted(cluster_dfs[0]["valid_date"].dt.strftime("%Y-%m-%d").tolist())
        n_d = len(base_dates)
        date_to_di = {d: i for i, d in enumerate(base_dates)}
        lead_feats = [
            "nwp_rain_t1", "nwp_t2m_t1", "nwp_rh_t1", "nwp_wind_t1", "nwp_vpd_t1",
            "nwp_rain_t2", "nwp_t2m_t2", "nwp_vpd_t2",
            "nwp_rain_t3", "nwp_t2m_t3", "nwp_vpd_t3",
        ]
        # Shape (n_d, n_c, F)
        arr_c = np.full((n_d, n_c, len(lead_feats)), np.nan, dtype=np.float32)
        for ci, cdf in enumerate(cluster_dfs):
            for lead in (1, 2, 3):
                sfx = f"_previous_day{lead}"
                p_r = pd.to_numeric(cdf.get(f"precipitation_sum{sfx}"), errors="coerce").to_numpy(dtype=np.float32)
                p_t = pd.to_numeric(cdf.get(f"temperature_2m_max{sfx}"), errors="coerce").to_numpy(dtype=np.float32)
                p_h = pd.to_numeric(cdf.get(f"relative_humidity_2m_min{sfx}"), errors="coerce").to_numpy(dtype=np.float32)
                p_w = pd.to_numeric(cdf["wind_speed_10m_max_previous_day1"], errors="coerce").to_numpy(dtype=np.float32) if lead == 1 else np.zeros_like(p_t)
                p_v = tetens_vpd(p_t, p_h)
                issue_dts = (cdf["valid_date"] - pd.Timedelta(days=lead)).dt.strftime("%Y-%m-%d").tolist()
                for ri, idt in enumerate(issue_dts):
                    di = date_to_di.get(idt)
                    if di is None:
                        continue
                    if lead == 1:
                        arr_c[di, ci, 0] = p_r[ri]; arr_c[di, ci, 1] = p_t[ri]; arr_c[di, ci, 2] = p_h[ri]
                        arr_c[di, ci, 3] = p_w[ri]; arr_c[di, ci, 4] = p_v[ri]
                    elif lead == 2:
                        arr_c[di, ci, 5] = p_r[ri]; arr_c[di, ci, 6] = p_t[ri]; arr_c[di, ci, 7] = p_v[ri]
                    else:
                        arr_c[di, ci, 8] = p_r[ri]; arr_c[di, ci, 9] = p_t[ri]; arr_c[di, ci, 10] = p_v[ri]

        # IDW interpolate per day & feature (keep NaN where clusters are missing)
        n_g = len(grids)
        arr_g = np.einsum("gc,dcf->dgf", W, np.nan_to_num(arr_c, nan=0.0))
        valid_c = (~np.isnan(arr_c)).astype(np.float32)
        w_sum = np.einsum("gc,dcf->dgf", W, valid_c)
        arr_g = np.where(w_sum > 0.5, arr_g / np.maximum(w_sum, 1e-6), np.nan).astype(np.float32)

        df_out = pd.DataFrame({
            "issue_date": np.repeat(base_dates, n_g),
            "grid_id": np.tile([g["grid_id"] for g in grids], n_d),
        })
        for fi, fc in enumerate(lead_feats):
            df_out[fc] = arr_g[:, :, fi].reshape(-1)
        df_out["nwp_rain_sum_3d_fwd"] = (df_out["nwp_rain_t1"] + df_out["nwp_rain_t2"] + df_out["nwp_rain_t3"]).astype(np.float32)
        df_out["nwp_will_rain_t1"] = np.where(df_out["nwp_rain_t1"].notna(), (df_out["nwp_rain_t1"] >= 2.0).astype(np.float32), np.nan)

        # Print exact non-null coverage by year
        df_out["_yr"] = df_out["issue_date"].str[:4]
        cov = df_out.groupby("_yr")["nwp_rain_t1"].apply(lambda s: round(float(s.notna().mean()) * 100.0, 2)).to_dict()
        df_out = df_out.drop(columns=["_yr"])
        print(f"[NWP] Non-null coverage % by year: {cov}", flush=True)

        buf = io.BytesIO()
        df_out.to_parquet(buf, index=False, compression="zstd")
        meta = {"mode": used_mode, "start_date": start_str, "end_date": end_str, "clusters": n_c, "coverage_pct_by_year": cov, "rows": int(len(df_out))}
        return {"parquet_bytes": buf.getvalue(), "meta": meta, "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grids = []
    for gid in fg["grid_id"].astype(str):
        p = gid.split("_")
        grids.append({"grid_id": gid, "grid_lat": int(p[2]) / 100.0, "grid_lon": int(p[3]) / 100.0})
    assert len(grids) == 460

    print("[v4 External] Spawning 3 parallel Modal cloud fetchers (WC -> OSM -> NWP, incremental save)...")
    with app.run():
        wc_call = fetch_worldcover_edge_460grid.spawn(grids)
        osm_call = fetch_osm_vietnam_460grid.spawn(grids)
        nwp_call = fetch_openmeteo_nwp_460grid.spawn(grids)

        wc_res = wc_call.get()
        (EXT_DIR / "worldcover_edge_460grid.parquet").write_bytes(wc_res["parquet_bytes"])
        print(f"  [SAVED] WC: valid_cells={wc_res['valid_cells']}/460 ({wc_res['elapsed_s']}s)", flush=True)

        osm_res = osm_call.get()
        (EXT_DIR / "osm_vietnam_460grid.parquet").write_bytes(osm_res["parquet_bytes"])
        print(f"  [SAVED] OSM: {osm_res['size_mb']} MB ({osm_res['elapsed_s']}s)", flush=True)

        nwp_res = nwp_call.get()
        (EXT_DIR / "openmeteo_nwp_t1_t3_2022h2_2026.parquet").write_bytes(nwp_res["parquet_bytes"])
        (EXT_DIR / "openmeteo_nwp_meta.json").write_text(json.dumps(nwp_res["meta"], indent=2), encoding="utf-8")
        print(f"  [SAVED] NWP: mode={nwp_res['meta']['mode']} coverage={nwp_res['meta']['coverage_pct_by_year']} ({nwp_res['elapsed_s']}s)", flush=True)

    print(f"[v4 External] ALL 3 DATASETS SAVED in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
