"""Fast targeted Modal Cloud fetcher for the 2 remaining v4 external datasets
(Lunar Calendar & WorldCover 2021 10m Edge are ALREADY saved locally!):
  1. `fetch_osm_fast`: Uses `aria2c` multi-connection download (16 streams, mirror fallback)
     to fetch `vietnam-latest.osm.pbf` in ~15-40s and extracts all 460-grid OSM features.
  2. `fetch_nwp_batch`: Fans out the 32 Vietnam spatial clusters across parallel Modal workers
     (4 clusters/worker x 8 workers) querying Open-Meteo `previous-runs-api.open-meteo.com`
     hourly (`2024-01-01..2026-11-16`) -> strictly causal daily `t+1, t+2, t+3` forecasts.

Run (outside sandbox):
    d:\\PBL6-Wildfire_Forecasting\\env\\Scripts\\python.exe ml_pipeline/04_weather_risk_forecasting/02e_fetch_osm_nwp_fast_modal.py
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

    app = modal.App("wildfire-v4-osm-nwp-fast")
except ImportError:
    modal, app = None, None


if app is not None:
    _OSM_IMG = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("aria2", "curl", "libexpat1", "libbz2-1.0", "zlib1g")
        .pip_install("osmium", "numpy", "pandas", "pyarrow")
    )
    _NWP_IMG = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("requests", "numpy", "pandas", "pyarrow")
    )

    @app.function(image=_OSM_IMG, cpu=4.0, memory=16384, timeout=1200)
    def fetch_osm_fast(grids: list[dict[str, Any]]) -> dict[str, Any]:
        import math
        import subprocess
        import osmium

        t0 = time.time()
        pbf = "/tmp/vietnam-latest.osm.pbf"
        urls = [
            "https://download.openstreetmap.fr/extracts/asia/vietnam-latest.osm.pbf",
            "https://download.geofabrik.de/asia/vietnam-latest.osm.pbf",
        ]
        ok = False
        for u in urls:
            print(f"[OSM] Trying multi-connection aria2c download: {u}", flush=True)
            rc = subprocess.run(
                ["aria2c", "-x", "16", "-s", "16", "-k", "4M", "--max-connection-per-server=16",
                 "--file-allocation=none", "--timeout=60", "--connect-timeout=20",
                 "-d", "/tmp", "-o", "vietnam-latest.osm.pbf", "--allow-overwrite=true", u],
                check=False,
            )
            if rc.returncode == 0 and Path(pbf).exists() and Path(pbf).stat().st_size > 100_000_000:
                ok = True
                break
            print(f"[OSM] Mirror failed (rc={rc.returncode}), trying next...", flush=True)
        if not ok:
            raise RuntimeError("All OSM mirrors failed!")
        size_mb = Path(pbf).stat().st_size / (1024 * 1024)
        print(f"[OSM] Downloaded {size_mb:.1f} MB in {time.time()-t0:.1f}s. Parsing...", flush=True)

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
            total, prev = 0.0, None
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

        class H(osmium.SimpleHandler):
            def node(self, n):
                t = n.tags
                if not t:
                    return
                pl, am, to, pw = t.get("place"), t.get("amenity"), t.get("tourism"), t.get("power")
                if not (pl in HAMLET_PL or am == "place_of_worship" or to in CAMP_TO or pw in POWER_T):
                    return
                ix = snap_idx(n.location.lat, n.location.lon)
                if ix < 0:
                    return
                if pl in HAMLET_PL: acc[ix, 4] += 1.0
                if am == "place_of_worship": acc[ix, 5] += 1.0
                if to in CAMP_TO: acc[ix, 6] += 1.0
                if pw in POWER_T: acc[ix, 7] += 1.0

            def way(self, w):
                t = w.tags
                if not t:
                    return
                hw, lu, am, to, pw = t.get("highway"), t.get("landuse"), t.get("amenity"), t.get("tourism"), t.get("power")
                itr, imn = hw in TRACK_HW, hw in MINOR_HW
                iwc = (lu == "cemetery") or (am == "place_of_worship")
                ito, ipw, ifm = to in CAMP_TO, pw in POWER_T, lu in FARM_LU
                if not (itr or imn or iwc or ito or ipw or ifm):
                    return
                nds = w.nodes
                if len(nds) == 0 or not nds[len(nds) // 2].location.valid():
                    return
                ix = snap_idx(nds[len(nds) // 2].lat, nds[len(nds) // 2].lon)
                if ix < 0:
                    return
                if itr: acc[ix, 0] += 1.0; acc[ix, 1] += way_len_km(nds)
                if imn: acc[ix, 2] += 1.0; acc[ix, 3] += way_len_km(nds)
                if iwc: acc[ix, 5] += 1.0
                if ito: acc[ix, 6] += 1.0
                if ipw: acc[ix, 7] += 1.0
                if ifm: acc[ix, 8] += 1.0

        H().apply_file(pbf, locations=True, idx="sparse_mem_array")
        df = pd.DataFrame(acc.astype(np.float32), columns=cols)
        df.insert(0, "grid_id", [g["grid_id"] for g in grids])
        for c in cols:
            df[f"log1p_{c}"] = np.log1p(df[c]).astype(np.float32)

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
        print(f"[OSM] DONE in {time.time()-t0:.1f}s | tracks>0: {(df['osm_track_path_count']>0).sum()}/460, total_track_km={df['osm_track_path_km'].sum():.0f}", flush=True)
        return {"parquet_bytes": buf.getvalue(), "size_mb": round(size_mb, 1), "elapsed_s": round(time.time() - t0, 1)}

    @app.function(image=_NWP_IMG, cpu=1.0, memory=4096, timeout=600)
    def fetch_nwp_cluster_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        import datetime as dt
        import requests

        end_dt = min(dt.date(2026, 11, 16), dt.datetime.utcnow().date() - dt.timedelta(days=1))
        end_str = end_dt.strftime("%Y-%m-%d")
        url_prev = "https://previous-runs-api.open-meteo.com/v1/forecast"
        hourly_vars = ",".join([
            "precipitation_previous_day1", "precipitation_previous_day2", "precipitation_previous_day3",
            "temperature_2m_previous_day1", "temperature_2m_previous_day2", "temperature_2m_previous_day3",
            "relative_humidity_2m_previous_day1", "relative_humidity_2m_previous_day2", "relative_humidity_2m_previous_day3",
            "wind_speed_10m_previous_day1",
        ])
        chunks = [
            ("2024-01-01", "2024-12-31"),
            ("2025-01-01", "2025-12-31"),
            ("2026-01-01", end_str),
        ]
        out = []
        for item in batch:
            ci, cla, clo = item["ci"], item["lat"], item["lon"]
            parts = []
            for a, b in chunks:
                params = {
                    "latitude": round(float(cla), 3), "longitude": round(float(clo), 3),
                    "start_date": a, "end_date": b,
                    "hourly": hourly_vars, "timezone": "Asia/Ho_Chi_Minh",
                }
                js = None
                for att in range(5):
                    try:
                        r = requests.get(url_prev, params=params, timeout=60)
                        if r.status_code == 200:
                            js = r.json()
                            break
                        time.sleep(2.5 * (att + 1))
                    except Exception:
                        time.sleep(2.5 * (att + 1))
                if js and "hourly" in js:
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
                    parts.append(agg_d)
                time.sleep(0.2)
            if not parts:
                print(f"  WARN: cluster {ci} returned empty!", flush=True)
                continue
            df_c = pd.concat(parts, ignore_index=True).drop_duplicates("valid_date").sort_values("valid_date")
            buf = io.BytesIO()
            df_c.to_parquet(buf, index=False)
            out.append({"ci": ci, "parquet_bytes": buf.getvalue()})
            print(f"  [NWP] Done cluster {ci} ({len(df_c)} days)", flush=True)
        return out


def main() -> None:
    t0 = time.time()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in fg["grid_id"].astype(str)]

    lats = np.array([g["grid_lat"] for g in grids], dtype=np.float64)
    lons = np.array([g["grid_lon"] for g in grids], dtype=np.float64)
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, (la, lo) in enumerate(zip(lats, lons)):
        buckets.setdefault((int(round(la / 1.4)), int(round(lo / 1.4))), []).append(i)
    c_lats = np.array([float(np.mean(lats[ix])) for ix in buckets.values()], dtype=np.float64)
    c_lons = np.array([float(np.mean(lons[ix])) for ix in buckets.values()], dtype=np.float64)
    n_c = len(c_lats)
    clusters = [{"ci": i, "lat": float(c_lats[i]), "lon": float(c_lons[i])} for i in range(n_c)]
    batches = [clusters[i : i + 4] for i in range(0, n_c, 4)]

    print(f"[Fast Fetch] Spawning OSM (aria2c 16x) + {len(batches)} parallel NWP batches ({n_c} clusters)...")
    nwp_items = []
    with app.run():
        osm_call = fetch_osm_fast.spawn(grids)
        for br in fetch_nwp_cluster_batch.map(batches):
            nwp_items.extend(br)
        # Save NWP right away as soon as all batches finish
        print(f"  [NWP] Got {len(nwp_items)}/{n_c} clusters. Interpolating IDW to 460 grids...", flush=True)
        d2 = (lats[:, None] - c_lats[None, :]) ** 2 + (lons[:, None] - c_lons[None, :]) ** 2
        nn = np.argpartition(d2, kth=2, axis=1)[:, :3]
        W = np.zeros((len(grids), n_c), dtype=np.float32)
        ri = np.arange(len(grids))[:, None]
        wt = 1.0 / (d2[ri, nn] + 0.02)
        W[ri, nn] = (wt / wt.sum(axis=1, keepdims=True)).astype(np.float32)

        cdfs = {it["ci"]: pd.read_parquet(io.BytesIO(it["parquet_bytes"])) for it in nwp_items}
        base_dates = sorted(next(iter(cdfs.values()))["valid_date"].dt.strftime("%Y-%m-%d").tolist())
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
                for row_i, idt in enumerate(idts):
                    di = d2i.get(idt)
                    if di is None:
                        continue
                    if lead == 1:
                        arr_c[di, ci, 0:5] = [pr[row_i], pt[row_i], ph[row_i], pw[row_i], pv[row_i]]
                    elif lead == 2:
                        arr_c[di, ci, 5:8] = [pr[row_i], pt[row_i], pv[row_i]]
                    else:
                        arr_c[di, ci, 8:11] = [pr[row_i], pt[row_i], pv[row_i]]

        arr_g = np.einsum("gc,dcf->dgf", W, np.nan_to_num(arr_c, nan=0.0))
        ws = np.einsum("gc,dcf->dgf", W, (~np.isnan(arr_c)).astype(np.float32))
        arr_g = np.where(ws > 0.4, arr_g / np.maximum(ws, 1e-6), np.nan).astype(np.float32)

        df_nwp = pd.DataFrame({
            "issue_date": np.repeat(base_dates, len(grids)),
            "grid_id": np.tile([g["grid_id"] for g in grids], n_d),
        })
        for fi, fc in enumerate(lead_feats):
            df_nwp[fc] = arr_g[:, :, fi].reshape(-1)
        df_nwp["nwp_rain_sum_3d_fwd"] = (df_nwp["nwp_rain_t1"] + df_nwp["nwp_rain_t2"] + df_nwp["nwp_rain_t3"]).astype(np.float32)
        df_nwp["nwp_will_rain_t1"] = np.where(df_nwp["nwp_rain_t1"].notna(), (df_nwp["nwp_rain_t1"] >= 2.0).astype(np.float32), np.nan)
        cov = df_nwp.assign(_y=df_nwp["issue_date"].str[:4]).groupby("_y")["nwp_rain_t1"].apply(lambda s: round(float(s.notna().mean()) * 100.0, 2)).to_dict()
        df_nwp.to_parquet(EXT_DIR / "openmeteo_nwp_t1_t3_2022h2_2026.parquet", index=False)
        (EXT_DIR / "openmeteo_nwp_meta.json").write_text(json.dumps({"mode": "previous_runs_hourly_to_daily", "clusters_ok": len(nwp_items), "coverage_pct_by_year": cov, "rows": int(len(df_nwp))}, indent=2), encoding="utf-8")
        print(f"  [SAVED] NWP coverage={cov}", flush=True)

        osm_res = osm_call.get()
        (EXT_DIR / "osm_vietnam_460grid.parquet").write_bytes(osm_res["parquet_bytes"])
        print(f"  [SAVED] OSM {osm_res['size_mb']} MB ({osm_res['elapsed_s']}s)", flush=True)

    print(f"[Fast Fetch] ALL DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
