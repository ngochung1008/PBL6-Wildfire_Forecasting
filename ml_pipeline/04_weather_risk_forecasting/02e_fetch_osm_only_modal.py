"""Fetch & save OSM Vietnam 460-grid parquet ONLY (already proven 100% working via aria2c 16x!)."""

from __future__ import annotations

import io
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

import modal

app = modal.App("wildfire-v4-osm-only")
_OSM_IMG = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("aria2", "libexpat1", "libbz2-1.0", "zlib1g")
    .pip_install("osmium", "numpy", "pandas", "pyarrow")
)


@app.function(image=_OSM_IMG, cpu=4.0, memory=16384, timeout=900)
def fetch_osm(grids: list[dict[str, Any]]) -> bytes:
    import subprocess
    import osmium

    t0 = time.time()
    pbf = "/tmp/vietnam-latest.osm.pbf"
    url = "https://download.openstreetmap.fr/extracts/asia/vietnam-latest.osm.pbf"
    rc = subprocess.run(
        ["aria2c", "-x", "16", "-s", "16", "-k", "4M", "--max-connection-per-server=16",
         "--file-allocation=none", "--timeout=60", "--connect-timeout=20",
         "-d", "/tmp", "-o", "vietnam-latest.osm.pbf", "--allow-overwrite=true", url],
        check=False,
    )
    if rc.returncode != 0 or not Path(pbf).exists() or Path(pbf).stat().st_size < 100_000_000:
        url2 = "https://download.geofabrik.de/asia/vietnam-latest.osm.pbf"
        subprocess.run(
            ["aria2c", "-x", "16", "-s", "16", "-k", "4M", "--max-connection-per-server=16",
             "--file-allocation=none", "--timeout=60", "--connect-timeout=20",
             "-d", "/tmp", "-o", "vietnam-latest.osm.pbf", "--allow-overwrite=true", url2],
            check=True,
        )
    print(f"[OSM] Downloaded {Path(pbf).stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)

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

    def snap(lat: float, lon: float) -> int:
        if lat < 8.0 or lat > 24.0 or lon < 102.0 or lon > 110.0:
            return -1
        la = int(round(round(lat / 0.25) * 0.25 * 100))
        lo = int(round(round(lon / 0.25) * 0.25 * 100))
        return valid_gids.get(f"VN_025_{la:04d}_{lo:05d}", -1)

    def wlen(nodes) -> float:
        tot, prev = 0.0, None
        for nd in nodes:
            if not nd.location.valid():
                continue
            cur = (nd.lat, nd.lon)
            if prev is not None:
                dl = (cur[0] - prev[0]) * 111.195
                do = (cur[1] - prev[1]) * 111.195 * math.cos(math.radians(0.5 * (cur[0] + prev[0])))
                tot += math.hypot(dl, do)
            prev = cur
        return tot

    class H(osmium.SimpleHandler):
        def node(self, n):
            t = n.tags
            if not t: return
            pl, am, to, pw = t.get("place"), t.get("amenity"), t.get("tourism"), t.get("power")
            if not (pl in HAMLET_PL or am == "place_of_worship" or to in CAMP_TO or pw in POWER_T): return
            ix = snap(n.location.lat, n.location.lon)
            if ix < 0: return
            if pl in HAMLET_PL: acc[ix, 4] += 1.0
            if am == "place_of_worship": acc[ix, 5] += 1.0
            if to in CAMP_TO: acc[ix, 6] += 1.0
            if pw in POWER_T: acc[ix, 7] += 1.0

        def way(self, w):
            t = w.tags
            if not t: return
            hw, lu, am, to, pw = t.get("highway"), t.get("landuse"), t.get("amenity"), t.get("tourism"), t.get("power")
            itr, imn = hw in TRACK_HW, hw in MINOR_HW
            iwc = (lu == "cemetery") or (am == "place_of_worship")
            ito, ipw, ifm = to in CAMP_TO, pw in POWER_T, lu in FARM_LU
            if not (itr or imn or iwc or ito or ipw or ifm): return
            nds = w.nodes
            if len(nds) == 0 or not nds[len(nds) // 2].location.valid(): return
            ix = snap(nds[len(nds) // 2].lat, nds[len(nds) // 2].lon)
            if ix < 0: return
            if itr: acc[ix, 0] += 1.0; acc[ix, 1] += wlen(nds)
            if imn: acc[ix, 2] += 1.0; acc[ix, 3] += wlen(nds)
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
                if dl == 0.0 and do == 0.0: continue
                j = c2i.get((round(la + dl, 2), round(lo + do, 2)))
                if j is not None: adj[i, j] = 1.0
    adj /= np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
    df["osm_track_km_3x3"] = (adj @ df["osm_track_path_km"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["osm_hamlet_3x3"] = (adj @ df["osm_hamlet_village_count"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["osm_worship_3x3"] = (adj @ df["osm_worship_cemetery_count"].to_numpy(dtype=np.float32)).astype(np.float32)

    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    print(f"[OSM] DONE in {time.time()-t0:.1f}s | tracks>0={(df['osm_track_path_count']>0).sum()}/460, track_km={df['osm_track_path_km'].sum():.0f}", flush=True)
    return buf.getvalue()


def main() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grids = [{"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0} for g in fg["grid_id"].astype(str)]
    with app.run():
        data = fetch_osm.remote(grids)
    out = EXT_DIR / "osm_vietnam_460grid.parquet"
    out.write_bytes(data)
    print(f"[OSM] Saved {len(data):,} bytes -> {out}")


if __name__ == "__main__":
    main()
