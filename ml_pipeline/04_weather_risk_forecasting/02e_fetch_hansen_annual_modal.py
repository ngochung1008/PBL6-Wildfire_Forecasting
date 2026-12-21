"""Fetch annual causal forest-loss & dynamic forest-edge features (2012..2026)
from Hansen Global Forest Change GFC-2025-v1.13 (30m, public GCS, zero auth).

STRICT CAUSALITY:
  For forecast year `y` (e.g. 2026), ONLY loss pixels with `1 <= lossyear <= y - 2001`
  (i.e. through end of year `y - 1`, 2025) are used.

Outputs:
  - data/04_weather_risk_forecasting/external/hansen_gfc_annual_460grid_2012_2026.parquet
  - data/04_weather_risk_forecasting/external/hansen_gfc_annual_meta.json
"""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path

import modal
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
PROJECT_ROOT = Path("/app") if Path("/app/ml_pipeline").is_dir() else (_HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent)
FOREST_GRID_PATH = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid.parquet"
EXT_DIR = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external"

app = modal.App("wildfire-v46-hansen-annual")
_IMG = modal.Image.debian_slim(python_version="3.11").pip_install("rasterio", "requests", "numpy", "pandas", "pyarrow")

BASE_URL = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13"


def _tile_name(lat: float, lon: float) -> str:
    # Hansen 10x10 deg tiles are named by upper-left corner (lat_top in {10,20,30}, lon_left in {100,110})
    lat_top = int(math.ceil(lat / 10.0) * 10)
    lon_left = int(math.floor(lon / 10.0) * 10)
    return f"{lat_top:02d}N_{lon_left:03d}E"


@app.function(image=_IMG, cpu=4.0, memory=16384, timeout=900)
def extract_hansen_annual(grids: list[dict]) -> dict:
    import rasterio
    from rasterio.windows import from_bounds
    import requests

    t0 = time.time()
    tmp_dir = Path("/tmp/hansen")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Group grids by intersecting tile(s) (check all 4 corners of each 0.25x0.25 deg cell)
    half = 0.125
    tile_set: set[str] = set()
    for g in grids:
        la, lo = float(g["grid_lat"]), float(g["grid_lon"])
        for dl in (-half + 1e-4, half - 1e-4):
            for dn in (-half + 1e-4, half - 1e-4):
                tile_set.add(_tile_name(la + dl, lo + dn))
    tiles = sorted(tile_set)
    print(f"[Hansen] Intersecting tiles ({len(tiles)}): {tiles}", flush=True)

    # Download each needed tile once via streaming HTTP (much faster than hundreds of /vsicurl/ range calls)
    local_paths: dict[tuple[str, str], Path] = {}
    for tn in tiles:
        for layer in ("treecover2000", "lossyear"):
            fname = f"Hansen_GFC-2025-v1.13_{layer}_{tn}.tif"
            fpath = tmp_dir / fname
            url = f"{BASE_URL}/{fname}"
            t_dl = time.time()
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(fpath, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            print(f"  Downloaded {fname} ({fpath.stat().st_size / 1e6:.1f} MB in {time.time()-t_dl:.1f}s)", flush=True)
            local_paths[(layer, tn)] = fpath

    years = list(range(2012, 2027))
    # Map each grid to its primary tile (center) and support cross-tile cells gracefully
    grid_by_tile: dict[str, list[dict]] = {}
    for g in grids:
        tn = _tile_name(float(g["grid_lat"]), float(g["grid_lon"]))
        grid_by_tile.setdefault(tn, []).append(g)

    rows: list[dict] = []
    # Keep track of max lossyear seen to confirm 2025 (code 25) is populated
    max_ly_seen = 0
    cnt_ly25_total = 0

    for tn, g_list in sorted(grid_by_tile.items()):
        with rasterio.open(local_paths[("treecover2000", tn)]) as ds_tc, rasterio.open(local_paths[("lossyear", tn)]) as ds_ly:
            for g in g_list:
                gid = str(g["grid_id"])
                la, lo = float(g["grid_lat"]), float(g["grid_lon"])
                b_minx = max(ds_tc.bounds.left, lo - half)
                b_maxx = min(ds_tc.bounds.right, lo + half)
                b_miny = max(ds_tc.bounds.bottom, la - half)
                b_maxy = min(ds_tc.bounds.top, la + half)
                win = from_bounds(b_minx, b_miny, b_maxx, b_maxy, transform=ds_tc.transform).round_offsets().round_lengths()
                tc = ds_tc.read(1, window=win)
                ly = ds_ly.read(1, window=win)
                n_px = float(tc.size)
                if n_px <= 0:
                    continue
                if ly.size > 0:
                    mx = int(ly.max())
                    if mx > max_ly_seen:
                        max_ly_seen = mx
                    cnt_ly25_total += int((ly == 25).sum())

                # Base forest mask in year 2000 (standard Hansen >= 30% canopy threshold)
                f2000 = tc >= 30
                has_loss = ly > 0
                f2000_n = float(f2000.sum())
                # Precompute forest-loss counts per year code k in 1..25 (2001..2025)
                # Edge adjacency on 30m grid is fast on boolean arrays (~900x900)
                for y in years:
                    k_max = y - 2001  # strictly causal: loss through end of year y-1
                    # Remaining forest entering forecast year `y`
                    rem_forest = f2000 & ~((ly >= 1) & (ly <= k_max))
                    f_frac = float(rem_forest.sum()) / n_px

                    l1_m = f2000 & (ly == k_max)
                    l2_m = f2000 & (ly >= max(1, k_max - 1)) & (ly <= k_max)
                    l3_m = f2000 & (ly >= max(1, k_max - 2)) & (ly <= k_max)
                    l5_m = f2000 & (ly >= max(1, k_max - 4)) & (ly <= k_max)

                    loss_1y = float(l1_m.sum()) / n_px
                    loss_2y = float(l2_m.sum()) / n_px
                    loss_3y = float(l3_m.sum()) / n_px
                    loss_5y = float(l5_m.sum()) / n_px
                    loss_accel = loss_1y / (loss_5y / 5.0 + 1e-4)

                    # 4-directional pixel adjacency edges on 30m raster
                    n_pairs = max(float((rem_forest.shape[0] - 1) * rem_forest.shape[1] + rem_forest.shape[0] * (rem_forest.shape[1] - 1)), 1.0)
                    # Total forest boundary edge density
                    e_tot = (
                        float((rem_forest[:-1, :] != rem_forest[1:, :]).sum())
                        + float((rem_forest[:, :-1] != rem_forest[:, 1:]).sum())
                    ) / n_pairs
                    # Dynamic forest <-> recent loss (y-3..y-1) edge density (high-fuel slash-and-burn interface!)
                    e_rl = (
                        float(((rem_forest[:-1, :] & l3_m[1:, :]) | (l3_m[:-1, :] & rem_forest[1:, :])).sum())
                        + float(((rem_forest[:, :-1] & l3_m[:, 1:]) | (l3_m[:, :-1] & rem_forest[:, 1:])).sum())
                    ) / n_pairs
                    frag = e_tot / (f_frac + 0.05)

                    rows.append({
                        "grid_id": gid,
                        "year": int(y),
                        "hansen_forest_frac": np.float32(f_frac),
                        "hansen_loss_1y": np.float32(loss_1y),
                        "hansen_loss_2y": np.float32(loss_2y),
                        "hansen_loss_3y": np.float32(loss_3y),
                        "hansen_loss_5y": np.float32(loss_5y),
                        "hansen_loss_accel": np.float32(loss_accel),
                        "hansen_edge_forest_recentloss": np.float32(e_rl),
                        "hansen_edge_forest_total": np.float32(e_tot),
                        "hansen_forest_frag": np.float32(frag),
                        "_f2000_frac": np.float32(f2000_n / n_px),
                    })
        print(f"  Processed tile {tn} ({len(g_list)} grids) elapsed={time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows).drop(columns=["_f2000_frac"]).sort_values(["year", "grid_id"]).reset_index(drop=True)
    # Build 3x3 spatial means per year
    uniq_g = sorted(df["grid_id"].unique().tolist())
    n_g = len(uniq_g)
    coords = np.array([[int(g.split("_")[2]) / 100.0, int(g.split("_")[3]) / 100.0] for g in uniq_g], dtype=np.float32)
    adj = ((np.abs(coords[:, 0:1] - coords[:, 0:1].T) <= 0.26) & (np.abs(coords[:, 1:2] - coords[:, 1:2].T) <= 0.26)).astype(np.float32)
    w_mat = adj / np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
    n_y = len(years)
    assert len(df) == n_y * n_g, f"Expected {n_y*n_g}, got {len(df)}"
    for src, dst in (
        ("hansen_loss_1y", "hansen_loss_1y_3x3"),
        ("hansen_loss_3y", "hansen_loss_3y_3x3"),
        ("hansen_edge_forest_recentloss", "hansen_edge_recentloss_3x3"),
    ):
        arr = df[src].to_numpy(dtype=np.float32).reshape(n_y, n_g)
        df[dst] = (arr @ w_mat.T).reshape(-1).astype(np.float32)

    nulls = int(df.isna().sum().sum())
    assert nulls == 0, f"Unexpected nulls: {nulls}"
    yr_means = df.groupby("year")["hansen_loss_1y"].mean().round(6).to_dict()
    print(f"[Hansen] DONE in {time.time()-t0:.1f}s | rows={len(df):,} | max_ly={max_ly_seen} | px_ly25={cnt_ly25_total:,}", flush=True)
    print(f"[Hansen] Mean hansen_loss_1y by year: {yr_means}", flush=True)

    buf = io.BytesIO()
    df.to_parquet(buf, index=False, compression="zstd")
    return {
        "parquet_bytes": buf.getvalue(),
        "meta": {
            "source": "Hansen_GFC-2025-v1.13",
            "tiles": tiles,
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "years": [2012, 2026],
            "grids": n_g,
            "nulls": nulls,
            "max_lossyear_code": max_ly_seen,
            "total_lossyear_2025_pixels": cnt_ly25_total,
            "mean_loss_1y_by_year": yr_means,
            "elapsed_s": round(time.time() - t0, 1),
        },
    }


def main() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    fg = pd.read_parquet(FOREST_GRID_PATH, columns=["grid_id"]).sort_values("grid_id").reset_index(drop=True)
    grids = [
        {"grid_id": g, "grid_lat": int(g.split("_")[2]) / 100.0, "grid_lon": int(g.split("_")[3]) / 100.0}
        for g in fg["grid_id"].astype(str)
    ]
    with app.run():
        res = extract_hansen_annual.remote(grids)
    out_pq = EXT_DIR / "hansen_gfc_annual_460grid_2012_2026.parquet"
    out_meta = EXT_DIR / "hansen_gfc_annual_meta.json"
    out_pq.write_bytes(res["parquet_bytes"])
    out_meta.write_text(json.dumps(res["meta"], indent=2), encoding="utf-8")
    print(f"[Hansen] SAVED -> {out_pq} | meta={res['meta']}")


if __name__ == "__main__":
    main()
