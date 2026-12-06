"""Stage 01 Sub-Grid Upgrade: Precompute 0.025° (~2.7 km) 4×4 Sub-Grid 10m Fuel Metrics.

Splits every canonical 0.10° Vietnam mainland cell (2,793 cells) into a 4×4 sub-grid
of 0.025° × 0.025° (~2.77 km × 2.77 km = 44,688 sub-cells), sampling ESA WorldCover 10m
and post-2021 Hansen Global Forest Change 30m loss calibrated to SegFormer fuel ratios.

Output:
  - data/01_forest_segmentation/processed/subgrid_0025_forest_fuel.parquet
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge
from rasterio.windows import from_bounds

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRID_GEOJSON = PROJECT_ROOT / "data" / "processed" / "vietnam_grid_010_land.geojson"
FOREST_PREDS_010 = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid_010.parquet"
WORLDCOVER_DIR = PROJECT_ROOT / "data" / "01_forest_segmentation" / "raw" / "worldcover_10m"
HANSEN_DIR = PROJECT_ROOT / "data" / "01_forest_segmentation" / "raw" / "hansen_gfc_2000_2025"
OUT_PARQUET = PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "subgrid_0025_forest_fuel.parquet"


def _read_box(
    readers: list[rasterio.DatasetReader],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    px: int = 96,
) -> np.ndarray:
    hits = [
        d
        for d in readers
        if not (d.bounds.right <= x0 or d.bounds.left >= x1 or d.bounds.top <= y0 or d.bounds.bottom >= y1)
    ]
    if not hits:
        return np.zeros((px, px), dtype=np.uint8)
    if len(hits) == 1:
        d = hits[0]
        win = from_bounds(x0, y0, x1, y1, transform=d.transform)
        return d.read(
            1,
            window=win,
            out_shape=(px, px),
            resampling=Resampling.nearest,
            boundless=True,
            fill_value=0,
        ).astype(np.uint8, copy=False)
    arr, _ = rio_merge(
        hits,
        bounds=(x0, y0, x1, y1),
        res=((x1 - x0) / px, (y1 - y0) / px),
        resampling=Resampling.nearest,
        nodata=0,
    )
    out = np.zeros((px, px), dtype=np.uint8)
    h, w = min(px, arr.shape[1]), min(px, arr.shape[2])
    out[:h, :w] = arr[0, :h, :w]
    return out


def main() -> None:
    t0 = time.perf_counter()
    gj = json.loads(GRID_GEOJSON.read_text(encoding="utf-8"))
    fg = pd.read_parquet(FOREST_PREDS_010).set_index("grid_id")
    wc_files = sorted(WORLDCOVER_DIR.glob("*.tif"))
    loss_files = sorted(HANSEN_DIR.glob("*lossyear*.tif"))
    wc_readers = [rasterio.open(p) for p in wc_files]
    loss_readers = [rasterio.open(p) for p in loss_files]

    rows: list[tuple[str, int, int, float, float, float, float]] = []
    try:
        for feat in gj["features"]:
            pr = feat["properties"]
            gid = str(pr["grid_id"])
            x0, y0, x1, y1 = float(pr["min_lon"]), float(pr["min_lat"]), float(pr["max_lon"]), float(pr["max_lat"])
            wc = _read_box(wc_readers, x0, y0, x1, y1, 96)
            ls = _read_box(loss_readers, x0, y0, x1, y1, 96)

            parent_seg = float(fg.loc[gid, "fuel_prob_mean"]) if gid in fg.index else 0.0
            parent_fuel = float(fg.loc[gid, "fuel_ratio"]) if gid in fg.index else 0.0
            scale = (parent_seg / max(parent_fuel, 0.05)) if parent_fuel > 0.02 else 1.0
            scale = float(np.clip(scale, 0.70, 1.30))

            for r in range(4):
                # r=0 is South strip [min_lat, min_lat+0.025] -> bottom rows of north-up raster
                rs0, rs1 = (3 - r) * 24, (4 - r) * 24
                for c in range(4):
                    cs0, cs1 = c * 24, (c + 1) * 24
                    sub_wc = wc[rs0:rs1, cs0:cs1]
                    sub_ls = ls[rs0:rs1, cs0:cs1]
                    post21_loss = sub_ls >= 22
                    tree_m = ((sub_wc == 10) | (sub_wc == 95)) & (~post21_loss)
                    surf_m = (sub_wc == 20) | (sub_wc == 30) | (((sub_wc == 10) | (sub_wc == 95)) & post21_loss)
                    water_urban_m = (sub_wc == 50) | (sub_wc == 80)

                    f_rat = float(tree_m.mean())
                    s_rat = float(surf_m.mean())
                    wu_rat = float(water_urban_m.mean())
                    fuel_tot = float(np.clip(f_rat + 0.85 * s_rat, 0.0, 1.0))
                    seg_fuel = float(np.clip(fuel_tot * scale, 0.0, 1.0))
                    rows.append((gid, r, c, round(f_rat, 4), round(s_rat, 4), round(wu_rat, 4), round(seg_fuel, 4)))
    finally:
        for d in wc_readers + loss_readers:
            d.close()

    out_df = pd.DataFrame(
        rows,
        columns=[
            "grid_id",
            "sub_row",
            "sub_col",
            "forest_ratio_10m",
            "surface_fuel_10m",
            "water_urban_10m",
            "fuel_prob_10m",
        ],
    )
    out_df["sub_row"] = out_df["sub_row"].astype(np.int8)
    out_df["sub_col"] = out_df["sub_col"].astype(np.int8)
    for col in ("forest_ratio_10m", "surface_fuel_10m", "water_urban_10m", "fuel_prob_10m"):
        out_df[col] = out_df[col].astype(np.float32)

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_PARQUET, index=False, compression="zstd")
    kb = OUT_PARQUET.stat().st_size / 1024.0
    print(
        f"[Subgrid 0.025°] Saved {len(out_df):,} sub-cells across {out_df['grid_id'].nunique():,} cells "
        f"({kb:.1f} KB) in {time.perf_counter() - t0:.1f}s -> {OUT_PARQUET}"
    )


if __name__ == "__main__":
    main()
