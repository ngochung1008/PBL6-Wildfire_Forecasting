"""Memory-safe raster helpers: point sampling and block statistics over tiled GeoTIFFs (WorldCover, Hansen)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from vnfire.config import HANSEN_DIR, WORLDCOVER_DIR


def worldcover_tiles() -> list[Path]:
    return sorted(WORLDCOVER_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif"))


def hansen_tiles(layer: str) -> list[Path]:
    return sorted(HANSEN_DIR.glob(f"Hansen_GFC-2024-v1.12_{layer}_*.tif"))


def sample_points(tiles: list[Path], lat: np.ndarray, lon: np.ndarray, fill: int = 0, rows_per_block: int = 2000) -> np.ndarray:
    """Nearest-pixel sampling of uint8 tiles at many points, reading in row blocks (low RAM)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    out = np.full(len(lat), fill, dtype=np.uint8)
    for p in tiles:
        with rasterio.open(p) as ds:
            b = ds.bounds
            m = (lat < b.top) & (lat >= b.bottom) & (lon >= b.left) & (lon < b.right)
            if not m.any():
                continue
            idx = np.nonzero(m)[0]
            rows = np.clip(((b.top - lat[idx]) / ds.res[1]).astype(np.int64), 0, ds.height - 1)
            cols = np.clip(((lon[idx] - b.left) / ds.res[0]).astype(np.int64), 0, ds.width - 1)
            order = np.argsort(rows)
            idx, rows, cols = idx[order], rows[order], cols[order]
            for r0 in range(0, ds.height, rows_per_block):
                sel = (rows >= r0) & (rows < r0 + rows_per_block)
                if not sel.any():
                    continue
                rmin = int(rows[sel].min())
                rmax = int(rows[sel].max())
                cmin = int(cols[sel].min())
                cmax = int(cols[sel].max())
                win = Window(cmin, rmin, cmax - cmin + 1, rmax - rmin + 1)
                block = ds.read(1, window=win)
                out[idx[sel]] = block[rows[sel] - rmin, cols[sel] - cmin]
    return out


def block_class_fractions(
    tiles: list[Path],
    classes: list[int],
    target_res: float,
    lat_top: float = 24.0,
    lon_left: float = 102.0,
    n_rows: int = 1600,
    n_cols: int = 800,
    rows_per_chunk_blocks: int = 4,
) -> dict[int, np.ndarray]:
    """Fraction of each class inside every target-grid block (e.g. 0.01°) from a 10 m categorical raster."""
    fr = {c: np.zeros((n_rows, n_cols), dtype=np.float32) for c in classes}
    cnt = np.zeros((n_rows, n_cols), dtype=np.float32)
    for p in tiles:
        with rasterio.open(p) as ds:
            b = ds.bounds
            k = int(round(target_res / ds.res[0]))  # source pixels per target block (e.g. 120)
            blocks_y = ds.height // k
            blocks_x = ds.width // k
            gr0 = int(round((lat_top - b.top) / target_res))
            gc0 = int(round((b.left - lon_left) / target_res))
            for by in range(0, blocks_y, rows_per_chunk_blocks):
                nb = min(rows_per_chunk_blocks, blocks_y - by)
                arr = ds.read(1, window=Window(0, by * k, blocks_x * k, nb * k))
                arr = arr.reshape(nb, k, blocks_x, k)
                for c in classes:
                    f = (arr == c).mean(axis=(1, 3), dtype=np.float32)
                    rr = slice(gr0 + by, gr0 + by + nb)
                    cc = slice(gc0, gc0 + blocks_x)
                    tr0, tr1 = max(rr.start, 0), min(rr.stop, n_rows)
                    tc0, tc1 = max(cc.start, 0), min(cc.stop, n_cols)
                    if tr1 <= tr0 or tc1 <= tc0:
                        continue
                    fr[c][tr0:tr1, tc0:tc1] = f[tr0 - rr.start : tr1 - rr.start, tc0 - cc.start : tc1 - cc.start]
                rr0, rr1 = max(gr0 + by, 0), min(gr0 + by + nb, n_rows)
                cc0, cc1 = max(gc0, 0), min(gc0 + blocks_x, n_cols)
                if rr1 > rr0 and cc1 > cc0:
                    cnt[rr0:rr1, cc0:cc1] = 1.0
    fr["_covered"] = cnt  # type: ignore[index]
    return fr


def block_mean_continuous(
    tiles: list[Path],
    target_res: float,
    lat_top: float = 24.0,
    lon_left: float = 102.0,
    n_rows: int = 1600,
    n_cols: int = 800,
    transform=None,
    rows_per_chunk_blocks: int = 4,
) -> np.ndarray:
    """Block mean of a continuous uint8 raster (e.g. Hansen treecover2000) on the target grid."""
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    for p in tiles:
        with rasterio.open(p) as ds:
            b = ds.bounds
            k = int(round(target_res / ds.res[0]))
            gr0 = int(round((lat_top - b.top) / target_res))
            gc0 = int(round((b.left - lon_left) / target_res))
            # only rows/cols that intersect the target grid
            by0 = max(0, -gr0)
            by1 = min(ds.height // k, n_rows - gr0)
            bx0 = max(0, -gc0)
            bx1 = min(ds.width // k, n_cols - gc0)
            if by1 <= by0 or bx1 <= bx0:
                continue
            for by in range(by0, by1, rows_per_chunk_blocks):
                nb = min(rows_per_chunk_blocks, by1 - by)
                arr = ds.read(1, window=Window(bx0 * k, by * k, (bx1 - bx0) * k, nb * k)).astype(np.float32)
                if transform is not None:
                    arr = transform(arr)
                arr = arr.reshape(nb, k, bx1 - bx0, k).mean(axis=(1, 3))
                out[gr0 + by : gr0 + by + nb, gc0 + bx0 : gc0 + bx1] = arr
    return out
