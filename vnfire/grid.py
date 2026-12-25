"""0.10° base grid (2,793 mainland cells, ERA5-Land native points) and 0.01° pixel helpers."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from vnfire.config import GRID_010_TABLE


@lru_cache(maxsize=1)
def load_grid() -> pd.DataFrame:
    """Canonical cell table sorted by grid_id (row order == cube column order)."""
    g = pd.read_parquet(GRID_010_TABLE)
    g = g.sort_values("grid_id").reset_index(drop=True)
    g["lat_center"] = g["lat_center"].astype(np.float64).round(2)
    g["lon_center"] = g["lon_center"].astype(np.float64).round(2)
    g["cell_idx"] = np.arange(len(g), dtype=np.int32)
    return g


def grid_id_010(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Snap points to the 0.10° cell id ``VN_010_LLLL_LLLLL`` (centres on 0.1° multiples)."""
    la = np.round(np.asarray(lat, dtype=np.float64) * 10.0) / 10.0
    lo = np.round(np.asarray(lon, dtype=np.float64) * 10.0) / 10.0
    li = np.round(la * 100).astype(np.int64)
    oi = np.round(lo * 100).astype(np.int64)
    return np.char.add(
        np.char.add("VN_010_", np.char.zfill(li.astype(str), 4)), np.char.add("_", np.char.zfill(oi.astype(str), 5))
    )


def cell_index_lookup() -> dict[str, int]:
    g = load_grid()
    return dict(zip(g["grid_id"].tolist(), g["cell_idx"].tolist()))


def neighbor_matrix(radius: int = 1, include_self: bool = False, g: pd.DataFrame | None = None):
    """Sparse (n_cells x n_cells) adjacency for a (2r+1)x(2r+1) Queen neighbourhood on the 0.10° grid."""
    from scipy.sparse import csr_matrix

    g = load_grid() if g is None else g
    li = np.round(g["lat_center"].to_numpy() * 10).astype(int)
    oi = np.round(g["lon_center"].to_numpy() * 10).astype(int)
    pos = {(a, b): i for i, (a, b) in enumerate(zip(li, oi))}
    rows, cols = [], []
    for i, (a, b) in enumerate(zip(li, oi)):
        for da in range(-radius, radius + 1):
            for db in range(-radius, radius + 1):
                if da == 0 and db == 0 and not include_self:
                    continue
                j = pos.get((a + da, b + db))
                if j is not None:
                    rows.append(i)
                    cols.append(j)
    n = len(g)
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))


def pixel_id_001(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integer pixel indices on the 0.01° grid (row from 24.0°N southward, col from 102.0°E)."""
    r = np.floor((24.0 - np.asarray(lat, dtype=np.float64)) / 0.01).astype(np.int32)
    c = np.floor((np.asarray(lon, dtype=np.float64) - 102.0) / 0.01).astype(np.int32)
    return r, c
