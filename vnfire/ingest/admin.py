"""Province name for every 0.10° cell (GADM 4.1 level-1, 63 provinces as of the GADM release).

Note: since 1 July 2025 Vietnam merged its provinces into 34 units; GADM still carries the 63 pre-merger names,
which are kept here because all historical statistics (2012–2025) refer to them.
"""

from __future__ import annotations

import zipfile

import geopandas as gpd
import pandas as pd

from vnfire.config import GADM_L1_ZIP, V4_STATIC
from vnfire.grid import load_grid


def build() -> pd.DataFrame:
    with zipfile.ZipFile(GADM_L1_ZIP) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".json"))
        with zf.open(name) as f:
            prov = gpd.read_file(f)
    g = load_grid()
    pts = gpd.GeoDataFrame(g[["grid_id"]], geometry=gpd.points_from_xy(g["lon_center"], g["lat_center"]), crs="EPSG:4326")
    j = gpd.sjoin(pts, prov[["NAME_1", "geometry"]], how="left", predicate="within")
    j = j.drop_duplicates("grid_id")
    miss = j["NAME_1"].isna()
    if miss.any():  # coastal centres just outside polygons -> nearest province
        near = gpd.sjoin_nearest(pts[pts["grid_id"].isin(j.loc[miss, "grid_id"])].to_crs(3405), prov[["NAME_1", "geometry"]].to_crs(3405), how="left")
        j.loc[miss, "NAME_1"] = j.loc[miss, "grid_id"].map(near.drop_duplicates("grid_id").set_index("grid_id")["NAME_1"])
    out = j[["grid_id", "NAME_1"]].rename(columns={"NAME_1": "province"})
    # GADM writes "NghệAn" -> "Nghệ An"
    def _space(name: str) -> str:
        chars = []
        for i, ch in enumerate(name):
            if i and ch.isupper() and name[i - 1].islower():
                chars.append(" ")
            chars.append(ch)
        return "".join(chars)

    out["province"] = out["province"].astype(str).map(_space)
    V4_STATIC.mkdir(parents=True, exist_ok=True)
    out.to_parquet(V4_STATIC / "cell_province.parquet", index=False)
    return out


if __name__ == "__main__":
    o = build()
    print(o["province"].value_counts().head(), o["province"].isna().sum())
