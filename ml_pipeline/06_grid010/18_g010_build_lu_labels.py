"""Grid 0.1° v5 — R0/R1: build the multi-sensor union label LU and an overlay feature cube on it (local CPU).

LU (train + primary evaluation label) = cell has >= 1 VIIRS point of type 0, confidence n/h, class forest OR wildland,
not industrial, on the Vietnam local day — from EVERY VIIRS sensor that flew that day
(S-NPP to 2026-11-02, NOAA-20 from 2018-04, NOAA-21 when available). n_sensor_label[t] = sensors that delivered data.

Overlay cube  data/v5/cube/feat_lu/  (FeatureStore(feat_dir=...) compatible):
  * fire-history state features recomputed on LU with the exact vnfire formulas (cube.py): ff_*, nb*_ff_*, days_since_ff,
    frp_7d_log, wild_*, agro_*, region_ff_rate_365d, label_valid_7d, + clim_ff / clim_ff_nb1 / clim_agro_nb2 (+ LOYO)
  * every other array (weather, all-sensor aux, ENSO, other climatologies) is hard-linked from data/v4/cube/feat (no copy)
  * y_fire.npy = LU, label_valid.npy = LU validity
Evaluation cubes  data/v5/cube/labels_lu/ : y_l0 (old label), y_lu, y_l3 (LU ∪ MODIS forest/wild), gfa_ign (Global Fire
  Atlas ignitions), n_sensor_label, plus press events mapped to cells (events_cells.parquet).
Options (v8, default off = the training-time build above, unchanged):
  G010_GAP_PATCH=1  replace the archive points of the (satellite, day) pairs in data/v4/interim/firms_sp_gap_patch_points.parquet
                    (FIRMS SP for the empty archive days 2026-07-30 .. 09-22, script 43) by those SP points
  G010_LU_TAG=_gap  write to data/v5/cube/feat_lu<TAG>/ and labels_lu<TAG>/ instead (keeps the training-time cubes intact)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.config import LABEL_START  # noqa: E402
from vnfire.features import cube as C  # noqa: E402
from vnfire.grid import cell_index_lookup, grid_id_010, neighbor_matrix, pixel_id_001  # noqa: E402

SRC = ROOT / "data" / "v4" / "cube" / "feat"
TAG = os.environ.get("G010_LU_TAG", "")
DST = ROOT / "data" / "v5" / "cube" / f"feat_lu{TAG}"
LAB = ROOT / "data" / "v5" / "cube" / f"labels_lu{TAG}"
INTERIM = ROOT / "data" / "v4" / "interim"
GFA = ROOT / "data" / "03_thermal_fire_detection" / "raw" / "gfa" / "SHP_ignitions.zip"
EVENTS = ROOT / "data" / "events" / "fire_events_vietnam.json"
RECOMPUTED = ["ff_cnt_1d", "ff_3d", "ff_7d", "ff_30d", "ff_rate_90d", "ff_rate_365d", "days_since_ff", "frp_7d_log",
              "nb1_ff_1d", "nb1_ff_7d", "nb1_ff_30d", "nb2_ff_7d", "nb2_ff_rate_365d", "wild_7d", "nb1_wild_30d",
              "agro_7d", "nb2_agro_7d", "nb2_agro_30d", "region_ff_rate_365d", "label_valid_7d"]
RECOMPUTED_CLIM = ["clim_ff", "clim_ff_nb1", "clim_agro_nb2"]


def log(m):
    print(f"[lu {time.strftime('%H:%M:%S')}] {m}", flush=True)


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def counts(points: pd.DataFrame, d_index: pd.Series, nD: int, nC: int, weight: str | None = None) -> np.ndarray:
    di = d_index.reindex(pd.to_datetime(points["vn_date"])).to_numpy()
    ok = ~np.isnan(di)
    a = np.zeros((nD, nC), np.float64)
    w = 1.0 if weight is None else points[weight].to_numpy(np.float64)[ok]
    np.add.at(a, (di[ok].astype(int), points["cell_idx"].to_numpy()[ok].astype(int)), w)
    return a


def main() -> None:
    t_all = time.time()
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "clim").mkdir(exist_ok=True)
    (DST / "clim_loyo").mkdir(exist_ok=True)
    LAB.mkdir(parents=True, exist_ok=True)
    meta = json.loads((SRC / "meta.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(np.load(SRC / "dates.npy"))
    g = C.load_grid().reset_index(drop=True)
    nD, nC = len(dates), len(g)
    d_index = pd.Series(np.arange(nD), index=dates)

    # ------------------------------------------------------------------ points (archive + NRT after the archive end)
    p = pd.read_parquet(INTERIM / "firms_points.parquet", columns=["satellite", "vn_date", "cell_idx", "pix_r", "pix_c", "fire_class", "frp"])
    nrt_path = INTERIM / "firms_nrt_points.parquet"
    if nrt_path.is_file():
        nrt = pd.read_parquet(nrt_path)
        last = p.groupby("satellite")["vn_date"].max()
        nrt = nrt[nrt["vn_date"] > nrt["satellite"].map(last).fillna(pd.Timestamp("1900-01-01"))]
        p = pd.concat([p, nrt[[c for c in p.columns if c in nrt.columns]]], ignore_index=True)
    if os.environ.get("G010_GAP_PATCH", "") == "1":
        gp = pd.read_parquet(INTERIM / "firms_sp_gap_patch_points.parquet", columns=list(p.columns))
        days = set(zip(gp["satellite"].astype(str), pd.to_datetime(gp["vn_date"])))
        drop = np.array([k in days for k in zip(p["satellite"].astype(str), pd.to_datetime(p["vn_date"]))])
        p = pd.concat([p[~drop], gp], ignore_index=True)
        log(f"gap patch: {int(drop.sum()):,} archive points replaced by {len(gp):,} SP points on {len(days)} (satellite, day) pairs")
    p["fire_class"] = p["fire_class"].astype(str)
    p = p[p["vn_date"] >= pd.Timestamp(LABEL_START)]
    sat = p["satellite"].astype(str).replace({"SNPP": "N", "Suomi NPP": "N", "J1": "N20", "NOAA-20": "N20", "1": "N20", "J2": "N21", "NOAA-21": "N21"})
    # NOAA-21 is NOT part of the trained v5/v5U label (S-NPP ∪ NOAA-20). Planned option only (G010_USE_N21=1): NOAA-21
    # replaces S-NPP (ended 2026-11-02) on days without S-NPP data, so the label would keep 2 sensors.
    if os.environ.get("G010_USE_N21", "") == "1":
        snpp_days = set(pd.to_datetime(p.loc[sat == "N", "vn_date"]).unique())
        drop21 = (sat == "N21") & pd.to_datetime(p["vn_date"]).isin(snpp_days)
    else:
        drop21 = sat == "N21"
    p, sat = p[~drop21], sat[~drop21]
    log(f"NOAA-21 points kept {int((sat == 'N21').sum()):,} (dropped {int(drop21.sum()):,}; G010_USE_N21={os.environ.get('G010_USE_N21', '0')})")
    n_sensor = np.zeros(nD, np.int8)
    for s in ("N", "N20", "N21"):
        di = d_index.reindex(pd.to_datetime(p.loc[sat == s, "vn_date"])).dropna().astype(int).to_numpy()
        has = np.bincount(di, minlength=nD) > 0
        n_sensor += has.astype(np.int8)
        log(f"sensor {s}: {int(has.sum())} days with data")
    valid = (dates >= pd.Timestamp(LABEL_START)) & (n_sensor > 0)
    fw = p["fire_class"].isin(["forest", "wildland"])
    ff_cnt = counts(p[fw], d_index, nD, nC).astype(np.float32)
    wild = (counts(p[p.fire_class == "wildland"], d_index, nD, nC) > 0).astype(np.float32)
    agro = (counts(p[p.fire_class == "agro"], d_index, nD, nC) > 0).astype(np.float32)
    frp = counts(p[fw], d_index, nD, nC, "frp").astype(np.float32)
    ff = (ff_cnt > 0).astype(np.float32)
    old_valid = np.load(SRC / "label_valid.npy")
    log(f"LU fire cell-days {int(ff[valid].sum()):,} vs old {int(np.load(SRC / 'y_fire.npy', mmap_mode='r')[old_valid].sum()):,}; "
        f"valid days {int(valid.sum())} (old {int(old_valid.sum())}); days with 2+ sensors {int((n_sensor >= 2).sum())}")

    # ------------------------------------------------------------------ fire-history features (vnfire cube.py formulas)
    vmask = valid.astype(np.float32)
    vdays = {w: C.roll_sum(vmask[:, None], w)[:, 0] for w in (7, 30, 90, 365)}
    adj1, adj2 = neighbor_matrix(1, g=g), neighbor_matrix(2, g=g)
    F: dict[str, np.ndarray] = {}
    F["ff_cnt_1d"] = np.log1p(ff_cnt)
    F["ff_3d"] = C.roll_sum(ff, 3)
    F["ff_7d"] = C.roll_sum(ff, 7)
    F["ff_30d"] = C.roll_sum(ff, 30)
    F["ff_rate_90d"] = C.roll_sum(ff, 90) / np.maximum(vdays[90], 1)[:, None]
    F["ff_rate_365d"] = C.roll_sum(ff, 365) / np.maximum(vdays[365], 1)[:, None]
    init = np.asarray(np.load(SRC / "days_since_ff.npy", mmap_mode="r")[0], np.float32) - 1  # same warm start as the old cube (days_since adds 1 on day 0)
    F["days_since_ff"] = C.days_since(ff > 0, cap=1000, init=init)
    F["frp_7d_log"] = np.log1p(C.roll_sum(frp, 7))
    F["nb1_ff_1d"] = C.spatial_sum(ff, adj1)
    F["nb1_ff_7d"] = C.spatial_sum(F["ff_7d"], adj1)
    F["nb1_ff_30d"] = C.spatial_sum(F["ff_30d"], adj1)
    F["nb2_ff_7d"] = C.spatial_sum(F["ff_7d"], adj2)
    F["nb2_ff_rate_365d"] = C.spatial_sum(F["ff_rate_365d"], adj2) / np.maximum(np.asarray(adj2.sum(axis=1)).ravel(), 1)[None, :]
    F["wild_7d"] = C.roll_sum(wild, 7)
    F["nb1_wild_30d"] = C.spatial_sum(C.roll_sum(wild, 30), adj1)
    F["agro_7d"] = C.roll_sum(agro, 7)
    F["nb2_agro_7d"] = C.spatial_sum(F["agro_7d"], adj2)
    F["nb2_agro_30d"] = C.spatial_sum(C.roll_sum(agro, 30), adj2)
    eco = g["ecoregion"].astype("category").cat.codes.to_numpy()
    reg = np.zeros((nD, nC), np.float32)
    ff365 = C.roll_sum(ff, 365)
    for e in np.unique(eco):
        m = eco == e
        reg[:, m] = (ff365[:, m].mean(axis=1) / np.maximum(vdays[365], 1))[:, None]
    F["region_ff_rate_365d"] = reg
    F["label_valid_7d"] = np.repeat((vdays[7] / 7.0)[:, None], nC, axis=1).astype(np.float32)
    assert set(F) == set(RECOMPUTED)
    for k, a in F.items():
        np.save(DST / f"{k}.npy", np.asarray(a, np.float32))
    log(f"{len(F)} fire-history features saved")

    clim_src = {"clim_ff": ff,
                "clim_ff_nb1": C.spatial_sum(ff, adj1) / np.maximum(np.asarray(adj1.sum(axis=1)).ravel(), 1)[None, :],
                "clim_agro_nb2": C.spatial_sum(agro, adj2) / np.maximum(np.asarray(adj2.sum(axis=1)).ravel(), 1)[None, :]}
    years = list(meta["clim_years"])
    for name, x in clim_src.items():
        mu, _ = C.doy_climatology(x, dates, years, half_window=10)
        np.save(DST / "clim" / f"{name}.npy", mu)
        loyo = np.zeros((len(years), 366, nC), np.float32)
        for i, y in enumerate(years):
            loyo[i], _ = C.doy_climatology(x, dates, [yy for yy in years if yy != y], half_window=10)
        np.save(DST / "clim_loyo" / f"{name}.npy", loyo)
    log("climatologies saved")

    # ------------------------------------------------------------------ links for everything else, targets, meta
    nlink = 0
    for src in SRC.glob("*.npy"):
        if src.stem in RECOMPUTED or src.stem in ("y_fire", "label_valid"):
            continue
        link(src, DST / src.name)
        nlink += 1
    for sub in ("clim", "clim_loyo"):
        for src in (SRC / sub).glob("*.npy"):
            if src.stem not in RECOMPUTED_CLIM:
                link(src, DST / sub / src.name)
    for f in ("state_last.npz",):
        if (SRC / f).is_file():
            link(SRC / f, DST / f)
    np.save(DST / "y_fire.npy", ff.astype(np.int8))
    np.save(DST / "label_valid.npy", valid)
    meta2 = dict(meta, built_at_vn=pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat(), label="LU: VIIRS all sensors, forest+wildland",
                 source_cube=str(SRC.relative_to(ROOT)), recomputed=RECOMPUTED + RECOMPUTED_CLIM)
    (DST / "meta.json").write_text(json.dumps(meta2, indent=2), encoding="utf-8")
    log(f"overlay cube ready: {len(RECOMPUTED)} recomputed + {nlink} linked arrays -> {DST}")

    # ------------------------------------------------------------------ evaluation cubes
    np.save(LAB / "y_l0.npy", np.load(SRC / "y_fire.npy"))
    np.save(LAB / "label_valid_l0.npy", old_valid)
    np.save(LAB / "y_lu.npy", ff.astype(np.int8))
    np.save(LAB / "n_sensor_label.npy", n_sensor)
    m = pd.read_parquet(INTERIM / "modis_points.parquet")
    m = m[m["vn_date"] >= pd.Timestamp(LABEL_START)]
    lk = p.groupby(["pix_r", "pix_c"])["fire_class"].agg(lambda s: s.value_counts().index[0]).rename("cls").reset_index()
    m["pix_r"], m["pix_c"] = pixel_id_001(m["latitude"].to_numpy(), m["longitude"].to_numpy())
    m = m.merge(lk, on=["pix_r", "pix_c"], how="left")
    mod = counts(m[m["cls"].isin(["forest", "wildland"])], d_index, nD, nC) > 0
    np.save(LAB / "y_l3.npy", ((ff > 0) | mod).astype(np.int8))

    import geopandas as gpd

    lut = cell_index_lookup()
    rows = []
    for y in range(2012, dates[-1].year + 1):
        try:
            gg = gpd.read_file(f"zip://{GFA.as_posix()}!GFA_v20260408_ignitions_{y}.shp", bbox=(102, 8, 110, 24), ignore_geometry=True)
        except Exception:  # noqa: BLE001
            continue
        gg["cell_idx"] = pd.Series(grid_id_010(gg["lat"].to_numpy(), gg["lon"].to_numpy())).map(lut).to_numpy()
        rows.append(gg[gg["cell_idx"].notna()][["start_date", "cell_idx", "size"]])
    G = pd.concat(rows, ignore_index=True).assign(vn_date=lambda d: pd.to_datetime(d["start_date"]))
    np.save(LAB / "gfa_ign.npy", (counts(G, d_index, nD, nC) > 0).astype(np.int8))
    gfa_last = str(G["vn_date"].max().date())

    ev = json.loads(EVENTS.read_text(encoding="utf-8"))["events"]
    E = pd.DataFrame([{k: e.get(k) for k in ("id", "date_start", "date_end", "lat", "lon", "level", "province")} for e in ev]).dropna(subset=["lat", "lon"])
    E["cell_idx"] = pd.Series(grid_id_010(E["lat"].to_numpy(float), E["lon"].to_numpy(float))).map(lut).to_numpy()
    E = E[E["cell_idx"].notna()].astype({"cell_idx": int})
    E["t_start"] = d_index.reindex(pd.to_datetime(E["date_start"])).to_numpy()
    E.to_parquet(LAB / "events_cells.parquet", index=False)
    info = {"lu_cell_days": int(ff[valid].sum()), "valid_days": int(valid.sum()), "days_2plus_sensors": int((n_sensor >= 2).sum()),
            "l3_cell_days": int(((ff > 0) | mod)[valid].sum()), "gfa_cell_days": int(np.load(LAB / "gfa_ign.npy").sum()), "gfa_last": gfa_last,
            "press_events_in_grid": int(len(E)), "press_levels": E["level"].value_counts().to_dict(), "elapsed_s": round(time.time() - t_all)}
    (LAB / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(f"evaluation cubes -> {LAB}: {info}")


if __name__ == "__main__":
    main()
