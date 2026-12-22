"""FIRMS active-fire points -> consistent daily labels on Vietnam local dates.

Label design (fixes legacy issues L6/L7):
  * **One VIIRS 375 m sensor per day**: S-NPP (Jan 2012 -> 2026-11-02, when NASA ended S-NPP fire production),
    NOAA-20 on days S-NPP has no data, NOAA-21 last. Never *summing* sensors avoids the label drift of 2018/2023
    (more overpasses = more detections). Days without data from any sensor are invalid (not "no fire").
  * `type == 0` (presumed vegetation fire; static industrial sources = type 2 are dropped) and confidence != low.
  * Local time: acq_date/acq_time are UTC -> converted to Vietnam time (+7h) **before** taking the date.
    (The S-NPP night overpass ~01:30 VN belongs to the next UTC date otherwise.)
  * Land cover at the *point* (ESA WorldCover 10 m 2021 + Hansen GFC treecover2000):
        forest   : tree cover (10), mangrove (95), or shrub/grass (20/30) with Hansen treecover2000 >= 30 %
        wildland : other natural vegetation (20, 30, 90)
        agro     : cropland (40)  -> "đốt đồng / đốt rơm rạ" activity feature
        other    : built-up, bare, water, etc.
  * Static negative sources from configs/regions_vn.yaml (power plants, steel works...) are removed.

Outputs:
  data/v4/interim/firms_points.parquet        (one row per point, with class, cell, 0.01° pixel)
  data/v4/cube/labels/{fire_forest,fire_wild,fire_agro,fire_any_sensor}.npy  (int16 counts, [days, cells])
  data/v4/cube/labels/frp_forest.npy          (float32)
  data/v4/cube/labels/label_valid.npy         (bool [days]; False before S-NPP or after last data)
  data/v4/cube/labels/aux_viirs_all.npy, aux_modis.npy, aux_n_viirs.npy, aux_n_modis.npy  (v4.2 auxiliary features)

Auxiliary "all sensors" features (v4.2, features only — never labels):
  * aux_viirs_all: VIIRS detections of *every* sensor (S-NPP + NOAA-20 + NOAA-21) and every land cover except static
    industrial sources; aux_modis: MODIS Terra + Aqua (type 0, confidence >= 30).
  * Their day is the **as-of day ending 17:00 Vietnam time**: a detection at or after 17:00 VN counts for the next
    day (MODIS Terra passes ~22:30 VN, after the 17:00 as-of cut-off) -> no information after the as-of moment.
  * aux_n_viirs / aux_n_modis: number of sensors that delivered any detection over Vietnam that day, so the model
    can account for the changing satellite constellation (1 VIIRS before 2018, 2 after; S-NPP ended 2026-11).
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd
import yaml

from vnfire.config import LABEL_START, MODIS_RAW, REGIONS_YAML, V4_CUBE, V4_INTERIM, V4_RAW, V4_STATIC, VIIRS_RAW
from vnfire.grid import cell_index_lookup, grid_id_010, pixel_id_001
from vnfire.ingest.rasters import hansen_tiles, sample_points, worldcover_tiles

LABEL_DIR = V4_CUBE / "labels"
POINTS_PATH = V4_INTERIM / "firms_points.parquet"

WC_FOREST = {10, 95}
WC_WILD = {20, 30, 90}
WC_AGRO = {40}


def to_vn_datetime(acq_date: pd.Series, acq_time: pd.Series) -> pd.Series:
    hhmm = acq_time.astype(str).str.strip().str.zfill(4)
    utc = pd.to_datetime(acq_date.astype(str) + " " + hhmm.str[:2] + ":" + hhmm.str[2:], format="%Y-%m-%d %H:%M")
    return utc + pd.Timedelta(hours=7)


def negative_source_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    cfg = yaml.safe_load(REGIONS_YAML.read_text(encoding="utf-8")) or {}
    m = np.zeros(len(lat), dtype=bool)
    for s in cfg.get("confirmed_negative_sources", []) or []:
        r = float(s.get("radius_km", 3.0))
        dy = (lat - float(s["lat"])) * 111.0
        dx = (lon - float(s["lon"])) * 111.0 * math.cos(math.radians(float(s["lat"])))
        m |= (dx * dx + dy * dy) <= r * r
    return m


def classify_points(df: pd.DataFrame) -> pd.DataFrame:
    t0 = time.perf_counter()
    lat = df["latitude"].to_numpy()
    lon = df["longitude"].to_numpy()
    wc = sample_points(worldcover_tiles(), lat, lon, fill=0)
    tc = sample_points(hansen_tiles("treecover2000"), lat, lon, fill=0)
    df["wc_class"] = wc
    df["treecover2000"] = tc
    forest = np.isin(wc, list(WC_FOREST)) | (np.isin(wc, [20, 30]) & (tc >= 30))
    wild = np.isin(wc, list(WC_WILD)) & ~forest
    agro = np.isin(wc, list(WC_AGRO))
    cls = np.full(len(df), "other", dtype=object)
    cls[agro] = "agro"
    cls[wild] = "wildland"
    cls[forest] = "forest"
    neg = negative_source_mask(lat, lon)
    cls[neg] = "industrial"
    df["fire_class"] = pd.Categorical(cls, categories=["forest", "wildland", "agro", "other", "industrial"])
    print(f"[firms] land-cover classification of {len(df):,} points in {time.perf_counter()-t0:.0f}s", flush=True)
    return df


def qc_points(v: pd.DataFrame) -> pd.DataFrame:
    """FIRMS VIIRS quality control + Vietnam local date (shared by the archive and the NRT feed)."""
    v = v.copy()
    v["satellite"] = v["satellite"].astype(str).str.strip()
    v["confidence"] = v["confidence"].astype(str).str.strip().str.lower()
    v = v[v["confidence"] != "l"]
    t = pd.to_numeric(v["type"], errors="coerce") if "type" in v.columns else pd.Series(np.nan, index=v.index)
    v = v[(t.isna()) | (t == 0)]  # NRT has no 'type' -> keep, static sources removed by negative mask
    v = v.drop_duplicates(["latitude", "longitude", "acq_date", "acq_time", "satellite"])
    dt_vn = to_vn_datetime(v["acq_date"], v["acq_time"])
    v = v.assign(vn_datetime=dt_vn, vn_date=dt_vn.dt.normalize())
    v = v.drop(columns=[c for c in ("acq_date", "acq_time", "type") if c in v.columns]).reset_index(drop=True)
    return v


def load_viirs_points(nrt_extra: pd.DataFrame | None = None) -> pd.DataFrame:
    cols = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence", "frp", "daynight", "type", "bright_ti4"]
    v = pd.read_parquet(VIIRS_RAW, columns=cols)
    if nrt_extra is not None and len(nrt_extra):
        v = pd.concat([v, nrt_extra[[c for c in cols if c in nrt_extra.columns]]], ignore_index=True)
    return qc_points(v)


def build(nrt_extra: pd.DataFrame | None = None) -> pd.DataFrame:
    V4_INTERIM.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    v = load_viirs_points(nrt_extra)
    print(f"[firms] {len(v):,} VIIRS points after QC ({v['satellite'].value_counts().to_dict()})", flush=True)

    v = _locate(v)
    v = classify_points(v)
    v.to_parquet(POINTS_PATH, index=False)
    print(f"[firms] saved points -> {POINTS_PATH} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return v


def _locate(v: pd.DataFrame) -> pd.DataFrame:
    gid = grid_id_010(v["latitude"].to_numpy(), v["longitude"].to_numpy())
    v["cell_idx"] = pd.Series(gid).map(cell_index_lookup()).fillna(-1).astype(np.int32).to_numpy()
    v = v[v["cell_idx"] >= 0].reset_index(drop=True)
    pr, pc = pixel_id_001(v["latitude"].to_numpy(), v["longitude"].to_numpy())
    v["pix_r"], v["pix_c"] = pr, pc
    return v


# ----------------------------------------------------------------------------- near-real-time feed (daily ops)
NRT_DIR = V4_RAW / "firms_nrt"
NRT_POINTS_PATH = V4_INTERIM / "firms_nrt_points.parquet"
# S-NPP active-fire production ended 2026-11-02 13:00 UTC (NASA FIRMS); NOAA-20 / NOAA-21 continue.
NRT_SOURCES = {"VIIRS_SNPP_NRT": "N", "VIIRS_NOAA20_NRT": "N20", "VIIRS_NOAA21_NRT": "N21"}
PUBLIC_7D = {  # no-key fallback (FIRMS public 7-day regional files)
    "VIIRS_SNPP_NRT": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_SouthEast_Asia_7d.csv",
    "VIIRS_NOAA20_NRT": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_SouthEast_Asia_7d.csv",
    "VIIRS_NOAA21_NRT": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_SouthEast_Asia_7d.csv",
}


def fetch_nrt(day_range: int = 5, end_date: str | None = None, sources: dict | None = None,
              public: dict | None = None) -> pd.DataFrame:
    """Download ``day_range`` (<=5) days of VIIRS NRT detections over Vietnam (MAP_KEY from FIRMS_MAP_KEY).
    end_date=None -> the most recent days; otherwise the window [end_date - day_range + 1, end_date] (UTC dates)."""
    import io
    import os

    import requests

    key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    NRT_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    sources = NRT_SOURCES if sources is None else sources
    public = PUBLIC_7D if public is None else public
    for src, sat in sources.items():
        if key:
            url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/102,8,110,24/{day_range}"
            if end_date:
                start = (pd.Timestamp(end_date) - pd.Timedelta(days=day_range - 1)).date()
                url += f"/{start}"
        else:
            url = public[src]
        df = None
        for attempt in range(5):
            try:
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                txt = r.text
                if not txt.startswith("latitude"):
                    raise RuntimeError(txt[:200])
                df = pd.read_csv(io.StringIO(txt))
                break
            except Exception as exc:  # noqa: BLE001
                msg = str(exc).replace(key, "***") if key else str(exc)  # never print the MAP_KEY (it is in the URL)
                print(f"[firms-nrt] {src} attempt {attempt+1}: {msg[:120]}", flush=True)
                time.sleep(30 * (attempt + 1))
        if df is None:
            continue
        df = df[(df["latitude"].between(8, 24)) & (df["longitude"].between(102, 110))]
        if sat is not None:
            df["satellite"] = sat
        df["firms_source"] = src
        frames.append(df)
        print(f"[firms-nrt] {src}: {len(df)} detections ({'API key' if key else 'public 7-day file'})", flush=True)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    stamp = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").strftime("%Y%m%d_%H%M")
    prefix = "modis_nrt" if sources is MODIS_NRT_SOURCES else "firms_nrt"
    out.to_csv(NRT_DIR / f"{prefix}_{stamp}_{end_date or 'latest'}.csv", index=False)
    return out


def backfill_nrt(start: str, end: str | None = None) -> pd.DataFrame:
    """Fill the gap between the archive file and today in 5-day API windows (needs FIRMS_MAP_KEY)."""
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).normalize()
    frames = []
    d = pd.Timestamp(start) + pd.Timedelta(days=4)
    while d - pd.Timedelta(days=4) <= end_ts:
        frames.append(fetch_nrt(5, str(min(d, end_ts).date())))
        d += pd.Timedelta(days=5)
        time.sleep(2)
    raw = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame()
    return append_nrt(raw)


def _class_lookup() -> pd.DataFrame | None:
    """Pixel (0.01°) -> majority land-cover class of historical, exactly classified points."""
    if not POINTS_PATH.is_file():
        return None
    h = pd.read_parquet(POINTS_PATH, columns=["pix_r", "pix_c", "fire_class"])
    h["fire_class"] = h["fire_class"].astype(str)
    return (h.groupby(["pix_r", "pix_c"])["fire_class"].agg(lambda s: s.value_counts().index[0]).rename("lk_class").reset_index())


def classify_nrt(v: pd.DataFrame) -> pd.DataFrame:
    """Exact point classification when the 10 m rasters are present, else historical pixel majority, else 1 km cover."""
    try:
        if worldcover_tiles() and hansen_tiles("treecover2000"):
            return classify_points(v)
    except Exception as exc:  # noqa: BLE001
        print(f"[firms-nrt] raster classification unavailable ({str(exc)[:80]}) -> lookup", flush=True)
    cls = pd.Series("other", index=v.index, dtype=object)
    lk = _class_lookup()
    if lk is not None:
        m = v[["pix_r", "pix_c"]].merge(lk, on=["pix_r", "pix_c"], how="left")["lk_class"]
        cls[m.notna().to_numpy()] = m[m.notna()].to_numpy()
    px_path = V4_STATIC / "pixels_1km.parquet"
    todo = cls.eq("other")
    if todo.any() and px_path.is_file():
        px = pd.read_parquet(px_path)
        need = [c for c in ("pix_r", "pix_c", "wc_tree", "wc_mangrove", "wc_shrub", "wc_grass", "wc_crop", "treecover2000") if c in px.columns]
        m = v.loc[todo, ["pix_r", "pix_c"]].merge(px[need], on=["pix_r", "pix_c"], how="left")
        m = m.fillna(0.0)
        tree = m["wc_tree"] + (m["wc_mangrove"] if "wc_mangrove" in m else 0.0)
        shrub_grass = m["wc_shrub"] + m["wc_grass"]
        forest = (tree >= 0.5) | ((shrub_grass >= 0.5) & (m["treecover2000"] >= 30))
        wild = shrub_grass >= 0.5
        agro = m["wc_crop"] >= 0.5
        c2 = np.where(forest, "forest", np.where(wild, "wildland", np.where(agro, "agro", "other")))
        cls[todo.to_numpy()] = c2
    neg = negative_source_mask(v["latitude"].to_numpy(), v["longitude"].to_numpy())
    cls[neg] = "industrial"
    v["fire_class"] = pd.Categorical(cls, categories=["forest", "wildland", "agro", "other", "industrial"])
    return v


def append_nrt(raw: pd.DataFrame) -> pd.DataFrame:
    """QC + locate + classify new NRT detections and merge them (exact de-duplication) into the NRT store."""
    if raw is None or raw.empty:
        return pd.read_parquet(NRT_POINTS_PATH) if NRT_POINTS_PATH.is_file() else pd.DataFrame()
    keep = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence", "frp", "daynight", "bright_ti4"]
    v = qc_points(raw[[c for c in keep if c in raw.columns]])
    v = _locate(v)
    v = classify_nrt(v)
    if NRT_POINTS_PATH.is_file():
        old = pd.read_parquet(NRT_POINTS_PATH)
        v = pd.concat([old, v], ignore_index=True)
    v["fire_class"] = pd.Categorical(v["fire_class"].astype(str), categories=["forest", "wildland", "agro", "other", "industrial"])
    v = v.drop_duplicates(["latitude", "longitude", "vn_datetime", "satellite"]).reset_index(drop=True)
    V4_INTERIM.mkdir(parents=True, exist_ok=True)
    v.to_parquet(NRT_POINTS_PATH, index=False)
    print(f"[firms-nrt] NRT store: {len(v):,} points, last VN date {v['vn_date'].max().date()}", flush=True)
    return v


def combined_points() -> pd.DataFrame:
    """Archive points + NRT points strictly after the archive's last day for that satellite (no double counting)."""
    pts = pd.read_parquet(POINTS_PATH)
    if not NRT_POINTS_PATH.is_file():
        return pts
    nrt = pd.read_parquet(NRT_POINTS_PATH)
    last = pts.groupby("satellite")["vn_date"].max()
    cut = nrt["satellite"].map(last).fillna(pd.Timestamp("1900-01-01"))
    add = nrt[nrt["vn_date"] > cut]
    cols = [c for c in pts.columns if c in add.columns]
    out = pd.concat([pts, add[cols]], ignore_index=True)
    out["fire_class"] = pd.Categorical(out["fire_class"].astype(str), categories=["forest", "wildland", "agro", "other", "industrial"])
    return out


# ----------------------------------------------------------------------------- MODIS (auxiliary features, v4.2)
MODIS_POINTS_PATH = V4_INTERIM / "modis_points.parquet"
MODIS_NRT_PATH = V4_INTERIM / "modis_nrt_points.parquet"
MODIS_NRT_SOURCES = {"MODIS_NRT": None}  # satellite column comes from the file (A / T)
MODIS_PUBLIC_7D = {"MODIS_NRT": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_SouthEast_Asia_7d.csv"}
AUX_CUTOFF_HOUR = 17  # as-of moment (Vietnam time): later detections belong to the next feature day
_MODIS_SAT = {"A": "Aqua", "AQUA": "Aqua", "T": "Terra", "TERRA": "Terra"}


def qc_modis(m: pd.DataFrame) -> pd.DataFrame:
    """MODIS C6.1: presumed vegetation fire (type 0 when present), confidence >= 30, Vietnam local time, in a cell."""
    m = m.copy()
    m["satellite"] = m["satellite"].astype(str).str.strip().str.upper().map(_MODIS_SAT).fillna(m["satellite"].astype(str))
    conf = pd.to_numeric(m["confidence"], errors="coerce")
    m = m[conf >= 30]
    if "type" in m.columns:
        t = pd.to_numeric(m["type"], errors="coerce")
        m = m[t.isna() | (t == 0)]
    m = m.drop_duplicates(["latitude", "longitude", "acq_date", "acq_time", "satellite"])
    dt_vn = to_vn_datetime(m["acq_date"], m["acq_time"])
    m = m.assign(vn_datetime=dt_vn, vn_date=dt_vn.dt.normalize())
    m = m[~negative_source_mask(m["latitude"].to_numpy(), m["longitude"].to_numpy())]
    m = _locate(m.reset_index(drop=True))
    return m[["latitude", "longitude", "satellite", "frp", "vn_datetime", "vn_date", "cell_idx"]].reset_index(drop=True)


def build_modis() -> pd.DataFrame | None:
    if not MODIS_RAW.is_file():
        print(f"[modis] archive not found ({MODIS_RAW}) -> MODIS features will be zero", flush=True)
        return None
    m = qc_modis(pd.read_parquet(MODIS_RAW))
    V4_INTERIM.mkdir(parents=True, exist_ok=True)
    m.to_parquet(MODIS_POINTS_PATH, index=False)
    print(f"[modis] {len(m):,} MODIS points in cells ({m['satellite'].value_counts().to_dict()}), "
          f"{m['vn_date'].min().date()} -> {m['vn_date'].max().date()}", flush=True)
    return m


def append_modis_nrt(raw: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_parquet(MODIS_NRT_PATH) if MODIS_NRT_PATH.is_file() else pd.DataFrame()
    if raw is None or raw.empty:
        return old
    m = qc_modis(raw)
    m = pd.concat([old, m], ignore_index=True).drop_duplicates(["latitude", "longitude", "vn_datetime", "satellite"])
    V4_INTERIM.mkdir(parents=True, exist_ok=True)
    m.to_parquet(MODIS_NRT_PATH, index=False)
    print(f"[modis-nrt] store: {len(m):,} points, last VN date {m['vn_date'].max().date()}", flush=True)
    return m


def backfill_modis_nrt(start: str, end: str | None = None) -> pd.DataFrame:
    """MODIS NRT in 5-day API windows from ``start`` (needs FIRMS_MAP_KEY; without it only the last 7 days exist)."""
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).normalize()
    frames = []
    d = pd.Timestamp(start) + pd.Timedelta(days=4)
    while d - pd.Timedelta(days=4) <= end_ts:
        frames.append(fetch_nrt(5, str(min(d, end_ts).date()), sources=MODIS_NRT_SOURCES, public=MODIS_PUBLIC_7D))
        d += pd.Timedelta(days=5)
        time.sleep(2)
    raw = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame()
    return append_modis_nrt(raw)


def combined_modis() -> pd.DataFrame | None:
    """MODIS archive + NRT strictly after the archive's last day per satellite (None if no MODIS at all)."""
    if not MODIS_POINTS_PATH.is_file() and MODIS_RAW.is_file():
        build_modis()
    parts = [pd.read_parquet(x) for x in (MODIS_POINTS_PATH,) if x.is_file()]
    arch = parts[0] if parts else None
    nrt = pd.read_parquet(MODIS_NRT_PATH) if MODIS_NRT_PATH.is_file() else None
    if arch is None:
        return nrt
    if nrt is None or nrt.empty:
        return arch
    last = arch.groupby("satellite")["vn_date"].max()
    cut = nrt["satellite"].map(last).fillna(pd.Timestamp("1900-01-01"))
    return pd.concat([arch, nrt[nrt["vn_date"] > cut]], ignore_index=True)


def _feature_day_index(vn_datetime: pd.Series, d_index: pd.Series) -> np.ndarray:
    fd = (pd.to_datetime(vn_datetime) + pd.Timedelta(hours=24 - AUX_CUTOFF_HOUR)).dt.normalize()
    return d_index.reindex(fd).to_numpy()


def rasterize_aux(dates: pd.DatetimeIndex, n_cells: int, viirs: pd.DataFrame, modis: pd.DataFrame | None, label_dir) -> None:
    """All-sensor detection counts per (feature day ending 17:00 VN, cell) + sensors-per-day (auxiliary features)."""
    d_index = pd.Series(np.arange(len(dates)), index=dates)
    out: dict[str, np.ndarray] = {}
    for key, pts, keep in (("viirs", viirs, None), ("modis", modis, None)):
        cnt = np.zeros((len(dates), n_cells), dtype=np.float64)
        nsat = np.zeros(len(dates), dtype=np.int8)
        if pts is not None and len(pts):
            if "fire_class" in pts.columns:
                pts = pts[pts["fire_class"].astype(str) != "industrial"]
            when = pts["vn_datetime"] if "vn_datetime" in pts.columns else pd.to_datetime(pts["vn_date"]) + pd.Timedelta(hours=12)
            di = _feature_day_index(when, d_index)
            ok = ~np.isnan(di)
            di = di[ok].astype(np.int64)
            ce = pts["cell_idx"].to_numpy()[ok]
            np.add.at(cnt, (di, ce), 1.0)
            sat = pts["satellite"].astype(str).to_numpy()[ok]
            for sname in np.unique(sat):
                nsat += (np.bincount(di[sat == sname], minlength=len(dates)) > 0).astype(np.int8)
        out[f"aux_{'viirs_all' if key == 'viirs' else 'modis'}"] = np.minimum(cnt, 32000).astype(np.int16)
        out[f"aux_n_{key}"] = nsat
    for k, a in out.items():
        np.save(label_dir / f"{k}.npy", a)
    nv, nm = out["aux_n_viirs"], out["aux_n_modis"]
    print(f"[firms] aux features: VIIRS all-sensor points={int(out['aux_viirs_all'].sum()):,}, MODIS points={int(out['aux_modis'].sum()):,}, "
          f"days with 0/1/2+ VIIRS sensors={int((nv == 0).sum())}/{int((nv == 1).sum())}/{int((nv >= 2).sum())}, "
          f"MODIS last day with data={dates[np.nonzero(nm)[0].max()].date() if nm.any() else None}", flush=True)


def rasterize_labels(dates: pd.DatetimeIndex, n_cells: int, points: pd.DataFrame | None = None,
                     label_dir=None, modis="auto") -> None:
    """Daily count cubes aligned with the weather cube dates."""
    if points is None:
        points = combined_points()
    label_dir = LABEL_DIR if label_dir is None else label_dir
    label_dir.mkdir(parents=True, exist_ok=True)
    d_index = pd.Series(np.arange(len(dates)), index=dates)
    di = d_index.reindex(points["vn_date"]).to_numpy()
    ok = ~np.isnan(di)
    p = points[ok].copy()
    p["di"] = di[ok].astype(np.int64)
    sat = p["satellite"].astype(str)
    is_n = sat.isin(["N", "SNPP", "Suomi NPP"]).to_numpy()
    is_20 = sat.isin(["N20", "J1", "NOAA-20", "1"]).to_numpy()
    di_np = p["di"].to_numpy()
    cnt_n = np.bincount(di_np[is_n], minlength=len(dates))
    cnt_20 = np.bincount(di_np[is_20], minlength=len(dates))
    is_21 = sat.isin(["N21", "J2", "NOAA-21"]).to_numpy()
    cnt_21 = np.bincount(di_np[is_21], minlength=len(dates))
    # Primary sensor per day: S-NPP; on days S-NPP delivered nothing (outages such as 2022-07, and permanently from
    # 2026-11-02 when NASA ended S-NPP fire production) use NOAA-20 (same VIIRS instrument, ~50 min later orbit,
    # 2019-2025 count ratio S-NPP/NOAA-20 = 0.99), then NOAA-21.
    use20 = (cnt_n == 0) & (cnt_20 > 0)
    use21 = (cnt_n == 0) & (cnt_20 == 0) & (cnt_21 > 0)
    sensor = np.where(cnt_n > 0, 1, np.where(use20, 2, np.where(use21, 3, 0))).astype(np.int8)  # 0 none,1 N,2 N20,3 N21
    primary = pd.Series((is_n & (sensor[di_np] == 1)) | (is_20 & use20[di_np]) | (is_21 & use21[di_np]), index=p.index)

    def count(mask: pd.Series, weight: str | None = None, dtype=np.int16) -> np.ndarray:
        arr = np.zeros((len(dates), n_cells), dtype=np.float64)
        sub = p[mask]
        w = sub[weight].to_numpy(dtype=np.float64) if weight else None
        np.add.at(arr, (sub["di"].to_numpy(), sub["cell_idx"].to_numpy()), 1.0 if w is None else w)
        return arr.astype(dtype)

    fc = p["fire_class"].astype(str)
    out = {
        "fire_forest": count(primary & (fc == "forest")),
        "fire_wild": count(primary & (fc == "wildland")),
        "fire_agro": count(primary & (fc == "agro")),
        "fire_any_sensor": count(fc.isin(["forest", "wildland"])),  # all sensors (auxiliary feature only)
        "frp_forest": count(primary & (fc == "forest"), "frp", np.float32),
    }
    # A day is a valid label day only if the primary sensor actually delivered data over Vietnam that day:
    # days with no detections from any VIIRS sensor (archive gaps such as August 2026) are NOT "no fire" days.
    valid = (dates >= pd.Timestamp(LABEL_START)) & (sensor > 0)
    for k, a in out.items():
        np.save(label_dir / f"{k}.npy", a)
    np.save(label_dir / "label_valid.npy", np.asarray(valid))
    np.save(label_dir / "label_sensor.npy", sensor)
    rasterize_aux(dates, n_cells, points, combined_modis() if isinstance(modis, str) and modis == "auto" else modis, label_dir)
    pos = (out["fire_forest"][valid] > 0).mean()
    in_range = dates >= pd.Timestamp(LABEL_START)
    print(
        f"[firms] labels rasterised to {dates[-1].date()}: valid days={int(valid.sum())}, "
        f"NOAA-20 / NOAA-21 substitute days={int((use20 & in_range).sum())} / {int((use21 & in_range).sum())}, no-data days={int(((sensor == 0) & in_range).sum())}, "
        f"forest-fire cell-day rate={pos:.4%}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-points", action="store_true")
    ap.add_argument("--backfill-nrt", default=None, help="YYYY-MM-DD: fetch NRT from this day to today")
    ap.add_argument("--modis", action="store_true", help="build MODIS archive points (+ backfill MODIS NRT with --backfill-nrt)")
    a = ap.parse_args()
    if a.modis:
        build_modis()
        if a.backfill_nrt:
            backfill_modis_nrt(a.backfill_nrt)
    elif a.backfill_nrt:
        backfill_nrt(a.backfill_nrt)
    elif not a.skip_points:
        build()
