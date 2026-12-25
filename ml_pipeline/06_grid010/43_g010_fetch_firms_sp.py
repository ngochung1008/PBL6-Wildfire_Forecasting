"""Grid 0.1° v8 phase 0 — fetch FIRMS standard-processing (SP) VIIRS points that the training stores do not have
(local CPU, light I/O). Nothing in the training-time stores is modified.

  1. NOAA-21 SP, 2023-03-01 -> last SP day (FIRMS data_availability), for the 0a measurement (label with 3 sensors).
     -> data/v4/interim/firms_n21_sp_points.parquet
  2. S-NPP + NOAA-20 SP for the archive gap (no points 2026-07-30 .. 2026-09-22), for the 0c label patch. For every
     (satellite, day) in 2026-07-27 .. 2026-09-26 the SP points replace the archive points when SP has more of them
     (no mixing of the two versions of a day).
     -> data/v4/interim/firms_sp_gap_patch_points.parquet  (+ the per-day choice in the audit)
Points go through vnfire's own QC / location / land-cover classification (same as the archive and the NRT feed).
Raw API windows are cached in data/v4/raw/firms_sp/ (a re-run only fetches the missing windows).
Audit -> data/05_multimodal_fusion/g010/g010_firms_sp_fetch.json
The MAP_KEY is read from .env in-process and never printed (FIRMS puts it in the URL; errors are masked).
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/43_g010_fetch_firms_sp.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from vnfire.ingest import firms  # noqa: E402

API = "https://firms.modaps.eosdis.nasa.gov/api"
RAW = ROOT / "data" / "v4" / "raw" / "firms_sp"
INTERIM = ROOT / "data" / "v4" / "interim"
OUT_N21 = INTERIM / "firms_n21_sp_points.parquet"
OUT_GAP = INTERIM / "firms_sp_gap_patch_points.parquet"
AUDIT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_firms_sp_fetch.json"
BBOX = "102,8,110,24"
DAYS = 5  # API window (days)
N21_START = "2023-03-01"
GAP = ("2026-07-27", "2026-09-26")  # fetch window around the empty archive days 2026-07-30 .. 2026-09-22
KEY = os.environ.get("FIRMS_MAP_KEY", "").strip()


def log(m: str) -> None:
    print(f"[sp {time.strftime('%H:%M:%S')}] {m}", flush=True)


def mask(s: str) -> str:
    return s.replace(KEY, "***") if KEY else s


def get(url: str, head: str = "latitude") -> str:
    import requests

    for attempt in range(6):
        try:
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            if r.text.startswith(head):
                return r.text
            raise RuntimeError(r.text[:200])
        except Exception as exc:  # noqa: BLE001
            log(f"attempt {attempt + 1}: {mask(str(exc))[:160]}")
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("FIRMS request failed 6 times")


def window(src: str, sat: str, start: pd.Timestamp) -> pd.DataFrame:
    """one cached API window [start, start + DAYS - 1] (UTC dates)"""
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / f"{src}_{start.date()}_{DAYS}d.csv"
    if not f.is_file():
        txt = get(f"{API}/area/csv/{KEY}/{src}/{BBOX}/{DAYS}/{start.date()}")
        f.write_text(txt, encoding="utf-8")
        time.sleep(1)
    df = pd.read_csv(f)
    df = df[df["latitude"].between(8, 24) & df["longitude"].between(102, 110)]
    df["satellite"] = sat
    return df


def fetch(src: str, sat: str, a: str, b: str) -> pd.DataFrame:
    starts = pd.date_range(a, b, freq=f"{DAYS}D")
    frames = []
    for i, s in enumerate(starts):
        frames.append(window(src, sat, s))
        if i % 20 == 0:
            log(f"{src}: window {i + 1}/{len(starts)} ({s.date()}), rows so far {sum(len(x) for x in frames):,}")
    raw = pd.concat([x for x in frames if len(x)], ignore_index=True)
    keep = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence", "frp", "daynight", "bright_ti4", "type"]
    v = firms.qc_points(raw[[c for c in keep if c in raw.columns]])
    v = firms._locate(v)
    v = firms.classify_nrt(v)
    v["fire_class"] = pd.Categorical(v["fire_class"].astype(str), categories=["forest", "wildland", "agro", "other", "industrial"])
    return v.drop_duplicates(["latitude", "longitude", "vn_datetime", "satellite"]).reset_index(drop=True)


def classify_check() -> dict:
    """Without the 10 m rasters, new points get the historical pixel-majority class (then the 1 km cover), like the NRT
    feed. Check it on archive points of 2026-01..07 (exact class) with a lookup built only from points before 2026."""
    h = pd.read_parquet(INTERIM / "firms_points.parquet")
    old, new = h[h["vn_date"] < "2026-01-01"], h[(h["vn_date"] >= "2026-01-01") & (h["vn_date"] <= "2026-07-29")].copy()
    lk = (old.assign(fire_class=old["fire_class"].astype(str)).groupby(["pix_r", "pix_c"])["fire_class"]
          .agg(lambda s: s.value_counts().index[0]).rename("lk_class").reset_index())
    keep = firms._class_lookup
    firms._class_lookup = lambda: lk
    try:
        got = firms.classify_nrt(new.drop(columns=["fire_class"]).reset_index(drop=True))["fire_class"].astype(str).to_numpy()
    finally:
        firms._class_lookup = keep
    ex = new["fire_class"].astype(str).to_numpy()
    lu_e, lu_g = pd.Series(ex).isin(["forest", "wildland"]).to_numpy(), pd.Series(got).isin(["forest", "wildland"]).to_numpy()
    return {"points": int(len(new)), "class_agreement": round(float((ex == got).mean()), 4),
            "lu_member_agreement": round(float((lu_e == lu_g).mean()), 4),
            "lu_precision": round(float((lu_e & lu_g).sum() / max(lu_g.sum(), 1)), 4), "lu_recall": round(float((lu_e & lu_g).sum() / max(lu_e.sum(), 1)), 4)}


def main() -> None:
    if not KEY:
        sys.exit("FIRMS_MAP_KEY missing in .env")
    log(f"FIRMS_MAP_KEY loaded ({len(KEY)} chars, masked)")
    parts = os.environ.get("G010_SP_PARTS", "n21,gap").split(",")
    res: dict = json.loads(AUDIT.read_text(encoding="utf-8")) if AUDIT.is_file() and "n21" not in parts else {}
    if "n21" in parts:
        res["classification_check_2026"] = classify_check()
        log(f"lookup classification vs exact (2026-01..07 archive points): {res['classification_check_2026']}")
    av = pd.read_csv(io.StringIO(get(f"{API}/data_availability/csv/{KEY}/ALL", head="data_id")))
    av_d = {r.data_id: (str(r.min_date), str(r.max_date)) for r in av.itertuples() if "VIIRS" in str(r.data_id)}
    log(f"availability: {av_d}")
    res["availability"] = av_d

    # ---- 1. NOAA-21 SP
    if "n21" in parts:
        n21_part(av_d, res)
    if "gap" in parts:
        gap_part(res)
    AUDIT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"-> {AUDIT}")


def n21_part(av_d: dict, res: dict) -> None:
    end21 = av_d.get("VIIRS_NOAA21_SP", (N21_START, "2026-09-30"))[1]
    n21 = fetch("VIIRS_NOAA21_SP", "N21", max(N21_START, av_d.get("VIIRS_NOAA21_SP", (N21_START,))[0]), end21)
    n21.to_parquet(OUT_N21, index=False)
    fw = n21["fire_class"].astype(str).isin(["forest", "wildland"])
    res["n21_sp"] = {"rows": int(len(n21)), "forest_wild": int(fw.sum()), "first": str(n21["vn_date"].min().date()),
                     "last": str(n21["vn_date"].max().date()), "days": int(n21["vn_date"].nunique()),
                     "by_class": {k: int(v) for k, v in n21["fire_class"].astype(str).value_counts().items()}}
    log(f"NOAA-21 SP: {res['n21_sp']} -> {OUT_N21.name}")


def gap_part(res: dict) -> None:
    """S-NPP + NOAA-20 SP for the archive gap; only VN days inside GAP are considered (the last API window runs past it)"""
    gap = pd.concat([fetch("VIIRS_SNPP_SP", "N", *GAP), fetch("VIIRS_NOAA20_SP", "N20", *GAP)], ignore_index=True)
    arch = pd.read_parquet(INTERIM / "firms_points.parquet", columns=["satellite", "vn_date"])
    lo, hi = pd.Timestamp(GAP[0]), pd.Timestamp(GAP[1])
    gap = gap[(gap["vn_date"] >= lo) & (gap["vn_date"] <= hi)].reset_index(drop=True)
    a_cnt = arch[(arch["vn_date"] >= lo) & (arch["vn_date"] <= hi)].groupby(["satellite", "vn_date"]).size()
    s_cnt = gap.groupby(["satellite", "vn_date"]).size()
    # the last SP window can end before GAP[1]; days where SP is the more complete source
    days = []
    for (s, d), n in s_cnt.items():
        na = int(a_cnt.get((s, d), 0))
        days.append({"satellite": s, "vn_date": str(d.date()), "sp": int(n), "archive": na, "use_sp": bool(n > na)})
    use = {(r["satellite"], pd.Timestamp(r["vn_date"])) for r in days if r["use_sp"]}
    key = list(zip(gap["satellite"], gap["vn_date"]))
    patch = gap[[k in use for k in key]].reset_index(drop=True)
    patch.to_parquet(OUT_GAP, index=False)
    res["gap_patch"] = {"rows": int(len(patch)), "forest_wild": int(patch["fire_class"].astype(str).isin(["forest", "wildland"]).sum()),
                        "days_replaced": sorted({r["vn_date"] for r in days if r["use_sp"]}), "per_day": days}
    log(f"gap patch: {len(patch):,} points, {len(res['gap_patch']['days_replaced'])} days use SP "
        f"({res['gap_patch']['days_replaced'][0]} .. {res['gap_patch']['days_replaced'][-1]}) -> {OUT_GAP.name}")


if __name__ == "__main__":
    main()
