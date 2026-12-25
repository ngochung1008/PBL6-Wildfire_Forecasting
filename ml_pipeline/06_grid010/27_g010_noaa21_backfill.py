"""Grid 0.1° v5U — backfill VIIRS NOAA-21 (and NOAA-20) NRT detections with the FIRMS MAP_KEY (local CPU, light I/O).

Why: NASA ended S-NPP fire production on 2026-11-02, so from that day the LU label (union of VIIRS sensors) has only
NOAA-20 — half the overpasses the v5U models were trained with (2 sensors since 2018-04). NOAA-21 carries the same VIIRS
instrument and restores the second sensor. Script 18 then uses NOAA-21 only on days without S-NPP data, so the label
keeps exactly the training-time constellation (never 3 sensors).

Steps
  1. FIRMS data_availability: first/last day of each NRT source the key can reach.
  2. NOAA-21 NRT from START_N21 (overlap window with S-NPP before 2026-11-02 to check that NOAA-21 ≈ S-NPP) to today;
     NOAA-20 NRT from the day after the archive's last NOAA-20 day to today (the NRT store has holes).
     5-day API windows, appended through vnfire.ingest.firms.append_nrt (QC, Vietnam local date, land-cover class,
     exact de-duplication).
  3. Audit: daily forest+wildland counts per sensor, NOAA-21/S-NPP and NOAA-21/NOAA-20 ratios on the overlap days.
     -> data/05_multimodal_fusion/g010/g010_noaa21_backfill.json

The key is read from .env in-process and never printed (FIRMS puts it in the URL; errors are masked).
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from vnfire.ingest import firms  # noqa: E402

OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_noaa21_backfill.json"
START_N21 = os.environ.get("G010_N21_START", "2026-09-24")  # first day after the FIRMS archive gap
API = "https://firms.modaps.eosdis.nasa.gov/api"


def log(m: str) -> None:
    print(f"[n21 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def availability(key: str) -> pd.DataFrame:
    import requests

    r = requests.get(f"{API}/data_availability/csv/{key}/ALL", timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return df[df["data_id"].astype(str).str.contains("VIIRS")]


def backfill(src: str, sat: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frames = []
    d = start + pd.Timedelta(days=4)
    while d - pd.Timedelta(days=4) <= end:
        frames.append(firms.fetch_nrt(5, str(min(d, end).date()), sources={src: sat}))
        d += pd.Timedelta(days=5)
        time.sleep(1)
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    key = os.environ.get("FIRMS_MAP_KEY", "").strip()
    if not key:
        sys.exit("FIRMS_MAP_KEY missing in .env")
    log(f"FIRMS_MAP_KEY loaded ({len(key)} chars, masked)")
    av = availability(key)
    log("data availability:\n" + av.to_string(index=False))
    av_d = {r.data_id: (str(r.min_date), str(r.max_date)) for r in av.itertuples()}

    today = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).normalize()
    arch = pd.read_parquet(firms.POINTS_PATH, columns=["satellite", "vn_date"])
    last20 = arch.loc[arch["satellite"] == "N20", "vn_date"].max()
    lo21 = max(pd.Timestamp(START_N21), pd.Timestamp(av_d.get("VIIRS_NOAA21_NRT", (START_N21,))[0]))
    lo20 = max(last20 + pd.Timedelta(days=1), pd.Timestamp(av_d.get("VIIRS_NOAA20_NRT", (str(last20.date()),))[0]))
    # FIRMS dates are UTC: the window end is today (UTC date <= VN date)
    raw21 = backfill("VIIRS_NOAA21_NRT", "N21", lo21, today)
    log(f"NOAA-21 raw {len(raw21):,} detections {lo21.date()} -> {today.date()}")
    raw20 = backfill("VIIRS_NOAA20_NRT", "N20", lo20, today)
    log(f"NOAA-20 raw {len(raw20):,} detections {lo20.date()} -> {today.date()}")
    nrt = firms.append_nrt(pd.concat([x for x in (raw21, raw20) if len(x)], ignore_index=True) if len(raw21) + len(raw20) else None)

    # ------------------------------------------------------------------ audit
    pts = pd.concat([arch.assign(fire_class=pd.read_parquet(firms.POINTS_PATH, columns=["fire_class"])["fire_class"].astype(str)),
                     nrt[["satellite", "vn_date", "fire_class"]].assign(fire_class=lambda d: d["fire_class"].astype(str))], ignore_index=True)
    pts = pts.drop_duplicates()  # audit only (archive/NRT overlap on N20 days is handled in the label scripts)
    pts = pts[(pts["vn_date"] >= lo21) & pts["fire_class"].isin(["forest", "wildland"])]
    daily = pts.groupby(["vn_date", "satellite"]).size().unstack(fill_value=0)
    for s in ("N", "N20", "N21"):
        if s not in daily:
            daily[s] = 0
    daily = daily.reindex(pd.date_range(lo21, today, freq="D"), fill_value=0)[["N", "N20", "N21"]]
    ov = daily[(daily["N"] > 0) & (daily["N21"] > 0)]
    after = daily[daily.index >= pd.Timestamp("2026-11-03")]
    res = {
        "availability": av_d,
        "fetched": {"N21": [str(lo21.date()), str(today.date()), int(len(raw21))], "N20": [str(lo20.date()), str(today.date()), int(len(raw20))]},
        "nrt_store": {s: [str(g["vn_date"].min().date()), str(g["vn_date"].max().date()), int(len(g))] for s, g in nrt.groupby("satellite")},
        "overlap_days_snpp_n21": int(len(ov)),
        "ratio_n21_over_snpp_forest_wild": round(float(ov["N21"].sum() / max(ov["N"].sum(), 1)), 3),
        "ratio_n21_over_n20_overlap": round(float(ov["N21"].sum() / max(ov["N20"].sum(), 1)), 3),
        "ratio_n21_over_n20_after_nov3": round(float(after["N21"].sum() / max(after["N20"].sum(), 1)), 3),
        "days_after_nov3_with_n21": int((after["N21"] > 0).sum()), "days_after_nov3": int(len(after)),
        "daily_forest_wild": {str(d.date()): [int(a), int(b), int(c)] for d, (a, b, c) in daily.iterrows()},
    }
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"overlap S-NPP/NOAA-21 days {res['overlap_days_snpp_n21']}: N21/SNPP {res['ratio_n21_over_snpp_forest_wild']}, "
        f"N21/N20 {res['ratio_n21_over_n20_overlap']}; after 11-03: N21/N20 {res['ratio_n21_over_n20_after_nov3']}, "
        f"N21 days {res['days_after_nov3_with_n21']}/{res['days_after_nov3']}")
    log("-> " + str(OUT))


if __name__ == "__main__":
    main()
