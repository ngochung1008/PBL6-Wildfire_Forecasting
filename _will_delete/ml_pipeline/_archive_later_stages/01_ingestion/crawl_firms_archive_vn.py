"""ml_pipeline/01_ingestion/crawl_firms_archive_vn.py
---------------------------------------------------
Cào tự động dữ liệu dị nhiệt & điểm cháy lịch sử Việt Nam (2000–2026) từ NASA FIRMS Area API.
Hỗ trợ cơ chế Resume (bỏ qua năm/chunk đã tải), rate-limit sleep và kiểm tra tính toàn vẹn.

Chạy thử 1 chunk:
    python -m ml_pipeline.01_ingestion.crawl_firms_archive_vn --test-chunk
Chạy tải toàn bộ:
    python -m ml_pipeline.01_ingestion.crawl_firms_archive_vn
"""

from __future__ import annotations

import argparse
import io
import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from ml_pipeline.core.config.settings import DATA_DIR, PROJECT_ROOT

VN_BBOX_STR = "102.0,8.0,110.0,24.0"
FIRMS_AREA_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{bbox}/{days}/{start_date}"

THERMAL_RAW_DIR = DATA_DIR / "03_thermal_fire_detection" / "raw"
MODIS_OUT_DIR = THERMAL_RAW_DIR / "modis_2000_2026"
VIIRS_OUT_DIR = THERMAL_RAW_DIR / "viirs_2012_2026"


def _load_firms_key() -> str:
    env_key = os.getenv("FIRMS_MAP_KEY", "").strip()
    if env_key:
        return env_key
    env_file = PROJECT_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("FIRMS_MAP_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("Không tìm thấy FIRMS_MAP_KEY trong biến môi trường hoặc tệp .env.")


def _fetch_chunk(map_key: str, source: str, start_d: date, days: int = 5) -> pd.DataFrame:
    url = FIRMS_AREA_URL.format(
        key=map_key,
        source=source,
        bbox=VN_BBOX_STR,
        days=days,
        start_date=start_d.strftime("%Y-%m-%d"),
    )
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=45)
            if resp.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            text = resp.text.strip()
            if not text or text.startswith("Invalid") or "\n" not in text:
                return pd.DataFrame()
            df = pd.read_csv(io.StringIO(text))
            if not df.empty:
                df["firms_source"] = source
            return df
        except Exception as exc:
            if attempt == 2:
                print(f"[WARN] {source} {start_d}: {exc}")
            time.sleep(2 * (attempt + 1))
    return pd.DataFrame()


_STR_METADATA_COLS = ("version", "confidence", "satellite", "instrument", "daynight", "acq_time", "firms_source")


def _normalize_firms_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in _STR_METADATA_COLS:
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def crawl_source_range(
    map_key: str,
    sources_by_cutoff: list[tuple[str, date, date]],
    out_dir: Path,
    merged_name: str,
    sleep_s: float = 0.6,
) -> Path:
    yearly_dir = out_dir / "yearly"
    yearly_dir.mkdir(parents=True, exist_ok=True)

    all_years = sorted({y for _, s, e in sources_by_cutoff for y in range(s.year, e.year + 1)})
    for yr in tqdm(all_years, desc=f"FIRMS {merged_name}"):
        yr_pq = yearly_dir / f"{yr}.parquet"
        if yr_pq.is_file() and yr_pq.stat().st_size > 0:
            continue

        yr_frames: list[pd.DataFrame] = []
        for source, s_date, e_date in sources_by_cutoff:
            cur = max(s_date, date(yr, 1, 1))
            end = min(e_date, date(yr, 12, 31))
            while cur <= end:
                days = min(5, (end - cur).days + 1)
                df_chunk = _fetch_chunk(map_key, source, cur, days=days)
                if not df_chunk.empty:
                    yr_frames.append(df_chunk)
                cur += timedelta(days=5)
                time.sleep(sleep_s)

        if yr_frames:
            yr_df = _normalize_firms_dtypes(pd.concat(yr_frames, ignore_index=True).drop_duplicates())
        else:
            yr_df = pd.DataFrame()
        yr_df.to_parquet(yr_pq, index=False)

    parts = [pd.read_parquet(yearly_dir / f"{yr}.parquet") for yr in all_years if (yearly_dir / f"{yr}.parquet").is_file()]
    non_empty = [_normalize_firms_dtypes(p) for p in parts if not p.empty]
    merged = _normalize_firms_dtypes(pd.concat(non_empty, ignore_index=True).drop_duplicates()) if non_empty else pd.DataFrame()

    pq_out = out_dir / f"{merged_name}.parquet"
    csv_out = out_dir / f"{merged_name}.csv"
    merged.to_parquet(pq_out, index=False)
    merged.to_csv(csv_out, index=False)
    print(f"[DONE] {merged_name}: {len(merged):,} rows -> {pq_out}")
    return pq_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl NASA FIRMS Vietnam Archive (2000-2026)")
    parser.add_argument("--test-chunk", action="store_true", help="Chỉ tải thử 1 chunk 10 ngày để kiểm tra API.")
    args = parser.parse_args()

    map_key = _load_firms_key()
    today = date.today()

    if args.test_chunk:
        df_m = _fetch_chunk(map_key, "MODIS_SP", date(2024, 3, 1), days=5)
        df_v = _fetch_chunk(map_key, "VIIRS_SNPP_SP", date(2024, 3, 1), days=5)
        print(f"[TEST CHUNK OK] MODIS_SP={len(df_m)} rows | VIIRS_SNPP_SP={len(df_v)} rows")
        return

    nrt_cutoff = today - timedelta(days=60)
    crawl_source_range(
        map_key=map_key,
        sources_by_cutoff=[
            ("MODIS_SP", date(2000, 11, 1), nrt_cutoff),
            ("MODIS_NRT", nrt_cutoff + timedelta(days=1), today),
        ],
        out_dir=MODIS_OUT_DIR,
        merged_name="modis_vnm_2000_2026",
    )
    crawl_source_range(
        map_key=map_key,
        sources_by_cutoff=[
            ("VIIRS_SNPP_SP", date(2012, 1, 20), nrt_cutoff),
            ("VIIRS_NOAA20_SP", date(2018, 1, 1), nrt_cutoff),
            ("VIIRS_SNPP_NRT", nrt_cutoff + timedelta(days=1), today),
            ("VIIRS_NOAA20_NRT", nrt_cutoff + timedelta(days=1), today),
        ],
        out_dir=VIIRS_OUT_DIR,
        merged_name="viirs_vnm_2012_2026",
    )


if __name__ == "__main__":
    main()
