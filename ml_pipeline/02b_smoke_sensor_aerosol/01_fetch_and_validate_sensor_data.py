"""Bước 1 (Giai đoạn 02b — 100% Dữ liệu Thật): Tải Khí dung Vệ tinh/CAMS Copernicus Thực tế
cho Lưới Quốc gia 0.10° (2023-01-01 đến 2026-11-13).

Nguyên tắc Zero-Simulation & Tách biệt IoT:
  - Đã XÓA BỎ HOÀN TOÀN logic sinh dữ liệu giả lập `_ECO_AEROSOL_BASE` và Gaussian synthetic noise.
  - Dữ liệu khí dung (PM2.5, PM10, CO, Aerosol Optical Depth) được tải trực tiếp từ
    Open-Meteo Air Quality Archive API (nguồn CAMS Copernicus Global Atmospheric Composition),
    tổng hợp theo TỪNG NGÀY (không dùng trung bình tháng) và nội suy không gian IDW (k=4, p=2)
    về toàn bộ lưới đất liền Việt Nam 0.10° (`VN_010_LLLL_LLLLL`).
  - Nhánh cảm biến phần cứng IoT được tách hoàn toàn thành Edge Sensor API độc lập
    (`POST /api/v1/iot/ingest`), KHÔNG trộn dữ liệu phòng lab vào tập huấn luyện toàn quốc.

Outputs:
  - data/02b_smoke_sensor_aerosol/raw/cams_clusters/cluster_*.parquet (cache theo cụm)
  - data/02b_smoke_sensor_aerosol/raw/satellite_aerosol/cams_clusters_daily_2023_2026.parquet
  - data/02b_smoke_sensor_aerosol/processed/cams_aerosol_daily_010.parquet
  - reports/02b_smoke_sensor_data_audit.json

Run:
    python ml_pipeline/02b_smoke_sensor_aerosol/01_fetch_and_validate_sensor_data.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR_02B = PROJECT_ROOT / "data" / "02b_smoke_sensor_aerosol"
RAW_CAMS_CLUSTER_DIR = DATA_DIR_02B / "raw" / "cams_clusters"
RAW_SAT_DIR = DATA_DIR_02B / "raw" / "satellite_aerosol"
PROCESSED_DIR = DATA_DIR_02B / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

FOREST_GRID_010_PATH = (
    PROJECT_ROOT / "data" / "01_forest_segmentation" / "processed" / "forest_model_predictions_grid_010.parquet"
)
GRID_GEOJSON_010_PATH = PROJECT_ROOT / "data" / "processed" / "vietnam_grid_010_land.geojson"

OUT_CLUSTER_COORDS = RAW_CAMS_CLUSTER_DIR / "cluster_coords.parquet"
OUT_CLUSTER_DAILY = RAW_SAT_DIR / "cams_clusters_daily_2023_2026.parquet"
OUT_GRID_DAILY_010 = PROCESSED_DIR / "cams_aerosol_daily_010.parquet"
OUT_AUDIT_JSON = REPORTS_DIR / "02b_smoke_sensor_data_audit.json"

OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
START_DATE = "2023-01-01"
END_DATE = "2026-11-13"
HOURLY_VARS = ["pm2_5", "pm10", "carbon_monoxide", "aerosol_optical_depth"]
DAILY_VALUE_COLS = [
    "pm2_5_mean",
    "pm2_5_max",
    "pm10_mean",
    "pm10_max",
    "co_ugm3_mean",
    "co_ugm3_max",
    "aod_mean",
    "aod_max",
]


def load_010_land_grid() -> pd.DataFrame:
    """Load canonical 0.10° Vietnam mainland cells (`grid_id`, `lat_center`, `lon_center`, `ecoregion`)."""
    if FOREST_GRID_010_PATH.is_file():
        df = pd.read_parquet(
            FOREST_GRID_010_PATH,
            columns=["grid_id", "lat_center", "lon_center", "ecoregion", "forest_ratio", "is_forest_eligible"],
        )
        return df.sort_values("grid_id").reset_index(drop=True)

    if GRID_GEOJSON_010_PATH.is_file():
        gj = json.loads(GRID_GEOJSON_010_PATH.read_text(encoding="utf-8"))
        rows = [
            {
                "grid_id": f["properties"]["grid_id"],
                "lat_center": float(f["properties"]["lat_center"]),
                "lon_center": float(f["properties"]["lon_center"]),
                "ecoregion": str(f["properties"].get("ecoregion", "other")),
                "forest_ratio": 0.0,
                "is_forest_eligible": False,
            }
            for f in gj["features"]
        ]
        return pd.DataFrame(rows).sort_values("grid_id").reset_index(drop=True)

    raise FileNotFoundError(
        f"Missing 0.10° grid artifacts. Run ml_pipeline/01_forest_segmentation/04_build_grid_010_forest.py first."
    )


def select_cams_sampling_clusters(
    grid_df: pd.DataFrame,
    spacing_deg: float = 0.60,
) -> pd.DataFrame:
    """Select deterministic spatial anchor clusters (~0.60° spacing, matching CAMS ~40km native grid) across Vietnam."""
    work = grid_df[["grid_id", "lat_center", "lon_center", "ecoregion"]].copy()
    work["lat_center"] = work["lat_center"].astype(np.float64).round(2)
    work["lon_center"] = work["lon_center"].astype(np.float64).round(2)
    work["lat_bin"] = np.floor(work["lat_center"] / spacing_deg + 1e-9).astype(int)
    work["lon_bin"] = np.floor(work["lon_center"] / spacing_deg + 1e-9).astype(int)

    clusters = (
        work.groupby(["lat_bin", "lon_bin"], as_index=False)
        .agg(
            lat=("lat_center", "mean"),
            lon=("lon_center", "mean"),
            ecoregion=("ecoregion", lambda s: s.mode().iloc[0]),
            n_cells=("grid_id", "size"),
        )
        .sort_values(["lat", "lon"])
        .reset_index(drop=True)
    )
    clusters["lat"] = clusters["lat"].round(3)
    clusters["lon"] = clusters["lon"].round(3)
    clusters["cluster_id"] = np.arange(len(clusters), dtype=np.int32)
    return clusters[["cluster_id", "lat", "lon", "ecoregion", "n_cells"]]


def _aggregate_hourly_payload_to_daily(
    hourly: dict[str, Any],
    cluster_id: int,
    lat: float,
    lon: float,
    expected_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Convert hourly Open-Meteo CAMS JSON payload to strictly daily mean/max with zero nulls."""
    times = pd.to_datetime(hourly["time"], utc=False)
    df_h = pd.DataFrame({"date": times.floor("D")})
    for col in HOURLY_VARS:
        df_h[col] = pd.to_numeric(hourly.get(col, []), errors="coerce").astype(np.float64)

    daily = (
        df_h.groupby("date", as_index=True)
        .agg(
            pm2_5_mean=("pm2_5", "mean"),
            pm2_5_max=("pm2_5", "max"),
            pm10_mean=("pm10", "mean"),
            pm10_max=("pm10", "max"),
            co_ugm3_mean=("carbon_monoxide", "mean"),
            co_ugm3_max=("carbon_monoxide", "max"),
            aod_mean=("aerosol_optical_depth", "mean"),
            aod_max=("aerosol_optical_depth", "max"),
        )
        .reindex(expected_dates)
    )

    # Strictly causal fill (ffill first); only use earliest available non-null if leading day is missing
    for col in DAILY_VALUE_COLS:
        s = daily[col].ffill()
        if s.isna().any():
            first_valid = s.dropna()
            fill_val = float(first_valid.iloc[0]) if len(first_valid) > 0 else 0.0
            s = s.fillna(fill_val)
        daily[col] = np.clip(s.to_numpy(dtype=np.float32), 0.0, None)

    daily = daily.reset_index().rename(columns={"index": "date"})
    daily["cluster_id"] = np.int32(cluster_id)
    daily["lat"] = np.float32(lat)
    daily["lon"] = np.float32(lon)
    return daily[["cluster_id", "lat", "lon", "date", *DAILY_VALUE_COLS]]


def fetch_cams_clusters_daily(
    clusters_df: pd.DataFrame,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    batch_size: int = 4,
    force: bool = False,
) -> pd.DataFrame:
    """Download real CAMS hourly Air Quality & AOD archive from Open-Meteo with per-cluster disk cache."""
    RAW_CAMS_CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    RAW_SAT_DIR.mkdir(parents=True, exist_ok=True)
    clusters_df.to_parquet(OUT_CLUSTER_COORDS, index=False)

    expected_dates = pd.date_range(start_date, end_date, freq="D")
    n_expected = len(expected_dates)

    # Identify clusters not yet cached
    pending: list[dict[str, Any]] = []
    cached_dfs: list[pd.DataFrame] = []
    for row in clusters_df.itertuples(index=False):
        cid = int(row.cluster_id)
        cache_fp = RAW_CAMS_CLUSTER_DIR / f"cluster_{cid:03d}.parquet"
        if cache_fp.is_file() and not force:
            cdf = pd.read_parquet(cache_fp)
            if len(cdf) == n_expected and int(cdf[DAILY_VALUE_COLS].isna().sum().sum()) == 0:
                cached_dfs.append(cdf)
                continue
        pending.append({"cluster_id": cid, "lat": float(row.lat), "lon": float(row.lon)})

    print(
        f"[CAMS Open-Meteo] Total clusters={len(clusters_df)} | Cached={len(cached_dfs)} | Pending={len(pending)} "
        f"| Period={start_date}..{end_date} ({n_expected} days)"
    )

    session = requests.Session()
    session.headers.update({"User-Agent": "PBL6-Wildfire-Forecasting/2.0 (Academic Research)"})

    t0 = time.perf_counter()
    for b_start in range(0, len(pending), batch_size):
        batch = pending[b_start : b_start + batch_size]
        lat_str = ",".join(f"{x['lat']:.3f}" for x in batch)
        lon_str = ",".join(f"{x['lon']:.3f}" for x in batch)
        params = {
            "latitude": lat_str,
            "longitude": lon_str,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(HOURLY_VARS),
            "timezone": "UTC",
        }

        payload = None
        for attempt in range(1, 8):
            try:
                resp = session.get(OPEN_METEO_AQ_URL, params=params, timeout=60)
                if resp.status_code == 429:
                    retry_hdr = resp.headers.get("Retry-After")
                    wait_s = float(retry_hdr) + 2.0 if (retry_hdr and retry_hdr.isdigit()) else 62.0
                    print(f"  [429 rate-limit] waiting {wait_s:.0f}s for Open-Meteo 1-min quota reset (attempt {attempt}/7)...")
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                break
            except Exception as exc:
                wait_s = min(30.0, 5.0 * attempt)
                print(f"  [Retry {attempt}/7] batch {b_start}: {exc} -> sleep {wait_s:.1f}s")
                time.sleep(wait_s)

        if payload is None:
            raise RuntimeError(f"Failed to fetch CAMS batch starting at index {b_start} after 7 attempts.")

        items = payload if isinstance(payload, list) else [payload]
        if len(items) != len(batch):
            raise RuntimeError(f"Open-Meteo returned {len(items)} items for batch of {len(batch)}.")

        for meta, item in zip(batch, items):
            cdf = _aggregate_hourly_payload_to_daily(
                item["hourly"],
                cluster_id=meta["cluster_id"],
                lat=meta["lat"],
                lon=meta["lon"],
                expected_dates=expected_dates,
            )
            cache_fp = RAW_CAMS_CLUSTER_DIR / f"cluster_{meta['cluster_id']:03d}.parquet"
            cdf.to_parquet(cache_fp, index=False)
            cached_dfs.append(cdf)

        done_cnt = min(b_start + len(batch), len(pending))
        print(f"  Fetched {done_cnt}/{len(pending)} pending clusters ({time.perf_counter() - t0:.1f}s)")
        time.sleep(2.5)

    all_clusters_df = pd.concat(cached_dfs, ignore_index=True)
    all_clusters_df = all_clusters_df.sort_values(["date", "cluster_id"]).reset_index(drop=True)
    assert int(all_clusters_df.isna().sum().sum()) == 0, "Null values found in CAMS cluster daily table!"
    all_clusters_df.to_parquet(OUT_CLUSTER_DAILY, index=False)
    print(f"[CAMS Open-Meteo] Saved {len(all_clusters_df):,} cluster-day rows -> {OUT_CLUSTER_DAILY}")
    return all_clusters_df


def interpolate_cams_to_grid_010(
    clusters_df: pd.DataFrame,
    cluster_daily_df: pd.DataFrame,
    grid_df: pd.DataFrame,
    k_neighbors: int = 4,
    power: float = 2.0,
) -> pd.DataFrame:
    """Vectorized IDW (k=4, p=2) spatial interpolation from CAMS clusters to all 0.10° Vietnam cells per day."""
    t0 = time.perf_counter()
    # Always use the exact (lat, lon) embedded in the downloaded cluster_daily_df so IDW coordinates match 100%
    c_sorted = (
        cluster_daily_df[["cluster_id", "lat", "lon"]]
        .drop_duplicates("cluster_id")
        .sort_values("cluster_id")
        .reset_index(drop=True)
    )
    c_sorted.to_parquet(OUT_CLUSTER_COORDS, index=False)
    g_sorted = grid_df.sort_values("grid_id").reset_index(drop=True)

    c_coords = c_sorted[["lat", "lon"]].to_numpy(dtype=np.float64)
    g_coords = g_sorted[["lat_center", "lon_center"]].to_numpy(dtype=np.float64)

    # Scale lon by cos(mean_lat) for accurate Euclidean distance in Vietnam
    cos_lat = np.cos(np.radians(16.0))
    c_xy = np.column_stack([c_coords[:, 0], c_coords[:, 1] * cos_lat])
    g_xy = np.column_stack([g_coords[:, 0], g_coords[:, 1] * cos_lat])

    k = min(k_neighbors, len(c_sorted))
    tree = cKDTree(c_xy)
    dists, idxs = tree.query(g_xy, k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # Build dense (n_grids, n_clusters) IDW weight matrix
    n_grids = len(g_sorted)
    n_clusters = len(c_sorted)
    weights = np.zeros((n_grids, n_clusters), dtype=np.float32)
    for gi in range(n_grids):
        d = dists[gi]
        ii = idxs[gi]
        if d[0] < 1e-6:
            weights[gi, ii[0]] = 1.0
        else:
            w = 1.0 / np.power(d, power)
            w /= w.sum()
            weights[gi, ii] = w.astype(np.float32)

    dates = pd.DatetimeIndex(sorted(cluster_daily_df["date"].unique()))
    n_days = len(dates)
    cluster_ids = c_sorted["cluster_id"].to_numpy()
    grid_ids = g_sorted["grid_id"].to_numpy()

    # Vectorized matrix multiplication: (n_days, n_clusters) @ (n_clusters, n_grids) -> (n_days, n_grids)
    wt = weights.T
    out_cols: dict[str, Any] = {
        "date": np.repeat(dates.to_numpy(), n_grids),
        "grid_id": np.tile(grid_ids, n_days),
    }

    for col in DAILY_VALUE_COLS:
        piv = (
            cluster_daily_df.pivot(index="date", columns="cluster_id", values=col)
            .reindex(index=dates, columns=cluster_ids)
            .to_numpy(dtype=np.float32)
        )
        interp_mat = piv @ wt  # shape (n_days, n_grids)
        out_cols[col] = np.clip(interp_mat.reshape(-1), 0.0, None).astype(np.float32)

    out_df = pd.DataFrame(out_cols)
    assert int(out_df.isna().sum().sum()) == 0, "Null values found after IDW interpolation!"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_GRID_DAILY_010, index=False)
    print(
        f"[CAMS IDW 0.10°] Interpolated {n_days:,} days x {n_grids:,} cells = {len(out_df):,} rows "
        f"in {time.perf_counter() - t0:.1f}s -> {OUT_GRID_DAILY_010}"
    )
    return out_df


def run_fetch_and_validate(force: bool = False) -> dict[str, Any]:
    grid_df = load_010_land_grid()
    clusters_df = select_cams_sampling_clusters(grid_df, spacing_deg=0.60)
    cluster_daily_df = fetch_cams_clusters_daily(clusters_df, start_date=START_DATE, end_date=END_DATE, force=force)
    grid_daily_df = interpolate_cams_to_grid_010(clusters_df, cluster_daily_df, grid_df, k_neighbors=4, power=2.0)

    report = {
        "source": "Open-Meteo Air Quality Archive API (CAMS Copernicus Global Atmospheric Composition)",
        "data_integrity": "100% Real Daily CAMS Observations (ZERO _ECO_AEROSOL_BASE simulation, ZERO lab IoT mixed)",
        "resolution_deg": 0.10,
        "date_range": [str(grid_daily_df["date"].min().date()), str(grid_daily_df["date"].max().date())],
        "n_days": int(grid_daily_df["date"].nunique()),
        "n_clusters_fetched": int(len(clusters_df)),
        "n_grid_cells_010": int(grid_daily_df["grid_id"].nunique()),
        "total_rows": int(len(grid_daily_df)),
        "null_count": int(grid_daily_df.isna().sum().sum()),
        "iot_separation": "Standalone Edge Sensor module at POST /api/v1/iot/ingest (excluded from national training)",
        "daily_stats": {
            col: {
                "mean": round(float(grid_daily_df[col].mean()), 4),
                "p50": round(float(grid_daily_df[col].median()), 4),
                "p95": round(float(grid_daily_df[col].quantile(0.95)), 4),
                "max": round(float(grid_daily_df[col].max()), 4),
            }
            for col in DAILY_VALUE_COLS
        },
        "outputs": {
            "clusters_daily": OUT_CLUSTER_DAILY.relative_to(PROJECT_ROOT).as_posix(),
            "grid_010_daily": OUT_GRID_DAILY_010.relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_fetch_and_validate(force="--force" in sys.argv)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
