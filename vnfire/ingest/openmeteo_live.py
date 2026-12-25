"""Live weather for daily operations (Open-Meteo forecast API, free for non-commercial use).

ERA5-Land arrives ~5–6 days late, so the daily run needs two extra pieces of weather:
  1. **Provisional recent days** (last ERA5 day + 1 .. as-of day): model analysis/short forecasts from Open-Meteo,
     bias-corrected per cell against ERA5-Land over the overlapping days, so the drought state (FWI, Nesterov,
     dry spells) is continuous up to the as-of day. They are replaced by ERA5 automatically once CDS publishes.
  2. **Forecast days** (as-of + 1 .. + 16): raw (not bias-corrected) forecasts feed the short-lead ``fire_nwp``
     model. Raw on purpose: the model was trained with *raw-forecast* error statistics (nwp_error.py).

Every hourly value is requested in Vietnam local time (timezone=Asia/Ho_Chi_Minh) and aggregated with exactly the
cube conventions: 07h/13h/16h observations, rain windows 07h->07h, 07h->13h, 07h->16h, radiation 07h->16h.

Cost control: cells are grouped on a 0.2° mesh (~750 points, the forecast models are 9–11 km anyway) and requested
in batches; one daily run uses ~2,500 of the 10,000 weighted calls/day allowed by the free tier.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

from vnfire.config import VN_TZ_NAME, open_meteo
from vnfire.grid import load_grid
from vnfire.ingest.era5_cube import BASE_VARS

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY = [
    "temperature_2m", "dew_point_2m", "wind_speed_10m", "precipitation", "shortwave_radiation",
    "soil_moisture_0_to_1cm", "soil_moisture_1_to_3cm", "soil_moisture_3_to_9cm",
]
MESH_DEG = 0.2
BATCH = 50


def mesh_points(g: pd.DataFrame | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Representative 0.2° points and, for each 0.1° cell, the index of its point."""
    g = load_grid() if g is None else g
    key = (np.floor(g["lat_center"] / MESH_DEG).astype(int).astype(str) + "_"
           + np.floor(g["lon_center"] / MESH_DEG).astype(int).astype(str))
    codes, uniq = pd.factorize(key)
    pts = g.groupby(codes)[["lat_center", "lon_center"]].mean().reset_index(drop=True)
    pts.columns = ["lat", "lon"]
    return pts, codes


def _get(params: dict) -> list[dict]:
    for attempt in range(8):
        try:
            r = requests.get(*open_meteo(FORECAST_URL, params), timeout=180)
        except requests.exceptions.RequestException:
            time.sleep(20 * (attempt + 1))
            continue
        if r.status_code == 429:
            time.sleep(65 * (attempt + 1))
            continue
        r.raise_for_status()
        js = r.json()
        return js if isinstance(js, list) else [js]
    raise RuntimeError("Open-Meteo forecast API unavailable / rate-limited")


def fetch_hourly(pts: pd.DataFrame, past_days: int = 31, forecast_days: int = 16, pause_s: float = 20.0) -> dict[str, pd.DataFrame]:
    """-> {var: DataFrame[hourly VN-local time x points]}"""
    frames: dict[str, list[pd.DataFrame]] = {v: [] for v in HOURLY}
    for b0 in range(0, len(pts), BATCH):
        sub = pts.iloc[b0 : b0 + BATCH]
        params = {
            "latitude": ",".join(f"{x:.3f}" for x in sub["lat"]),
            "longitude": ",".join(f"{x:.3f}" for x in sub["lon"]),
            "hourly": ",".join(HOURLY),
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": VN_TZ_NAME,
            "wind_speed_unit": "kmh",
        }
        res = _get(params)
        for j, loc in enumerate(res):
            h = loc["hourly"]
            idx = pd.to_datetime(h["time"])
            for v in HOURLY:
                frames[v].append(pd.DataFrame({b0 + j: np.asarray(h[v], dtype=np.float64)}, index=idx))
        print(f"  [open-meteo] {min(b0 + BATCH, len(pts))}/{len(pts)} points", flush=True)
        if b0 + BATCH < len(pts):
            time.sleep(pause_s)  # stay well below 600 weighted calls / minute
    return {v: pd.concat(fr, axis=1).sort_index(axis=1) for v, fr in frames.items()}


def hourly_to_base(H: dict[str, pd.DataFrame]) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Hourly (VN local) -> base variables per VN date with the ERA5 cube definitions. Values are point-based."""
    idx = H["temperature_2m"].index
    hour = idx.hour
    day = idx.normalize()

    def at(var: str, hh: int) -> pd.DataFrame:
        df = H[var][hour == hh]
        df.index = df.index.normalize()
        return df

    def win_sum(var: str, lo: int, hi: int) -> pd.DataFrame:  # stamps lo..hi on the same date (preceding-hour sums)
        df = H[var][(hour >= lo) & (hour <= hi)]
        return df.groupby(df.index.normalize()).sum(min_count=hi - lo + 1)

    # rain 07h(D-1) -> 07h(D) = stamps 08:00 (D-1) .. 07:00 (D)  ->  key (stamp + 16 h).date
    P = H["precipitation"]
    rain77 = P.groupby((P.index + pd.Timedelta(hours=16)).normalize()).sum(min_count=24)
    sm = (1.0 * H["soil_moisture_0_to_1cm"] + 2.0 * H["soil_moisture_1_to_3cm"] + 4.0 * H["soil_moisture_3_to_9cm"]) / 7.0
    sm07 = sm[hour == 7]
    sm07.index = sm07.index.normalize()
    out = {
        "t13": at("temperature_2m", 13), "t16": at("temperature_2m", 16), "t07": at("temperature_2m", 7),
        "td13": at("dew_point_2m", 13), "td16": at("dew_point_2m", 16), "td07": at("dew_point_2m", 7),
        "wind13": at("wind_speed_10m", 13), "wind16": at("wind_speed_10m", 16),
        "srad": win_sum("shortwave_radiation", 8, 16) * 3600.0 / 1e6,
        "rain_7to7": rain77, "rain_7to13": win_sum("precipitation", 8, 13), "rain_7to16": win_sum("precipitation", 8, 16),
        "swvl1": sm07,
    }
    days = pd.DatetimeIndex(sorted(set(day)))
    # keep only complete days (first past day lacks the previous evening for rain_7to7)
    complete = days[1:]
    arrs = {k: v.reindex(complete).to_numpy(dtype=np.float32) for k, v in out.items()}
    for a, b in (("td13", "t13"), ("td16", "t16"), ("td07", "t07")):
        arrs[a] = np.minimum(arrs[a], arrs[b])
    return complete, arrs


def to_cells(arrs: dict[str, np.ndarray], codes: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[:, codes] for k, v in arrs.items()}


ADDITIVE = ("t13", "t16", "t07", "td13", "td16", "td07", "swvl1")
RATIO = {"wind13": (0.5, 2.0), "wind16": (0.5, 2.0), "srad": (0.7, 1.3), "rain_7to7": (0.5, 2.0),
         "rain_7to13": (0.5, 2.0), "rain_7to16": (0.5, 2.0)}


def bias_correct(om_dates: pd.DatetimeIndex, om: dict[str, np.ndarray], era_dates: pd.DatetimeIndex,
                 era: dict[str, np.ndarray], min_overlap: int = 7) -> tuple[dict[str, np.ndarray], dict]:
    """Per-cell additive (temperatures, soil moisture) or clipped multiplicative (wind, radiation, rain) correction
    of Open-Meteo towards ERA5-Land, estimated on the overlapping days."""
    common = om_dates.intersection(era_dates)
    info = {"overlap_days": int(len(common))}
    if len(common) < min_overlap:
        info["applied"] = False
        return om, info
    io = om_dates.get_indexer(common)
    ie = era_dates.get_indexer(common)
    out = {}
    for k, v in om.items():
        e, o = era[k][ie], v[io]
        if k in ADDITIVE:
            b = np.nanmean(e - o, axis=0)
            out[k] = (v + b[None, :]).astype(np.float32)
            info[f"{k}_mean_bias"] = round(float(np.nanmean(b)), 3)
        else:
            lo, hi = RATIO[k]
            se, so = np.nansum(e, axis=0), np.nansum(o, axis=0)
            r = np.where(so > (10.0 if k.startswith("rain") else 1e-6), se / np.maximum(so, 1e-6), 1.0)
            r = np.clip(r, lo, hi)
            out[k] = (v * r[None, :]).astype(np.float32)
            info[f"{k}_mean_ratio"] = round(float(np.nanmean(r)), 3)
    for a, b in (("td13", "t13"), ("td16", "t16"), ("td07", "t07")):
        out[a] = np.minimum(out[a], out[b])
    out["swvl1"] = np.clip(out["swvl1"], 0, 0.8)
    for k in ("wind13", "wind16", "srad", "rain_7to7", "rain_7to13", "rain_7to16"):
        out[k] = np.maximum(out[k], 0)
    info["applied"] = True
    return out, info


def daily_forecast_features(dates: pd.DatetimeIndex, base: dict[str, np.ndarray], as_of: pd.Timestamp, n_days: int = 7) -> dict[str, np.ndarray]:
    """Target-day weather for leads 1..n_days (same definitions as nwp_error.daily_from_hourly) -> [n_days, cells]."""
    from vnfire.features.cube import rh_from

    i0 = dates.get_loc(as_of)
    sl = slice(i0 + 1, i0 + 1 + n_days)
    t13, t16 = base["t13"][sl], base["t16"][sl]
    td13, td16 = base["td13"][sl], base["td16"][sl]
    rain24 = base["rain_7to7"][sl] - base["rain_7to16"][i0 : i0 + n_days] + base["rain_7to16"][sl]
    es = 6.1078 * np.exp(17.27 * t13 / (t13 + 237.3))
    ea = 6.1078 * np.exp(17.27 * td13 / (td13 + 237.3))
    return {
        "t_max": np.maximum(t13, t16),
        "rh_min": np.minimum(rh_from(t13, td13), rh_from(t16, td16)),
        "vpd13": np.maximum(es - ea, 0) / 10.0,
        "wind_max": np.maximum(base["wind13"][sl], base["wind16"][sl]),
        "rain24": np.maximum(rain24, 0.0),
    }


def fetch_live(past_days: int = 31, forecast_days: int = 16) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Convenience: everything at 0.10° cell resolution (raw, not bias-corrected)."""
    g = load_grid()
    pts, codes = mesh_points(g)
    print(f"[open-meteo] {len(pts)} mesh points for {len(g)} cells", flush=True)
    H = fetch_hourly(pts, past_days, forecast_days)
    dates, arrs = hourly_to_base(H)
    cells = to_cells(arrs, codes)
    assert set(cells) == set(BASE_VARS)
    return dates, cells
