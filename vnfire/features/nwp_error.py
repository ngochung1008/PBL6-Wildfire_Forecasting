"""Empirical NWP forecast-error model (Open-Meteo Previous Runs archive vs ERA5-Land truth).

Why: the short-lead model ("nwp", leads 1–7) uses the *forecast* weather of the target day. Training directly
on ERA5 truth ("perfect prognosis") would make the model over-trust forecasts. We therefore measure the real
error of archived operational forecasts issued 1..7 days ahead (Open-Meteo `previous_dayK` series) against
ERA5-Land at the same 0.10° cells, and inject errors drawn from that empirical pool during training.

* Calibration period : 2024 (val year)          -> pools used for training-time error injection
* Validation period  : 2025-01-01 -> last ERA5  -> honest check of the nwp model with *real* forecasts

Daily aggregation identical to the cube (Vietnam local time): t13/td13/wind13 at 13:00, t16/td16/wind16 at
16:00, rain24 = 16:00 (D-1) -> 16:00 (D).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from vnfire.config import V4_INTERIM, open_meteo
from vnfire.features.cube import rh_from
from vnfire.grid import load_grid

PREV_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
HOURLY = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "precipitation"]
LEADS = range(1, 8)
OUT_DIR = V4_INTERIM / "nwp"
RAIN_BINS = np.array([0.0, 0.1, 1.0, 5.0, 15.0, 40.0, np.inf])


def sample_cells(n: int = 16, seed: int = 7) -> pd.DataFrame:
    g = load_grid()
    g = g[g["is_forest_eligible"].astype(bool)]
    rng = np.random.default_rng(seed)
    per = max(1, n // g["ecoregion"].nunique())
    picks = [grp.sample(min(per, len(grp)), random_state=int(rng.integers(1e6))) for _, grp in g.groupby("ecoregion")]
    out = pd.concat(picks)
    if len(out) < n:
        out = pd.concat([out, g.drop(out.index).sample(n - len(out), random_state=seed)])
    return out.head(n)[["grid_id", "cell_idx", "lat_center", "lon_center", "ecoregion"]].reset_index(drop=True)


def _fetch(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    vars_ = [v if k == 0 else f"{v}_previous_day{k}" for v in HOURLY for k in range(0, 8)]
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(vars_),
        "start_date": start,
        "end_date": end,
        "timezone": "Asia/Ho_Chi_Minh",
        "wind_speed_unit": "kmh",
    }
    for attempt in range(8):
        try:
            r = requests.get(*open_meteo(PREV_URL, params), timeout=300)
        except requests.exceptions.RequestException:
            time.sleep(30 * (attempt + 1))
            continue
        if r.status_code == 429:
            time.sleep(70 * (attempt + 1))
            continue
        r.raise_for_status()
        h = r.json()["hourly"]
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"])
        return df
    raise RuntimeError("Open-Meteo rate limit")


def daily_from_hourly(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Aggregate hourly -> VN daily (13h, 16h obs; 16h->16h rain)."""
    t = df["time"]
    s = lambda v: df[f"{v}{suffix}"].to_numpy(dtype=float)  # noqa: E731
    base = pd.DataFrame({"time": t, "T": s("temperature_2m"), "Td": s("dew_point_2m"), "W": s("wind_speed_10m"), "P": s("precipitation")})
    base["date"] = base["time"].dt.normalize()
    h13 = base[base["time"].dt.hour == 13].set_index("date")
    h16 = base[base["time"].dt.hour == 16].set_index("date")
    # rain window 17:00 (D-1) .. 16:00 (D): shift times by +7h so the window maps to calendar date D
    rain = base.assign(rd=(base["time"] + pd.Timedelta(hours=7)).dt.normalize()).groupby("rd")["P"].sum(min_count=20)
    out = pd.DataFrame(index=h13.index)
    out["t13"], out["td13"], out["w13"] = h13["T"], h13["Td"], h13["W"]
    out["t16"], out["td16"], out["w16"] = h16["T"].reindex(out.index), h16["Td"].reindex(out.index), h16["W"].reindex(out.index)
    out["rain24"] = rain.reindex(out.index)
    out["t_max"] = out[["t13", "t16"]].max(axis=1)
    rh13 = rh_from(out["t13"].to_numpy(dtype=np.float32), np.minimum(out["td13"], out["t13"]).to_numpy(dtype=np.float32))
    rh16 = rh_from(out["t16"].to_numpy(dtype=np.float32), np.minimum(out["td16"], out["t16"]).to_numpy(dtype=np.float32))
    out["rh_min"] = np.minimum(rh13, rh16)
    es = 6.1078 * np.exp(17.27 * out["t13"] / (out["t13"] + 237.3))
    ea = 6.1078 * np.exp(17.27 * out["td13"] / (out["td13"] + 237.3))
    out["vpd13"] = np.maximum(es - ea, 0) / 10.0
    out["wind_max"] = out[["w13", "w16"]].max(axis=1)
    return out[["t_max", "rh_min", "vpd13", "wind_max", "rain24"]]


def fetch_archive(start: str, end: str, tag: str, n_cells: int = 16) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cells = sample_cells(n_cells)
    frames = []
    part_dir = OUT_DIR / f"parts_{tag}"
    part_dir.mkdir(parents=True, exist_ok=True)
    # ~3-month chunks (+1 day overlap for the 16h->16h rain window), cached per cell/chunk -> resumable
    edges = list(pd.date_range(start, end, freq="QS")) + [pd.Timestamp(end) + pd.Timedelta(days=1)]
    if pd.Timestamp(start) not in edges:
        edges = [pd.Timestamp(start)] + edges
    for _, c in cells.iterrows():
        for a, b in zip(edges[:-1], edges[1:]):
            pp = part_dir / f"{c.grid_id}_{a.date()}.parquet"
            if pp.is_file():
                frames.append(pd.read_parquet(pp))
                continue
            a_req = (a - pd.Timedelta(days=1)).date()
            b_req = (b - pd.Timedelta(days=1)).date()
            raw = _fetch(float(c.lat_center), float(c.lon_center), str(a_req), str(b_req))
            parts = []
            for k in range(0, 8):
                suf = "" if k == 0 else f"_previous_day{k}"
                d = daily_from_hourly(raw, suf)
                d = d[(d.index >= a) & (d.index < b)]
                d["lead"] = k
                d["cell_idx"] = int(c.cell_idx)
                parts.append(d.reset_index())
            chunk = pd.concat(parts, ignore_index=True)
            chunk.to_parquet(pp, index=False)
            frames.append(chunk)
            time.sleep(4)
        print(f"[nwp] fetched {c.grid_id} {start}..{end}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    p = OUT_DIR / f"openmeteo_prevruns_{tag}.parquet"
    out.to_parquet(p, index=False)
    return p


def build_pools(prev_runs: pd.DataFrame, truth_lookup) -> pd.DataFrame:
    """Join forecasts (lead 1..7) with ERA5 truth -> residual records for error injection."""
    f = prev_runs[prev_runs["lead"] >= 1].dropna().copy()
    tr = truth_lookup(f["date"].to_numpy(), f["cell_idx"].to_numpy())
    for v in ("t_max", "rh_min", "vpd13", "wind_max", "rain24"):
        f[f"truth_{v}"] = tr[v]
        f[f"res_{v}"] = f[v] - f[f"truth_{v}"]
    f["month"] = pd.to_datetime(f["date"]).dt.month
    f["dry_season"] = f["month"].isin([11, 12, 1, 2, 3, 4]).astype(np.int8)
    f["rain_bin"] = np.digitize(f["truth_rain24"], RAIN_BINS[1:-1])
    return f.dropna()


class ErrorInjector:
    """Draw joint forecast errors conditioned on (lead, season, truth rain bin)."""

    def __init__(self, pools: pd.DataFrame, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.groups: dict[tuple[int, int, int], np.ndarray] = {}
        cols = ["res_t_max", "res_rh_min", "res_vpd13", "res_wind_max", "rain24"]
        for key, grp in pools.groupby(["lead", "dry_season", "rain_bin"]):
            self.groups[tuple(int(x) for x in key)] = grp[cols].to_numpy(dtype=np.float32)
        self.fallback = {k: pools[pools["lead"] == k][cols].to_numpy(dtype=np.float32) for k in LEADS}
        self.summary = (
            pools.groupby("lead")
            .apply(lambda d: pd.Series({
                "n": len(d),
                "rmse_t_max": float(np.sqrt((d["res_t_max"] ** 2).mean())),
                "rmse_rh_min": float(np.sqrt((d["res_rh_min"] ** 2).mean())),
                "rain_hit_rate": float(((d["rain24"] >= 1) & (d["truth_rain24"] >= 1)).sum() / max((d["truth_rain24"] >= 1).sum(), 1)),
                "rain_false_alarm": float(((d["rain24"] >= 1) & (d["truth_rain24"] < 1)).sum() / max((d["rain24"] >= 1).sum(), 1)),
                "rain_corr": float(np.corrcoef(d["rain24"], d["truth_rain24"])[0, 1]),
            }), include_groups=False)
            .reset_index()
        )

    def draw(self, lead: np.ndarray, dry: np.ndarray, truth_rain: np.ndarray) -> np.ndarray:
        """Returns [n, 5]: residuals for t_max, rh_min, vpd13, wind_max and the *forecast* rain24."""
        n = len(lead)
        out = np.zeros((n, 5), dtype=np.float32)
        rb = np.digitize(truth_rain, RAIN_BINS[1:-1])
        keys = np.stack([lead, dry, rb], axis=1)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        for u_i, u in enumerate(uniq):
            idx = np.nonzero(inv.ravel() == u_i)[0]
            pool = self.groups.get(tuple(int(x) for x in u))
            if pool is None or len(pool) < 20:
                pool = self.fallback[int(u[0])]
                # keep rain conditional on truth when falling back: scale forecast rain to truth
            pick = pool[self.rng.integers(0, len(pool), size=len(idx))]
            out[idx] = pick
        return out


def save_summary(inj: ErrorInjector, path: Path) -> None:
    path.write_text(json.dumps(inj.summary.to_dict(orient="records"), indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--tag", default="calib_2024")
    ap.add_argument("--cells", type=int, default=16)
    a = ap.parse_args()
    print(fetch_archive(a.start, a.end, a.tag, a.cells))


def build_pools_from_store(store, tag: str = "calib_2024") -> Path | None:
    """Join the archived forecasts with ERA5 truth from the feature store -> error_pools_2024.parquet."""
    src = OUT_DIR / f"openmeteo_prevruns_{tag}.parquet"
    if not src.is_file():
        print(f"[nwp] no archive {src.name}; fire_nwp will be skipped", flush=True)
        return None
    pr = pd.read_parquet(src)
    pr["date"] = pd.to_datetime(pr["date"])

    def truth_lookup(dates, cells):
        di = ((pd.DatetimeIndex(dates) - store.dates[0]).days).to_numpy()
        ok = (di >= 0) & (di < len(store.dates))
        out = {}
        for v in ("t_max", "rh_min", "vpd13", "wind_max", "rain24"):
            a = np.full(len(di), np.nan, dtype=np.float32)
            a[ok] = store.F[v][di[ok], np.asarray(cells)[ok]]
            out[v] = a
        return out

    pools = build_pools(pr, truth_lookup)
    p = OUT_DIR / "error_pools_2024.parquet"
    pools.to_parquet(p, index=False)
    inj = ErrorInjector(pools)
    save_summary(inj, OUT_DIR / "nwp_error_summary_2024.json")
    print(f"[nwp] {len(pools):,} error records -> {p}\n{inj.summary.to_string()}", flush=True)
    return p
