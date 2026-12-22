"""Head-to-head with the official Copernicus CEMS / GWIS / EFFIS fire-danger products on the v4 test period.

Two products from the CEMS Early Warning Data Store (EWDS, https://ewds.climate.copernicus.eu):

1. ``cems-fire-historical-v1`` (GEFF driven by ERA5 reanalysis = *observed* weather). Scored on the target day
   itself, i.e. as if GWIS had a perfect weather forecast. This is an upper bound for every GWIS 1–10 day
   forecast, which uses imperfect forecast weather. Indices: Canadian FWI (+ FFMC, DC), Australian McArthur
   FFDI, US NFDRS energy release component, burning index and Keetch–Byram drought index.
2. ``cems-fire-seasonal`` (GEFF driven by SEAS5, issued on the 1st of each month, up to ~7 months ahead).
   For lead k and target day T the forecast used is the latest issue available at t0 = T − k
   (issue + PUBLICATION_DELAY_DAYS <= t0), ensemble mean, valid on T. Compared with v4 at the same lead.

Every index is scored raw and multiplied by the cell fuel probability (same treatment as the Nesterov and FWI
baselines in evaluate.py). Same rows as v4: every cell x every labelled target day of the test period.

Needs the EWDS terms of use accepted once for the account of the CDS key (https://ewds.climate.copernicus.eu,
"Terms of use of the CEMS Early Warning Data Store"). The CDS personal access token works on EWDS.
Output: reports/v4/gwis_comparison.json, reports/v4/GWIS_COMPARISON.md
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vnfire.config import REPORTS_V4, TEST_START, V4_RAW
from vnfire.features.samples import FeatureStore
from vnfire.models.forecaster import Forecaster

EWDS_URL = "https://ewds.climate.copernicus.eu/api"
AREA = [24.0, 102.0, 8.0, 110.0]  # N, W, S, E (Vietnam)
GWIS_DIR = V4_RAW / "gwis"
HIST_VARS = {
    "fire_weather_index": "FWI (Canada, GWIS)",
    "fire_danger_index": "FFDI McArthur (Australia)",
    "energy_release_component": "ERC (NFDRS, USA)",
    "burning_index": "BI (NFDRS, USA)",
    "keetch_byram_drought_index": "KBDI",
    "fine_fuel_moisture_code": "FFMC",
    "drought_code": "DC",
}
SEAS_VARS = {"fire_weather_index": "FWI seasonal (GWIS/SEAS5)", "fire_danger_index": "FFDI seasonal (GWIS/SEAS5)"}
HIST_LEADS = (1, 3, 7)
SEAS_LEADS = (14, 30, 45, 60, 90)
PUBLICATION_DELAY_DAYS = 6  # seasonal runs of the 1st are not public on the 1st; be conservative
SEAS_MAX_LEAD_DAYS = 125


def pr_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    from sklearn.metrics import average_precision_score

    return round(float(average_precision_score(y, s)), 5) if 0 < y.sum() < len(y) else None


def _client():
    import cdsapi

    key = os.environ.get("CDSAPI_KEY") or os.environ.get("CDS_KEY")
    if not key:
        rc = Path.home() / ".cdsapirc"
        m = re.search(r"key:\s*(\S+)", rc.read_text()) if rc.is_file() else None
        key = m.group(1) if m else None
    if not key:
        raise RuntimeError("no CDS/EWDS key (Modal secret cds-api or ~/.cdsapirc)")
    return cdsapi.Client(url=EWDS_URL, key=key, quiet=True, progress=False)


def _retrieve(c, dataset: str, req: dict, out: Path) -> Path:
    if out.is_file() and out.stat().st_size > 0:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    for attempt in range(6):
        try:
            c.retrieve(dataset, req).download(str(tmp))
            tmp.replace(out)
            return out
        except Exception as exc:  # never echo the key: cdsapi messages do not contain it, but be safe
            msg = str(exc)
            if "required site policies" in msg or "licence" in msg.lower():
                raise RuntimeError("EWDS terms of use not accepted for this account: accept them at "
                                   "https://ewds.climate.copernicus.eu (Terms of use of the CEMS Early Warning Data Store). "
                                   f"Server said: {msg[:240]}") from None
            print(f"[gwis] retry {attempt + 1} {out.name}: {msg[:160]}", flush=True)
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"EWDS download failed: {out.name}")


def download(last: pd.Timestamp) -> None:
    c = _client()
    months = pd.period_range(pd.Timestamp(TEST_START).to_period("M"), last.to_period("M"), freq="M")
    for m in months:  # reanalysis-driven indices, one file per month
        days = [f"{d:02d}" for d in range(1, m.days_in_month + 1)]
        req = {"product_type": ["reanalysis"], "variable": list(HIST_VARS), "system_version": ["4_1"],
               "year": [str(m.year)], "month": [f"{m.month:02d}"], "day": days, "grid": "0.25/0.25",
               "data_format": "netcdf", "area": AREA}
        out = GWIS_DIR / "hist" / f"gwis_hist_{m.year}_{m.month:02d}.nc"
        try:
            _retrieve(c, "cems-fire-historical-v1", dict(req, dataset_type="consolidated_dataset"), out)
        except RuntimeError as exc:
            if "terms of use" in str(exc):
                raise
            _retrieve(c, "cems-fire-historical-v1", dict(req, dataset_type="intermediate_dataset"), out)
        print(f"[gwis] historical {m}", flush=True)
    first_issue = (pd.Timestamp(TEST_START) - pd.Timedelta(days=SEAS_MAX_LEAD_DAYS)).to_period("M")
    for m in pd.period_range(first_issue, last.to_period("M"), freq="M"):
        hours = [str(12 + 24 * d) for d in range(SEAS_MAX_LEAD_DAYS + 31)]
        req = {"variable": list(SEAS_VARS), "release_version": "5", "year": [str(m.year)], "month": [f"{m.month:02d}"],
               "day": ["01"], "leadtime_hour": hours, "data_format": "netcdf", "area": AREA}
        try:
            _retrieve(c, "cems-fire-seasonal", req, GWIS_DIR / "seasonal" / f"gwis_seas_{m.year}_{m.month:02d}.nc")
            print(f"[gwis] seasonal issue {m}", flush=True)
        except RuntimeError as exc:
            if "terms of use" in str(exc):
                raise
            print(f"[gwis] seasonal issue {m} unavailable: {str(exc)[:120]}", flush=True)


def _open(path: Path):
    import xarray as xr

    ds = xr.open_dataset(path)
    ren = {k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in ds.dims or k in ds.coords}
    return ds.rename(ren)


def _nearest_index(grid_lat: np.ndarray, grid_lon: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (np.abs(grid_lat[None, :] - lat[:, None]).argmin(1), np.abs(grid_lon[None, :] - lon[:, None]).argmin(1))


def _short_names(ds) -> dict[str, str]:
    """EWDS netcdf files use GRIB short names; map them back by long_name."""
    m = {}
    for n in ds.data_vars:
        ln = ds[n].attrs.get("long_name", "").lower().replace("-", " ").replace("_", " ")
        for v in list(HIST_VARS) + list(SEAS_VARS):
            if v.replace("_", " ") in ln or n == v:
                m[v] = n
    miss = [n for n in ds.data_vars if n not in m.values()]
    if miss:
        print(f"[gwis] unmatched variables: {[(n, ds[n].attrs.get('long_name')) for n in miss]}", flush=True)
    return m


def run() -> dict:
    t_all = time.perf_counter()
    store = FeatureStore()
    fc = Forecaster().bind(store)
    last = store.dates[np.nonzero(store.label_valid)[0].max()]
    download(last)
    feat = store.feature_names()
    fuel_col = feat.index("s_fuel_prob_mean")
    lat = store.grid["lat_center"].to_numpy(); lon = store.grid["lon_center"].to_numpy()

    # ---------------------------------------------------------------- 1. reanalysis-driven (perfect weather)
    hist = {v: np.full((len(store.dates), store.n_cells), np.nan, np.float32) for v in HIST_VARS}
    for f in sorted((GWIS_DIR / "hist").glob("gwis_hist_*.nc")):
        ds = _open(f)
        names = _short_names(ds)
        tname = "valid_time" if "valid_time" in ds.coords else "time"
        iy, ix = _nearest_index(ds["lat"].values, ds["lon"].values, lat, lon)
        days = pd.to_datetime(ds[tname].values).normalize()
        ok = (days >= store.dates[0]) & (days <= store.dates[-1])
        ti = np.array([store.date_index(d) for d in days[ok]], dtype=int)
        for v, n in names.items():
            if v in hist:
                hist[v][ti] = ds[n].values[ok][:, iy, ix]
    res: dict = {"test_period": [str(TEST_START), str(last.date())], "source": "Copernicus CEMS EWDS (GEFF v4.1 / seasonal v5)",
                 "historical_perfect_weather": {}, "seasonal": {}}
    for L in HIST_LEADS:
        rows = store.full_grid_rows(TEST_START, last, L)
        X = store.make_X(rows["t0"], rows["cell"], rows["lead"])
        y = rows["y"]
        fuel = np.clip(X[:, fuel_col], 0, 1)
        p4 = fc.predict("fire_core", X, L)
        e = {"n": int(len(y)), "positives": int(y.sum()), "v4_fire_core": pr_auc(y, p4)}
        for v, lab in HIST_VARS.items():
            s = hist[v][rows["T"], rows["cell"]]
            keep = np.isfinite(s)
            cov = float(keep.mean())
            if cov < 0.5:
                e[v] = {"label": lab, "coverage": round(cov, 4)}
                continue
            e[v] = {"label": lab, "coverage": round(cov, 4), "last_day": str(store.dates[rows["T"][keep].max()].date()),
                    "pr_auc": pr_auc(y[keep], s[keep]), "pr_auc_x_fuel": pr_auc(y[keep], s[keep] * fuel[keep]),
                    "v4_same_rows": pr_auc(y[keep], p4[keep])}
        res["historical_perfect_weather"][int(L)] = e
        print(f"[gwis hist L={L}] v4(all rows)={e['v4_fire_core']} " + " ".join(
            f"{v}={e[v].get('pr_auc_x_fuel')}" for v in HIST_VARS), flush=True)

    # ---------------------------------------------------------------- 2. seasonal forecasts (issued monthly)
    seas_files = {pd.Period(re.search(r"(\d{4})_(\d{2})", f.name).group(0).replace("_", "-"), "M"): f
                  for f in (GWIS_DIR / "seasonal").glob("gwis_seas_*.nc")}
    cache: dict = {}

    def seas_field(issue: pd.Period, v: str):
        if (issue, v) not in cache:
            ds = _open(seas_files[issue])
            names = _short_names(ds)
            if v not in names:
                cache[(issue, v)] = None
            else:
                a = ds[names[v]]
                if "number" in a.dims:
                    a = a.mean("number")
                lt = "step" if "step" in a.dims else ("leadtime_hour" if "leadtime_hour" in a.dims else a.dims[0])
                iy, ix = _nearest_index(ds["lat"].values, ds["lon"].values, lat, lon)
                arr = a.values  # [lead, lat, lon]
                steps = a[lt].values
                lead_days = ((pd.to_timedelta(steps) / pd.Timedelta(hours=1)).astype(float) if np.issubdtype(steps.dtype, np.timedelta64)
                             else steps.astype(float)) // 24
                cache[(issue, v)] = (lead_days.astype(int), arr[:, iy, ix])
        return cache[(issue, v)]

    for L in SEAS_LEADS:
        rows = store.full_grid_rows(TEST_START, last, L)
        X = store.make_X(rows["t0"], rows["cell"], rows["lead"])
        y = rows["y"]
        fuel = np.clip(X[:, fuel_col], 0, 1)
        t0_dates = store.dates[rows["t0"]]
        T_dates = store.dates[rows["T"]]
        issue = (t0_dates - pd.Timedelta(days=PUBLICATION_DELAY_DAYS)).to_period("M")
        e = {"n": int(len(y)), "positives": int(y.sum()), "v4_fire_core": pr_auc(y, fc.predict("fire_core", X, L))}
        for v, lab in SEAS_VARS.items():
            s = np.full(len(y), np.nan, np.float32)
            for iss in np.unique(issue):
                if iss not in seas_files:
                    continue
                f = seas_field(iss, v)
                if f is None:
                    continue
                ld, arr = f
                m = np.asarray(issue == iss)
                d = ((T_dates[m] - iss.start_time).days).to_numpy()
                pos = np.searchsorted(ld, d)
                okm = (pos < len(ld)) & (ld[np.minimum(pos, len(ld) - 1)] == d)
                idx = np.nonzero(m)[0][okm]
                s[idx] = arr[pos[okm], rows["cell"][idx]]
            cov = float(np.isfinite(s).mean())
            if cov < 0.5:
                e[v] = {"label": lab, "coverage": round(cov, 4)}
                continue
            keep = np.isfinite(s)
            e[v] = {"label": lab, "coverage": round(cov, 4),
                    "pr_auc": pr_auc(y[keep], s[keep]), "pr_auc_x_fuel": pr_auc(y[keep], s[keep] * fuel[keep]),
                    "v4_same_rows": pr_auc(y[keep], fc.predict("fire_core", X[keep], L))}
        res["seasonal"][int(L)] = e
        print(f"[gwis seas L={L}] v4={e['v4_fire_core']} " + " ".join(
            f"{v}={e[v].get('pr_auc_x_fuel')}(v4 same rows {e[v].get('v4_same_rows')})" for v in SEAS_VARS), flush=True)

    res["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    REPORTS_V4.mkdir(parents=True, exist_ok=True)
    (REPORTS_V4 / "gwis_comparison.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    write_markdown(res)
    return res


def write_markdown(res: dict) -> None:
    f = lambda d, k: "—" if not isinstance(d, dict) or d.get(k) is None else f"{d[k]:.3f}"
    out = ["# So sánh với chỉ số nguy cơ cháy chính thức của Copernicus CEMS / GWIS / EFFIS", "",
           f"Tập test {res['test_period'][0]} → {res['test_period'][1]}, mọi ô × mọi ngày có nhãn. PR-AUC (cao hơn là tốt hơn). "
           "Chỉ số GWIS được chấm cả dạng thô và nhân với xác suất vật liệu cháy của ô (cách xử lý giống baseline Nesterov/FWI).", "",
           "## 1. GWIS với thời tiết thực đo (ERA5) — mức trần của dự báo GWIS 1–10 ngày", "",
           "| Lead | v4 core (cùng dòng) | " + " | ".join(HIST_VARS.values()) + " |", "|---:|---:|" + "---:|" * len(HIST_VARS)]
    for L, e in res["historical_perfect_weather"].items():
        v4s = next((e[v]["v4_same_rows"] for v in HIST_VARS if isinstance(e.get(v), dict) and "v4_same_rows" in e[v]), e["v4_fire_core"])
        out.append(f"| {L} | **{v4s:.3f}** | " + " | ".join(
            f"{f(e[v], 'pr_auc')} / {f(e[v], 'pr_auc_x_fuel')}" for v in HIST_VARS) + " |")
    out += ["", "Mỗi ô chỉ số: thô / × vật liệu cháy.", "", "## 2. Dự báo mùa GWIS (SEAS5, phát hành ngày 1 hằng tháng)", "",
            "| Lead | v4 core (cùng dòng) | " + " | ".join(SEAS_VARS.values()) + " |", "|---:|---:|" + "---:|" * len(SEAS_VARS)]
    for L, e in res["seasonal"].items():
        v4s = next((e[v]["v4_same_rows"] for v in SEAS_VARS if isinstance(e.get(v), dict) and "v4_same_rows" in e[v]), e["v4_fire_core"])
        out.append(f"| {L} | **{v4s:.3f}** | " + " | ".join(f"{f(e[v], 'pr_auc')} / {f(e[v], 'pr_auc_x_fuel')}" for v in SEAS_VARS) + " |")
    (REPORTS_V4 / "GWIS_COMPARISON.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
