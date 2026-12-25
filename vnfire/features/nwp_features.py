"""Forecast-weather features for the target day (short-lead "nwp" model).

Two sources with *identical* definitions:
  * training / simulated evaluation: ERA5-Land truth at the target days + empirical forecast errors
    (ErrorInjector, calibrated on real archived Open-Meteo forecasts)
  * live / archived-forecast evaluation: real Open-Meteo forecasts aggregated with nwp_error.daily_from_hourly
"""

from __future__ import annotations

import numpy as np

from vnfire.features.nwp_error import ErrorInjector
from vnfire.features.samples import NWP_FEATURES, FeatureStore


def inject_nwp(store: FeatureStore, t0: np.ndarray, cell: np.ndarray, lead: np.ndarray, inj: ErrorInjector) -> dict[str, np.ndarray]:
    n = len(t0)
    F = store.F
    month = store.dates[np.minimum(t0 + lead, len(store.dates) - 1)].month.to_numpy()
    out = {k: np.zeros(n, dtype=np.float32) for k in NWP_FEATURES}
    rain_sum = np.zeros(n, dtype=np.float32)
    run = F["dry_days"][t0, cell].astype(np.float32).copy()
    for j in range(1, int(lead.max()) + 1):
        m = lead >= j
        if not m.any():
            break
        tj = t0[m] + j
        cj = cell[m]
        truth_rain = F["rain24"][tj, cj]
        mon = store.dates[tj].month.to_numpy()
        dry = np.isin(mon, [11, 12, 1, 2, 3, 4]).astype(np.int64)
        draw = inj.draw(np.full(m.sum(), j, dtype=np.int64), dry, truth_rain)
        fc_rain = np.maximum(draw[:, 4], 0.0)
        rain_sum[m] += fc_rain
        run[m] = np.where(fc_rain < 1.0, run[m] + 1.0, 0.0)
        last = m.copy()
        last[m] = lead[m] == j
        if last.any():
            sel = lead[m] == j
            ti, ci = tj[sel], cj[sel]
            out["nwp_t_max_T"][last] = F["t_max"][ti, ci] + draw[sel, 0]
            out["nwp_rh_min_T"][last] = np.clip(F["rh_min"][ti, ci] + draw[sel, 1], 1, 100)
            out["nwp_vpd13_T"][last] = np.maximum(F["vpd13"][ti, ci] + draw[sel, 2], 0)
            out["nwp_wind_max_T"][last] = np.maximum(F["wind_max"][ti, ci] + draw[sel, 3], 0)
            out["nwp_rain24_T"][last] = fc_rain[sel]
    out["nwp_rain_sum_to_T"] = rain_sum
    out["nwp_dry_days_to_T"] = run
    _ = month
    return out


def nwp_from_daily_forecast(daily: dict[str, np.ndarray], dry_days_t0: np.ndarray, lead: int) -> dict[str, np.ndarray]:
    """daily[var] shape [lead_days(1..lead), cells] of real forecasts for days t0+1..t0+lead."""
    rain = np.maximum(daily["rain24"][:lead], 0.0)
    run = dry_days_t0.astype(np.float32).copy()
    for j in range(lead):
        run = np.where(rain[j] < 1.0, run + 1.0, 0.0)
    return {
        "nwp_t_max_T": daily["t_max"][lead - 1],
        "nwp_rh_min_T": daily["rh_min"][lead - 1],
        "nwp_vpd13_T": daily["vpd13"][lead - 1],
        "nwp_wind_max_T": daily["wind_max"][lead - 1],
        "nwp_rain24_T": rain[lead - 1],
        "nwp_rain_sum_to_T": rain.sum(axis=0),
        "nwp_dry_days_to_T": run,
    }
