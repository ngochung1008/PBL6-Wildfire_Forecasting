"""Backtest on documented real wildfires (press reports + Global Fire Atlas polygons), 2024 -> today.

For each event and lead L in (1, 3, 7, 14, 30): pretend today is (start_date - L), forecast the start day with
everything after that hidden, and record where the event's 0.10° cell (or its 3x3 neighbourhood) ranks among the
2,793 cells. Baselines from the same as-of day: official Nesterov P × fuel and the fire climatology.
2024 events lie in the validation year (thresholds tuned there) and are reported separately from 2025+ (test).

Output: reports/v4/events_backtest.csv, reports/v4/events_backtest.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from vnfire.config import EVENT_CATALOG, REPORTS_V4, TEST_START
from vnfire.features.samples import FeatureStore
from vnfire.grid import cell_index_lookup, grid_id_010, neighbor_matrix
from vnfire.models.forecaster import Forecaster

LEADS = (1, 3, 7, 14, 30)


def _rank_pct(score: np.ndarray, idx: int) -> float:
    """Share of cells scored strictly higher (0 = best)."""
    return float((score > score[idx]).mean())


def _rank_in_province(score: np.ndarray, idx: int, members: np.ndarray) -> tuple[float, int]:
    """(share of the province's cells scored strictly higher, 1-based rank inside the province)."""
    s = score[members]
    higher = int((s > score[idx]).sum())
    return higher / len(members), higher + 1


PROV_TOP_FRAC = 0.05  # same shortlist rule as vnfire.ops.daily.add_province_topk


def run(store: FeatureStore | None = None, fc: Forecaster | None = None) -> dict:
    store = store or FeatureStore()
    fc = fc or Forecaster()
    ev = pd.read_parquet(EVENT_CATALOG)
    ev["start_date"] = pd.to_datetime(ev["start_date"])
    ev = ev[ev["start_date"] >= "2024-01-01"].copy()
    lut = cell_index_lookup()
    ev["cell_idx"] = pd.Series(grid_id_010(ev["lat"].to_numpy(), ev["lon"].to_numpy()), index=ev.index).map(lut)
    ev = ev[ev["cell_idx"].notna() & (ev["cell_idx"] < store.n_cells)]
    adj = neighbor_matrix(1, include_self=True, g=store.grid).tocsr()
    fc.bind(store)
    names = store.feature_names()
    ix = {n: i for i, n in enumerate(names)}
    cells = np.arange(store.n_cells)
    from vnfire.admin2025 import province_table

    pt = province_table()
    prov = (store.grid["grid_id"].map(pt.set_index("grid_id")["province"]).fillna("").to_numpy()
            if pt is not None else np.full(store.n_cells, ""))
    members_of = {pv: np.nonzero(prov == pv)[0] for pv in np.unique(prov)}
    from vnfire.regions import region_names_of

    _regions = region_names_of(store.grid)
    _thr_cache: dict = {}

    def thr_cell(L: int) -> np.ndarray:  # ngưỡng phục vụ theo ô (toàn quốc hoặc theo vùng)
        if L not in _thr_cache:
            _thr_cache[L] = fc.thresholds_for("fire_core", L, _regions)
        return _thr_cache[L]

    rows = []
    for _, e in ev.iterrows():
        c = int(e["cell_idx"])
        nb = adj.indices[adj.indptr[c] : adj.indptr[c + 1]]
        mem = members_of[prov[c]]
        quota = max(1, int(np.ceil(PROV_TOP_FRAC * len(mem))))
        for L in LEADS:
            t0 = store.date_index(e["start_date"]) - L
            if t0 < 0 or t0 >= len(store.dates):
                continue
            X = store.make_X(np.full(store.n_cells, t0), cells, np.full(store.n_cells, L), use_loyo=False)
            p = fc.predict("fire_core", X, L)
            fuel = np.clip(X[:, ix["s_fuel_prob_mean"]], 0, 1)
            nest = np.expm1(X[:, ix["nesterov_log"]]) * fuel
            clim = X[:, ix["T_clim_ff"]]
            p_nb = np.asarray([p[nb].max()])
            rp_v4, rk_v4 = _rank_in_province(p, c, mem)
            rp_ne, rk_ne = _rank_in_province(nest, c, mem)
            rp_cl, rk_cl = _rank_in_province(clim, c, mem)
            rows.append({
                "event_id": e["event_id"], "event_name": e["event_name"], "province": e["province"],
                "source_type": e["source_type"], "start_date": str(e["start_date"].date()),
                "set": "test" if e["start_date"] >= pd.Timestamp(TEST_START) else "val_2024", "lead": L,
                "p_fire": round(float(p[c]), 5), "alert": int(p[c] >= thr_cell(L)[c]),
                "alert_3x3": int(any(p[j] >= thr_cell(L)[j] for j in nb)),
                "rank_pct_v4": round(_rank_pct(p, c), 4),
                "rank_pct_v4_3x3": round(float((p > p_nb[0]).mean()), 4),
                "rank_pct_nesterov": round(_rank_pct(nest, c), 4),
                "rank_pct_climatology": round(_rank_pct(clim, c), 4),
                "province_2025": prov[c], "province_cells": int(len(mem)), "province_quota": quota,
                "rank_in_province_v4": rk_v4, "rank_in_province_nesterov": rk_ne, "rank_in_province_climatology": rk_cl,
                "rank_pct_in_province_v4": round(rp_v4, 4), "rank_pct_in_province_nesterov": round(rp_ne, 4),
                "rank_pct_in_province_climatology": round(rp_cl, 4),
            })
    df = pd.DataFrame(rows)
    REPORTS_V4.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS_V4 / "events_backtest.csv", index=False, encoding="utf-8-sig")
    summ: dict = {}
    for (s, L), g in df.groupby(["set", "lead"]):
        summ.setdefault(s, {})[int(L)] = {
            "events": int(len(g)),
            "v4_in_top5pct": round(float((g["rank_pct_v4"] < 0.05).mean()), 3),
            "v4_3x3_in_top5pct": round(float((g["rank_pct_v4_3x3"] < 0.05).mean()), 3),
            "nesterov_in_top5pct": round(float((g["rank_pct_nesterov"] < 0.05).mean()), 3),
            "climatology_in_top5pct": round(float((g["rank_pct_climatology"] < 0.05).mean()), 3),
            "v4_alert_rate": round(float(g["alert"].mean()), 3),
            "v4_alert_3x3_rate": round(float(g["alert_3x3"].mean()), 3),
            "median_rank_pct_v4": round(float(g["rank_pct_v4"].median()), 4),
            "median_rank_pct_nesterov": round(float(g["rank_pct_nesterov"].median()), 4),
            # per-province shortlist (5% of the province's cells): what one provincial Kiểm lâm unit would patrol
            "v4_in_province_shortlist": round(float((g["rank_in_province_v4"] <= g["province_quota"]).mean()), 3),
            "nesterov_in_province_shortlist": round(float((g["rank_in_province_nesterov"] <= g["province_quota"]).mean()), 3),
            "climatology_in_province_shortlist": round(float((g["rank_in_province_climatology"] <= g["province_quota"]).mean()), 3),
            "median_rank_pct_in_province_v4": round(float(g["rank_pct_in_province_v4"].median()), 4),
            "median_rank_pct_in_province_nesterov": round(float(g["rank_pct_in_province_nesterov"].median()), 4),
            "median_rank_pct_in_province_climatology": round(float(g["rank_pct_in_province_climatology"].median()), 4),
        }
    (REPORTS_V4 / "events_backtest.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=2, ensure_ascii=False), flush=True)
    return summ


if __name__ == "__main__":
    run()
