"""Grid 0.1° — audit of fire-label sources before a multi-sensor label union (local CPU, no training).

Sources, all on the Vietnam local calendar day and the 2,793-cell grid:
  L0   current label  : primary VIIRS sensor of the day (S-NPP, else NOAA-20), class forest, confidence n/h
  N/J1 VIIRS per sensor (S-NPP / NOAA-20), classes forest + wildland (+ agro reported separately)
  MOD  MODIS Terra + Aqua (C6.1, conf >= 30), class from the 0.01° pixel majority of VIIRS points (else 'unk')
  GFA  Global Fire Atlas ignitions (from MCD64A1 burn dates): cell of the ignition point on start_date

Questions answered:
  1. how many fire cell-days each source adds over L0, per year (and the sensor-count drift 2012-17 vs 2018+)
  2. how many NEW-fire events (clean 3x3 for 7 days, 24h) each label has, and how many are invisible to L0
  3. agreement with an independent source (GFA ignitions, MCD64A1-based): share matched within 3x3 and ±1 day
  4. v3 (WBNnR fold B, eval 2024, 24h): how many of its 'false alarms' are fires under the union label
Output: data/05_multimodal_fusion/g010/g010_label_sources_audit.json
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.samples import FeatureStore  # noqa: E402

OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_label_sources_audit.json"
GFA = ROOT / "data" / "03_thermal_fire_detection" / "raw" / "gfa" / "SHP_ignitions.zip"
INTERIM = ROOT / "data" / "v4" / "interim"
B3 = np.ones((3, 3), bool)
spec = __import__("importlib.util").util.spec_from_file_location("cov", ROOT / "ml_pipeline" / "06_grid010" / "11_g010_fresh_event_coverage.py")
cov = __import__("importlib.util").util.module_from_spec(spec)
spec.loader.exec_module(cov)


def log(m):
    print(f"[labels {time.strftime('%H:%M:%S')}] {m}", flush=True)


def cube(points: pd.DataFrame, d_index: pd.Series, nD: int, nC: int) -> np.ndarray:
    di = d_index.reindex(pd.to_datetime(points["vn_date"])).to_numpy()
    ok = ~np.isnan(di)
    a = np.zeros((nD, nC), bool)
    a[di[ok].astype(int), points["cell_idx"].to_numpy()[ok].astype(int)] = True
    return a


def main() -> None:
    S = FeatureStore(mmap=True)
    R = cov.Raster(S.grid)
    dates = pd.DatetimeIndex(S.dates)
    nD, nC = len(dates), S.n_cells
    d_index = pd.Series(np.arange(nD), index=dates)
    valid = np.asarray(S.label_valid, bool)
    L0 = np.asarray(S.y_fire, np.int8) > 0
    years = dates.year.to_numpy()

    # ---------------------------------------------------------------- VIIRS per sensor and class
    p = pd.read_parquet(INTERIM / "firms_points.parquet", columns=["satellite", "vn_date", "cell_idx", "pix_r", "pix_c", "fire_class", "confidence"])
    nrt = pd.read_parquet(INTERIM / "firms_nrt_points.parquet")
    last = p.groupby("satellite")["vn_date"].max()
    nrt = nrt[nrt["vn_date"] > nrt["satellite"].map(last).fillna(pd.Timestamp("1900-01-01"))]
    p = pd.concat([p, nrt[[c for c in p.columns if c in nrt.columns]]], ignore_index=True)
    p["fire_class"] = p["fire_class"].astype(str)
    fw = p["fire_class"].isin(["forest", "wildland"])
    C = {}
    for s in ("N", "N20"):
        C[f"{s}_forest"] = cube(p[(p.satellite == s) & (p.fire_class == "forest")], d_index, nD, nC)
        C[f"{s}_fw"] = cube(p[(p.satellite == s) & fw], d_index, nD, nC)
        C[f"{s}_agro"] = cube(p[(p.satellite == s) & (p.fire_class == "agro")], d_index, nD, nC)
    log(f"VIIRS cubes built ({len(p):,} points)")

    # ---------------------------------------------------------------- MODIS with pixel-majority class
    m = pd.read_parquet(INTERIM / "modis_points.parquet")
    mn = INTERIM / "modis_nrt_points.parquet"
    if mn.is_file():
        x = pd.read_parquet(mn)
        lm = m.groupby("satellite")["vn_date"].max()
        m = pd.concat([m, x[x["vn_date"] > x["satellite"].map(lm).fillna(pd.Timestamp("1900-01-01"))]], ignore_index=True)
    m = m[m["vn_date"] >= dates[0]]
    lk = p.groupby(["pix_r", "pix_c"])["fire_class"].agg(lambda s: s.value_counts().index[0]).rename("cls").reset_index()
    from vnfire.grid import pixel_id_001
    m["pix_r"], m["pix_c"] = pixel_id_001(m["latitude"].to_numpy(), m["longitude"].to_numpy())
    m = m.merge(lk, on=["pix_r", "pix_c"], how="left")
    m["cls"] = m["cls"].fillna("unk")
    C["MOD_fw"] = cube(m[m.cls.isin(["forest", "wildland"])], d_index, nD, nC)
    C["MOD_unk"] = cube(m[m.cls == "unk"], d_index, nD, nC)
    log(f"MODIS: {len(m):,} points, class shares {m.cls.value_counts(normalize=True).round(3).to_dict()}")

    # ---------------------------------------------------------------- GFA ignitions
    import geopandas as gpd
    from vnfire.grid import cell_index_lookup, grid_id_010
    lut = cell_index_lookup()
    rows = []
    for y in range(dates[0].year, dates[-1].year + 1):
        try:
            g = gpd.read_file(f"zip://{GFA.as_posix()}!GFA_v20260408_ignitions_{y}.shp", bbox=(102, 8, 110, 24), ignore_geometry=True)
        except Exception as e:  # noqa: BLE001
            log(f"GFA {y}: {str(e)[:80]}")
            continue
        g["cell_idx"] = pd.Series(grid_id_010(g["lat"].to_numpy(), g["lon"].to_numpy())).map(lut).to_numpy()
        g = g[g["cell_idx"].notna()]
        rows.append(g[["start_date", "cell_idx", "size", "landcover"]])
    G = pd.concat(rows, ignore_index=True)
    G["vn_date"] = pd.to_datetime(G["start_date"])
    G["cell_idx"] = G["cell_idx"].astype(int)
    C["GFA"] = cube(G, d_index, nD, nC)
    log(f"GFA ignitions in cells: {len(G):,} ({G.vn_date.min().date()} .. {G.vn_date.max().date()})")

    # ---------------------------------------------------------------- label variants
    V = {
        "L0_primary_forest": L0,
        "L1_primary_forest+wild": None,
        "L2_viirs_union_fw": C["N_fw"] | C["N20_fw"],
        "L3_viirs+modis_fw": C["N_fw"] | C["N20_fw"] | C["MOD_fw"],
    }
    # primary sensor of the day = S-NPP if it delivered any point over Vietnam that day (same rule as vnfire)
    dn = d_index.reindex(pd.to_datetime(p.loc[p.satellite == "N", "vn_date"])).dropna().astype(int).to_numpy()
    prim_n = (np.bincount(dn, minlength=nD) > 0)[:, None]
    V["L1_primary_forest+wild"] = np.where(prim_n, C["N_fw"], C["N20_fw"])
    chk = np.where(prim_n, C["N_forest"], C["N20_forest"])
    log(f"rebuilt primary-forest label vs cube y_fire: agreement on fire cell-days {float((chk & L0).sum() / max(L0.sum(), 1)):.4f}, "
        f"extra {int((chk & ~L0).sum())}")
    out = {"years": {}, "notes": []}
    for y in range(2012, dates[-1].year + 1):
        t = (years == y) & valid
        r = {k: int(v[t].sum()) for k, v in V.items()}
        r.update({f"src_{k}": int(C[k][t].sum()) for k in ("N_forest", "N20_forest", "N_fw", "N20_fw", "N_agro", "MOD_fw", "MOD_unk", "GFA")})
        r["valid_days"] = int(t.sum())
        out["years"][y] = r
    tab = pd.DataFrame(out["years"]).T
    log("cell-days per year:\n" + tab[["valid_days", "L0_primary_forest", "L1_primary_forest+wild", "L2_viirs_union_fw", "L3_viirs+modis_fw", "src_GFA"]].to_string())

    # sensor drift: union / single primary, before vs after NOAA-20
    for a, b in (("L2_viirs_union_fw", "L1_primary_forest+wild"),):
        pre = tab.loc[2013:2017, a].sum() / tab.loc[2013:2017, b].sum()
        post = tab.loc[2019:2025, a].sum() / tab.loc[2019:2025, b].sum()
        out["drift_union_over_primary"] = {"2013-17": round(float(pre), 3), "2019-25": round(float(post), 3)}
        log(f"drift {a}/{b}: 2013-17 {pre:.3f} vs 2019-25 {post:.3f}")

    # ---------------------------------------------------------------- new-fire events (24h, clean 3x3 for 7 days) per label
    def clean_of(Y):
        cs = np.cumsum(Y, axis=0, dtype=np.int32)
        f7 = cs.copy()
        f7[7:] -= cs[:-7]
        return f7 > 0

    span = np.nonzero((years >= 2019) & (years <= 2025))[0]
    span = span[valid[span] & valid[np.minimum(span + 1, nD - 1)]]
    ev = {}
    for name in ("L0_primary_forest", "L2_viirs_union_fw", "L3_viirs+modis_fw"):
        Y = V[name]
        f7 = clean_of(Y)
        n_ev, cells = 0, np.zeros((nD, nC), bool)
        for t0 in span[:-1]:
            clean = ~R.dilate(f7[t0], 1)
            lab, n = ndimage.label(R.to2d(Y[t0 + 1] & clean), structure=B3)
            n_ev += n
            cells[t0 + 1] = Y[t0 + 1] & clean
        ev[name] = (n_ev, cells)
    # how many union new-event cells are visible (any fire within 3x3, ±1 day) in L0
    L0d = np.zeros_like(L0)
    for t in range(nD):
        L0d[t] = R.dilate(L0[max(t - 1, 0): t + 2].any(0), 1)
    out["new_events_2019_2025"] = {}
    for name, (n_ev, cells) in ev.items():
        seen = cells & L0d
        out["new_events_2019_2025"][name] = {"events": int(n_ev), "event_cells": int(cells.sum()),
                                             "event_cells_seen_by_L0_3x3_pm1d": round(float(seen.sum() / max(cells.sum(), 1)), 3)}
    log(f"new events 2019-2025: {out['new_events_2019_2025']}")

    # ---------------------------------------------------------------- agreement with GFA ignitions (independent, MCD64A1)
    gfa = C["GFA"]
    agree = {}
    tt = np.nonzero((years >= 2013) & (years <= 2025) & valid)[0]
    for name in ("L0_primary_forest", "L2_viirs_union_fw", "L3_viirs+modis_fw"):
        Y = V[name]
        hit = n = 0
        for t in tt:
            g = gfa[t]
            if not g.any():
                continue
            near = R.dilate(Y[max(t - 1, 0): t + 2].any(0), 1)
            hit += int((g & near).sum())
            n += int(g.sum())
        agree[name] = round(hit / max(n, 1), 3)
    out["gfa_ignitions_matched_3x3_pm1d"] = agree
    log(f"GFA ignition cell-days matched (3x3, ±1d) 2013-2025: {agree}")

    # ---------------------------------------------------------------- v3 false alarms under union labels (fold B eval 2024, 24h)
    r = pickle.loads((ROOT / "data" / "05_multimodal_fusion" / "g010" / "runs_v3" / "WBNnR_B_24h.pkl").read_bytes())
    e = r["parts"]["eval"]
    t1, c = e["t0"].astype(int) + 1, e["cell"].astype(int)
    pv = e["p"]
    n_alert = int(L0[t1, c].sum())  # alerts = as many as L0 positives (precision = recall point for L0)
    top = np.argsort(-pv)[:n_alert]
    res = {}
    for name in ("L0_primary_forest", "L1_primary_forest+wild", "L2_viirs_union_fw", "L3_viirs+modis_fw"):
        y = V[name][t1, c]
        res[name] = {"pos_rate": round(float(y.mean()), 5), "pr_auc": round(float(ap(y, pv)), 4), "precision_top": round(float(y[top].mean()), 4),
                     "recall_top": round(float(y[top].sum() / max(y.sum(), 1)), 4)}
    yu = V["L3_viirs+modis_fw"][t1, c]
    y0 = L0[t1, c]
    fp = ~y0[top]
    res["v3_false_alarms_that_are_union_fires"] = round(float(yu[top][fp].mean()), 4)
    out["v3_foldB_2024_24h_vs_labels"] = res
    out["v3_foldB_n_alerts"] = n_alert
    log(f"v3 fold B 2024 24h scored on each label: {json.dumps(res, indent=1)}")

    OUT.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    log(f"-> {OUT}")


if __name__ == "__main__":
    main()
