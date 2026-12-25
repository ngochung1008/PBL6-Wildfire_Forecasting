"""Grid 0.1° v8 phase 0c — patch the 53 empty label days (2026-08-01 .. 09-22, plus 09-23 where SP has more) with FIRMS SP points, into NEW cubes
(local CPU). The training-time cubes feat_lu/ and labels_lu/ are not touched.

  1. script 18 with G010_GAP_PATCH=1 G010_LU_TAG=_gap -> data/v5/cube/feat_lu_gap/ + labels_lu_gap/
     (LU label, LU fire-history features and climatologies from the patched points; every other array hard-linked)
  2. the all-sensor VIIRS features that the v4 cube built from the same archive (vall_cnt_1d, vall_7d, vall_30d,
     nb1_vall_7d, nb2_vall_30d, anyf_3d, days_since_anyf, n_viirs; vnfire.features.cube formulas, feature day ending
     17:00 VN as in firms.rasterize_aux): counts = existing counts - replaced archive points + SP points. The formulas
     are first re-run on the existing counts and must reproduce the existing arrays on CHECK (2014-01-01 .. 2026-12-07;
     the cube was built with warm-up days before 2011 and its last 3 days used other NRT, so the series ends differ);
     the patched array is then existing + (formulas on patched counts - formulas on existing counts), which is 0 before
     the patch window, and replaces its link in feat_lu_gap/ (unlink first: the links share the inode with
     data/v4/cube/feat). G010_GAP_SKIP18=1 reuses an existing labels_lu_gap/ instead of re-running script 18.
  3. checks: y_lu / features unchanged outside the patch window, LU fire cell-days of the patched weeks vs the same
     weeks of 2019-2025, sensors per day.
MODIS (modis_*; its own archive gap 2026-08-31 .. 09-20) is not patched here.
Output: data/05_multimodal_fusion/g010/g010_gap_patch_build.json
Run: PYTHONIOENCODING=utf-8 PYTHONPATH=. env/Scripts/python.exe ml_pipeline/06_grid010/46_g010_gap_patch_build.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vnfire.features.cube import days_since, load_grid, roll_mean, roll_sum, spatial_sum  # noqa: E402
from vnfire.grid import neighbor_matrix  # noqa: E402
from vnfire.ingest.firms import AUX_CUTOFF_HOUR  # noqa: E402

V5 = ROOT / "data" / "v5" / "cube"
FEAT, GAPF, LAB, GAPL = V5 / "feat_lu", V5 / "feat_lu_gap", V5 / "labels_lu", V5 / "labels_lu_gap"
INTERIM = ROOT / "data" / "v4" / "interim"
OUT = ROOT / "data" / "05_multimodal_fusion" / "g010" / "g010_gap_patch_build.json"
GAP = ("2026-08-01", "2026-09-23")
CHECK = ("2014-01-01", "2026-12-07")
AUXF = ["vall_cnt_1d", "vall_7d", "vall_30d", "nb1_vall_7d", "nb2_vall_30d", "anyf_3d", "days_since_anyf", "n_viirs"]
T0 = time.time()


def log(m):
    print(f"[gap {time.time() - T0:6.0f}s] {m}", flush=True)


def feature_day(vn_datetime: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """firms._feature_day_index: a detection at or after 17:00 VN belongs to the next feature day"""
    fd = (pd.to_datetime(vn_datetime) + pd.Timedelta(hours=24 - AUX_CUTOFF_HOUR)).dt.normalize()
    return pd.Series(np.arange(len(dates)), index=dates).reindex(fd).to_numpy()


def counts(pts: pd.DataFrame, dates, nC) -> tuple[np.ndarray, np.ndarray]:
    pts = pts[pts["fire_class"].astype(str) != "industrial"]
    di = feature_day(pts["vn_datetime"], dates)
    ok = ~np.isnan(di)
    cnt = np.zeros((len(dates), nC), np.float64)
    np.add.at(cnt, (di[ok].astype(int), pts["cell_idx"].to_numpy()[ok]), 1.0)
    sat = pts["satellite"].astype(str).to_numpy()[ok]
    per_sat = {s: np.bincount(di[ok].astype(int)[sat == s], minlength=len(dates)) > 0 for s in np.unique(sat)}
    return cnt, per_sat


def derived(vall_cnt: np.ndarray, mod_cnt: np.ndarray, n_daily: np.ndarray, adj1, adj2) -> dict:
    vall = (vall_cnt > 0).astype(np.float32)
    mod = (mod_cnt > 0).astype(np.float32)
    anyf = np.maximum(vall, mod)
    F = {"vall_cnt_1d": np.log1p(vall_cnt).astype(np.float32), "vall_7d": roll_sum(vall, 7), "vall_30d": roll_sum(vall, 30)}
    F["nb1_vall_7d"] = spatial_sum(F["vall_7d"], adj1)
    F["nb2_vall_30d"] = spatial_sum(F["vall_30d"], adj2)
    F["anyf_3d"] = roll_sum(anyf, 3)
    F["days_since_anyf"] = days_since(anyf > 0, cap=1000)
    F["n_viirs"] = np.repeat(roll_mean(n_daily.astype(np.float32)[:, None], 7), vall.shape[1], axis=1).astype(np.float32)
    return F


def maxdiff(a, b) -> float:
    return float(np.nanmax(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def main() -> None:
    res: dict = {"note": __doc__.split("\n")[0]}
    # ---- 1. label + LU history features (script 18, patched, new directories)
    if os.environ.get("G010_GAP_SKIP18", "") == "1" and (GAPL / "y_lu.npy").is_file():
        log("script 18 skipped (G010_GAP_SKIP18=1): reusing labels_lu_gap/ and feat_lu_gap/")
        res["script18_log_tail"] = "skipped"
    else:
        env = dict(os.environ, G010_GAP_PATCH="1", G010_LU_TAG="_gap", PYTHONIOENCODING="utf-8", PYTHONPATH=str(ROOT))
        r = subprocess.run([sys.executable, str(ROOT / "ml_pipeline" / "06_grid010" / "18_g010_build_lu_labels.py")], env=env,
                           capture_output=True, text=True, encoding="utf-8")
        print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
        if r.returncode != 0:
            sys.exit("script 18 failed")
        res["script18_log_tail"] = r.stdout.strip().splitlines()[-6:]
    dates = pd.DatetimeIndex(np.load(FEAT / "dates.npy"))
    T = len(dates)
    g = load_grid().reset_index(drop=True)
    nC = len(g)
    adj1, adj2 = neighbor_matrix(1, g=g), neighbor_matrix(2, g=g)

    # ---- 2. all-sensor VIIRS features
    E = {k: np.asarray(np.load(FEAT / f"{k}.npy", mmap_mode="r"), np.float32) for k in AUXF + ["modis_cnt_1d"]}
    vall_cnt = np.rint(np.expm1(E["vall_cnt_1d"].astype(np.float64)))
    mod_cnt = np.rint(np.expm1(E["modis_cnt_1d"].astype(np.float64)))
    # daily number of VIIRS sensors behind n_viirs (7-day mean): from the archive + NRT points as the cube used them
    pts = pd.read_parquet(INTERIM / "firms_points.parquet", columns=["satellite", "vn_datetime", "vn_date", "cell_idx", "fire_class"])
    nrt = pd.read_parquet(INTERIM / "firms_nrt_points.parquet", columns=["satellite", "vn_datetime", "vn_date", "cell_idx", "fire_class"])
    last = pts.groupby("satellite")["vn_date"].max()
    nrt = nrt[nrt["vn_date"] > nrt["satellite"].map(last).fillna(pd.Timestamp("1900-01-01"))]
    allp = pd.concat([pts, nrt], ignore_index=True)
    cnt_rebuilt, per_sat = counts(allp, dates, nC)
    n_daily = np.sum([v for v in per_sat.values()], axis=0).astype(np.float32)
    D0 = derived(vall_cnt, mod_cnt, n_daily, adj1, adj2)
    ck = np.asarray((dates >= CHECK[0]) & (dates <= CHECK[1]))
    rep = {k: maxdiff(D0[k][ck], E[k][ck]) for k in AUXF}
    res["reproduce_existing_on_check_days"] = {"days": list(CHECK), **{k: round(v, 6) for k, v in rep.items()}}
    res["reproduce_existing_whole_series"] = {k: round(maxdiff(D0[k], E[k]), 6) for k in AUXF}
    res["rebuilt_counts_vs_existing"] = {"cells_equal_share": round(float((cnt_rebuilt == vall_cnt).mean()), 6),
                                         "max_abs": float(np.abs(cnt_rebuilt - vall_cnt).max())}
    log(f"reproduction on {CHECK} (max |diff|): {rep}; whole series {res['reproduce_existing_whole_series']}; "
        f"counts rebuilt from points vs cube: {res['rebuilt_counts_vs_existing']}")
    bad = {k: v for k, v in rep.items() if v > 1e-4 and k != "n_viirs"}
    if bad or rep["n_viirs"] > 1e-3:
        res["patched_aux"] = False
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        sys.exit(f"formulas do not reproduce the cube arrays: {bad or rep} -> aux features NOT patched")
    gp = pd.read_parquet(INTERIM / "firms_sp_gap_patch_points.parquet")
    pairs = set(zip(gp["satellite"].astype(str), pd.to_datetime(gp["vn_date"])))
    rep_old = allp[[k in pairs for k in zip(allp["satellite"].astype(str), pd.to_datetime(allp["vn_date"]))]]
    c_old, s_old = counts(rep_old, dates, nC)
    c_new, s_new = counts(gp, dates, nC)
    touched = np.any((c_old > 0) | (c_new > 0), axis=1)
    res["rebuilt_counts_vs_existing_on_patched_feature_days"] = {
        "days": int(touched.sum()), "cells_equal_share": round(float((cnt_rebuilt[touched] == vall_cnt[touched]).mean()), 6),
        "replaced_points_not_in_cube": int(np.maximum(c_old - vall_cnt, 0).sum())}
    vall_new = np.maximum(vall_cnt - c_old + c_new, 0)
    sat_all = {s: per_sat.get(s, np.zeros(T, bool)).copy() for s in set(per_sat) | set(s_new)}
    for s, v in s_new.items():
        sat_all[s] |= v
    n_new = np.sum([v for v in sat_all.values()], axis=0).astype(np.float32)
    D1 = derived(vall_new, mod_cnt, n_new, adj1, adj2)
    changed = {}
    for k in AUXF:
        P = (E[k].astype(np.float64) + (D1[k].astype(np.float64) - D0[k].astype(np.float64))).astype(np.float32)
        d = np.any(np.abs(P - E[k]) > 1e-6, axis=1)
        changed[k] = [str(dates[d].min().date()), str(dates[d].max().date()), int(d.sum())] if d.any() else None
        assert not d[np.asarray(dates < GAP[0])].any(), f"{k} changed before the patch window"
        dst = GAPF / f"{k}.npy"
        if dst.exists():
            dst.unlink()  # a hard link to data/v4/cube/feat: never write through it
        np.save(dst, P)
    res["patched_aux"] = True
    res["aux_days_changed"] = changed
    res["aux_points_added_minus_removed"] = int(c_new.sum() - c_old.sum())
    log(f"aux features patched; days changed: {changed}")
    for k in AUXF:  # the training-time arrays must be untouched
        assert maxdiff(np.load(FEAT / f"{k}.npy", mmap_mode="r"), E[k]) == 0.0, k

    # ---- 3. checks
    y0, y1 = np.load(LAB / "y_lu.npy"), np.load(GAPL / "y_lu.npy")
    lo, hi = pd.Timestamp(GAP[0]) - pd.Timedelta(days=3), pd.Timestamp(GAP[1]) + pd.Timedelta(days=3)
    inside = np.asarray((dates >= lo) & (dates <= hi))
    diff_days = np.any(y0 != y1, axis=1)
    v0, v1 = np.load(FEAT / "label_valid.npy"), np.load(GAPF / "label_valid.npy")
    n0, n1 = np.load(LAB / "n_sensor_label.npy"), np.load(GAPL / "n_sensor_label.npy")
    res["label_checks"] = {
        "days_with_changed_y_lu": int(diff_days.sum()), "changed_days_outside_patch_window": int((diff_days & ~inside).sum()),
        "fire_cell_days_added": int(y1.sum() - y0.sum()), "valid_days_before_after": [int(v0.sum()), int(v1.sum())],
        "gap_days_sensors": pd.Series(n1[np.asarray((dates >= GAP[0]) & (dates <= GAP[1]))]).value_counts().to_dict(),
        "first_last_changed_day": [str(dates[diff_days].min().date()), str(dates[diff_days].max().date())] if diff_days.any() else None}
    # LU fire cell-days per valid day in the patched window vs the same calendar window of 2019-2025
    def rate(Y, V, a, b):
        m = np.asarray((dates >= a) & (dates <= b)) & V
        return round(float(Y[m].sum() / max(m.sum(), 1)), 1)
    same = {str(y): rate(y1, v1, pd.Timestamp(f"{y}-08-01"), pd.Timestamp(f"{y}-09-23")) for y in range(2019, 2027)}
    res["fire_cells_per_day_aug01_sep23"] = same
    res["fire_cells_per_day_around"] = {"2026-07-01..07-31": rate(y1, v1, pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-31")),
                                        "2026-09-24..10-20": rate(y1, v1, pd.Timestamp("2026-09-24"), pd.Timestamp("2026-10-20"))}
    rec = ["ff_cnt_1d", "ff_7d", "ff_30d", "ff_rate_365d", "days_since_ff", "nb1_ff_7d"]
    res["lu_history_days_changed"] = {}
    for k in rec:
        a, b = np.load(FEAT / f"{k}.npy", mmap_mode="r"), np.load(GAPF / f"{k}.npy", mmap_mode="r")
        d = np.any(np.abs(np.asarray(a) - np.asarray(b)) > 1e-6, axis=1)
        res["lu_history_days_changed"][k] = [str(dates[d].min().date()), str(dates[d].max().date()), int(d.sum())] if d.any() else None
    log(f"label checks {res['label_checks']}")
    log(f"fire cells/day Aug01-Sep23 by year {same}; around {res['fire_cells_per_day_around']}")
    log(f"LU history days changed {res['lu_history_days_changed']}")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"-> {OUT}")


if __name__ == "__main__":
    main()
