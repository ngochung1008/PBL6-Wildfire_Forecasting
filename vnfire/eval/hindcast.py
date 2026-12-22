"""Hindcast ("che dữ liệu"): pretend today is AS_OF and forecast TARGET, then compare with what really happened.

Every feature is read through ``FeatureStore.make_X`` at the as-of index only; with ``--strict`` the feature
arrays are physically truncated after AS_OF before predicting (proves nothing after AS_OF can leak).

    python -m vnfire.eval.hindcast --as-of 2026-07-31 --target 2026-10-01
    python -m vnfire.eval.hindcast --as-of 2026-03-10 --lead 3 --top 30 --pixels

Outputs: reports/v4/hindcast/hindcast_<asof>_<target>.csv (+ _pixels.parquet) and a printed summary.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from vnfire.config import MAX_LEAD, REPORTS_V4, V4_STATIC
from vnfire.features.samples import FeatureStore
from vnfire.models.forecaster import Forecaster


def hindcast(as_of: str, target: str | None = None, lead: int | None = None, top: int = 30, strict: bool = True,
             pixels: bool = False, store: FeatureStore | None = None, fc: Forecaster | None = None) -> dict:
    store = store or FeatureStore()
    fc = fc or Forecaster()
    t0 = store.date_index(as_of)
    if t0 < 0 or t0 >= len(store.dates):
        raise ValueError(f"as_of {as_of} outside feature range {store.dates[0].date()}..{store.dates[-1].date()}")
    if lead is None:
        lead = (pd.Timestamp(target) - pd.Timestamp(as_of)).days
    T = pd.Timestamp(as_of) + pd.Timedelta(days=lead)
    note = None
    lead_model = lead
    if lead > MAX_LEAD:
        lead_model = MAX_LEAD
        note = f"lead {lead} > {MAX_LEAD} days: beyond deterministic predictability; using the {MAX_LEAD}-day (climatological) regime"
    if lead < 1:
        raise ValueError("target must be after as_of")

    F_backup = None
    if strict:  # physically hide everything after as_of
        F_backup = store.F
        store.F = {k: v[: t0 + 1] for k, v in store.F.items()}
    try:
        cells = np.arange(store.n_cells)
        X = store.make_X(np.full(store.n_cells, t0), cells, np.full(store.n_cells, lead_model), use_loyo=False)
    finally:
        if F_backup is not None:
            store.F = F_backup
    fc.bind(store)  # align columns by name before any predict (models were trained on different feature sets)
    p_fire = fc.predict("fire_core", X, lead_model)
    p_rain = fc.predict("rain_core", X, lead_model) if fc.has("rain_core") else np.full(store.n_cells, np.nan)
    from vnfire.regions import region_names_of

    thr = fc.thresholds_for("fire_core", lead_model, region_names_of(store.grid))
    names = store.feature_names()
    clim = X[:, names.index("T_clim_ff")]
    df = store.grid[["grid_id", "lat_center", "lon_center", "ecoregion"]].copy()
    from vnfire.admin2025 import province_table

    pt = province_table()
    if pt is not None:
        pt = pt.set_index("grid_id")
        df["province"] = df["grid_id"].map(pt["province"])
        df["province_old"] = df["grid_id"].map(pt["province_old"])
    else:
        df["province"] = store.grid.get("province_name")
    df["p_fire"] = p_fire
    df["alert"] = (p_fire >= thr).astype(int)
    df["climatology"] = clim
    df["p_rain_ge1mm"] = p_rain
    df["rank"] = df["p_fire"].rank(ascending=False, method="first").astype(int)

    Ti = t0 + lead
    truth = None
    if Ti < len(store.dates) and store.label_valid[Ti]:
        y = store.y_fire[Ti]
        yr = store.y_rain[Ti]
        df["observed_fire"] = y
        df["observed_rain_ge1mm"] = yr
        n_f = int(y.sum())
        topk = df.nsmallest(top, "rank")
        from sklearn.metrics import average_precision_score, roc_auc_score

        truth = {
            "observed_fire_cells": n_f,
            "fires_in_top_k": int(topk["observed_fire"].sum()),
            "top_k": top,
            "alerts": int(df["alert"].sum()),
            "alerts_correct": int((df["alert"] & (df["observed_fire"] == 1)).sum()),
            "fires_detected_by_alerts": int((df["alert"] & (df["observed_fire"] == 1)).sum()),
            "pr_auc_day": round(float(average_precision_score(y, p_fire)), 4) if 0 < n_f < len(y) else None,
            "roc_auc_day": round(float(roc_auc_score(y, p_fire)), 4) if 0 < n_f < len(y) else None,
            "climatology_pr_auc_day": round(float(average_precision_score(y, clim)), 4) if 0 < n_f < len(y) else None,
            "observed_rain_share": round(float(yr.mean()), 4),
            "mean_predicted_rain_prob": round(float(np.nanmean(p_rain)), 4),
        }
        # cách của Kiểm lâm (cấp Nesterov ≥ III trên ô có rừng, tính tại as-of) so với v4 cảnh báo CÙNG số ô
        from vnfire.features.fwi import nesterov_class

        ncls = nesterov_class(np.expm1(X[:, names.index("nesterov_log")]))
        kl = (ncls >= 3) & store.grid["is_forest_eligible"].to_numpy(dtype=bool)
        k = int(kl.sum())
        truth["kiemlam_ge3_cells"] = k
        truth["kiemlam_ge3_fires"] = int((kl & (y > 0)).sum())
        truth["v4_same_area_fires"] = int(df.loc[df["rank"] <= k, "observed_fire"].sum()) if k else 0
        df["kiemlam_ge3"] = kl.astype(int)
    out_dir = REPORTS_V4 / "hindcast"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"hindcast_{pd.Timestamp(as_of).date()}_{T.date()}"
    df.sort_values("rank").to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
    if pixels and (V4_STATIC / "pixel_q_1km.parquet").is_file():
        from vnfire.models.downscale import pixel_risk

        q = pd.read_parquet(V4_STATIC / "pixel_q_1km.parquet")
        q["p_fire_1km"] = pixel_risk(p_fire, q)
        q.nlargest(5000, "p_fire_1km").to_parquet(out_dir / f"{stem}_pixels.parquet", index=False)
    summary = {
        "as_of": str(pd.Timestamp(as_of).date()),
        "target": str(T.date()),
        "lead_days": int(lead),
        "note": note,
        "strict_truncation": strict,
        "threshold": float(np.median(thr)),
        "top_cells": df.nsmallest(top, "rank")[["grid_id", "province", "lat_center", "lon_center", "p_fire", "climatology"]]
        .round(4).to_dict(orient="records"),
        "truth": truth,
        # để vẽ bản đồ: ô xếp hạng cao (top) + ô cảnh báo + ô cháy thật
        "map_cells": df[(df["rank"] <= max(top, 1)) | (df["alert"] == 1) | (df.get("observed_fire", 0) == 1)]
        [[c for c in ("grid_id", "province", "lat_center", "lon_center", "p_fire", "alert", "rank", "observed_fire", "kiemlam_ge3")
          if c in df]]
        .round(4).to_dict(orient="records"),
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", required=True)
    ap.add_argument("--target", default=None)
    ap.add_argument("--lead", type=int, default=None)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--pixels", action="store_true")
    ap.add_argument("--no-strict", action="store_true")
    a = ap.parse_args()
    s = hindcast(a.as_of, a.target, a.lead, a.top, not a.no_strict, a.pixels)
    print(json.dumps({k: v for k, v in s.items() if k != "top_cells"}, indent=2, ensure_ascii=False, default=str))
    print("Top cells:")
    for r in s["top_cells"][:15]:
        print(f"  {r['grid_id']}  p={r['p_fire']:.3f}  clim={r['climatology']:.3f}")
