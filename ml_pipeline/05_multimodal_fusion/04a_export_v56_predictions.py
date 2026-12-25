"""Phase 0.3 (Stage 05 v6): Export per-cell Val + Test predictions of the saved v5.6 bundle.

Replays `models/fusion_v56/multimodal_fusion_v56.joblib` (no retraining):
  * `m1_cleanbase` == M1_v5 champion on FIRMS labels (165 features)
  * `m2_union`     == M2_v56 champion on UNION labels (FIRMS ∪ MCD64A1 >= 2px)
and asserts the replayed Test PR-AUC matches `metrics_mcd64a1_v56.json` (|Δ| < 2e-5).

Output (CPU, ~minutes):
  - data/05_multimodal_fusion/analysis/v56_preds_val_test.parquet
  - data/05_multimodal_fusion/analysis/v56_preds_meta.json  (thresholds, replay check, row counts)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_v6 as ev  # noqa: E402
import v6_data  # noqa: E402

PROJECT_ROOT = v6_data.PROJECT_ROOT
BUNDLE_PATH = PROJECT_ROOT / "models" / "fusion_v56" / "multimodal_fusion_v56.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "fusion_v56" / "metrics_mcd64a1_v56.json"
OUT_PQ = v6_data.ANALYSIS_DIR / "v56_preds_val_test.parquet"
OUT_META = v6_data.ANALYSIS_DIR / "v56_preds_meta.json"

CONTEXT_COLS = [
    "issue_date", "grid_id", "ecoregion", "month", "forest_prob", "is_forest_eligible",
    "is_fresh_regime", "fire_self_1d", "fire_self_3d", "fire_prev_30d", "days_since_fire",
    "neighbor_3x3_fire_lag1_3d", "neighbor_3x3_fire_lag1_7d", "nb5x5_fire_3d", "eco_fire_1d",
    "has_hotspot_today", "hotspot_count", "frp_max", "persistence_24h", "persistence_72h",
    "cloud_obscured", "rain_mm", "fwi", "vpd_max_kpa",
    "nwp_aft_cloud_mean_t1", "nwp_rain_t1", "nwp_rain_t2", "nwp_rain_t3", "nwp_aft_vpd_max_t1",
    "weather_risk_24h", "weather_risk_48h", "weather_risk_72h",
    "gt_forecast_risk_24h", "gt_forecast_risk_48h", "gt_forecast_risk_72h",
] + v6_data.MCD_COLS


def main() -> None:
    t0 = time.time()
    v6_data.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    print("[0.3] Building v5.6 feature frame (CPU) ...", flush=True)
    df, grids, _ = v6_data.build_feature_frame(include_mcd=True)
    print(f"  frame: {len(df):,} rows x {df.shape[1]} cols, {len(grids)} grids ({time.time()-t0:.0f}s)", flush=True)

    va_m = ev.date_mask(df["issue_date"], *ev.LEGACY_VAL)
    te_m = df["issue_date"].to_numpy().astype(str) >= ev.TEST[0]
    va = df[va_m].reset_index(drop=True)
    te = df[te_m].reset_index(drop=True)
    g_va, g_te = ev.forest_gate(va), ev.forest_gate(te)
    val_days, test_days = int(va["issue_date"].nunique()), int(te["issue_date"].nunique())

    bundle = joblib.load(BUNDLE_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    out_va = va[CONTEXT_COLS].copy(); out_va["split"] = "val"
    out_te = te[CONTEXT_COLS].copy(); out_te["split"] = "test"
    meta: dict = {"bundle": str(BUNDLE_PATH.relative_to(PROJECT_ROOT)), "val_days": val_days, "test_days": test_days,
                  "val_rows": int(len(va)), "test_rows": int(len(te)), "horizons": {}}

    for h in ev.HORIZONS:
        hb = bundle["horizons"][h]
        yv = va[f"gt_forecast_risk_{h}"].to_numpy(dtype=np.int32)
        yt = te[f"gt_forecast_risk_{h}"].to_numpy(dtype=np.int32)
        hm: dict = {}
        for tag, bk, pk, mk in (("m1", "m1_cleanbase", "m1_platt", "M1_v5_CleanBase"),
                                ("m2", "m2_union", "m2_platt", "M2_v56_TrainUnion_MCD64")):
            pv, _ = v6_data.predict_stacker(hb[bk], hb[pk], va, g_va, h)
            pt, _ = v6_data.predict_stacker(hb[bk], hb[pk], te, g_te, h)
            got = float(average_precision_score(yt, pt))
            exp = float(metrics["horizons"][h]["models"][mk]["firms_test"]["all"]["pr_auc"])
            ok = abs(got - exp) < 2e-5
            print(f"  [{h} {tag}] replay Test PR-AUC={got:.5f} vs published {exp:.5f} -> {'OK' if ok else 'MISMATCH'}", flush=True)
            if not ok:
                raise SystemExit(f"Replay mismatch for {h} {tag}: {got:.6f} vs {exp:.6f}")
            th_watch = ev.opt_f1_th(yv, pv)
            out_va[f"p_{tag}_{h}"] = pv
            out_te[f"p_{tag}_{h}"] = pt
            hm[tag] = {"test_pr_auc": round(got, 5), "published": exp, "th_watch_valF1": th_watch}
        tiers = hb["tiers_m1"]
        hm["m1"]["tiers"] = {k: float(v) for k, v in tiers.items()}
        meta["horizons"][h] = hm

    out = pd.concat([out_va, out_te], ignore_index=True)
    for c in out.columns:
        if out[c].dtype == np.float64:
            out[c] = out[c].astype(np.float32)
    out.to_parquet(OUT_PQ, index=False, compression="zstd")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[0.3] DONE -> {OUT_PQ} ({len(out):,} rows), {OUT_META} in {meta['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
