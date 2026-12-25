"""Step 2 (Stage 05 v5.6): `MCD64A1` Historical Label Audit & Label-Cleaned Training Experiment.

STRICT ZERO-LEAKAGE GOVERNANCE:
  - `MCD64A1` is NEVER used as a prediction input feature!
  - Part A audits historical FIRMS label cleanliness over `2022-07-01..max_mcd64_date` (2026-10-31):
      1. Yearly & ecoregion breakdown of MCD64A1 burned scars vs FIRMS hotspots.
      2. Cloud-missed large fires: % of MCD64A1 burns missed by FIRMS, and % under cloud cover.
      3. Small sub-pixel fires: % of FIRMS positives with no MCD64A1 scar within ±3 days.
      4. Test False-Positive Audit (WATCH/WARNING/CRITICAL): how many "FP" alerts were actually
         verified MCD64A1 burns (exact window & ±3d uncertainty) -> Raw vs MCD64-Adjusted Precision!
  - Part B runs a controlled Train-ONLY label-cleaning experiment (exact 165 `M1_v5` features, 1-seed):
      * `M1_v5_CleanBase`: Original FIRMS labels, w=1.0
      * `M2_v56_TrainUnion_MCD64`: Train y = FIRMS | (MCD64 >= 2 px)
      * `M3_v56_PU_MaskBurnedNeg`: Keep y = FIRMS, mask w=0 on Train negatives with MCD64 ±3d >= 1 px
    Evaluated on BOTH Standard Original FIRMS Test (501d, N=230,460) AND MCD64-Cleaned Union Test
    (488d, 2025-07-01..2026-10-31, N=224,480).

Outputs (isolated under models/fusion_v56/):
  - models/fusion_v56/multimodal_fusion_v56.joblib
  - models/fusion_v56/metrics_mcd64a1_v56.json
  - reports/STAGE05_V56_MCD64A1_LABEL_AUDIT_REPORT.md
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v45 = _load_mod("v45_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03e_train_multimodal_fusion_v45.py")
v5f = _load_mod("v5f_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03g_train_fresh_specialist_v5.py")
v5 = _load_mod("v5_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03h_train_multimodal_fusion_v5.py")
v55 = _load_mod("v55_mod", PROJECT_ROOT / "ml_pipeline" / "05_multimodal_fusion" / "03i_train_multimodal_fusion_v55_modis.py")

MCD_PATH = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external" / "mcd64a1_burned_area_daily_460grid_2022h2_2026.parquet"
MCD_META = PROJECT_ROOT / "data" / "04_weather_risk_forecasting" / "external" / "mcd64a1_burned_area_meta.json"
OUT_DIR = PROJECT_ROOT / "models" / "fusion_v56"
MODEL_OUT = OUT_DIR / "multimodal_fusion_v56.joblib"
METRICS_OUT = OUT_DIR / "metrics_mcd64a1_v56.json"
REPORT_MD = PROJECT_ROOT / "reports" / "STAGE05_V56_MCD64A1_LABEL_AUDIT_REPORT.md"

MCD_COLS = [
    "mcd64_has_coverage", "mcd64_burned_px_0d", "mcd64_burned_ha_0d",
    "mcd64_unc_mean_0d", "mcd64_unc_le3_px_0d", "mcd64_unmapped_frac",
    "mcd64_fire_24h_px1", "mcd64_fire_24h_px2",
    "mcd64_fire_48h_px1", "mcd64_fire_48h_px2",
    "mcd64_fire_72h_px1", "mcd64_fire_72h_px2",
    "mcd64_near_3d_px1", "mcd64_near_3d_px2",
]


def sl(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return v5.sl(p, eps)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Stage 05 v5.6] Loading base + ERA5-SM + MCD64A1 ...", flush=True)

    art_v45 = joblib.load(v5.V45_MODEL_PATH)
    m_v45 = json.loads(v5.V45_METRICS_PATH.read_text(encoding="utf-8"))
    mcd_meta = json.loads(MCD_META.read_text(encoding="utf-8"))
    max_mcd_date = str(mcd_meta["max_end_date"])

    base = pd.read_parquet(v45.FUSION_V3_PATH)
    base["issue_date"] = base["issue_date"].astype(str)
    base["grid_id"] = base["grid_id"].astype(str)
    base = (
        base.merge(pd.read_parquet(v45.LUNAR_PATH), on="issue_date", how="left")
        .merge(pd.read_parquet(v45.OSM_PATH), on="grid_id", how="left")
        .merge(pd.read_parquet(v45.WC_PATH), on="grid_id", how="left")
        .sort_values(["issue_date", "grid_id"])
        .reset_index(drop=True)
    )
    nwp_b = pd.read_parquet(v45.NWP_BASE_PATH); nwp_b["issue_date"] = nwp_b["issue_date"].astype(str); nwp_b["grid_id"] = nwp_b["grid_id"].astype(str)
    nwp_r = pd.read_parquet(v45.NWP_RICH_PATH); nwp_r["issue_date"] = nwp_r["issue_date"].astype(str); nwp_r["grid_id"] = nwp_r["grid_id"].astype(str)
    nwp_h = pd.read_parquet(v45.NWP_HIST_PATH); nwp_h["issue_date"] = nwp_h["issue_date"].astype(str); nwp_h["grid_id"] = nwp_h["grid_id"].astype(str)
    era5_sm = pd.read_parquet(v5.ERA5_SM_PATH); era5_sm["issue_date"] = era5_sm["issue_date"].astype(str); era5_sm["grid_id"] = era5_sm["grid_id"].astype(str)
    tv_oof = pd.read_parquet(v5.TV_LITE_OOF_PATH); tv_oof["issue_date"] = tv_oof["issue_date"].astype(str); tv_oof["grid_id"] = tv_oof["grid_id"].astype(str)
    f13_oof = pd.read_parquet(v5.FRESH13_OOF_PATH); f13_oof["issue_date"] = f13_oof["issue_date"].astype(str); f13_oof["grid_id"] = f13_oof["grid_id"].astype(str)

    mcd = pd.read_parquet(MCD_PATH)
    mcd["issue_date"] = mcd["issue_date"].astype(str)
    mcd["grid_id"] = mcd["grid_id"].astype(str)

    grids = sorted(base["grid_id"].unique().tolist())
    n_g = len(grids)
    adj = v45.build_adj_3x3(grids)
    df = v45.prepare_dataset(base, nwp_b, nwp_r, nwp_h, art_v45["heat_map"], art_v45["eco_map"], adj, n_g)
    df = v5.add_v5_features(df, era5_sm, tv_oof, f13_oof, adj, grids)

    # Merge MCD64A1 strictly for AUDIT & TRAIN-ONLY label cleaning (NEVER in feature list f_m1!)
    df = df.merge(mcd[["issue_date", "grid_id"] + MCD_COLS], on=["issue_date", "grid_id"], how="left")
    df = df.sort_values(["issue_date", "grid_id"]).reset_index(drop=True)
    assert int(df[MCD_COLS].isna().sum().sum()) == 0, "Nulls after MCD64A1 merge!"

    # Compute FIRMS ±3d around t+1 strictly for Part A overlap audit (shape n_d x n_g)
    n_d = len(df) // n_g
    f24 = df["gt_forecast_risk_24h"].to_numpy(dtype=np.int8).reshape(n_d, n_g)
    f_near3 = np.zeros_like(f24)
    for off in range(-3, 4):
        sh = np.zeros_like(f24)
        if off > 0:
            sh[:-off] = f24[off:]
        elif off < 0:
            sh[-off:] = f24[:off]
        else:
            sh = f24
        f_near3 = np.maximum(f_near3, sh)
    df["_firms_near3_t1"] = f_near3.reshape(-1)
    # Also compute FIRMS 24h shifted for 72h audit
    f72 = df["gt_forecast_risk_72h"].to_numpy(dtype=np.int8)

    # =========================================================================
    # PART A: HISTORICAL LABEL CLEANLINESS AUDIT (2022-07-01..max_mcd_date)
    # =========================================================================
    print(f"\n[Audit] Auditing FIRMS vs MCD64A1 (2022-07-01..{max_mcd_date}) ...", flush=True)
    cov = df[df["issue_date"] <= max_mcd_date].copy()
    cov["year"] = cov["issue_date"].str[:4]
    cov["is_fg"] = (cov["forest_prob"].to_numpy() >= 0.15) & cov["is_forest_eligible"].to_numpy(dtype=bool)
    cov_fg = cov[cov["is_fg"]]

    yearly_audit = []
    for yr, sub in cov_fg.groupby("year"):
        yearly_audit.append({
            "year": str(yr),
            "rows_fg": int(len(sub)),
            "firms_24h_pos": int((sub["gt_forecast_risk_24h"] == 1).sum()),
            "mcd_px1_24h": int((sub["mcd64_fire_24h_px1"] == 1).sum()),
            "mcd_px2_24h": int((sub["mcd64_fire_24h_px2"] == 1).sum()),
            "mcd_burned_ha": round(float(sub["mcd64_burned_ha_0d"].sum()), 1),
            "mcd_px2_missed_by_firms_exact": int(((sub["mcd64_fire_24h_px2"] == 1) & (sub["gt_forecast_risk_24h"] == 0)).sum()),
            "mcd_px2_missed_by_firms_3d": int(((sub["mcd64_fire_24h_px2"] == 1) & (sub["_firms_near3_t1"] == 0)).sum()),
        })

    eco_audit = []
    for ec, sub in cov_fg.groupby("ecoregion"):
        m1 = sub["mcd64_fire_24h_px1"] == 1
        m2 = sub["mcd64_fire_24h_px2"] == 1
        fp_ = sub["gt_forecast_risk_24h"] == 1
        eco_audit.append({
            "ecoregion": str(ec),
            "firms_24h_pos": int(fp_.sum()),
            "mcd_px1_24h": int(m1.sum()),
            "mcd_px2_24h": int(m2.sum()),
            "mcd_burned_ha": round(float(sub["mcd64_burned_ha_0d"].sum()), 1),
            "mcd_px2_detected_firms_3d_pct": round(float(sub.loc[m2, "_firms_near3_t1"].mean()) * 100.0, 1) if m2.sum() else 0.0,
            "firms_matched_mcd_3d_pct": round(float(sub.loc[fp_, "mcd64_near_3d_px1"].mean()) * 100.0, 1) if fp_.sum() else 0.0,
        })

    def _overlap_stats(sub: pd.DataFrame, m_col: str, f_col: str, f_near_col: str) -> dict[str, Any]:
        mm = sub[m_col] == 1
        ff = sub[f_col] == 1
        n_m = int(mm.sum())
        n_f = int(ff.sum())
        det_exact = int((mm & ff).sum())
        det_3d = int((mm & (sub[f_near_col] == 1)).sum())
        miss_exact = mm & (~ff)
        miss_3d = mm & (sub[f_near_col] == 0)
        cloudy_flag = (sub["cloud_obscured"] == 1) | (sub["nwp_aft_cloud_mean_t1"] >= 70.0)
        # Check cloudy pct on missed fires (note nwp_aft_cloud_mean_t1 > 0 mainly 2022H2-2026)
        n_me = int(miss_exact.sum())
        n_m3 = int(miss_3d.sum())
        return {
            "mcd_total": n_m,
            "firms_total": n_f,
            "mcd_detected_firms_exact": det_exact,
            "mcd_detected_firms_exact_pct": round(det_exact / max(n_m, 1) * 100.0, 2),
            "mcd_detected_firms_3d": det_3d,
            "mcd_detected_firms_3d_pct": round(det_3d / max(n_m, 1) * 100.0, 2),
            "mcd_missed_exact": n_me,
            "mcd_missed_exact_cloudy_pct": round(float(cloudy_flag[miss_exact].mean()) * 100.0, 2) if n_me else 0.0,
            "mcd_missed_3d": n_m3,
            "mcd_missed_3d_cloudy_pct": round(float(cloudy_flag[miss_3d].mean()) * 100.0, 2) if n_m3 else 0.0,
            "firms_matched_mcd_px1_3d": int((ff & (sub["mcd64_near_3d_px1"] == 1)).sum()),
            "firms_matched_mcd_px1_3d_pct": round(float((sub.loc[ff, "mcd64_near_3d_px1"] == 1).mean()) * 100.0, 2) if n_f else 0.0,
            "baseline_cloudy_pct": round(float(cloudy_flag.mean()) * 100.0, 2),
        }

    # Check also inside ALL rows (including non-forest/edge) vs forest-gated
    ov_24_px1 = _overlap_stats(cov_fg, "mcd64_fire_24h_px1", "gt_forecast_risk_24h", "_firms_near3_t1")
    ov_24_px2 = _overlap_stats(cov_fg, "mcd64_fire_24h_px2", "gt_forecast_risk_24h", "_firms_near3_t1")
    ov_72_px2 = _overlap_stats(cov_fg, "mcd64_fire_72h_px2", "gt_forecast_risk_72h", "_firms_near3_t1")
    ov_24_px2_all = _overlap_stats(cov, "mcd64_fire_24h_px2", "gt_forecast_risk_24h", "_firms_near3_t1")

    # Separate check strictly on NWP-covered 2024-2026 rows for exact nwp_aft_cloud_mean_t1 breakdown
    cov_2426 = cov_fg[cov_fg["issue_date"] >= "2024-01-01"]
    m2_miss_2426 = (cov_2426["mcd64_fire_24h_px2"] == 1) & (cov_2426["_firms_near3_t1"] == 0)
    cld_2426_miss = round(float(((cov_2426.loc[m2_miss_2426, "cloud_obscured"] == 1) | (cov_2426.loc[m2_miss_2426, "nwp_aft_cloud_mean_t1"] >= 70.0)).mean()) * 100.0, 2) if m2_miss_2426.sum() else 0.0

    print(f"  [Audit 24h px>=1 FG] {ov_24_px1}", flush=True)
    print(f"  [Audit 24h px>=2 FG] {ov_24_px2}", flush=True)
    print(f"  [Audit 72h px>=2 FG] {ov_72_px2}", flush=True)
    print(f"  [Audit 24h px>=2 ALL] {ov_24_px2_all} | 2024-26 missed cloudy%={cld_2426_miss}%", flush=True)

    # =========================================================================
    # PART B: CONTROLLED TRAIN-ONLY LABEL-CLEANING EXPERIMENT (exact 165 M1_v5 feats)
    # =========================================================================
    tr = df[df["issue_date"] <= "2024-06-30"].reset_index(drop=True)
    va = df[(df["issue_date"] >= "2024-07-01") & (df["issue_date"] <= "2025-06-30")].reset_index(drop=True)
    te = df[df["issue_date"] >= "2025-07-01"].reset_index(drop=True)
    te_mcd_mask = (te["issue_date"] <= max_mcd_date).to_numpy()
    te_mcd = te[te_mcd_mask].reset_index(drop=True)
    val_days, test_days = int(va["issue_date"].nunique()), int(te["issue_date"].nunique())

    g_tr = (tr["forest_prob"].to_numpy() >= 0.15) & tr["is_forest_eligible"].to_numpy(dtype=bool)
    g_va = (va["forest_prob"].to_numpy() >= 0.15) & va["is_forest_eligible"].to_numpy(dtype=bool)
    g_te = (te["forest_prob"].to_numpy() >= 0.15) & te["is_forest_eligible"].to_numpy(dtype=bool)
    fr_tr_g = tr.loc[g_tr, "is_fresh_regime"].to_numpy(dtype=np.float32)
    fr_te_full = te["is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
    fr_te_mcd = te_mcd["is_fresh_regime"].to_numpy(dtype=np.float32) == 1.0
    dnb_te_full = (te["ecoregion"].astype(str) == "dong_nam_bo").to_numpy()

    f_m1 = v45.BASE_B_COLS + v45.HUMAN_COLS + v45.NWP_BASE_COLS + v45.NWP_RICH_COLS + v5.NWP_T2T3_FWD_COLS + v5.ERA5_SM_COLS + v5f.PILLAR2_COLS
    assert not any(c.startswith("mcd64") for c in f_m1), "LEAKAGE: mcd64 col inside features!"

    Xtr = tr.loc[g_tr, f_m1].astype(np.float32)
    Xva = va.loc[g_va, f_m1].astype(np.float32)
    Xte = te.loc[g_te, f_m1].astype(np.float32)
    L_tr = tr.loc[g_tr, v45.LIN_COLS].astype(np.float32).to_numpy()
    L_va = va.loc[g_va, v45.LIN_COLS].astype(np.float32).to_numpy()
    L_te = te.loc[g_te, v45.LIN_COLS].astype(np.float32).to_numpy()

    tr_n3_px1 = tr.loc[g_tr, "mcd64_near_3d_px1"].to_numpy(dtype=np.int8)

    results: dict[str, Any] = {
        "mcd64_meta": mcd_meta,
        "audit": {
            "date_range": f"2022-07-01..{max_mcd_date}",
            "yearly_fg": yearly_audit,
            "ecoregion_fg": eco_audit,
            "overlap_24h_px1_fg": ov_24_px1,
            "overlap_24h_px2_fg": ov_24_px2,
            "overlap_72h_px2_fg": ov_72_px2,
            "overlap_24h_px2_all_cells": ov_24_px2_all,
            "missed_24h_px2_3d_cloudy_pct_2024_2026": cld_2426_miss,
        },
        "fp_audit_test": {},
        "horizons": {},
    }
    saved_models: dict[str, Any] = {}

    for h in ("24h", "48h", "72h"):
        print(f"\n==================== STAGE 05 v5.6 | HORIZON {h} ====================", flush=True)
        tcol = f"gt_forecast_risk_{h}"
        mcol_px2 = f"mcd64_fire_{h}_px2"
        mcol_px1 = f"mcd64_fire_{h}_px1"

        y_tr_orig = tr.loc[g_tr, tcol].to_numpy(dtype=np.int32)
        y_tr_union = np.maximum(y_tr_orig, tr.loc[g_tr, mcol_px2].to_numpy(dtype=np.int32))
        w_one = np.ones(len(y_tr_orig), dtype=np.float32)
        w_pu_mask = np.where((y_tr_orig == 0) & (tr_n3_px1 == 1), 0.0, 1.0).astype(np.float32)
        n_added_pos = int((y_tr_union == 1).sum() - (y_tr_orig == 1).sum())
        n_masked_neg = int((w_pu_mask == 0.0).sum())
        print(f"  Train cleaning stats: +{n_added_pos} union positives (MCD64>=2px) | {n_masked_neg} masked burned negatives (MCD64 ±3d>=1px)", flush=True)

        y_va_g = va.loc[g_va, tcol].to_numpy(dtype=np.int32)
        yv_full = va[tcol].to_numpy(dtype=np.int32)
        yt_full = te[tcol].to_numpy(dtype=np.int32)
        yt_mcd_firms = te_mcd[tcol].to_numpy(dtype=np.int32)
        yt_mcd_union = np.maximum(yt_mcd_firms, te_mcd[mcol_px2].to_numpy(dtype=np.int32))

        zb_tr = sl(tr.loc[g_tr, f"weather_risk_{h}"].to_numpy())
        zb_va = sl(va.loc[g_va, f"weather_risk_{h}"].to_numpy())
        zb_te = sl(te.loc[g_te, f"weather_risk_{h}"].to_numpy())

        def _cal_full(zv, zt):
            pl = LogisticRegression(C=10.0).fit(zv.reshape(-1, 1), y_va_g)
            pv = np.zeros(len(va), dtype=np.float32); pt = np.zeros(len(te), dtype=np.float32)
            pv[g_va] = np.clip(pl.predict_proba(zv.reshape(-1, 1))[:, 1], 0.0, 1.0)
            pt[g_te] = np.clip(pl.predict_proba(zt.reshape(-1, 1))[:, 1], 0.0, 1.0)
            return pv, pt, pl

        # M0: Exact v4.5 Ref
        pv0 = v5.predict_v45_ref(art_v45, h, va, g_va)
        pt0 = v5.predict_v45_ref(art_v45, h, te, g_te)
        expected_v45 = float(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["all"]["pr_auc"])
        assert abs(float(average_precision_score(yt_full, pt0)) - expected_v45) < 2e-5

        fp_v45_all = int(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["all"]["fp"])
        fp_v45_fr = int(m_v45["horizons"][h]["M3_v45_MultiGBDT_FreshBoost"]["fresh"]["fp"])

        # M1: Clean Base (exact M1_v5)
        zv1, zt1, inf1 = v55.fit_stacker(zb_tr, zb_va, zb_te, Xtr, y_tr_orig, w_one, fr_tr_g, Xva, y_va_g, Xte, L_tr, L_va, L_te, f_m1, seeds=(42,))
        pv1, pt1, pl1 = _cal_full(zv1, zt1)

        # M2: Train Union (FIRMS | MCD64 >= 2px)
        zv2, zt2, inf2 = v55.fit_stacker(zb_tr, zb_va, zb_te, Xtr, y_tr_union, w_one, fr_tr_g, Xva, y_va_g, Xte, L_tr, L_va, L_te, f_m1, seeds=(42,))
        pv2, pt2, pl2 = _cal_full(zv2, zt2)

        # M3: PU Mask Burned Negatives (w=0 where FIRMS==0 & MCD64 ±3d >= 1px)
        zv3, zt3, inf3 = v55.fit_stacker(zb_tr, zb_va, zb_te, Xtr, y_tr_orig, w_pu_mask, fr_tr_g, Xva, y_va_g, Xte, L_tr, L_va, L_te, f_m1, seeds=(42,))
        pv3, pt3, pl3 = _cal_full(zv3, zt3)

        # False-Positive Audit on Test (2025-07-01..2026-10-31, N=224,480) for M0_v45 & M1_v5
        th_wa = v45.opt_f1_th(yv_full, pv1)
        th_wn = v45.find_tier_th(yv_full, pv1, val_days, min_prec=0.65, max_ad=18.0, floor_th=th_wa + 0.05)
        th_cr = v45.find_tier_th(yv_full, pv1, val_days, min_prec=0.80, max_ad=10.0, floor_th=th_wn + 0.05)
        pt1_mcd = pt1[te_mcd_mask]
        mcd_ex = te_mcd[mcol_px1].to_numpy(dtype=np.int8)
        mcd_n3 = te_mcd["mcd64_near_3d_px1"].to_numpy(dtype=np.int8)

        fp_tiers = {}
        for tname, tval in (("WATCH", th_wa), ("WARNING", th_wn), ("CRITICAL", th_cr)):
            al = pt1_mcd >= tval
            n_al = int(al.sum())
            tp_f = int((al & (yt_mcd_firms == 1)).sum())
            fp_m = al & (yt_mcd_firms == 0)
            n_fp = int(fp_m.sum())
            fp_ex_mcd = int((fp_m & (mcd_ex == 1)).sum())
            fp_3d_mcd = int((fp_m & (mcd_n3 == 1)).sum())
            fp_tiers[tname] = {
                "th": round(float(tval), 4),
                "alerts": n_al, "tp_firms": tp_f, "fp_firms": n_fp,
                "fp_verified_mcd_exact": fp_ex_mcd,
                "fp_verified_mcd_exact_pct": round(fp_ex_mcd / max(n_fp, 1) * 100.0, 2),
                "fp_verified_mcd_3d": fp_3d_mcd,
                "fp_verified_mcd_3d_pct": round(fp_3d_mcd / max(n_fp, 1) * 100.0, 2),
                "raw_prec_pct": round(tp_f / max(n_al, 1) * 100.0, 2),
                "adj_prec_exact_pct": round((tp_f + fp_ex_mcd) / max(n_al, 1) * 100.0, 2),
                "adj_prec_3d_pct": round((tp_f + fp_3d_mcd) / max(n_al, 1) * 100.0, 2),
            }
        results["fp_audit_test"][h] = fp_tiers
        print(f"  [FP Audit {h} WATCH] FP={fp_tiers['WATCH']['fp_firms']:,} | verified MCD exact={fp_tiers['WATCH']['fp_verified_mcd_exact']} ({fp_tiers['WATCH']['fp_verified_mcd_exact_pct']}%) | ±3d={fp_tiers['WATCH']['fp_verified_mcd_3d']} ({fp_tiers['WATCH']['fp_verified_mcd_3d_pct']}%) | Prec {fp_tiers['WATCH']['raw_prec_pct']}% -> {fp_tiers['WATCH']['adj_prec_3d_pct']}%", flush=True)

        # Evaluate all models on BOTH Standard FIRMS Test & MCD64 Union Test
        h_out: dict[str, Any] = {
            "train_added_union_pos": n_added_pos, "train_masked_burned_neg": n_masked_neg,
            "fp_v45_all": fp_v45_all, "fp_v45_fresh": fp_v45_fr,
            "models": {},
        }
        pr1_ref = float(average_precision_score(yt_full, pt1))
        for nm, pv, pt in (
            ("M0_v45_Ref", pv0, pt0),
            ("M1_v5_CleanBase", pv1, pt1),
            ("M2_v56_TrainUnion_MCD64", pv2, pt2),
            ("M3_v56_PU_MaskBurnedNeg", pv3, pt3),
        ):
            th = v45.opt_f1_th(yv_full, pv)
            ev_all = v45.eval_counts(yt_full, pt, th, test_days)
            ev_fr = v45.eval_counts(yt_full[fr_te_full], pt[fr_te_full], th, test_days)
            ev_dnb = v45.eval_counts(yt_full[dnb_te_full], pt[dnb_te_full], th, test_days)
            at_a = v5f.eval_at_fixed_fp(yt_full, pt, fp_v45_all)
            at_f = v5f.eval_at_fixed_fp(yt_full[fr_te_full], pt[fr_te_full], fp_v45_fr)

            pt_m = pt[te_mcd_mask]
            u_pr = float(average_precision_score(yt_mcd_union, pt_m))
            u_roc = float(roc_auc_score(yt_mcd_union, pt_m))
            u_f1 = float(f1_score(yt_mcd_union, (pt_m >= th).astype(np.int32), zero_division=0))
            u_fr_pr = float(average_precision_score(yt_mcd_union[fr_te_mcd], pt_m[fr_te_mcd]))

            h_out["models"][nm] = {
                "firms_test": {"all": ev_all, "fresh": ev_fr, "dnb": ev_dnb, "all_at_fp_v45": at_a, "fresh_at_fp_v45": at_f},
                "union_test": {"pr_auc": round(u_pr, 5), "roc_auc": round(u_roc, 5), "f1": round(u_f1, 4), "fresh_pr": round(u_fr_pr, 5)},
            }
            print(
                f"  {nm:24s} | FIRMS PR={ev_all['pr_auc']:.5f} (Δv5={ev_all['pr_auc']-pr1_ref:+.5f}) Fr={ev_fr['pr_auc']:.5f} | "
                f"UNION PR={u_pr:.5f} Fr={u_fr_pr:.5f} | @FP_v45(ALL TP={at_a['tp']}, Fr TP={at_f['tp']})",
                flush=True,
            )

        results["horizons"][h] = h_out
        saved_models[h] = {
            "m1_cleanbase": inf1["bundle"], "m1_platt": pl1,
            "m2_union": inf2["bundle"], "m2_platt": pl2,
            "m3_pumask": inf3["bundle"], "m3_platt": pl3,
            "tiers_m1": {"watch": th_wa, "warning": th_wn, "critical": th_cr},
        }

    joblib.dump({"stage": "05_mcd64a1_v56", "horizons": saved_models, "heat_map": art_v45["heat_map"], "eco_map": art_v45["eco_map"]}, MODEL_OUT, compress=3)
    METRICS_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown Report
    md = [
        "# BÁO CÁO `MCD64A1` (ZERO-AUTH) — KIỂM CHỨNG ĐỘ SẠCH NHÃN LỊCH SỬ & `STAGE 05 v5.6`",
        "",
        f"- **Nguồn kiểm chứng độc lập:** `MCD64A1 C6.1` (500m Burned Area, Planetary Computer STAC, `2022-07-01..{max_mcd_date}`, `0` auth, `0` lỗi tải).",
        f"- **Tổng vết cháy xác nhận (`2022 H2–2026-10`):** **`{mcd_meta['total_burned_ha_2022h2_2026']:,.1f} ha`** | `{mcd_meta['burned_celldays_px1']:,}` ô-ngày (`>=1 px`) | `{mcd_meta['burned_celldays_px2']:,}` ô-ngày (`>=2 px ≈ 43 ha`).",
        "- **Chống rò rỉ tuyệt đối:** `MCD64A1` **KHÔNG BAO GIỜ** làm feature đầu vào (`165` biến giữ nguyên của `M1_v5`); Part B chỉ sửa nhãn/trọng số trong Train `<= 2024-06-30`.",
        "",
        "## Phần A — Kiểm chứng Độ sạch Nhãn lịch sử `FIRMS` tại Việt Nam",
        "",
        "### A1. Thống kê theo năm (tập ô đủ điều kiện rừng)",
        "",
        "| Năm | Ô `FIRMS 24h=1` | Ô `MCD64 >=1px` | Ô `MCD64 >=2px` | Diện tích cháy `MCD64` (ha) | Bỏ sót exact (`t+1`) | Bỏ sót hoàn toàn (`±3d`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in yearly_audit:
        md.append(f"| `{r['year']}` | {r['firms_24h_pos']:,} | {r['mcd_px1_24h']:,} | {r['mcd_px2_24h']:,} | {r['mcd_burned_ha']:,.1f} | {r['mcd_px2_missed_by_firms_exact']:,} | {r['mcd_px2_missed_by_firms_3d']:,} |")

    md += [
        "",
        "### A2. Phân tích Bỏ sót do mây & Cháy nhỏ dưới pixel (`FIRMS` vs `MCD64A1`)",
        "",
        "| Tập kiểm tra | `MCD64` tổng | `FIRMS` bắt exact (`t+1`) | `FIRMS` bắt `±3d` | `MCD64` bị sót (`±3d`) | **% bị sót khi có mây** *(nền chung)* | `FIRMS` có vết `MCD64 ±3d` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, ov in (
        ("`24h px>=1` (rừng)", ov_24_px1),
        ("`24h px>=2` (rừng, ~43ha)", ov_24_px2),
        ("`72h px>=2` (rừng, ~43ha)", ov_72_px2),
        ("`24h px>=2` (mọi ô VN)", ov_24_px2_all),
    ):
        md.append(
            f"| {label} | {ov['mcd_total']:,} | {ov['mcd_detected_firms_exact']:,} ({ov['mcd_detected_firms_exact_pct']}%) | "
            f"{ov['mcd_detected_firms_3d']:,} ({ov['mcd_detected_firms_3d_pct']}%) | {ov['mcd_missed_3d']:,} | "
            f"**{ov['mcd_missed_3d_cloudy_pct']}%** *({ov['baseline_cloudy_pct']}%)* | {ov['firms_matched_mcd_px1_3d_pct']}% |"
        )
    md.append("")
    md.append(f"- Riêng giai đoạn có đủ `NWP mây` (`2024–2026`, `px>=2`): tỷ lệ vết cháy bị `FIRMS` bỏ sót (`±3d`) rơi vào điều kiện có mây = **`{cld_2426_miss}%`**.")
    md += [
        "",
        "### A3. Phân bố theo Vùng sinh thái (tập rừng)",
        "",
        "| Vùng sinh thái | `FIRMS 24h=1` | `MCD64 >=1px` | `MCD64 >=2px` | Diện tích (ha) | `MCD64>=2px` được `FIRMS` bắt (`±3d`) | `FIRMS` khớp `MCD64` (`±3d`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eco_audit:
        md.append(f"| `{r['ecoregion']}` | {r['firms_24h_pos']:,} | {r['mcd_px1_24h']:,} | {r['mcd_px2_24h']:,} | {r['mcd_burned_ha']:,.1f} | {r['mcd_px2_detected_firms_3d_pct']}% | {r['firms_matched_mcd_3d_pct']}% |")

    md += [
        "",
        f"### A4. Kiểm toán 'Báo giả (`FP`)' trên Test (`2025-07-01..{max_mcd_date}`, `N = {len(te_mcd):,}`, dùng `M1_v5_CleanBase`)",
        "",
        "| Horizon | Tầng | Tổng báo | `FP` theo `FIRMS` | **`FP` có vết `MCD64` exact** | **`FP` có vết `MCD64 ±3d`** | `Prec` gốc | **`Prec` hiệu chỉnh `±3d`** |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for h in ("24h", "48h", "72h"):
        for tn in ("WATCH", "WARNING", "CRITICAL"):
            x = results["fp_audit_test"][h][tn]
            md.append(
                f"| `{h}` | `{tn}` | {x['alerts']:,} | {x['fp_firms']:,} | **{x['fp_verified_mcd_exact']:,}** ({x['fp_verified_mcd_exact_pct']}%) | "
                f"**{x['fp_verified_mcd_3d']:,}** ({x['fp_verified_mcd_3d_pct']}%) | {x['raw_prec_pct']}% | **{x['adj_prec_3d_pct']}%** |"
            )

    md += [
        "",
        "## Phần B — Thí nghiệm Huấn luyện Nhãn sạch (`Stage 05 v5.6`, `165` features y hệt `M1_v5`)",
        "",
    ]
    for h in ("24h", "48h", "72h"):
        hr = results["horizons"][h]
        r1 = hr["models"]["M1_v5_CleanBase"]
        md += [
            f"### Horizon `{h}` *(Train: `+{hr['train_added_union_pos']}` dương `Union`, `{hr['train_masked_burned_neg']}` âm bị che `w=0`)*",
            "",
            "| Mô hình | `FIRMS PR` | `Δ vs M1` | `FIRMS Fresh` | `FIRMS ĐNB` | `ECE` | `UNION PR` | `UNION Fresh` | `TP @ FP_v45 (ALL / Fr)` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for nm in ("M0_v45_Ref", "M1_v5_CleanBase", "M2_v56_TrainUnion_MCD64", "M3_v56_PU_MaskBurnedNeg"):
            d = hr["models"][nm]
            fa, ff, fd = d["firms_test"]["all"], d["firms_test"]["fresh"], d["firms_test"]["dnb"]
            aa, af = d["firms_test"]["all_at_fp_v45"], d["firms_test"]["fresh_at_fp_v45"]
            ut = d["union_test"]
            md.append(
                f"| `{nm}` | **{fa['pr_auc']:.5f}** | **{fa['pr_auc']-r1['firms_test']['all']['pr_auc']:+.5f}** | {ff['pr_auc']:.5f} | {fd['pr_auc']:.5f} | {fa['ece']:.5f} | "
                f"**{ut['pr_auc']:.5f}** | {ut['fresh_pr']:.5f} | {aa['tp']:,} / {af['tp']:,} |"
            )
        md.append("")

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Stage 05 v5.6] ALL DONE in {time.time()-t0:.1f}s -> {MODEL_OUT}, {METRICS_OUT}, {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
